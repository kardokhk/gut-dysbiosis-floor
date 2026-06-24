#!/usr/bin/env python
"""Stage 7 — Community detection + keystone identification.

For every (cohort × track × stratum) network from Stage 6:
  * Build bipartite graph (species ↔ metabolite), edge weight = |ρ|.
  * Leiden community detection (RBConfigurationVertexPartition, resolution=1.0, seed=42, weighted).
  * Compute degree, weighted_degree, betweenness (path length = 1/|ρ|), community_id.
  * Keystones: top 10 % by degree centrality, ranked WITHIN each node type.
  * Jackknife robustness (NEW per pipeline doc): leave-one-node-out, recompute degrees, fraction of
    iterations each candidate keystone remains in top 10 %.
  * Betweenness is reported as a secondary metric (not used to define keystones).

Inputs  : analysis/stage6_networks/<STUDY>/<track>/<stratum>/edges_fdr05.tsv
          where <track> ∈ {spearman, partial_spearman, spearman_sgb}
                <stratum> ∈ {<Study.Group> values, "pooled"}
Outputs : analysis/stage7_keystones/<STUDY>/<track>/<stratum>/{nodes,communities,network_metadata,keystones}.tsv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import igraph as ig
import leidenalg

REPO_ROOT = Path(__file__).resolve().parents[3]
TRACKS = ["spearman", "partial_spearman", "spearman_sgb"]
KEYSTONE_FRACTION = 0.10
LEIDEN_SEED = 42
LEIDEN_RESOLUTION = 1.0


def build_graph(edges: pd.DataFrame) -> ig.Graph:
    """Bipartite igraph: species nodes labeled type=0, metabolite nodes type=1."""
    species = edges["species"].astype(str).tolist()
    metab = edges["metabolite"].astype(str).tolist()
    species_set = sorted(set(species))
    metab_set = sorted(set(metab))
    sp_idx = {n: i for i, n in enumerate(species_set)}
    mb_idx = {n: i + len(species_set) for i, n in enumerate(metab_set)}

    edge_list = [(sp_idx[s], mb_idx[m]) for s, m in zip(species, metab)]
    weights = np.abs(edges["rho"].to_numpy()).tolist()
    rho_signed = edges["rho"].to_numpy().tolist()

    g = ig.Graph(n=len(species_set) + len(metab_set), edges=edge_list, directed=False)
    g.vs["name"] = species_set + metab_set
    g.vs["type"] = [False] * len(species_set) + [True] * len(metab_set)  # bipartite
    g.vs["node_type"] = ["species"] * len(species_set) + ["metabolite"] * len(metab_set)
    g.es["weight"] = weights
    g.es["rho"] = rho_signed
    return g


def jackknife_stability(g: ig.Graph, top_k_frac: float = KEYSTONE_FRACTION) -> dict:
    """Leave-one-node-out: per current keystone, fraction of N-1 iterations it remains in top-k%.

    Vectorised via dense adjacency.  For each candidate keystone ks (within its node type T):
      M[u, v] = (deg[u] - deg[ks]) - A[u, v] + A[ks, v]  for u ∈ T \ {ks}, v ∈ V \ {ks}
    A node u is strictly above ks after dropping v iff M[u, v] > 0; ks remains in the top
    k_top iff fewer than k_top type-mates are strictly above it.
    """
    n = g.vcount()
    deg = np.array(g.degree(), dtype=np.int32)
    types = np.array(g.vs["node_type"])

    A = np.zeros((n, n), dtype=np.int8)
    edges_arr = np.array(g.get_edgelist(), dtype=np.int32)
    if edges_arr.size:
        A[edges_arr[:, 0], edges_arr[:, 1]] = 1
        A[edges_arr[:, 1], edges_arr[:, 0]] = 1

    stab: dict = {}
    for nt in ("species", "metabolite"):
        idx = np.where(types == nt)[0]
        if len(idx) < 2:
            continue
        deg_t = deg[idx]
        k_top = max(1, int(np.ceil(len(idx) * top_k_frac)))
        order = np.argsort(-deg_t, kind="stable")
        baseline_top = idx[order[:k_top]]

        for ks in baseline_top:
            tmates = idx[idx != ks]                          # |T|-1
            deg_diff = deg[tmates] - deg[ks]                 # |T|-1
            # M[u, v] for u over tmates, v over all-but-ks
            v_mask = np.arange(n) != ks
            A_tv = A[np.ix_(tmates, np.where(v_mask)[0])]    # |T|-1 × N-1
            A_ks_v = A[ks, v_mask]                           # N-1
            M = deg_diff[:, None] - A_tv + A_ks_v[None, :]   # |T|-1 × N-1
            count_above = (M > 0).sum(axis=0)                # N-1
            survives = int((count_above < k_top).sum())
            stab[int(ks)] = survives / float(count_above.size)
    return stab


def process_network(study: str, track: str, stratum: str, edges_path: Path, out_dir: Path) -> dict | None:
    edges = pd.read_csv(edges_path, sep="\t")
    if edges.empty:
        return None

    g = build_graph(edges)
    n_nodes = g.vcount()
    n_edges = g.ecount()

    # Leiden community detection
    part = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=LEIDEN_RESOLUTION,
        seed=LEIDEN_SEED,
    )
    membership = np.array(part.membership)
    modularity = float(part.modularity)

    # Centralities
    degree = np.array(g.degree())
    weighted_degree = np.array(g.strength(weights="weight"))
    # Betweenness: path length = 1/|ρ| so stronger correlations mean shorter paths.
    inv_w = [1.0 / w if w > 0 else 1e9 for w in g.es["weight"]]
    betweenness = np.array(g.betweenness(weights=inv_w))

    types = np.array(g.vs["node_type"])
    names = np.array(g.vs["name"])

    # Per-node mean ρ direction (positive vs negative associations)
    sign_sum = np.zeros(n_nodes)
    for e in g.es:
        sign_sum[e.source] += e["rho"]
        sign_sum[e.target] += e["rho"]
    mean_rho = sign_sum / np.where(degree > 0, degree, 1)

    # Keystones: top 10% by degree, within each node type
    keystone_species = np.zeros(n_nodes, dtype=bool)
    keystone_metab = np.zeros(n_nodes, dtype=bool)
    for nt, flag in (("species", keystone_species), ("metabolite", keystone_metab)):
        mask = types == nt
        if not mask.any():
            continue
        idx = np.where(mask)[0]
        deg_t = degree[idx]
        k_top = max(1, int(np.ceil(len(idx) * KEYSTONE_FRACTION)))
        top_idx = idx[np.argsort(-deg_t)[:k_top]]
        flag[top_idx] = True

    # Jackknife stability for current keystones only (rest = NaN)
    stab_map = jackknife_stability(g, KEYSTONE_FRACTION)
    stability = np.full(n_nodes, np.nan)
    for v, s in stab_map.items():
        stability[v] = s

    # Write nodes.tsv
    nodes_df = pd.DataFrame(
        {
            "name": names,
            "type": types,
            "degree": degree,
            "weighted_degree": weighted_degree,
            "betweenness": betweenness,
            "community_id": membership,
            "is_keystone_species": keystone_species,
            "is_keystone_metabolite": keystone_metab,
            "mean_rho": mean_rho,
            "jackknife_stability": stability,
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes_df.to_csv(out_dir / "nodes.tsv", sep="\t", index=False)

    # Communities summary
    comm_rows = []
    for cid in sorted(set(membership)):
        mask = membership == cid
        comm_rows.append(
            {
                "community_id": int(cid),
                "size": int(mask.sum()),
                "n_species": int(((types == "species") & mask).sum()),
                "n_metabolites": int(((types == "metabolite") & mask).sum()),
            }
        )
    comm_df = pd.DataFrame(comm_rows)
    comm_df.to_csv(out_dir / "communities.tsv", sep="\t", index=False)

    # Keystones rollup (species + metabolite keystones combined)
    is_keystone = keystone_species | keystone_metab
    keystones_df = nodes_df.loc[is_keystone].copy()
    keystones_df = keystones_df.sort_values(["type", "degree"], ascending=[True, False])
    keystones_df.to_csv(out_dir / "keystones.tsv", sep="\t", index=False)

    n_pos = int((np.array(g.es["rho"]) > 0).sum())
    n_neg = n_edges - n_pos
    density = float(2 * n_edges / (n_nodes * (n_nodes - 1))) if n_nodes > 1 else 0.0

    meta_df = pd.DataFrame(
        [
            {
                "study": study,
                "track": track,
                "stratum": stratum,
                "n_nodes": n_nodes,
                "n_species": int((types == "species").sum()),
                "n_metabolites": int((types == "metabolite").sum()),
                "n_edges": n_edges,
                "n_pos_edges": n_pos,
                "n_neg_edges": n_neg,
                "n_communities": int(len(set(membership))),
                "modularity": round(modularity, 6),
                "density": round(density, 6),
                "n_keystone_species": int(keystone_species.sum()),
                "n_keystone_metabolites": int(keystone_metab.sum()),
                "median_jackknife_stability": float(np.nanmedian(stability))
                if np.isfinite(stability).any()
                else np.nan,
            }
        ]
    )
    meta_df.to_csv(out_dir / "network_metadata.tsv", sep="\t", index=False)
    return meta_df.iloc[0].to_dict()


def run_cohort(study: str) -> int:
    s6 = REPO_ROOT / "analysis" / "stage6_networks" / study
    out_root = REPO_ROOT / "analysis" / "stage7_keystones" / study
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for track in TRACKS:
        track_dir = s6 / track
        if not track_dir.exists():
            continue
        for strat_dir in sorted(track_dir.iterdir()):
            edges_path = strat_dir / "edges_fdr05.tsv"
            if not edges_path.exists():
                continue
            stratum = strat_dir.name
            out_dir = out_root / track / stratum
            row = process_network(study, track, stratum, edges_path, out_dir)
            if row is None:
                # Network is empty → write a placeholder metadata row, no nodes file
                rows.append(
                    {
                        "study": study,
                        "track": track,
                        "stratum": stratum,
                        "n_nodes": 0,
                        "n_species": 0,
                        "n_metabolites": 0,
                        "n_edges": 0,
                        "n_pos_edges": 0,
                        "n_neg_edges": 0,
                        "n_communities": 0,
                        "modularity": np.nan,
                        "density": 0.0,
                        "n_keystone_species": 0,
                        "n_keystone_metabolites": 0,
                        "median_jackknife_stability": np.nan,
                    }
                )
            else:
                rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(out_root / "cohort_summary.tsv", sep="\t", index=False)

    print(
        f"[{study}] networks processed: {len(rows)}; "
        f"keystone-bearing: {int((summary['n_keystone_species'] > 0).sum())}",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("study")
    args = ap.parse_args()
    return run_cohort(args.study)


if __name__ == "__main__":
    sys.exit(main())
