#!/usr/bin/env python3
"""Build species x KO encoded-capacity matrix from UHGG eggNOG TSVs + KEGG KO lists."""
import os, re, glob, json
import pandas as pd

D = os.path.dirname(os.path.abspath(__file__))

# ---- KO definitions ----
PATHWAYS = {
 "polyamine": {
   "K01585":"speA_arginine_decarboxylase",
   "K01480":"speB_agmatinase",
   "K00797":"speE_spermidine_synthase",
   "K01611":"speD_SAMdecarboxylase",
   "K01581":"speC_ornithine_decarboxylase",
   "K11069":"potA_transport","K11070":"potB_transport","K11071":"potC_transport","K11072":"potD_transport",
   "K01582":"adiA_ldcC_lysine_decarboxylase(cadaverine)",
 },
 "butyrate": {
   # upstream acetyl-CoA -> butyryl-CoA backbone (Vital et al. 2014)
   "K00626":"thl_atoB_acetylCoA_acetyltransferase",
   "K00074":"hbd_3hydroxybutyrylCoA_dehydrogenase",
   "K01715":"crt_crotonase_enoylCoA_hydratase",
   "K00248":"bcd_butyrylCoA_dehydrogenase",
   "K03522":"etfA_electron_transfer_flavoprotein_a",
   "K03521":"etfB_electron_transfer_flavoprotein_b",
   # terminal (one of two routes)
   "K01034":"but_butyrylCoA_acetate_CoAtransferase_a(KOgapprone)",
   "K01035":"but_butyrylCoA_acetate_CoAtransferase_b(KOgapprone)",
   "K00929":"buk_butyrate_kinase",
   "K00634":"ptb_phosphotransbutyrylase",
 },
 "choline_TMA": {
   "K20038":"cutC_choline_TMA_lyase",
   "K20037":"cutD_activase",
 },
}
ALL_KO = [k for p in PATHWAYS.values() for k in p]

# roll-up logic per pathway: which KOs constitute "encoded?"
def rollup(present):
    # present: set of KOs
    out = {}
    # POLYAMINE biosynthesis encoded = any biosynthetic decarboxylase/synthase (speA/B/C/D/E), exclude transport-only
    biosyn = {"K01585","K01480","K00797","K01611","K01581"}
    out["polyamine_biosynth_encoded"] = "yes" if (present & biosyn) else "no"
    out["polyamine_speB_speE"] = "yes" if (present & {"K01480","K00797"}) else "no"
    # BUTYRATE: terminal step KO (note: 'but' gene K01034/5 is KO-gap-prone in gut taxa)
    but = ("K01034" in present and "K01035" in present)
    buk = "K00929" in present
    out["butyrate_terminal_KO"] = "+".join([x for x,c in [("but",but),("buk",buk)] if c]) or "none(KO-gap)"
    # Full acyl-CoA backbone: thl(K00626)+hbd(K00074)+crt(K01715)+bcd(K00248)+etfAB
    backbone = {"K00626","K00074","K01715","K00248","K03522","K03521"}
    n_back = len(present & backbone)
    out["butyrate_backbone_n/6"] = f"{n_back}/6"
    out["butyrate_etf"] = "yes" if (present & {"K03522","K03521"}) == {"K03522","K03521"} else "no"
    # CORE annotation-stable call = bcd(K00248) co-occurring with hbd(K00074):
    # the committed reductive steps; crt/thl are KO-gap-prone (e.g. crt missing in F.prau rep).
    core = ("K00248" in present and "K00074" in present)
    out["butyrate_encoded"] = "yes" if core else ("partial" if "K00248" in present else "no")
    # CHOLINE->TMA encoded = cutC (cutD ideally too)
    out["choline_cutC_encoded"] = "yes" if "K20038" in present else "no"
    out["choline_cutCD"] = "yes" if ("K20038" in present and "K20037" in present) else "no"
    return out

# ---- load KO sets per source ----
def ko_from_eggnog(path):
    kos=set()
    with open(path) as f:
        for line in f:
            if line.startswith("#"): continue
            for m in re.findall(r'K\d{5}', line):
                kos.add(m)
    return kos

def ko_from_kegg(path):
    kos=set()
    with open(path) as f:
        for line in f:
            for m in re.findall(r'K\d{5}', line):
                kos.add(m)
    return kos

# species -> (group, provenance, ko_set)
rows = []

# UHGG-derived (primary). map: species -> (group, mgyg)
uhgg = [
 ("Faecalicatena fissicatena","A","MGYG000001368","UHGG (GTDB: Muricomes fissicatena_A)"),
 ("Ruminococcus lactaris","A","MGYG000001310","UHGG (GTDB: Mediterraneibacter lactaris)"),
 ("Fusicatenibacter saccharivorans","A","MGYG000000251","UHGG"),
 ("Faecalibacillus intestinalis","A","MGYG000000045","UHGG"),
 ("Blautia massiliensis","A","MGYG000000142","UHGG (GTDB: Blautia_A)"),
 ("Blautia faecis","A","MGYG000000002","UHGG (GTDB: Blautia_A)"),
 ("Agathobacter rectalis","A","MGYG000002492","UHGG (=Eubacterium rectale)"),
 ("Blautia wexlerae","A","MGYG000001338","UHGG (GTDB: Blautia_A wexlerae_A)"),
 ("Veillonella atypica","B","MGYG000001444","UHGG"),
 ("Streptococcus mitis","B","MGYG000003392","UHGG"),
 ("Mediterraneibacter faecis","B","MGYG000000249","UHGG"),
 ("Allisonella histaminiformans","B","MGYG000002990","UHGG"),
 ("Faecalibacterium prausnitzii","B","MGYG000001300","UHGG (positive control)"),
]
for sp,grp,mgyg,prov in uhgg:
    p = os.path.join(D,"egg",f"{mgyg}.tsv")
    kos = ko_from_eggnog(p)
    rows.append(dict(species=sp,group=grp,provenance=f"{mgyg} | {prov}",source="UHGG",ko=kos & set(ALL_KO),allko=kos))

# KEGG-derived primary (species absent or fallback)
kegg = [
 ("Mogibacterium diversum","B","mdv","KEGG GENOME mdv (Mogibacterium diversum CCUG 47132, type strain) -- FALLBACK (species absent from UHGG)"),
 ("Roseburia inulinivorans (genus proxy: R. hominis)","B","rho","KEGG GENOME rho (Roseburia hominis) -- GENUS PROXY for R. inulinivorans (R. inulinivorans absent from UHGG R207 & KEGG); butyrate positive control"),
]
for sp,grp,org,prov in kegg:
    p = os.path.join(D,"kegg",f"{org}_ko.txt")
    kos = ko_from_kegg(p)
    rows.append(dict(species=sp,group=grp,provenance=f"{org} | {prov}",source="KEGG",ko=kos & set(ALL_KO),allko=kos))

# ---- build matrix ----
out_rows=[]
for r in rows:
    present = r["ko"]
    d = {"species":r["species"],"group":r["group"],"provenance":r["provenance"],"source":r["source"]}
    for ko in ALL_KO:
        d[ko] = 1 if ko in present else 0
    d.update(rollup(set(r["allko"]) & set(ALL_KO)))
    d["n_total_KO_in_genome"]=len(r["allko"])
    out_rows.append(d)

mat = pd.DataFrame(out_rows)
# column order
ko_cols=ALL_KO
roll_cols=["polyamine_biosynth_encoded","polyamine_speB_speE","butyrate_encoded",
           "butyrate_backbone_n/6","butyrate_terminal_KO","butyrate_etf","choline_cutC_encoded","choline_cutCD"]
cols=["species","group","source","provenance"]+ko_cols+roll_cols+["n_total_KO_in_genome"]
mat=mat[cols]
mat=mat.sort_values(["group","species"]).reset_index(drop=True)
mat.to_csv(os.path.join(D,"species_KO_matrix.tsv"),sep="\t",index=False)

# KO legend
with open(os.path.join(D,"KO_legend.tsv"),"w") as f:
    f.write("KO\tgene\tpathway\n")
    for pw,kd in PATHWAYS.items():
        for ko,g in kd.items():
            f.write(f"{ko}\t{g}\t{pw}\n")

print(mat.to_string())
print("\nWrote species_KO_matrix.tsv with", len(mat), "species")

# ---- validation: UHGG vs KEGG for species in both ----
val_pairs = {
 "Veillonella atypica":("MGYG000001444","vat"),
 "Ruminococcus lactaris":("MGYG000001310","rlr"),
 "Blautia wexlerae":("MGYG000001338","bwx"),
 "Blautia massiliensis":("MGYG000000142","bmas"),
 "Faecalibacillus intestinalis":("MGYG000000045","fit"),
 "Agathobacter rectalis":("MGYG000002492","ere"),
 "Streptococcus mitis":("MGYG000003392","smb"),
 "Faecalibacterium prausnitzii":("MGYG000001300","fpr"),
}
print("\n==== UHGG vs KEGG cross-validation (target KOs only) ====")
val_report=[]
for sp,(mg,org) in val_pairs.items():
    u = ko_from_eggnog(os.path.join(D,"egg",f"{mg}.tsv")) & set(ALL_KO)
    k = ko_from_kegg(os.path.join(D,"kegg",f"{org}_ko.txt")) & set(ALL_KO)
    only_u = sorted(u-k); only_k = sorted(k-u); both=sorted(u&k)
    print(f"\n{sp}  [UHGG {mg} vs KEGG {org}]")
    print(f"   agree(both present): {both}")
    print(f"   UHGG-only: {only_u}   KEGG-only: {only_k}")
    val_report.append((sp,both,only_u,only_k))
json.dump({"val":[(s,b,u,k) for s,b,u,k in val_report]}, open(os.path.join(D,"validation.json"),"w"), indent=1)
