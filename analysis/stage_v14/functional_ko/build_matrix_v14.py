#!/usr/bin/env python3
"""v14: Build species x KO encoded-capacity matrix for the 18-species nucleus (+controls/edges).
Same PATHWAYS + rollup() as stage_v13/build_matrix.py. Extends the uhgg[] list with the
v14 nucleus members. KO source for new species = MGnify human-gut v2.0 species_catalogue
*_eggNOG.tsv (eggnog-mapper output), identical format to the v13 egg/*.tsv files."""
import os, re, glob, json
import pandas as pd

D = os.path.dirname(os.path.abspath(__file__))

# ---- KO definitions (UNCHANGED from v13) ----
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
   "K00626":"thl_atoB_acetylCoA_acetyltransferase",
   "K00074":"hbd_3hydroxybutyrylCoA_dehydrogenase",
   "K01715":"crt_crotonase_enoylCoA_hydratase",
   "K00248":"bcd_butyrylCoA_dehydrogenase",
   "K03522":"etfA_electron_transfer_flavoprotein_a",
   "K03521":"etfB_electron_transfer_flavoprotein_b",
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

# roll-up logic per pathway (UNCHANGED from v13)
def rollup(present):
    out = {}
    biosyn = {"K01585","K01480","K00797","K01611","K01581"}
    out["polyamine_biosynth_encoded"] = "yes" if (present & biosyn) else "no"
    out["polyamine_speB_speE"] = "yes" if (present & {"K01480","K00797"}) else "no"
    # producer-arm = speC (ornithine decarboxylase) and/or speD (SAM decarboxylase)
    out["polyamine_speC_speD_producerarm"] = "yes" if (present & {"K01581","K01611"}) else "no"
    but = ("K01034" in present and "K01035" in present)
    buk = "K00929" in present
    out["butyrate_terminal_KO"] = "+".join([x for x,c in [("but",but),("buk",buk)] if c]) or "none(KO-gap)"
    backbone = {"K00626","K00074","K01715","K00248","K03522","K03521"}
    n_back = len(present & backbone)
    out["butyrate_backbone_n/6"] = f"{n_back}/6"
    out["butyrate_etf"] = "yes" if (present & {"K03522","K03521"}) == {"K03522","K03521"} else "no"
    core = ("K00248" in present and "K00074" in present)
    out["butyrate_encoded"] = "yes" if core else ("partial" if "K00248" in present else "no")
    out["choline_cutC_encoded"] = "yes" if "K20038" in present else "no"
    out["choline_cutCD"] = "yes" if ("K20038" in present and "K20037" in present) else "no"
    return out

# ---- load KO sets ----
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

rows = []

# UHGG-derived. (species, group, mgyg, provenance)
# group: NUCLEUS = v14 18-species nucleus ; B = edge/oral-translocator ; CTRL = control ;
#        NON-NUCLEUS = present in matrix but dropped from nucleus in v14 (was nucleus in v13)
uhgg = [
 # ---- v14 NUCLEUS members with a confirmed UHGG species-rep ----
 ("Faecalicatena fissicatena","NUCLEUS","MGYG000001368","UHGG (GTDB: Muricomes fissicatena_A); v14 anchor"),
 ("Fusicatenibacter saccharivorans","NUCLEUS","MGYG000000251","UHGG; v14 nucleus 5/10"),
 ("Faecalibacillus intestinalis","NUCLEUS","MGYG000000045","UHGG; v14 anchor"),
 ("Blautia massiliensis","NUCLEUS","MGYG000000142","UHGG (GTDB: Blautia_A massiliensis); v14 nucleus 5/10"),
 ("Blautia faecis","NUCLEUS","MGYG000000002","UHGG (GTDB: Blautia_A faecis); v14 nucleus 5/10"),
 ("Agathobacter rectalis","NUCLEUS","MGYG000002492","UHGG (=Eubacterium rectale); v14 nucleus 5/10; butyrate producer"),
 # ---- v14 NUCLEUS NEW species (8 added vs v13); 4 with UHGG reps ----
 ("Roseburia intestinalis","NUCLEUS","MGYG000000076","UHGG; NEW v14; expected butyrate producer"),
 ("Anaerostipes hadrus","NUCLEUS","MGYG000000028","UHGG (s__Anaerostipes hadrus_A); NEW v14; expected butyrate producer"),
 ("Coprococcus eutactus","NUCLEUS","MGYG000000018","UHGG; NEW v14; expected butyrate producer"),
 ("Romboutsia timonensis","NUCLEUS","MGYG000002563","UHGG; NEW v14"),
 # ---- DROPPED from nucleus in v14 (kept in matrix, relabelled NON-NUCLEUS) ----
 ("Ruminococcus lactaris","NON-NUCLEUS","MGYG000001310","UHGG (GTDB: Mediterraneibacter lactaris); v13 nucleus, DROPPED in v14"),
 ("Blautia wexlerae","NON-NUCLEUS","MGYG000001338","UHGG (GTDB: Blautia_A wexlerae_A); v13 nucleus, DROPPED in v14"),
 # ---- edge / oral-translocator (B) + controls ----
 ("Veillonella atypica","B","MGYG000001444","UHGG; oral translocator"),
 ("Streptococcus mitis","B","MGYG000003392","UHGG; oral translocator"),
 ("Mediterraneibacter faecis","B","MGYG000000249","UHGG; edge"),
 ("Allisonella histaminiformans","B","MGYG000002990","UHGG; histamine/polyamine translocator"),
 ("Faecalibacterium prausnitzii","CTRL","MGYG000001300","UHGG; butyrate positive control"),
]
for sp,grp,mgyg,prov in uhgg:
    p = os.path.join(D,"egg",f"{mgyg}.tsv")
    kos = ko_from_eggnog(p)
    rows.append(dict(species=sp,group=grp,provenance=f"{mgyg} | {prov}",source="UHGG",ko=kos & set(ALL_KO),allko=kos))

# KEGG-derived (species absent from UHGG, or fallback)
kegg = [
 ("Mogibacterium diversum","B","mdv","KEGG GENOME mdv (Mogibacterium diversum CCUG 47132, type strain) -- FALLBACK (absent from UHGG)"),
 ("Roseburia inulinivorans (GENUS PROXY: R. hominis)","NUCLEUS","rho","KEGG GENOME rho (Roseburia hominis) -- GENUS PROXY for R. inulinivorans (absent from UHGG R207 & KEGG); v14 nucleus 5/10; expected butyrate producer"),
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
ko_cols=ALL_KO
roll_cols=["polyamine_biosynth_encoded","polyamine_speB_speE","polyamine_speC_speD_producerarm",
           "butyrate_encoded","butyrate_backbone_n/6","butyrate_terminal_KO","butyrate_etf",
           "choline_cutC_encoded","choline_cutCD"]
cols=["species","group","source","provenance"]+ko_cols+roll_cols+["n_total_KO_in_genome"]
mat=mat[cols]
grp_order={"NUCLEUS":0,"NON-NUCLEUS":1,"B":2,"CTRL":3}
mat["_g"]=mat["group"].map(grp_order)
mat=mat.sort_values(["_g","species"]).drop(columns="_g").reset_index(drop=True)
mat.to_csv(os.path.join(D,"species_KO_matrix.tsv"),sep="\t",index=False)

with open(os.path.join(D,"KO_legend.tsv"),"w") as f:
    f.write("KO\tgene\tpathway\n")
    for pw,kd in PATHWAYS.items():
        for ko,g in kd.items():
            f.write(f"{ko}\t{g}\t{pw}\n")

print(mat[["species","group","source","butyrate_encoded","butyrate_backbone_n/6",
           "polyamine_biosynth_encoded","polyamine_speC_speD_producerarm",
           "choline_cutC_encoded","choline_cutCD"]].to_string())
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
    ep=os.path.join(D,"egg",f"{mg}.tsv"); kp=os.path.join(D,"kegg",f"{org}_ko.txt")
    if not (os.path.exists(ep) and os.path.exists(kp)): continue
    u = ko_from_eggnog(ep) & set(ALL_KO)
    k = ko_from_kegg(kp) & set(ALL_KO)
    only_u = sorted(u-k); only_k = sorted(k-u); both=sorted(u&k)
    print(f"\n{sp}  [UHGG {mg} vs KEGG {org}]")
    print(f"   agree(both present): {both}")
    print(f"   UHGG-only: {only_u}   KEGG-only: {only_k}")
    val_report.append((sp,both,only_u,only_k))

# ---- nucleus butyrate-producer tally ----
nuc = mat[mat.group=="NUCLEUS"]
n_but = (nuc["butyrate_encoded"]=="yes").sum()
summary = {
  "n_nucleus_rows": int((mat.group=="NUCLEUS").sum()),
  "n_nucleus_mapped_UHGG": int(((mat.group=="NUCLEUS")&(mat.source=="UHGG")).sum()),
  "n_nucleus_KEGG_proxy": int(((mat.group=="NUCLEUS")&(mat.source=="KEGG")).sum()),
  "nucleus_butyrate_producers": nuc[nuc.butyrate_encoded=="yes"]["species"].tolist(),
  "nucleus_n_butyrate_producers": int(n_but),
  "nucleus_choline_cutC": nuc[nuc.choline_cutC_encoded=="yes"]["species"].tolist(),
  "speC_speD_producerarm_species": mat[mat.polyamine_speC_speD_producerarm=="yes"]["species"].tolist(),
  "cutC_any_species": mat[mat.choline_cutC_encoded=="yes"]["species"].tolist(),
}
json.dump({"val":[(s,b,u,k) for s,b,u,k in val_report],"summary":summary},
          open(os.path.join(D,"validation.json"),"w"), indent=1)
print("\n==== v14 SUMMARY ====")
print(json.dumps(summary, indent=1))
