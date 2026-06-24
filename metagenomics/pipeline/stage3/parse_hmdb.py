#!/usr/bin/env python3
"""Parse HMDB 5.0 hmdb_metabolites.xml -> taxonomy TSV.

Stream parse with stdlib xml.etree.ElementTree.iterparse to keep memory bounded
(file is ~6 GB uncompressed, >200k metabolites). Emit one row per metabolite with:
  HMDB | Name | Kingdom | Super.Class | Class | Sub.Class | Direct.Parent
  | KEGG | Endogenous | Microbial | Food | Drug | Source.Origins
"""
import os
import sys
import csv
import xml.etree.ElementTree as ET

XML_PATH = sys.argv[1]
OUT_PATH = sys.argv[2]

NS = "{http://www.hmdb.ca}"
TAG_METAB = NS + "metabolite"


def text_of(elem, *tag_path):
    cur = elem
    for t in tag_path:
        cur = cur.find(NS + t) if cur is not None else None
        if cur is None:
            return ""
    return (cur.text or "").strip() if cur is not None else ""


def parse():
    n = 0
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
        w.writerow([
            "HMDB", "Name", "Kingdom", "Super.Class", "Class", "Sub.Class",
            "Direct.Parent", "KEGG", "Endogenous", "Microbial", "Food", "Drug",
            "Source.Origins",
        ])

        ctx = ET.iterparse(XML_PATH, events=("end",))
        for event, elem in ctx:
            if elem.tag != TAG_METAB:
                continue

            # Only process top-level <metabolite> (not nested protein refs etc.)
            # iterparse fires for nested elements too; HMDB schema has metabolite
            # only at root level, so this is safe.

            hmdb = text_of(elem, "accession")
            name = text_of(elem, "name")
            kingdom = text_of(elem, "taxonomy", "kingdom")
            super_class = text_of(elem, "taxonomy", "super_class")
            klass = text_of(elem, "taxonomy", "class")
            sub_class = text_of(elem, "taxonomy", "sub_class")
            direct_parent = text_of(elem, "taxonomy", "direct_parent")

            kegg = ""
            for db in elem.findall(NS + "kegg_id"):
                if db.text:
                    kegg = db.text.strip()
                    break

            origins = []
            ont = elem.find(NS + "ontology")
            if ont is not None:
                for root_term in ont.findall(NS + "root"):
                    rt_name = text_of(root_term, "term")
                    if rt_name == "Disposition":
                        # walk descendants for source origins
                        for desc in root_term.iter(NS + "term"):
                            t = (desc.text or "").strip()
                            if t in {
                                "Endogenous",
                                "Exogenous",
                                "Microbial",
                                "Food",
                                "Drug",
                                "Biological",
                                "Plant",
                            }:
                                origins.append(t)

            origins_uniq = sorted(set(origins))
            endo = "TRUE" if "Endogenous" in origins_uniq else "FALSE"
            microbial = "TRUE" if "Microbial" in origins_uniq else "FALSE"
            food = "TRUE" if "Food" in origins_uniq else "FALSE"
            drug = "TRUE" if "Drug" in origins_uniq else "FALSE"

            w.writerow([
                hmdb, name, kingdom, super_class, klass, sub_class,
                direct_parent, kegg, endo, microbial, food, drug,
                ";".join(origins_uniq),
            ])

            n += 1
            if n % 10000 == 0:
                print(f"  parsed {n} metabolites", flush=True)

            elem.clear()  # free memory

    print(f"DONE: wrote {n} metabolites to {OUT_PATH}", flush=True)
    return n


if __name__ == "__main__":
    parse()
