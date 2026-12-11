#!/usr/bin/env python3
"""
Mode B — Full Raw-Data Downloader for End-to-End Recomputation (Paper 16).

Uses ONLY the Python standard library (`urllib.request`, `gzip`, `tarfile`,
`shutil`, `csv`, `json`, `argparse`) to fetch every external raw input needed
to recompute all results from scratch into `data/`:

  - genomes     : All 127 NCBI genomes (.fasta) + feature tables (.ft) listed
                  in `supplement/Table_S1_all_127_genomes.csv`
  - pfam        : EMBL-EBI Pfam HMMs (PF00125, PF00808, PF09123, PF01918)
  - gtdb        : GTDB Release 226 `ar53_r226.tree` & `ar53_taxonomy_r226.tsv`
  - hocher2022  : Hocher et al. (2022) NAPsQuant archaeal proteomics tables
  - marinov2025 : Marinov et al. (2025) GSE245010 BigWig tracks
                  (GSM7834623, GSM7834624, GSM7834625, GSM7834633)
  - hocher2023  : Hocher et al. (2023) GSE220534 B. bacteriovorus HD100 RNA-seq
  - sanders2021 : Sanders et al. (2021) GSE151920 T. kodakarensis RNA-seq
  - kaplan2009  : Kaplan et al. (2009) GSE13622 yeast MNase-seq tracks
                  (GSM351491, GSM351492) + S. cerevisiae R64 genome & GFF

Examples:
  python src/download_all_data.py --dry-run
  python src/download_all_data.py --subset pfam,gtdb,hocher2022
  python src/download_all_data.py --subset all
"""

import argparse
import csv
import gzip
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
SUPP_DIR = os.path.join(ROOT, "supplement")
HEADERS = {"User-Agent": "Paper16ReproDownloader/1.0 (+https://github.com/aminems/bidirectional-chromatin-mechanics)"}

ALL_SUBSETS = (
    "genomes",
    "pfam",
    "gtdb",
    "hocher2022",
    "marinov2025",
    "hocher2023",
    "sanders2021",
    "kaplan2009",
)

# Exact destination mapping for the 24-bacterium bidirectional panel
BACT24_DEST = {
    "B. bacteriovorus HD100": "data/bact_histone/bhist_bbacteriovorus",
    "B. exovorus JSS":        "data/bact_histone/bhist_bexovorus",
    "Bdellovibrio sp.":       "data/bact_histone_ext/bdello_sp_nc01",
    "H. marinus SJ":          "data/bact_histone_ctrl/sheath_hmarinus",
    "Halobacteriovorax sp.":  "data/bact_histone_ext/bdello_halo_sp",
    "B. stolpii DSM 12778":   "data/bact_histone_ext/bdello_bstolpii",
    "P. starrii A3.12":       "data/bact_histone_ext/bdello_pstarrii",
    "E. minutum Pei191":      "data/bact_histone_ext/elusi_eminutum",
    "E. proavitum Rsa215":    "data/bact_histone_ext/elusi_eproavitum",
    "L. interrogans":         "data/bact_histone/bhist_linterrogans",
    "L. biflexa":             "data/bact_histone/bhist_lbiflexa",
    "L. borgpetersenii":      "data/bact_histone/bhist_lborgpetersenii",
    "M. xanthus DK1622":      "data/bact_histone_ctrl/ctrl_mxanthus",
    "G. sulfurreducens":      "data/bact_histone_ctrl/ctrl_gsulfurreducens",
    "D. vulgaris":            "data/bact_histone_ctrl/ctrl_dvulgaris",
    "S. cellulosum":          "data/bact_histone_ctrl/ctrl_scellulosum",
    "A. dehalogenans":        "data/bact_histone_ext/ctrl_anmyxobacter",
    "P. carbinolicus":        "data/bact_histone_ext/ctrl_pelobacter",
    "S. aciditrophicus":      "data/bact_histone_ext/ctrl_syntrophus",
    "B. burgdorferi":         "data/bact_histone_ctrl/ctrl_bburgdorferi",
    "T. pallidum":            "data/bact_histone_ctrl/ctrl_tpallidum",
    "T. denticola":           "data/bact_histone_ctrl/ctrl_tdenticola",
    "B. hyodysenteriae":      "data/bact_histone_ctrl/ctrl_bhyodysenteriae",
    "A. aeolicus":            "data/bact_histone/bhist_aaeolicus",
}

YEAST_CHROMS = (
    "NC_001133.9,NC_001134.8,NC_001135.5,NC_001136.10,"
    "NC_001137.3,NC_001138.5,NC_001139.9,NC_001140.6,"
    "NC_001141.2,NC_001142.9,NC_001143.9,NC_001144.5,"
    "NC_001145.3,NC_001146.8,NC_001147.6,NC_001148.4"
)


def _norm_rel(path_str):
    if not path_str:
        return None
    if path_str.startswith("paper16/"):
        return path_str[len("paper16/"):]
    return path_str


def load_manifest_map():
    for cand in (
        os.path.join(ROOT, "metadata", "master_manifest.json"),
        os.path.join(ROOT, "data", "master_manifest.json"),
    ):
        if os.path.exists(cand):
            with open(cand) as f:
                return {m["id"]: m for m in json.load(f)}
    return {}


def build_download_plan(selected_subsets):
    """Return ordered list of download item dicts: {subset, label, url, dest, postprocess}."""
    plan = []
    efetch = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

    # 1. All 127 NCBI genomes + feature tables from supplement/Table_S1_all_127_genomes.csv
    if "genomes" in selected_subsets:
        s1_path = os.path.join(SUPP_DIR, "Table_S1_all_127_genomes.csv")
        if not os.path.exists(s1_path):
            raise FileNotFoundError(f"Missing {s1_path}. Run `python src/build_supplement.py` first.")
        man_map = load_manifest_map()
        with open(s1_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                panel = row["panel"]
                gid = row["id"]
                lbl = row["label"]
                dom = row["domain"]
                acc = row["accession"].strip()
                if not acc:
                    raise ValueError(f"Empty accession in Table S1 for {gid} ({lbl})")

                if panel == "Main_97":
                    m = man_map.get(gid, {})
                    fa_rel = _norm_rel(m.get("fasta")) or f"data/fasta/{gid}.fasta"
                    ft_rel = _norm_rel(m.get("ft"))
                    if ft_rel is None and dom in ("Archaea", "Bacteria", "Virus"):
                        ft_rel = f"data/ft/{gid}.ft"
                elif panel == "Bact_Bidirectional_24":
                    stem = BACT24_DEST.get(lbl, f"data/bact_histone_ext/{gid}")
                    fa_rel = stem + ".fasta"
                    ft_rel = stem + ".ft"
                else:  # Bact_Step5_6
                    fa_rel = f"data/bact_histone_step5/{gid}.fasta"
                    ft_rel = f"data/bact_histone_step5/{gid}.ft"

                q_acc = urllib.parse.quote(acc)
                plan.append({
                    "subset": "genomes",
                    "label": f"{lbl} ({acc}) FASTA",
                    "url": f"{efetch}?db=nuccore&id={q_acc}&rettype=fasta&retmode=text",
                    "dest": os.path.join(ROOT, fa_rel),
                    "postprocess": "none",
                })
                if ft_rel and not ft_rel.endswith(".gff"):
                    plan.append({
                        "subset": "genomes",
                        "label": f"{lbl} ({acc}) Feature Table",
                        "url": f"{efetch}?db=nuccore&id={q_acc}&rettype=ft&retmode=text",
                        "dest": os.path.join(ROOT, ft_rel),
                        "postprocess": "none",
                    })

    # 2. Official EMBL-EBI Pfam HMMs (PF00125, PF00808, PF09123, PF01918)
    if "pfam" in selected_subsets:
        for pf_id, desc in [
            ("PF00125", "Core histone H2A/H2B/H3/H4"),
            ("PF00808", "Archaeal histone / CBFD_NFYB_HMF"),
            ("PF09123", "Bacterial sheathing histone DUF1931 / HBb"),
            ("PF01918", "Alba negative-control NAP"),
        ]:
            plan.append({
                "subset": "pfam",
                "label": f"Pfam {pf_id} ({desc})",
                "url": f"https://www.ebi.ac.uk/interpro/wwwapi//entry/pfam/{pf_id}?annotation=hmm",
                "dest": os.path.join(DATA_DIR, "pfam", f"{pf_id}.hmm"),
                "postprocess": "maybe_gunzip",
            })

    # 3. Official GTDB Release 226 Archaeal 53-marker tree & taxonomy
    if "gtdb" in selected_subsets:
        plan.append({
            "subset": "gtdb",
            "label": "GTDB r226 ar53 ML phylogeny",
            "url": "https://data.gtdb.ecogenomic.org/releases/release226/226.0/ar53_r226.tree",
            "dest": os.path.join(DATA_DIR, "gtdb", "ar53_r226.tree"),
            "postprocess": "none",
        })
        plan.append({
            "subset": "gtdb",
            "label": "GTDB r226 ar53 taxonomy table",
            "url": "https://data.gtdb.ecogenomic.org/releases/release226/226.0/ar53_taxonomy_r226.tsv.gz",
            "dest": os.path.join(DATA_DIR, "gtdb", "ar53_taxonomy_r226.tsv"),
            "postprocess": "gunzip",
        })

    # 4. Hocher et al. (2022) NAPsQuant proteomics tables from GitHub
    if "hocher2022" in selected_subsets:
        gh_base = "https://raw.githubusercontent.com/hocherantoine/NAPsQuant/main/Data"
        for fn in (
            "PerSpecie_CandidateNapCount_and_abundancy.txt",
            "Annotated_genomes_info_OperonsMapped_and_Phenotypes.txt",
            "Hocher_2022_Revisions_PerSpeciePFAM_abundancy.txt",
        ):
            plan.append({
                "subset": "hocher2022",
                "label": f"Hocher 2022 NAPsQuant: {fn}",
                "url": f"{gh_base}/{fn}",
                "dest": os.path.join(DATA_DIR, "hocher2022", fn),
                "postprocess": "none",
            })

    # 5. Marinov et al. (2025) GSE245010 BigWig tracks (GSM7834623-25, GSM7834633)
    if "marinov2025" in selected_subsets:
        for gsm, local_fn, desc in [
            ("GSM7834623", "gDNA.bw",        "Bacteriovorax naked gDNA control"),
            ("GSM7834624", "ATAC_HEPES1.bw", "Bacteriovorax bac-ATAC rep 1"),
            ("GSM7834625", "ATAC_HEPES2.bw", "Bacteriovorax bac-ATAC rep 2"),
            ("GSM7834633", "KAS_HEPES1.bw",  "Bacteriovorax KAS-seq rep 1"),
        ]:
            plan.append({
                "subset": "marinov2025",
                "label": f"Marinov 2025 GSE245010 {gsm} ({desc})",
                "url": f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7834nnn/{gsm}/suppl/",
                "dest": os.path.join(DATA_DIR, "exp_bdello", local_fn),
                "postprocess": "geo_suppl_bw",
            })

    # 6. Hocher et al. (2023) GSE220534 B. bacteriovorus HD100 RNA-seq
    if "hocher2023" in selected_subsets:
        plan.append({
            "subset": "hocher2023",
            "label": "Hocher 2023 GSE220534 B. bacteriovorus HD100 WT RNA-seq",
            "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE220nnn/GSE220534/suppl/GSE220534_HIID13_WT_Count_and_RPKM.txt.gz",
            "dest": os.path.join(DATA_DIR, "exp_bdello", "GSE220534_HIID13_WT_Count_and_RPKM.txt.gz"),
            "postprocess": "none",
        })

    # 7. Sanders et al. (2021) GSE151920 T. kodakarensis RNA-seq
    if "sanders2021" in selected_subsets:
        plan.append({
            "subset": "sanders2021",
            "label": "Sanders 2021 GSE151920 T. kodakarensis RNA-seq",
            "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE151nnn/GSE151920/suppl/GSE151920_diff_gene.tar.gz",
            "dest": os.path.join(DATA_DIR, "exp_archaea", "GSE151920_diff_gene.tar.gz"),
            "postprocess": "untar_gz",
        })

    # 8. Kaplan et al. (2009) GSE13622 yeast MNase-seq tracks + S. cerevisiae R64 genome/GFF
    if "kaplan2009" in selected_subsets:
        plan.append({
            "subset": "kaplan2009",
            "label": "Kaplan 2009 GSE13622 GSM351491 InVitro nucleosome occupancy",
            "url": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM351nnn/GSM351491/suppl/GSM351491_InVitro_normalized.tab.gz",
            "dest": os.path.join(DATA_DIR, "yeast_nucleosome", "GSM351491_InVitro_normalized.tab"),
            "postprocess": "gunzip",
        })
        plan.append({
            "subset": "kaplan2009",
            "label": "Kaplan 2009 GSE13622 GSM351492 InVivo YPD nucleosome occupancy",
            "url": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM351nnn/GSM351492/suppl/GSM351492_YPD_normalized.tab.gz",
            "dest": os.path.join(DATA_DIR, "yeast_nucleosome", "GSM351492_YPD_normalized.tab"),
            "postprocess": "gunzip",
        })
        plan.append({
            "subset": "kaplan2009",
            "label": "S. cerevisiae R64 full 16-chromosome nuclear genome FASTA",
            "url": f"{efetch}?db=nuccore&id={urllib.parse.quote(YEAST_CHROMS)}&rettype=fasta&retmode=text",
            "dest": os.path.join(DATA_DIR, "genomes", "s_cerevisiae.fasta"),
            "postprocess": "none",
        })
        plan.append({
            "subset": "kaplan2009",
            "label": "S. cerevisiae R64 RefSeq GFF3 annotation",
            "url": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/146/045/GCF_000146045.2_R64/GCF_000146045.2_R64_genomic.gff.gz",
            "dest": os.path.join(DATA_DIR, "genomes", "s_cerevisiae_R64.gff"),
            "postprocess": "gunzip",
        })

    return plan


def resolve_geo_bw_url(dir_url):
    req = urllib.request.Request(dir_url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=45) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    hrefs = re.findall(r'href="([^"]+)"', html)
    bw_files = [h for h in hrefs if h.lower().endswith((".bw", ".bigwig"))]
    if not bw_files:
        raise RuntimeError(f"No BigWig (.bw/.bigWig) file found in {dir_url}")
    return urllib.parse.urljoin(dir_url, bw_files[0])


def fetch_item(item, overwrite=False, delay=0.35):
    dest = item["dest"]
    if os.path.exists(dest) and os.path.getsize(dest) > 100 and not overwrite:
        print(f"  [CACHED] {os.path.relpath(dest, ROOT)} ({os.path.getsize(dest)/1e6:.2f} MB)")
        return

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = item["url"]
    pp = item["postprocess"]
    if pp == "geo_suppl_bw":
        url = resolve_geo_bw_url(url)

    tmp_path = dest + ".part"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=1024 * 256)

    if pp == "gunzip":
        with gzip.open(tmp_path, "rb") as gz_in, open(dest, "wb") as out_f:
            shutil.copyfileobj(gz_in, out_f, length=1024 * 256)
        os.remove(tmp_path)
    elif pp == "maybe_gunzip":
        with open(tmp_path, "rb") as f_chk:
            magic = f_chk.read(2)
        if magic == b"\x1f\x8b":
            with gzip.open(tmp_path, "rb") as gz_in, open(dest, "wb") as out_f:
                shutil.copyfileobj(gz_in, out_f, length=1024 * 256)
            os.remove(tmp_path)
        else:
            shutil.move(tmp_path, dest)
    elif pp == "untar_gz":
        shutil.move(tmp_path, dest)
        with tarfile.open(dest, "r:gz") as tf:
            tf.extractall(os.path.dirname(dest))
    else:
        shutil.move(tmp_path, dest)

    print(f"  [OK]     {os.path.relpath(dest, ROOT)} ({os.path.getsize(dest)/1e6:.2f} MB)")
    if "eutils.ncbi.nlm.nih.gov" in url:
        time.sleep(delay)


def parse_args():
    ap = argparse.ArgumentParser(
        description="Download all raw external data for Paper 16 end-to-end recomputation (Mode B)."
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print every target URL and destination path without downloading anything.",
    )
    ap.add_argument(
        "--subset",
        default="all",
        help=(
            "Comma-separated list of datasets to download, or 'all'. "
            f"Valid choices: {', '.join(ALL_SUBSETS)}"
        ),
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    if args.subset.strip().lower() == "all":
        selected = set(ALL_SUBSETS)
    else:
        selected = {s.strip().lower() for s in args.subset.split(",") if s.strip()}
        unknown = selected - set(ALL_SUBSETS)
        if unknown:
            print(f"ERROR: Unknown subset(s): {sorted(unknown)}. Valid: {ALL_SUBSETS}", file=sys.stderr)
            sys.exit(2)

    plan = build_download_plan(selected)
    counts = {}
    for item in plan:
        counts[item["subset"]] = counts.get(item["subset"], 0) + 1

    print("=" * 92)
    print(f"PAPER 16 RAW DATA DOWNLOADER (Mode B) — {len(plan)} target files across {len(counts)} subsets")
    print(f"Breakdown: {counts}")
    print("=" * 92)

    if args.dry_run:
        for i, item in enumerate(plan, 1):
            rel_dest = os.path.relpath(item["dest"], ROOT)
            pp_tag = f" [{item['postprocess']}]" if item["postprocess"] != "none" else ""
            print(f"[{i:03d}/{len(plan):03d}] ({item['subset']}) {item['label']}")
            print(f"          URL  : {item['url']}")
            print(f"          DEST : {rel_dest}{pp_tag}")
        print("\n[DRY-RUN COMPLETE] Zero files written; zero network requests made.")
        return

    for i, item in enumerate(plan, 1):
        print(f"[{i:03d}/{len(plan):03d}] ({item['subset']}) {item['label']}")
        fetch_item(item, overwrite=args.overwrite)

    print("\n[DOWNLOAD COMPLETE] All requested raw data files are ready in data/.")


if __name__ == "__main__":
    main()
