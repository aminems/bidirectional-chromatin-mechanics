#!/usr/bin/env python3
"""
Step 5 Data Fetcher:
  1. Additional independent bacterial histone clades & ecological predator control from NCBI:
     - Micavibrio aeruginosavorus ARL-13 (NC_016026.1): Alphaproteobacterial obligate predator (H- ecological control!)
     - Nostoc sp. PCC 7120 (NC_003272.1): Cyanobacteria (bacterial histone / DUF1931 clade)
     - Synechocystis sp. PCC 6803 (NC_000911.1): Cyanobacteria
     - Synechococcus elongatus PCC 7942 (NC_007604.1): Cyanobacteria
     - Planctopirus limnophila (NC_014148.1): Planctomycetota (bacterial histone clade)
     - Rhodopirellula baltica SH 1 (NC_005027.1): Planctomycetota
     - Spirochaeta thermophila DSM 6192 (NC_014540.1): Thermophilic Spirochaete control
     - Bacteriovorax sp. DB6 (NZ_CP024604.1) or Halobacteriovorax: extra Bdellovibrionota check if available
  2. Public Archaeal MNase-seq processed tracks from NCBI GEO:
     - Inspects GSE42909 (Nalabothula et al. 2013, T. kodakarensis in vivo & in vitro MNase-seq)
     - Inspects GSE33603 (Ammar et al. 2012, H. volcanii MNase-seq)
     - Inspects GSE125484 (Sanders et al. 2019, T. kodakarensis chromatin)
     and downloads the smallest clean wig/bedGraph/tab coverage file for direct overlay!
"""

import os
import re
import time
import urllib.request
import urllib.parse

OUT_BACT = "paper16/data/bact_histone_step5"
OUT_ARCH_EXP = "paper16/data/exp_archaea"
os.makedirs(OUT_BACT, exist_ok=True)
os.makedirs(OUT_ARCH_EXP, exist_ok=True)

NCBI_TARGETS = [
    ("pred_micavibrio",   "NC_016026.1", "Micavibrio aeruginosavorus ARL-13 (Alpha-predator H-)"),
    ("cyano_nostoc7120",  "NC_003272.1", "Nostoc sp. PCC 7120 (Cyanobacteria)"),
    ("cyano_synech6803",  "NC_000911.1", "Synechocystis sp. PCC 6803 (Cyanobacteria)"),
    ("cyano_synech7942",  "NC_007604.1", "Synechococcus elongatus PCC 7942 (Cyanobacteria)"),
    ("plancto_plimno",    "NC_014148.1", "Planctopirus limnophila (Planctomycetota)"),
    ("plancto_rbaltica",  "NC_005027.1", "Rhodopirellula baltica SH 1 (Planctomycetota)"),
    ("spiro_sthermo",     "NC_014540.1", "Spirochaeta thermophila DSM 6192 (Spirochaete)"),
]


def download(url, dest, max_mb=80):
    if os.path.exists(dest) and os.path.getsize(dest) > 500:
        print(f"  [CACHED] {dest} ({os.path.getsize(dest)/1e6:.2f} MB)")
        return True
    req = urllib.request.Request(url, headers={"User-Agent": "Paper16Research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = resp.read(int(max_mb * 1e6))
        with open(dest, "wb") as f:
            f.write(data)
        print(f"  [OK] {dest} ({len(data)/1e6:.2f} MB)")
        return True
    except Exception as e:
        print(f"  [ERR] {dest}: {e}")
        return False


def fetch_ncbi_genomes():
    print("=== 1. FETCHING STEP 5 BACTERIAL GENOMES & FEATURE TABLES ===")
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    for gid, acc, desc in NCBI_TARGETS:
        print(f"\n[{gid}] {desc} ({acc})")
        fa = os.path.join(OUT_BACT, f"{gid}.fasta")
        ft = os.path.join(OUT_BACT, f"{gid}.ft")
        download(f"{base}?db=nuccore&id={acc}&rettype=fasta&retmode=text", fa)
        time.sleep(0.4)
        download(f"{base}?db=nuccore&id={acc}&rettype=ft&retmode=text", ft)
        time.sleep(0.4)


def inspect_and_fetch_geo():
    print("\n=== 2. CHECKING PUBLIC ARCHAEAL MNase-seq DATASETS ON NCBI GEO ===")
    geo_series = [
        ("GSE42909", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE42nnn/GSE42909/suppl/"),
        ("GSE33603", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE33nnn/GSE33603/suppl/"),
        ("GSE125484", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE125nnn/GSE125484/suppl/"),
        ("GSE141386", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE141nnn/GSE141386/suppl/"),
    ]
    for gse, url in geo_series:
        print(f"\n[{gse}] Listing {url}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Paper16Research/1.0"})
            html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", errors="ignore")
            files = re.findall(r'href="([^"]+)"', html)
            files = [fn for fn in files if not fn.startswith(("?", "/")) and fn != "filelist.txt"]
            print(f"  Found {len(files)} files: {files[:12]}")
            # Download wig / bedGraph / bw / txt / tsv / csv / tar files under 40 MB
            for fn in files:
                low = fn.lower()
                if any(ext in low for ext in [".wig", ".bedgraph", ".bw", ".bigwig", ".tab", ".txt.gz", ".bed.gz", ".csv.gz", ".tsv.gz"]):
                    if "raw" in low and low.endswith(".tar"):
                        continue
                    dest = os.path.join(OUT_ARCH_EXP, f"{gse}_{fn}")
                    download(url + fn, dest, max_mb=50)
        except Exception as e:
            print(f"  [ERR] {gse}: {e}")


if __name__ == "__main__":
    fetch_ncbi_genomes()
    inspect_and_fetch_geo()
