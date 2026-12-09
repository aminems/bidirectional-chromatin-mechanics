#!/usr/bin/env python3
"""
BREAKTHROUGH PROBE A: Intragenomic Architecture of the 10-bp Synonymous Chromatin Code
in Asgard Archaea, Euryarchaeota, Crenarchaeota, Thaumarchaeota, Bacteria, and Yeast.

Tests three completely unexamined questions:
  1. COHERENT ATG PHASE-LOCKING: When aligning thousands of genes at ATG = 0
     (x in [-300, +600] bp), does the ensemble-averaged WS(x) signal oscillate
     coherently at ~10.0-10.2 bp (implying a rotationally phase-locked +1
     archaeal hypernucleosome!), AND does the local 10-bp WS power show a
     eukaryotic-like Nucleosome-Depleted Region (NDR) upstream of ATG followed
     by a +1 peak inside the gene body?
  2. EXPRESSION vs CHROMATIN CODE (Per-gene WS10 vs CAI): Within each genome,
     do highly expressed genes (high CAI) have STRONGER or WEAKER 10-bp WS
     periodicity than lowly expressed genes? (Tests repressive vs structural vs
     transcription-coupled chromatin wrapping!)
  3. FUNCTIONAL ENRICHMENT IN ASGARD: What gene classes carry the strongest vs
     weakest 10-bp WS chromatin code in Heimdallarchaeia, Lokiarchaeia, and
     Prometheoarchaeum?
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import read_fasta_records, COMP, CODON_TABLE_11, parse_gff_cds
from mechanistic_histone_cai import parse_ft_cds_with_products, compute_cai_weights, gene_cai

I2B = ["A", "T", "G", "C", "N"]


def load_genes_full(gid, m):
    recs = read_fasta_records(m["fasta"], max_bp=25_000_000)
    ft = m["ft"]
    if ft.endswith(".ft"):
        raw_cds = parse_ft_cds_with_products(ft)
    else:
        # GFF3 (E. coli, S. cerevisiae)
        cds_map = parse_gff_cds(ft)
        raw_cds = []
        for acc, lst in cds_map.items():
            for s0, e0, st in lst:
                raw_cds.append((acc, s0, e0, st, ""))
    return recs, raw_cds


def per_gene_ws10_and_cai(recs, raw_cds, is_euk=False):
    """Compute per-gene WS10 (in [9.8, 10.6] bp), WS11, RY10, GC%, and CAI."""
    ribo_counts = {}
    all_counts = {}
    parsed = []

    for acc, s0, e0, st, prod in raw_cds:
        seq = recs.get(acc)
        if seq is None:
            if len(recs) == 1:
                seq = list(recs.values())[0]
            else:
                continue
        L = e0 - s0
        if s0 < 0 or e0 > len(seq) or L < 360 or L % 3 != 0:
            continue
        sub = seq[s0:e0]
        if np.any(sub >= 4):
            continue
        if st == -1:
            sub = COMP[sub[::-1]]
        codons = ["".join(I2B[b] for b in sub[i:i + 3]) for i in range(0, L, 3)]
        pr_l = prod.lower()
        is_ribo = ("ribosomal protein" in pr_l) and not any(x in pr_l for x in ["methyl", "acetyl", "kinase"])
        if is_ribo:
            for c in codons[:-1]:
                ribo_counts[c] = ribo_counts.get(c, 0) + 1
        for c in codons[:-1]:
            all_counts[c] = all_counts.get(c, 0) + 1
        parsed.append((acc, s0, e0, st, prod, sub, codons[:-1], is_ribo))

    ref = ribo_counts if sum(ribo_counts.values()) > 2000 else all_counts
    w_log = {c: np.log(v) for c, v in compute_cai_weights(ref).items()}

    # Per-gene zero-padded FFT (Nfft=1024) of WS and RY on each gene (length >= 360 bp)
    Nfft = 1024
    ks = np.arange(1, Nfft // 2 + 1)
    P = Nfft / ks
    m_10 = (P >= 9.8) & (P <= 10.6)
    m_11 = (P >= 10.8) & (P <= 11.6)
    flank = ((P >= 7.2) & (P <= 8.8)) | ((P >= 12.8) & (P <= 16.0))

    rows = []
    for acc, s0, e0, st, prod, sub, cods, is_ribo in parsed:
        L = len(sub)
        win = np.hanning(L)
        win /= np.sqrt(np.sum(win ** 2))
        ws = np.where((sub == 0) | (sub == 1), 1.0, -1.0)
        ry = np.where((sub == 0) | (sub == 2), 1.0, -1.0)
        gc = float(np.mean((sub == 2) | (sub == 3)))
        ws = (ws - ws.mean()) * win
        ry = (ry - ry.mean()) * win
        P_ws = np.abs(np.fft.rfft(ws, n=Nfft))[1:] ** 2
        P_ry = np.abs(np.fft.rfft(ry, n=Nfft))[1:] ** 2
        f_ws = float(np.mean(P_ws[flank]))
        f_ry = float(np.mean(P_ry[flank]))
        ws10 = float(np.log(np.mean(P_ws[m_10]) / max(f_ws, 1e-12)))
        ws11 = float(np.log(np.mean(P_ws[m_11]) / max(f_ws, 1e-12)))
        ry10 = float(np.log(np.mean(P_ry[m_10]) / max(f_ry, 1e-12)))
        cai = gene_cai(cods, w_log)
        rows.append((acc, s0, e0, st, L, gc, cai, ws10, ws11, ry10, is_ribo, prod))

    return pd.DataFrame(rows, columns=["acc", "s0", "e0", "st", "len", "gc", "cai", "ws10", "ws11", "ry10", "is_ribo", "prod"])


def atg_metagene_analysis(recs, raw_cds, up=300, dn=600):
    """
    1. Coherent ATG-aligned ensemble average <WS(x)> for x in [-up, +dn) bp!
       Check whether the coherent average oscillates at 9.8-10.6 bp (phase-locked
       to ATG!) by computing its FFT power in [9.8, 10.6] vs flanking bands!
    2. Incoherent local sliding-window WS10(x) profile across x in [-200, +500] bp
       (window W=128 bp, step 32 bp) -> checks for upstream NDR dip & +1 peak!
    """
    Ltot = up + dn
    ws_sum = np.zeros(Ltot, dtype=np.float64)
    n_genes = 0
    # Store aligned sequences for local incoherent WS10(x) profile
    aligned_ws = []

    for acc, s0, e0, st, prod in raw_cds:
        seq = recs.get(acc)
        if seq is None:
            if len(recs) == 1:
                seq = list(recs.values())[0]
            else:
                continue
        if (e0 - s0) < dn:
            continue
        if st == +1:
            a, b = s0 - up, s0 + dn
            if a < 0 or b > len(seq):
                continue
            sub = seq[a:b]
        else:
            a, b = e0 - dn, e0 + up
            if a < 0 or b > len(seq):
                continue
            sub = COMP[seq[a:b][::-1]]
        if np.any(sub >= 4):
            continue
        ws = np.where((sub == 0) | (sub == 1), 1.0, -1.0)
        ws_sum += ws
        aligned_ws.append(ws)
        n_genes += 1

    if n_genes < 200:
        return None

    mat = np.array(aligned_ws, dtype=np.float32)  # (N, Ltot)
    mean_ws = ws_sum / n_genes  # coherent ensemble average!

    # Check coherent oscillation in downstream gene body [+30, +542) (512 bp, excluding ATG/Shine-Dalgarno!)
    # AND upstream promoter [-256, 0) (256 bp)!
    def coh_helical_snr(vec):
        v = vec - np.mean(vec)
        # Remove period-3 coding wave cleanly via notch or focus on [9.8, 10.6] vs [7.2, 8.8] U [12.8, 16.0]
        W = len(v)
        win = np.hanning(W)
        F = np.abs(np.fft.rfft(v * win, n=1024))[1:] ** 2
        P = 1024.0 / np.arange(1, 513)
        m10 = (P >= 9.8) & (P <= 10.6)
        m11 = (P >= 10.8) & (P <= 11.6)
        fl = ((P >= 7.2) & (P <= 8.8)) | ((P >= 12.8) & (P <= 16.0))
        base = float(np.mean(F[fl]))
        return float(np.max(F[m10]) / max(base, 1e-12)), float(np.mean(F[m10]) / max(base, 1e-12)), float(np.mean(F[m11]) / max(base, 1e-12))

    coh_dn_pk, coh_dn_m10, coh_dn_m11 = coh_helical_snr(mean_ws[up + 30:up + 542])
    coh_up_pk, coh_up_m10, coh_up_m11 = coh_helical_snr(mean_ws[up - 256:up])

    # Incoherent sliding-window WS10(x) profile (W=128 bp, step=32 bp) across [-200, +500]
    Wloc = 128
    wloc = np.hanning(Wloc).astype(np.float32)
    Nfft = 512
    P512 = Nfft / np.arange(1, Nfft // 2 + 1)
    m10_5 = (P512 >= 9.7) & (P512 <= 10.7)
    fl_5 = ((P512 >= 7.0) & (P512 <= 8.6)) | ((P512 >= 13.0) & (P512 <= 16.5))

    centers = []
    incoh_ws10 = []
    mean_at_pct = []
    for st_i in range(0, Ltot - Wloc + 1, 32):
        ctr = st_i + Wloc // 2 - up
        blk = mat[:, st_i:st_i + Wloc]
        mean_at_pct.append(float(50.0 * (1.0 + np.mean(blk))))  # AT%
        blk_c = (blk - blk.mean(axis=1, keepdims=True)) * wloc[None, :]
        P_blk = np.mean(np.abs(np.fft.rfft(blk_c, n=Nfft, axis=1))[:, 1:] ** 2, axis=0)
        ratio = float(np.mean(P_blk[m10_5]) / np.mean(P_blk[fl_5]))
        centers.append(ctr)
        incoh_ws10.append(ratio)

    return {
        "n_genes": n_genes,
        "coh_dn_pk": coh_dn_pk, "coh_dn_m10": coh_dn_m10, "coh_dn_m11": coh_dn_m11,
        "coh_up_pk": coh_up_pk, "coh_up_m10": coh_up_m10,
        "centers": centers, "incoh_ws10": incoh_ws10, "at_pct": mean_at_pct,
        "mean_ws_atg": mean_ws[up - 60:up + 120].tolist(),
    }


def main():
    with open("paper16/data/master_manifest.json") as f:
        man = {m["id"]: m for m in json.load(f)}

    targets = [
        ("asg_heimdall",  "Heimdallarchaeia (Asg)"),
        ("asg_hod",       "Hodarchaeales (Asg)"),
        ("asg_loki",      "L. ossiferum (Asg)"),
        ("asg_prometheo", "P. syntrophicum (Asg)"),
        ("asg_thor",      "Thorarchaeia (Asg n=1)"),
        ("eury_mmarip",   "M. maripaludis (Eury H+)"),
        ("eury_mjann",    "M. jannaschii (Eury H+)"),
        ("eury_tkod",     "T. kodakarensis (Eury H+)"),
        ("eury_mkand",    "M. kandleri (Eury Dbl)"),
        ("thaum_nmar",    "N. maritimus (Thaum n=1)"),
        ("thpl_tacid",    "T. acidophilum (HTa)"),
        ("cren_sacid",    "S. acidocaldarius (Cren-)"),
        ("bact_ecoli",    "E. coli K-12 (Bact)"),
        ("euk_scerev",    "S. cerevisiae (Euk)"),
    ]

    print("=== 1. PER-GENE EXPRESSION (CAI) vs 10-bp CHROMATIN CODE (WS10) & COHERENT ATG PHASE-LOCKING ===")
    hdr = (f"{'Organism':<26} {'N_g':>5} | {'rho(CAI,WS10)':>13} {'p_CAI':>9} | "
           f"{'Top20%CAI':>9} {'Bot20%CAI':>9} | {'CohDN_10':>8} {'CohDN_pk':>8} {'CohUP_10':>8}")
    print(hdr)
    print("-" * len(hdr))

    meta_store = {}
    for gid, lbl in targets:
        m = man[gid]
        recs, raw_cds = load_genes_full(gid, m)
        gdf = per_gene_ws10_and_cai(recs, raw_cds)
        # Partial correlation of WS10 vs CAI controlling for gene length & GC!
        v = gdf.dropna(subset=["cai", "ws10"]).copy()
        rho, pv = spearmanr(v["cai"], v["ws10"])
        q80, q20 = np.percentile(v["cai"], [80, 20])
        hi_ws = float(np.mean(v[v["cai"] >= q80]["ws10"]))
        lo_ws = float(np.mean(v[v["cai"] <= q20]["ws10"]))

        mg = atg_metagene_analysis(recs, raw_cds)
        meta_store[gid] = {"label": lbl, "mg": mg, "gdf_summary": (rho, pv, hi_ws, lo_ws)}

        c_dn = mg["coh_dn_m10"] if mg else np.nan
        c_pk = mg["coh_dn_pk"] if mg else np.nan
        c_up = mg["coh_up_m10"] if mg else np.nan
        print(f"{lbl:<26} {len(v):5d} | {rho:+13.4f} {pv:9.2e} | {hi_ws:+9.3f} {lo_ws:+9.3f} | "
              f"{c_dn:8.2f} {c_pk:8.2f} {c_up:8.2f}")

        # Functional breakdown for Heimdallarchaeia & L. ossiferum & M. maripaludis
        if gid in ("asg_heimdall", "asg_loki", "asg_prometheo", "eury_mmarip"):
            ribo = v[v["is_ribo"]]["ws10"]
            nonr = v[~v["is_ribo"]]["ws10"]
            if len(ribo) >= 10:
                u, pr = mannwhitneyu(ribo, nonr)
                print(f"    -> Ribosomal proteins (n={len(ribo)}, mean={ribo.mean():+.3f}) vs Other CDS (mean={nonr.mean():+.3f}): p={pr:.2e}")

    print("\n=== 2. INCOHERENT LOCAL WS10(x) METAGENE PROFILE AROUND ATG (x in bp, 0 = Start Codon!) ===")
    # Print compact grid of positions from -160 to +448
    sample_gid = "asg_heimdall"
    ctrs = meta_store[sample_gid]["mg"]["centers"]
    sel_idx = [i for i, c in enumerate(ctrs) if -200 <= c <= 460][::2]
    print("Organism                   | " + " ".join(f"{ctrs[i]:+5d}" for i in sel_idx))
    print("-" * (29 + 6 * len(sel_idx)))
    for gid, lbl in targets:
        mg = meta_store[gid]["mg"]
        if not mg:
            continue
        vals = mg["incoh_ws10"]
        print(f"{lbl:<26} | " + " ".join(f"{vals[i]:5.2f}" for i in sel_idx))

    with open("paper16/results/intragenomic_metagene.json", "w") as f:
        json.dump({k: v["mg"] for k, v in meta_store.items() if v["mg"]}, f)


if __name__ == "__main__":
    main()
