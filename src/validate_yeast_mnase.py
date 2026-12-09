#!/usr/bin/env python3
"""
Experimental Validation 2: Local WS10 vs. RY10 against Kaplan et al. (2009, Nature)
genome-wide in vitro and in vivo MNase-seq nucleosome occupancy in S. cerevisiae
(all 16 chromosomes, ~46,000 512-bp windows), before and after quadratic GC control!
"""

import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, "paper16/src")
from spectral_core import read_fasta_records

recs = read_fasta_records("data/genomes/s_cerevisiae.fasta", max_bp=25_000_000)
acc_map = {
    "NC_001133.9": 1, "NC_001134.8": 2, "NC_001135.5": 3, "NC_001136.10": 4,
    "NC_001137.3": 5, "NC_001138.5": 6, "NC_001139.9": 7, "NC_001140.6": 8,
    "NC_001141.2": 9, "NC_001142.9": 10, "NC_001143.9": 11, "NC_001144.5": 12,
    "NC_001145.3": 13, "NC_001146.8": 14, "NC_001147.6": 15, "NC_001148.4": 16,
}

W, hop = 512, 256
win = np.hanning(W)
win /= np.sqrt(np.sum(win ** 2))
ks = np.arange(1, W // 2 + 1)
P = W / ks
m_10 = (P >= 9.8) & (P <= 10.6)
flank = ((P >= 7.2) & (P <= 8.8)) | ((P >= 12.8) & (P <= 16.0))

rows = []
for acc, ch in acc_map.items():
    if acc not in recs:
        continue
    seq = recs[acc]
    L = len(seq)
    starts = np.arange(0, L - W + 1, hop)
    is_n = (seq >= 4).astype(np.int32)
    cs = np.concatenate(([0], np.cumsum(is_n)))
    starts = starts[(cs[starts + W] - cs[starts]) == 0]
    idx = starts[:, None] + np.arange(W)[None, :]
    segs = seq[idx]
    ws = np.where((segs == 0) | (segs == 1), 1.0, -1.0)
    ry = np.where((segs == 0) | (segs == 2), 1.0, -1.0)
    gc = np.mean((segs == 2) | (segs == 3), axis=1)
    P_ws = np.abs(np.fft.rfft((ws - ws.mean(1, keepdims=True)) * win[None, :], axis=1))[:, 1:] ** 2
    P_ry = np.abs(np.fft.rfft((ry - ry.mean(1, keepdims=True)) * win[None, :], axis=1))[:, 1:] ** 2
    ws10_loc = np.log(np.mean(P_ws[:, m_10], axis=1) / np.maximum(np.mean(P_ws[:, flank], axis=1), 1e-9))
    ry10_loc = np.log(np.mean(P_ry[:, m_10], axis=1) / np.maximum(np.mean(P_ry[:, flank], axis=1), 1e-9))
    for st, g, wv, rv in zip(starts, gc, ws10_loc, ry10_loc):
        rows.append((ch, st, g, wv, rv))
wdf = pd.DataFrame(rows, columns=["chr", "start", "gc", "ws10", "ry10"])

for tag, fn in [
    ("InVitro (reconstituted pure histone-DNA)", "data/yeast_nucleosome/GSM351491_InVitro_normalized.tab"),
    ("InVivo (YPD living cells)", "data/yeast_nucleosome/GSM351492_YPD_normalized.tab"),
]:
    occ = pd.read_csv(fn, sep="\t", names=["chr", "pos", "val"], skiprows=1)
    occ["b"] = ((occ["pos"] - 1) // hop).astype(int)
    agg = occ.groupby(["chr", "b"])["val"].mean().reset_index()
    b0 = agg.rename(columns={"b": "b0", "val": "v0"})
    b1 = agg.assign(b0=agg["b"] - 1)[["chr", "b0", "val"]].rename(columns={"val": "v1"})
    m = b0.merge(b1, on=["chr", "b0"])
    m["start"] = m["b0"] * hop
    m["occ"] = 0.5 * (m["v0"] + m["v1"])
    jm = wdf.merge(m[["chr", "start", "occ"]], on=["chr", "start"])

    # Residualize against quadratic GC content
    r_occ = jm["occ"] - np.polyval(np.polyfit(jm["gc"], jm["occ"], 2), jm["gc"])
    r_ws = jm["ws10"] - np.polyval(np.polyfit(jm["gc"], jm["ws10"], 2), jm["gc"])
    r_ry = jm["ry10"] - np.polyval(np.polyfit(jm["gc"], jm["ry10"], 2), jm["gc"])

    rw_raw, pw_raw = pearsonr(jm["ws10"], jm["occ"])
    rr_raw, pr_raw = pearsonr(jm["ry10"], jm["occ"])
    rw_gc, pw_gc = pearsonr(r_ws, r_occ)
    rr_gc, pr_gc = pearsonr(r_ry, r_occ)
    # Top vs bottom decile of WS10
    q90, q10 = np.percentile(jm["ws10"], [90, 10])
    d_occ = jm[jm["ws10"] >= q90]["occ"].mean() - jm[jm["ws10"] <= q10]["occ"].mean()

    print(f"\n=== S. cerevisiae MNase-seq {tag} (n={len(jm):,} 512-bp windows) ===")
    print(f"  Raw       WS10 vs Occ: r={rw_raw:+.4f} (p={pw_raw:.2e}) | RY10 vs Occ: r={rr_raw:+.4f} (p={pr_raw:.2e})")
    print(f"  GC-ctrl   WS10 vs Occ: r={rw_gc:+.4f} (p={pw_gc:.2e}) | RY10 vs Occ: r={rr_gc:+.4f} (p={pr_gc:.2e})")
    print(f"  Top-10% vs Bottom-10% WS10 mean occupancy delta: {d_occ:+.4f}")
