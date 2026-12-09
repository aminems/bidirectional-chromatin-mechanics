#!/usr/bin/env python3
"""
Experimental Validation 1: Hocher, Luger & Warnecke (2023, Nature Microbiology, GSE220534)
Direct experimental RNA-seq RPKM vs. pure-sequence per-gene WS10 anti-curvature code
in Bdellovibrio bacteriovorus HD100!
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as t_dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import read_fasta_records, COMP


def main():
    recs = read_fasta_records("paper16/data/bact_histone/bhist_bbacteriovorus.fasta")
    seq = max(recs.values(), key=len)
    ft_txt = open("paper16/data/bact_histone/bhist_bbacteriovorus.ft").read()

    gene_map = {}
    cds_rows = []
    cur = None
    cur_type = None
    for line in ft_txt.splitlines():
        if not line.strip() or line.startswith(">"):
            continue
        if not line.startswith("\t"):
            if cur is not None:
                if cur_type == "gene":
                    gene_map[(cur["s0"], cur["e0"], cur["st"])] = (cur["lt"], cur["olt"])
                elif cur_type == "CDS":
                    cds_rows.append(cur)
            parts = line.split("\t")
            if len(parts) >= 3 and parts[2] in ("gene", "CDS"):
                s_raw, e_raw = parts[0].lstrip("<>"), parts[1].lstrip("<>")
                if s_raw.isdigit() and e_raw.isdigit():
                    s1, e1 = int(s_raw), int(e_raw)
                    st = 1 if s1 <= e1 else -1
                    cur_type = parts[2]
                    cur = {"s0": min(s1, e1) - 1, "e0": max(s1, e1), "st": st, "lt": "", "olt": "", "prod": ""}
                else:
                    cur = None
            else:
                cur = None
        elif cur is not None:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                if parts[0] == "locus_tag":
                    cur["lt"] = parts[1]
                elif parts[0] == "old_locus_tag":
                    cur["olt"] = parts[1]
                elif parts[0] == "product":
                    cur["prod"] = parts[1]
    if cur is not None:
        if cur_type == "gene":
            gene_map[(cur["s0"], cur["e0"], cur["st"])] = (cur["lt"], cur["olt"])
        elif cur_type == "CDS":
            cds_rows.append(cur)
    for c in cds_rows:
        lt, olt = gene_map.get((c["s0"], c["e0"], c["st"]), ("", ""))
        c["lt"], c["olt"] = lt, olt

    Nfft = 1024
    ks = np.arange(1, Nfft // 2 + 1)
    P = Nfft / ks
    m10 = (P >= 9.8) & (P <= 10.6)
    m11 = (P >= 10.8) & (P <= 11.6)
    fl = ((P >= 7.2) & (P <= 8.8)) | ((P >= 12.8) & (P <= 16.0))

    grows = []
    for c in cds_rows:
        L = c["e0"] - c["s0"]
        if L < 360 or L % 3 != 0 or c["s0"] < 0 or c["e0"] > len(seq):
            continue
        sub = seq[c["s0"]:c["e0"]]
        if np.any(sub >= 4):
            continue
        if c["st"] == -1:
            sub = COMP[sub[::-1]]
        win = np.hanning(L)
        win /= np.sqrt(np.sum(win ** 2))
        ws = np.where((sub == 0) | (sub == 1), 1.0, -1.0)
        gc = float(np.mean((sub == 2) | (sub == 3)))
        Pws = np.abs(np.fft.rfft((ws - ws.mean()) * win, n=Nfft))[1:] ** 2
        ws10 = float(np.log(np.mean(Pws[m10]) / max(np.mean(Pws[fl]), 1e-12)))
        ws11 = float(np.log(np.mean(Pws[m11]) / max(np.mean(Pws[fl]), 1e-12)))
        grows.append((c["lt"], c["olt"], L, gc, ws10, ws11, c["prod"]))

    gdf = pd.DataFrame(grows, columns=["lt", "olt", "len", "gc", "ws10", "ws11", "prod"])
    rpkm = pd.read_csv("paper16/data/exp_bdello/GSE220534_HIID13_WT_Count_and_RPKM.txt.gz", sep="\t")
    rpkm["gene_id"] = rpkm["ID"].str.replace("^gene-", "", regex=True)
    m1 = gdf.merge(rpkm, left_on="olt", right_on="gene_id")
    if len(m1) < 500:
        m1 = gdf.merge(rpkm, left_on="lt", right_on="gene_id")

    m1["log_rpkm"] = np.log10(m1["RPKM_WT"] + 1.0)
    rho, pv = spearmanr(m1["log_rpkm"], m1["ws10"])
    q80, q20 = np.percentile(m1["log_rpkm"], [80, 20])
    hi = m1[m1["log_rpkm"] >= q80]["ws10"].mean()
    lo = m1[m1["log_rpkm"] <= q20]["ws10"].mean()

    y = m1["ws10"].to_numpy()
    X = np.column_stack([
        np.ones(len(y)),
        (m1["log_rpkm"] - m1["log_rpkm"].mean()) / m1["log_rpkm"].std(),
        (m1["gc"] - m1["gc"].mean()) / m1["gc"].std(),
        (np.log(m1["len"]) - np.log(m1["len"]).mean()) / np.log(m1["len"]).std(),
    ])
    b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    dof = len(y) - 4
    se = np.sqrt(np.diag(np.sum((y - X @ b) ** 2) / dof * np.linalg.inv(X.T @ X)))
    t_v = b[1] / se[1]
    p_v = 2 * t_dist.sf(abs(t_v), dof)

    print(f"=== HOCHER 2023 (GSE220534) B. BACTERIOVORUS HD100 RNA-SEQ vs WS10 (N={len(m1)} genes) ===")
    print(f"  Spearman rho(log_RPKM, WS10) = {rho:+.4f} (p = {pv:.2e})")
    print(f"  Top 20% RPKM mean WS10 = {hi:+.4f} | Bot 20% RPKM mean WS10 = {lo:+.4f} | diff = {hi - lo:+.4f}")
    print(f"  GC+Len-controlled OLS: beta_RPKM = {b[1]:+.4f}, t = {t_v:+.2f}, p = {p_v:.2e}")

    # Check P. starrii A3.12 length!
    ps = max(read_fasta_records("paper16/data/bact_histone_ext/bdello_pstarrii.fasta").values(), key=len)
    print(f"  P. starrii A3.12 (NZ_CP139487.1) length = {len(ps)} bp")


if __name__ == "__main__":
    main()
