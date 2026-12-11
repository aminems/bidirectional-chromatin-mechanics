#!/usr/bin/env python3
"""
Paper 16 Transparent Hardening & Sensitivity Suite:
Computes and logs ALL primary tests AND sensitivity/null checks (including negative-control
RY10 channel, non-overlapping grids, partial R^2, yeast in-vivo/512-bp nulls, and Hocher
proteomics subsets) directly into results/hardening_step2.json so that downstream figure
and table scripts read exclusively from logged outputs with ZERO hand-typed literals.
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, mannwhitneyu, t as t_dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from spectral_core import read_fasta_records, parse_ft_features, COMP
from bw_reader import read_bigwig
from run_pgls import upgma_vcv, fit_pgls


def pjoin(*parts):
    """Resolve input paths relative to repo root (works in both monorepo and standalone release_repo)."""
    cand = os.path.join(ROOT, *parts)
    if os.path.exists(cand):
        return cand
    parent_cand = os.path.join(os.path.dirname(ROOT), *parts)
    if os.path.exists(parent_cand):
        return parent_cand
    return cand


def out_join(*parts):
    """Always write generated outputs inside ROOT."""
    path = os.path.join(ROOT, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def ols_clustered(X, y, cluster_ids):
    """OLS with classical i.i.d. SEs, CR1 block-clustered SEs, and partial r / partial R^2 for X[:, 1]."""
    n, k = X.shape
    b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    dof = n - k
    XtX_inv = np.linalg.inv(X.T @ X)
    se_ols = np.sqrt(np.diag((np.sum(res ** 2) / dof) * XtX_inv))

    uniq = np.unique(cluster_ids)
    G = len(uniq)
    meat = np.zeros((k, k), dtype=np.float64)
    for g in uniq:
        m = cluster_ids == g
        u = X[m].T @ res[m]
        meat += np.outer(u, u)
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    cov_cl = scale * (XtX_inv @ meat @ XtX_inv)
    se_cl = np.sqrt(np.diag(cov_cl))

    # Partial correlation & partial R^2 of X[:, 1] given remaining covariates
    ctrl_cols = [c for c in range(k) if c != 1]
    Xc = X[:, ctrl_cols]
    by, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    bx, *_ = np.linalg.lstsq(Xc, X[:, 1], rcond=None)
    r_part = float(np.corrcoef(X[:, 1] - Xc @ bx, y - Xc @ by)[0, 1])

    t_ols = float(b[1] / se_ols[1])
    p_ols = float(2.0 * t_dist.sf(abs(t_ols), dof))
    t_cl = float(b[1] / se_cl[1])
    p_cl = float(2.0 * t_dist.sf(abs(t_cl), max(G - 1, 1)))
    return {
        "n": int(n), "n_clusters": int(G), "beta": float(b[1]),
        "r_partial": r_part, "partial_r2_pct": float(100.0 * r_part ** 2),
        "t_ols": t_ols, "p_ols": p_ols, "t_cl": t_cl, "p_cl": p_cl,
    }


def part1_hocher_proteomics():
    print("=" * 90)
    print("PART 1: HOCHER ET AL. (2022) PROTEOMICS — FULL TRANSPARENT SENSITIVITY REPORT")
    print("=" * 90)
    df = pd.read_csv(pjoin("results", "hocher2022_experimental_validation.csv"))
    out = {}

    subsets = [
        ("all_n15", df, 1e-4),
        ("histone_pos_n10", df[df["Histone_Total"] > 0].copy(), 0.0),
        ("histone_pos_excl_nmar_n9", df[(df["Histone_Total"] > 0) & (df["label"] != "N. maritimus")].copy(), 0.0),
        ("drop_actual_extremes_n13", df[~df["label"].isin(["N. maritimus", "A. profundus"])].copy(), 1e-4),
        ("pos_drop_extremes_n8", df[(df["Histone_Total"] > 0) & (~df["label"].isin(["N. maritimus", "A. profundus"]))].copy(), 0.0),
    ]
    for subset_name, sub, eps in subsets:
        x_log = np.log10(sub["Histone_Total"].to_numpy() + eps)
        x_lin = sub["Histone_Total"].to_numpy()
        rec = {"n": int(len(sub))}
        print(f"\n[{subset_name}] (n={len(sub)}):")
        for col in ["ws_10", "dWS10", "pos3_ws10", "his_cai_pct"]:
            y = sub[col].to_numpy()
            rp, pp = pearsonr(x_log, y)
            rs, ps = spearmanr(x_lin, y)
            rec[col] = {"r": float(rp), "p_r": float(pp), "rho": float(rs), "p_rho": float(ps)}
            print(f"  {col:<12}: r(log)={rp:+.4f} (p={pp:.2e}) | rho={rs:+.4f} (p={ps:.2e})")
        out[subset_name] = rec

    for tag, sub, add_eps in [("loo_n15", df, 1e-4), ("loo_pos_n10", df[df["Histone_Total"] > 0].copy(), 0.0)]:
        x = np.log10(sub["Histone_Total"].to_numpy() + add_eps)
        y = sub["ws_10"].to_numpy()
        dy = sub["dWS10"].to_numpy()
        loo_w = [(sub.iloc[i]["label"], float(pearsonr(np.delete(x, i), np.delete(y, i))[0]),
                  float(pearsonr(np.delete(x, i), np.delete(y, i))[1])) for i in range(len(sub))]
        loo_d = [(sub.iloc[i]["label"], float(pearsonr(np.delete(x, i), np.delete(dy, i))[0]),
                  float(pearsonr(np.delete(x, i), np.delete(dy, i))[1])) for i in range(len(sub))]
        w_min = min(loo_w, key=lambda t: t[1])
        d_min = min(loo_d, key=lambda t: t[1])
        print(f"\n[{tag}] LOO min r(WS10)={w_min[1]:+.4f} (p={w_min[2]:.3f}, drop {w_min[0]}) | "
              f"min r(dWS10)={d_min[1]:+.4f} (p={d_min[2]:.3f}, drop {d_min[0]})")
        out[tag] = {"ws10_min": w_min, "dws10_min": d_min}

    dist_df = pd.read_csv(pjoin("results", "archaea_16s_dist.csv"), index_col=0)
    sub_p = df[df["id"].isin(dist_df.index) & df["OGT_C"].notna()].copy()
    ids = list(sub_p["id"])
    D = dist_df.loc[ids, ids].to_numpy()
    V, _ = upgma_vcv(D)
    X = np.column_stack([
        np.ones(len(sub_p)),
        sub_p["log_Histone_MS"].to_numpy(),
        sub_p["OGT_C"].to_numpy(),
        sub_p["gc_pct"].to_numpy(),
    ])
    out["pgls_hocher"] = {}
    for targ in ["ws_10", "dWS10"]:
        y = sub_p[targ].to_numpy()
        out["pgls_hocher"][targ] = {
            "ols": fit_pgls(y, X, V, lam=0.0),
            "pgls_ml": fit_pgls(y, X, V, lam=None),
        }
    return out


def part2_marinov_full_sensitivity():
    print("\n" + "=" * 90)
    print("PART 2: MARINOV (2025) bac-ATAC & KAS-seq — WS10 vs RY10, ALL GRIDS, BLOCK-CLUSTERED")
    print("=" * 90)
    atac1 = read_bigwig(pjoin("data", "exp_bdello", "ATAC_HEPES1.bw"))["chr"]
    atac2 = read_bigwig(pjoin("data", "exp_bdello", "ATAC_HEPES2.bw"))["chr"]
    kas1  = read_bigwig(pjoin("data", "exp_bdello", "KAS_HEPES1.bw"))["chr"]
    gd_d  = read_bigwig(pjoin("data", "exp_bdello", "gDNA.bw"))
    gdna_raw = gd_d[max(gd_d, key=lambda k: len(gd_d[k]))]
    L_bw = len(atac1)
    gdna = np.roll(gdna_raw, 3130468)
    atac_norm = np.log2((0.5 * (atac1 + atac2) + 0.5) / (gdna + 0.5)).astype(np.float32)
    kas_norm  = np.log2((kas1 + 0.5) / (gdna + 0.5)).astype(np.float32)

    seq = max(read_fasta_records(pjoin("data", "bact_histone_ext", "bdello_pstarrii.fasta")).values(), key=len)
    cds = max(parse_ft_features(pjoin("data", "bact_histone_ext", "bdello_pstarrii.ft"))[0].values(), key=len)

    deep_cod = np.zeros(len(seq), dtype=bool)
    for s0, e0, _ in cds:
        if (e0 - s0) >= 560:
            deep_cod[s0 + 150:e0 - 150] = True

    arms = [(0, 600000, 248120), (600000, 1200000, 248060), (2700000, 4050000, 252808)]
    W = 256
    w = np.hanning(W)
    P = 512.0 / np.arange(1, 257)
    m10 = (P >= 9.7) & (P <= 10.7)
    fl = ((P >= 7.0) & (P <= 8.6)) | ((P >= 13.0) & (P <= 16.5))

    out = {"deep_coding_256bp": {}, "per_gene_3446": {}}
    rng = np.random.default_rng(42)

    for grid_name, off, step in [
        ("nonoverlap_phase0", 0, 256),
        ("nonoverlap_phase128", 128, 256),
        ("cola_50pct_overlap", 0, 128),
    ]:
        rows = []
        for x0, x1, C in arms:
            for p in range(x0 + 500 + off, x1 - 500 - W, step):
                if not np.all(deep_cod[p:p + W]):
                    continue
                sub = seq[p:p + W]
                if np.any(sub >= 4):
                    continue
                b0 = (C - (p + W)) % L_bw
                if b0 + W > L_bw:
                    continue
                sa = atac_norm[b0:b0 + W]
                sk = kas_norm[b0:b0 + W]
                ws = np.where((sub == 0) | (sub == 1), 1.0, -1.0)
                ry = np.where((sub == 0) | (sub == 2), 1.0, -1.0)
                Pw = np.abs(np.fft.rfft((ws - ws.mean()) * w, n=512))[1:] ** 2
                Pr = np.abs(np.fft.rfft((ry - ry.mean()) * w, n=512))[1:] ** 2
                ws10 = float(np.log(np.mean(Pw[m10]) / max(np.mean(Pw[fl]), 1e-12)))
                ry10 = float(np.log(np.mean(Pr[m10]) / max(np.mean(Pr[fl]), 1e-12)))
                gc = float(np.mean((sub == 2) | (sub == 3)))
                aa_tt = float(np.mean(((sub[:-1] == 0) & (sub[1:] == 0)) | ((sub[:-1] == 1) & (sub[1:] == 1))))
                rows.append((p, p // 20000, ws10, ry10, gc, aa_tt, p / 1e6, float(sa.mean()), float(sk.mean())))

        df = pd.DataFrame(rows, columns=["pos", "blk20k", "ws10", "ry10", "gc", "aatt", "pos_mb", "atac", "kas"])
        out["deep_coding_256bp"][grid_name] = {}
        print(f"\n[{grid_name}] N={len(df)}, 20-kb blocks={df['blk20k'].nunique()}:")
        for feat in ["ws10", "ry10"]:
            X = np.column_stack([np.ones(len(df)), df[feat], df["gc"], df["gc"] ** 2, df["aatt"], df["pos_mb"]])
            Xc = X[:, [0, 2, 3, 4, 5]]
            out["deep_coding_256bp"][grid_name][feat] = {}
            for col in ["atac", "kas"]:
                y = df[col].to_numpy()
                res = ols_clustered(X, y, df["blk20k"].to_numpy())
                by, *_ = np.linalg.lstsq(Xc, y, rcond=None)
                bw, *_ = np.linalg.lstsq(Xc, df[feat].to_numpy(), rcond=None)
                ry_res = y - Xc @ by
                rw_res = df[feat].to_numpy() - Xc @ bw
                r_obs = float(np.corrcoef(rw_res, ry_res)[0, 1])
                shifts = rng.integers(50, len(rw_res) - 50, size=2000)
                r_null = np.array([float(np.corrcoef(np.roll(rw_res, sh), ry_res)[0, 1]) for sh in shifts])
                res["p_circ_shift"] = float((np.sum(np.abs(r_null) >= abs(r_obs)) + 1) / (len(shifts) + 1))
                out["deep_coding_256bp"][grid_name][feat][col] = res
                print(f"  {feat} -> {col:<4}: r={res['r_partial']:+.4f} (R2={res['partial_r2_pct']:.3f}%) | "
                      f"OLS t={res['t_ols']:+.2f} | 20kb-Cl t={res['t_cl']:+.2f} (p={res['p_cl']:.3f}) | Circ p={res['p_circ_shift']:.3f}")

    # Per-gene validation (N=3,446 non-overlapping genes) for BOTH WS10 and RY10!
    gdf = pd.read_csv(pjoin("results", "marinov_pstarrii_gene_validation.csv"))
    Nfft_g = 1024; Pg = Nfft_g / np.arange(1, Nfft_g // 2 + 1)
    m10g = (Pg >= 9.8) & (Pg <= 10.6); flg = ((Pg >= 7.2) & (Pg <= 8.8)) | ((Pg >= 12.8) & (Pg <= 16.0))
    ry_g = []
    for _, r in gdf.iterrows():
        s0, e0, st = int(r["s0"]), int(r["e0"]), int(r["st"])
        sub = seq[s0:e0]
        if st == -1:
            sub = COMP[sub[::-1]]
        ry = np.where((sub == 0) | (sub == 2), 1.0, -1.0)
        wn = np.hanning(len(ry)); wn /= np.sqrt(np.sum(wn ** 2))
        Pr = np.abs(np.fft.rfft((ry - ry.mean()) * wn, n=Nfft_g))[1:] ** 2
        ry_g.append(float(np.log(np.mean(Pr[m10g]) / max(np.mean(Pr[flg]), 1e-12))))
    gdf["ry10"] = ry_g
    gdf.to_csv(out_join("results", "marinov_pstarrii_gene_validation.csv"), index=False)

    blkg = (gdf["s0"] // 20000).to_numpy()
    print(f"\n[Per-gene N={len(gdf)} genes, 20-kb blocks={len(np.unique(blkg))}]:")
    for feat in ["ws10", "ry10"]:
        Xg = np.column_stack([np.ones(len(gdf)), gdf[feat], gdf["gc"], gdf["gc"] ** 2, np.log(gdf["len"])])
        out["per_gene_3446"][feat] = {}
        for col in ["atac_body", "kas_body"]:
            res = ols_clustered(Xg, gdf[col].to_numpy(), blkg)
            out["per_gene_3446"][feat][col] = res
            print(f"  {feat} -> {col:<9}: r={res['r_partial']:+.4f} (R2={res['partial_r2_pct']:.3f}%) | "
                  f"OLS t={res['t_ols']:+.2f} | 20kb-Cl t={res['t_cl']:+.2f} (p={res['p_cl']:.4f})")

    # Also compute B. bacteriovorus HD100 RNA-seq (Hocher 2023) directly here so Fig 8 reads 0 literals!
    # Re-use validate_bdello_experimental.py logic cleanly
    import gzip
    hd_seq = max(read_fasta_records(pjoin("data", "bact_histone", "bhist_bbacteriovorus.fasta")).values(), key=len)
    hd_ft = pjoin("data", "bact_histone", "bhist_bbacteriovorus.ft")
    # Parse old_locus_tag (Bdxxxx) from .ft
    bd_genes = {}
    cur_c, cur_t = None, None
    with open(hd_ft) as f:
        for ln in f:
            if not ln.startswith("\t") and ln.strip() and not ln.startswith(">"):
                if cur_c and cur_t:
                    bd_genes[cur_t] = cur_c
                p = ln.rstrip("\n").split("\t")
                if len(p) >= 3 and p[2] == "gene":
                    s, e = int(p[0].lstrip("<>")), int(p[1].lstrip("<>"))
                    cur_c = (min(s, e) - 1, max(s, e), 1 if s < e else -1)
                    cur_t = None
                else:
                    cur_c, cur_t = None, None
            elif cur_c and ("\told_locus_tag\t" in ln or "\tlocus_tag\t" in ln):
                val = ln.strip().split("\t", 1)[1]
                if val.startswith("Bd") and not val.startswith("Bd_"):
                    cur_t = val
                elif cur_t is None:
                    cur_t = val
    if cur_c and cur_t:
        bd_genes[cur_t] = cur_c

    rna_path = pjoin("data", "exp_bdello", "GSE220534_HIID13_WT_Count_and_RPKM.txt.gz")
    if os.path.exists(rna_path):
        rdf = pd.read_csv(rna_path, sep="\t")
        rdf["gene_id"] = rdf["ID"].astype(str).str.replace("^gene-", "", regex=True)
        rpkm_col = "RPKM_WT" if "RPKM_WT" in rdf.columns else [c for c in rdf.columns if "rpkm" in c.lower()][0]
        rrows = []
        for _, rr in rdf.iterrows():
            tag = str(rr["gene_id"]).strip()
            if tag not in bd_genes:
                continue
            s0, e0, st = bd_genes[tag]
            L = e0 - s0
            if L < 360 or L % 3 != 0 or e0 > len(hd_seq):
                continue
            sub = hd_seq[s0:e0]
            if np.any(sub >= 4):
                continue
            if st == -1:
                sub = COMP[sub[::-1]]
            ws = np.where((sub == 0) | (sub == 1), 1.0, -1.0)
            ry = np.where((sub == 0) | (sub == 2), 1.0, -1.0)
            wn = np.hanning(L); wn /= np.sqrt(np.sum(wn ** 2))
            Pw = np.abs(np.fft.rfft((ws - ws.mean()) * wn, n=Nfft_g))[1:] ** 2
            Pr = np.abs(np.fft.rfft((ry - ry.mean()) * wn, n=Nfft_g))[1:] ** 2
            ws10_b = float(np.log(np.mean(Pw[m10g]) / max(np.mean(Pw[flg]), 1e-12)))
            ry10_b = float(np.log(np.mean(Pr[m10g]) / max(np.mean(Pr[flg]), 1e-12)))
            gc_b = float(np.mean((sub == 2) | (sub == 3)))
            rpkm = float(rr[rpkm_col])
            rrows.append((s0 // 20000, ws10_b, ry10_b, gc_b, np.log(L), np.log10(rpkm + 1.0)))
        bdf = pd.DataFrame(rrows, columns=["blk", "ws10", "ry10", "gc", "logL", "log_rpkm"])
        out["bdello_rnaseq_hocher2023"] = {}
        for feat in ["ws10", "ry10"]:
            Xb = np.column_stack([np.ones(len(bdf)), bdf[feat], bdf["gc"], bdf["logL"]])
            res = ols_clustered(Xb, bdf["log_rpkm"].to_numpy(), bdf["blk"].to_numpy())
            out["bdello_rnaseq_hocher2023"][feat] = res
            print(f"  HD100 RNA-seq {feat} (N={len(bdf)}): OLS t={res['t_ols']:+.2f} (p={res['p_ols']:.3f}) | 20kb-Cl t={res['t_cl']:+.2f} (p={res['p_cl']:.3f})")

    return out


def parse_yeast_cds(gff_path):
    cds = {}
    with open(gff_path) as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip():
                continue
            p = ln.split("\t")
            if len(p) >= 5 and p[2] == "CDS":
                cds.setdefault(p[0], []).append((int(p[3]) - 1, int(p[4])))
    return cds


def part3_yeast_deep_coding_nonoverlap():
    print("\n" + "=" * 90)
    print("PART 3: KAPLAN (2009) S. CEREVISIAE DEEP-CODING — WS10 vs RY10, IN VITRO & IN VIVO")
    print("=" * 90)
    recs = read_fasta_records(pjoin("data", "genomes", "s_cerevisiae.fasta"), max_bp=25_000_000)
    cds_map = parse_yeast_cds(pjoin("data", "genomes", "s_cerevisiae_R64.gff"))
    acc_map = {
        "NC_001133.9": 1, "NC_001134.8": 2, "NC_001135.5": 3, "NC_001136.10": 4,
        "NC_001137.3": 5, "NC_001138.5": 6, "NC_001139.9": 7, "NC_001140.6": 8,
        "NC_001141.2": 9, "NC_001142.9": 10, "NC_001143.9": 11, "NC_001144.5": 12,
        "NC_001145.3": 13, "NC_001146.8": 14, "NC_001147.6": 15, "NC_001148.4": 16,
    }

    out = {}
    for W in [256, 512]:
        win = np.hanning(W); win /= np.sqrt(np.sum(win ** 2))
        Nfft = 512; ks = np.arange(1, Nfft // 2 + 1); P = Nfft / ks
        m_10 = (P >= 9.7) & (P <= 10.7)
        flank = ((P >= 7.0) & (P <= 8.6)) | ((P >= 13.0) & (P <= 16.5))

        rows = []
        for acc, ch in acc_map.items():
            if acc not in recs:
                continue
            seq = recs[acc]; L = len(seq)
            deep_cod = np.zeros(L, dtype=bool)
            for s0, e0 in cds_map.get(acc, []):
                if (e0 - s0) >= (W + 300):
                    deep_cod[s0 + 150:e0 - 150] = True
            for p in range(0, L - W + 1, W):
                if not np.all(deep_cod[p:p + W]):
                    continue
                sub = seq[p:p + W]
                if np.any(sub >= 4):
                    continue
                ws = np.where((sub == 0) | (sub == 1), 1.0, -1.0)
                ry = np.where((sub == 0) | (sub == 2), 1.0, -1.0)
                gc = float(np.mean((sub == 2) | (sub == 3)))
                aa_tt = float(np.mean(((sub[:-1] == 0) & (sub[1:] == 0)) | ((sub[:-1] == 1) & (sub[1:] == 1))))
                Pw = np.abs(np.fft.rfft((ws - ws.mean()) * win, n=Nfft))[1:] ** 2
                Pr = np.abs(np.fft.rfft((ry - ry.mean()) * win, n=Nfft))[1:] ** 2
                ws10 = float(np.log(np.mean(Pw[m_10]) / max(np.mean(Pw[flank]), 1e-12)))
                ry10 = float(np.log(np.mean(Pr[m_10]) / max(np.mean(Pr[flank]), 1e-12)))
                rows.append((ch, p, ch * 1000 + p // 20000, gc, aa_tt, p / 1e6, ws10, ry10))

        wdf = pd.DataFrame(rows, columns=["chr", "start", "blk20k", "gc", "aatt", "pos_mb", "ws10", "ry10"])
        out[f"W{W}"] = {}
        for tag, fn in [
            ("InVitro", pjoin("data", "yeast_nucleosome", "GSM351491_InVitro_normalized.tab")),
            ("InVivo_YPD", pjoin("data", "yeast_nucleosome", "GSM351492_YPD_normalized.tab")),
        ]:
            occ = pd.read_csv(fn, sep="\t", names=["chr", "pos", "val"], skiprows=1)
            occ["b"] = ((occ["pos"] - 1) // W).astype(int)
            agg = occ.groupby(["chr", "b"])["val"].mean().reset_index()
            agg["start"] = agg["b"] * W
            jm = wdf.merge(agg[["chr", "start", "val"]], on=["chr", "start"])
            openness = -jm["val"].to_numpy()
            X = np.column_stack([np.ones(len(jm)), jm["ws10"], jm["gc"], jm["gc"] ** 2, jm["aatt"], jm["pos_mb"]])
            Xr = np.column_stack([np.ones(len(jm)), jm["ry10"], jm["gc"], jm["gc"] ** 2, jm["aatt"], jm["pos_mb"]])
            res_ws = ols_clustered(X, openness, jm["blk20k"].to_numpy())
            res_ry = ols_clustered(Xr, openness, jm["blk20k"].to_numpy())
            out[f"W{W}"][tag] = {"ws10_to_openness": res_ws, "ry10_to_openness": res_ry}
            print(f"  Yeast W={W} {tag:<10} (N={len(jm):,}): WS10 cl t={res_ws['t_cl']:+.2f} (p={res_ws['p_cl']:.3f}) | "
                  f"RY10 cl t={res_ry['t_cl']:+.2f} (p={res_ry['p_cl']:.3f})")
    return out


def part4_archaea_and_bacteria_subgroup_checks():
    print("\n" + "=" * 90)
    print("PART 4: ARCHAEA SUBGROUP & BACTERIA SPECIFICITY TRANSPARENT SUMMARY")
    print("=" * 90)
    s1 = pd.read_csv(pjoin("supplement", "Table_S1_all_127_genomes.csv"))
    arch = s1[s1["domain"] == "Archaea"].copy()
    out = {"archaea_subgroups": {}, "bacteria_specificity": {}}
    for tag, sub in [
        ("all_archaea_n59", arch),
        ("pfam_pos_n41", arch[arch["n_hist_pfam"] >= 1]),
        ("excl_asgard_n51", arch[arch["clade"] != "Asgard"]),
        ("pfam_pos_excl_asgard_n34", arch[(arch["clade"] != "Asgard") & (arch["n_hist_pfam"] >= 1)]),
        ("eury_all_n31", arch[arch["clade"].isin(["Eury-H+", "Eury-Dbl", "Halo-Min", "Thermopl-H-"])]),
        ("eury_wrap_n24", arch[arch["clade"].isin(["Eury-H+", "Eury-Dbl"])]),
    ]:
        rw, pw = spearmanr(sub["n_hist_pfam"], sub["ws_10"])
        rd, pd_ = spearmanr(sub["n_hist_pfam"], sub["dWS10_mono"])
        out["archaea_subgroups"][tag] = {
            "n": int(len(sub)), "rho_ws10": float(rw), "p_ws10": float(pw),
            "rho_dws10": float(rd), "p_dws10": float(pd_),
        }
        print(f"  {tag:<28}: rho(WS10)={rw:+.3f} (p={pw:.2e}) | rho(dWS10)={rd:+.3f} (p={pd_:.2e})")

    bact = s1[s1["domain"] == "Bacteria"].copy()
    bd = bact[bact["clade"].str.contains("Bdello", na=False)]
    sis = bact[bact["clade"].str.contains("Myxo", na=False)]
    non_bd = bact[~bact["clade"].str.contains("Bdello", na=False)]
    u_sis, p_sis = mannwhitneyu(sis["ws_10"], bd["ws_10"], alternative="greater")
    u_all, p_all = mannwhitneyu(non_bd["ws_10"], bd["ws_10"], alternative="greater")
    r_gc, p_gc = pearsonr(bd["gc_pct"], bd["ws_10"])
    # ATG jump AUC against ALL annotated non-Bdello bacteria (excluding M. aeruginosavorus non-synonymous promoter jump or all!)
    non_bd_jmp = non_bd.dropna(subset=["atg_jump"])
    u_jmp, p_jmp = mannwhitneyu(non_bd_jmp["atg_jump"], bd["atg_jump"], alternative="greater")
    out["bacteria_specificity"] = {
        "n_bdello": int(len(bd)),
        "n_myxo_sisters": int(len(sis)),
        "n_all_other_bact": int(len(non_bd)),
        "auc_ws10_vs_sisters": float(u_sis / (len(bd) * len(sis))),
        "p_ws10_vs_sisters": float(p_sis),
        "auc_ws10_vs_all_bacteria": float(u_all / (len(bd) * len(non_bd))),
        "p_ws10_vs_all_bacteria": float(p_all),
        "within_bdello_r_gc_ws10": float(r_gc),
        "within_bdello_p_gc_ws10": float(p_gc),
        "auc_jump_vs_all_annotated_bact": float(u_jmp / (len(bd) * len(non_bd_jmp))),
        "p_jump_vs_all_annotated_bact": float(p_jmp),
    }
    print(f"  Bdello vs sisters AUC={out['bacteria_specificity']['auc_ws10_vs_sisters']:.3f} | "
          f"vs ALL 31 bacteria AUC={out['bacteria_specificity']['auc_ws10_vs_all_bacteria']:.3f} | "
          f"within-Bdello r(GC, WS10)={r_gc:+.3f} (p={p_gc:.4f})")
    return out


def main():
    summary = {
        "hocher_proteomics": part1_hocher_proteomics(),
        "marinov_bac_atac": part2_marinov_full_sensitivity(),
        "yeast_mnase": part3_yeast_deep_coding_nonoverlap(),
        "subgroup_and_specificity": part4_archaea_and_bacteria_subgroup_checks(),
    }
    out_path = out_join("results", "hardening_step2.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
