#!/usr/bin/env python3
"""
Paper 16 Hardening Pass (Step 2):
  1. Hocher et al. (2022) proteomics robustness:
     - Full n=15 AND strictly histone-positive n=10 (Histone_Total > 0, no zero-inflation/pseudocount)
     - Leave-one-out min/max r & rho
     - Dropping actual extremes (N. maritimus & A. profundus)
     - Phylogenetic GLS (16S tree) of WS10/dWS10 ~ log10(Histone_MS) + OGT + GC%
  2. Marinov et al. (2025) bac-ATAC & KAS-seq spatial-autocorrelation control:
     - Strictly NON-OVERLAPPING 256-bp deep-coding-interior windows (>=150 bp from ANY gene end)
     - Full controls: GC, GC^2, AA/TT dinucleotide frequency, chromosomal coordinate
     - 20-kb genomic-block clustered SEs (CR1) + circular-shift permutation p-value
     - Per-gene (N=3,446) 20-kb block-clustered SEs
  3. Kaplan et al. (2009) S. cerevisiae MNase-seq apples-to-apples deep-coding control:
     - Strictly NON-OVERLAPPING 256-bp & 512-bp deep-coding-interior windows (>=150 bp from CDS ends)
     - Same GC + GC^2 + AA/TT + position controls + 20-kb block-clustered SEs
     - Both InVitro (GSM351491) and InVivo YPD (GSM351492)
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, t as t_dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import read_fasta_records, parse_ft_features
from bw_reader import read_bigwig
from run_pgls import upgma_vcv, fit_pgls


def ols_clustered(X, y, cluster_ids):
    """OLS with both classical i.i.d. and CR1 block-clustered standard errors."""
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
    # CR1 finite-sample correction
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    cov_cl = scale * (XtX_inv @ meat @ XtX_inv)
    se_cl = np.sqrt(np.diag(cov_cl))

    t_ols = float(b[1] / se_ols[1])
    p_ols = float(2.0 * t_dist.sf(abs(t_ols), dof))
    t_cl = float(b[1] / se_cl[1])
    p_cl = float(2.0 * t_dist.sf(abs(t_cl), max(G - 1, 1)))
    return {
        "n": int(n), "n_clusters": int(G), "beta": float(b[1]),
        "t_ols": t_ols, "p_ols": p_ols, "t_cl": t_cl, "p_cl": p_cl,
    }


def part1_hocher_proteomics():
    print("=" * 88)
    print("PART 1: HOCHER ET AL. (2022) PROTEOMICS ROBUSTNESS & PGLS")
    print("=" * 88)
    df = pd.read_csv("paper16/results/hocher2022_experimental_validation.csv")
    out = {}

    for subset_name, sub in [
        ("all_n15", df),
        ("histone_pos_n10", df[df["Histone_Total"] > 0].copy()),
        ("drop_actual_extremes_n13", df[~df["label"].isin(["N. maritimus", "A. profundus"])].copy()),
        ("pos_drop_extremes_n8", df[(df["Histone_Total"] > 0) & (~df["label"].isin(["N. maritimus", "A. profundus"]))].copy()),
    ]:
        x_log = np.log10(sub["Histone_Total"].to_numpy() + (0.0 if subset_name.startswith(("histone_pos", "pos_")) else 1e-4))
        x_lin = sub["Histone_Total"].to_numpy()
        rec = {"n": len(sub)}
        print(f"\n[{subset_name}] (n={len(sub)}):")
        for col in ["ws_10", "dWS10", "pos3_ws10", "his_cai_pct"]:
            y = sub[col].to_numpy()
            rp, pp = pearsonr(x_log, y)
            rs, ps = spearmanr(x_lin, y)
            rec[col] = {"r": float(rp), "p_r": float(pp), "rho": float(rs), "p_rho": float(ps)}
            print(f"  {col:<12}: r(log)={rp:+.4f} (p={pp:.2e}) | rho={rs:+.4f} (p={ps:.2e})")
        out[subset_name] = rec

    # Leave-one-out on all n=15 and histone_pos n=10
    for tag, sub, add_eps in [("loo_n15", df, 1e-4), ("loo_pos_n10", df[df["Histone_Total"] > 0].copy(), 0.0)]:
        x = np.log10(sub["Histone_Total"].to_numpy() + add_eps)
        y = sub["ws_10"].to_numpy()
        dy = sub["dWS10"].to_numpy()
        loo_w = [(sub.iloc[i]["label"], float(pearsonr(np.delete(x, i), np.delete(y, i))[0])) for i in range(len(sub))]
        loo_d = [(sub.iloc[i]["label"], float(pearsonr(np.delete(x, i), np.delete(dy, i))[0])) for i in range(len(sub))]
        w_min = min(loo_w, key=lambda t: t[1])
        d_min = min(loo_d, key=lambda t: t[1])
        print(f"\n[{tag}] LOO min r(WS10) = {w_min[1]:+.4f} (drop {w_min[0]}) | min r(dWS10) = {d_min[1]:+.4f} (drop {d_min[0]})")
        out[tag] = {"ws10_min": w_min, "dws10_min": d_min}

    # PGLS on Hocher proteomics using 16S distance matrix
    dist_df = pd.read_csv("paper16/results/archaea_16s_dist.csv", index_col=0)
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
    print(f"\n[PGLS on Hocher 2022 proteomics, n={len(sub_p)}]: y ~ log10(Histone_MS) + OGT + GC%")
    for targ in ["ws_10", "dWS10"]:
        y = sub_p[targ].to_numpy()
        res_ols = fit_pgls(y, X, V, lam=0.0)
        res_ml = fit_pgls(y, X, V, lam=None)
        out["pgls_hocher"][targ] = {"ols": res_ols, "pgls_ml": res_ml}
        print(f"  {targ:<6} OLS    : Hist beta={res_ols['beta'][1]:+.2f} (p={res_ols['p'][1]:.2e}) | OGT p={res_ols['p'][2]:.2e} | GC p={res_ols['p'][3]:.2e}")
        print(f"  {targ:<6} PGLS-ML: lam={res_ml['lambda']:.3f}, Hist beta={res_ml['beta'][1]:+.2f} (p={res_ml['p'][1]:.2e}) | OGT p={res_ml['p'][2]:.2e} | GC p={res_ml['p'][3]:.2e}")

    return out


def part2_marinov_nonoverlap_clustered():
    print("\n" + "=" * 88)
    print("PART 2: MARINOV (2025) bac-ATAC & KAS-seq NON-OVERLAPPING + BLOCK-CLUSTERED SEs")
    print("=" * 88)
    atac1 = read_bigwig("paper16/data/exp_bdello/ATAC_HEPES1.bw")["chr"]
    atac2 = read_bigwig("paper16/data/exp_bdello/ATAC_HEPES2.bw")["chr"]
    kas1  = read_bigwig("paper16/data/exp_bdello/KAS_HEPES1.bw")["chr"]
    gd_d  = read_bigwig("paper16/data/exp_bdello/gDNA.bw")
    gdna_raw = gd_d[max(gd_d, key=lambda k: len(gd_d[k]))]
    L_bw = len(atac1)
    gdna = np.roll(gdna_raw, 3130468)
    atac_norm = np.log2((0.5 * (atac1 + atac2) + 0.5) / (gdna + 0.5)).astype(np.float32)
    kas_norm  = np.log2((kas1 + 0.5) / (gdna + 0.5)).astype(np.float32)

    seq = max(read_fasta_records("paper16/data/bact_histone_ext/bdello_pstarrii.fasta").values(), key=len)
    cds = max(parse_ft_features("paper16/data/bact_histone_ext/bdello_pstarrii.ft")[0].values(), key=len)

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

    # Strictly NON-OVERLAPPING step = W = 256 bp!
    rows = []
    for x0, x1, C in arms:
        for p in range(x0 + 500, x1 - 500 - W, W):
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
            P_w = np.abs(np.fft.rfft((ws - ws.mean()) * w, n=512))[1:] ** 2
            ws10 = float(np.log(np.mean(P_w[m10]) / max(np.mean(P_w[fl]), 1e-12)))
            gc = float(np.mean((sub == 2) | (sub == 3)))
            aa_tt = float(np.mean(((sub[:-1] == 0) & (sub[1:] == 0)) | ((sub[:-1] == 1) & (sub[1:] == 1))))
            rows.append((p, p // 20000, ws10, gc, aa_tt, p / 1e6, float(sa.mean()), float(sk.mean())))

    df = pd.DataFrame(rows, columns=["pos", "blk20k", "ws10", "gc", "aatt", "pos_mb", "atac", "kas"])
    X = np.column_stack([np.ones(len(df)), df["ws10"], df["gc"], df["gc"] ** 2, df["aatt"], df["pos_mb"]])
    out = {"deep_coding_nonoverlap_256bp": {}}
    print(f"Strictly NON-OVERLAPPING 256-bp deep-coding windows (>=150 bp from gene ends): N={len(df)}, 20kb blocks={df['blk20k'].nunique()}")
    for col, nm in [("atac", "bac-ATAC"), ("kas", "KAS-seq")]:
        y = df[col].to_numpy()
        res = ols_clustered(X, y, df["blk20k"].to_numpy())
        # Circular shift permutation preserving exact spatial autocorrelation of both X_ctrl and y
        # Residualize ws10 and y on controls (GC, GC^2, AATT, pos_mb), then circular-shift ws10_res!
        Xc = X[:, [0, 2, 3, 4, 5]]
        b_y, *_ = np.linalg.lstsq(Xc, y, rcond=None)
        b_w, *_ = np.linalg.lstsq(Xc, df["ws10"].to_numpy(), rcond=None)
        ry = y - Xc @ b_y
        rw = df["ws10"].to_numpy() - Xc @ b_w
        r_obs = float(np.corrcoef(rw, ry)[0, 1])
        rng = np.random.default_rng(42)
        shifts = rng.integers(50, len(rw) - 50, size=2000)
        r_null = np.array([float(np.corrcoef(np.roll(rw, sh), ry)[0, 1]) for sh in shifts])
        p_circ = float((np.sum(np.abs(r_null) >= abs(r_obs)) + 1) / (len(shifts) + 1))
        res["r_partial"] = r_obs
        res["p_circ_shift"] = p_circ
        out["deep_coding_nonoverlap_256bp"][col] = res
        print(f"  {nm:<10}: r_part={r_obs:+.4f} | OLS t={res['t_ols']:+.2f} (p={res['p_ols']:.2e}) | "
              f"20kb-Clustered t={res['t_cl']:+.2f} (p={res['p_cl']:.2e}) | CircShift p={p_circ:.4f}")

    # Per-gene validation with 20kb clustered SEs
    gdf = pd.read_csv("paper16/results/marinov_pstarrii_gene_validation.csv")
    Xg = np.column_stack([np.ones(len(gdf)), gdf["ws10"], gdf["gc"], gdf["gc"] ** 2, np.log(gdf["len"])])
    blkg = (gdf["s0"] // 20000).to_numpy()
    out["per_gene_3446"] = {}
    print(f"\nPer-gene validation (N={len(gdf)} genes, 20kb blocks={len(np.unique(blkg))}):")
    for col in ["atac_body", "kas_body"]:
        res = ols_clustered(Xg, gdf[col].to_numpy(), blkg)
        out["per_gene_3446"][col] = res
        print(f"  {col:<10}: OLS t={res['t_ols']:+.2f} (p={res['p_ols']:.2e}) | 20kb-Clustered t={res['t_cl']:+.2f} (p={res['p_cl']:.2e})")
    return out


def parse_yeast_cds(gff_path):
    """Parse CDS coordinates per RefSeq accession from s_cerevisiae_R64.gff."""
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
    print("\n" + "=" * 88)
    print("PART 3: KAPLAN (2009) S. CEREVISIAE DEEP-CODING NON-OVERLAPPING + BLOCK-CLUSTERED SEs")
    print("=" * 88)
    recs = read_fasta_records("data/genomes/s_cerevisiae.fasta", max_bp=25_000_000)
    cds_map = parse_yeast_cds("data/genomes/s_cerevisiae_R64.gff")
    acc_map = {
        "NC_001133.9": 1, "NC_001134.8": 2, "NC_001135.5": 3, "NC_001136.10": 4,
        "NC_001137.3": 5, "NC_001138.5": 6, "NC_001139.9": 7, "NC_001140.6": 8,
        "NC_001141.2": 9, "NC_001142.9": 10, "NC_001143.9": 11, "NC_001144.5": 12,
        "NC_001145.3": 13, "NC_001146.8": 14, "NC_001147.6": 15, "NC_001148.4": 16,
    }

    out = {}
    for W in [256, 512]:
        win = np.hanning(W)
        win /= np.sqrt(np.sum(win ** 2))
        Nfft = 512
        ks = np.arange(1, Nfft // 2 + 1)
        P = Nfft / ks
        m_10 = (P >= 9.7) & (P <= 10.7)
        flank = ((P >= 7.0) & (P <= 8.6)) | ((P >= 13.0) & (P <= 16.5))

        rows = []
        for acc, ch in acc_map.items():
            if acc not in recs:
                continue
            seq = recs[acc]
            L = len(seq)
            deep_cod = np.zeros(L, dtype=bool)
            for s0, e0 in cds_map.get(acc, []):
                if (e0 - s0) >= (W + 300):
                    deep_cod[s0 + 150:e0 - 150] = True
            for p in range(0, L - W + 1, W):  # strictly NON-OVERLAPPING!
                if not np.all(deep_cod[p:p + W]):
                    continue
                sub = seq[p:p + W]
                if np.any(sub >= 4):
                    continue
                ws = np.where((sub == 0) | (sub == 1), 1.0, -1.0)
                ry = np.where((sub == 0) | (sub == 2), 1.0, -1.0)
                gc = float(np.mean((sub == 2) | (sub == 3)))
                aa_tt = float(np.mean(((sub[:-1] == 0) & (sub[1:] == 0)) | ((sub[:-1] == 1) & (sub[1:] == 1))))
                P_ws = np.abs(np.fft.rfft((ws - ws.mean()) * win, n=Nfft))[1:] ** 2
                P_ry = np.abs(np.fft.rfft((ry - ry.mean()) * win, n=Nfft))[1:] ** 2
                ws10 = float(np.log(np.mean(P_ws[m_10]) / max(np.mean(P_ws[flank]), 1e-12)))
                ry10 = float(np.log(np.mean(P_ry[m_10]) / max(np.mean(P_ry[flank]), 1e-12)))
                rows.append((ch, p, ch * 1000 + p // 20000, gc, aa_tt, p / 1e6, ws10, ry10))

        wdf = pd.DataFrame(rows, columns=["chr", "start", "blk20k", "gc", "aatt", "pos_mb", "ws10", "ry10"])
        out[f"W{W}"] = {}

        for tag, fn in [
            ("InVitro", "data/yeast_nucleosome/GSM351491_InVitro_normalized.tab"),
            ("InVivo_YPD", "data/yeast_nucleosome/GSM351492_YPD_normalized.tab"),
        ]:
            occ = pd.read_csv(fn, sep="\t", names=["chr", "pos", "val"], skiprows=1)
            occ["b"] = ((occ["pos"] - 1) // W).astype(int)
            agg = occ.groupby(["chr", "b"])["val"].mean().reset_index()
            agg["start"] = agg["b"] * W
            jm = wdf.merge(agg[["chr", "start", "val"]], on=["chr", "start"])
            # Openness = -occupancy (same sign convention as bac-ATAC: positive = more open chromatin)
            openness = -jm["val"].to_numpy()
            X = np.column_stack([np.ones(len(jm)), jm["ws10"], jm["gc"], jm["gc"] ** 2, jm["aatt"], jm["pos_mb"]])
            res_ws = ols_clustered(X, openness, jm["blk20k"].to_numpy())
            Xr = np.column_stack([np.ones(len(jm)), jm["ry10"], jm["gc"], jm["gc"] ** 2, jm["aatt"], jm["pos_mb"]])
            res_ry = ols_clustered(Xr, openness, jm["blk20k"].to_numpy())
            out[f"W{W}"][tag] = {"ws10_to_openness": res_ws, "ry10_to_openness": res_ry}
            print(f"  Yeast W={W} {tag:<10} (deep coding, non-overlap, N={len(jm):,}, blocks={jm['blk20k'].nunique()}):")
            print(f"    WS10 -> Openness: OLS t={res_ws['t_ols']:+.2f} (p={res_ws['p_ols']:.2e}) | "
                  f"20kb-Clustered t={res_ws['t_cl']:+.2f} (p={res_ws['p_cl']:.2e})")
            print(f"    RY10 -> Openness: OLS t={res_ry['t_ols']:+.2f} (p={res_ry['p_ols']:.2e}) | "
                  f"20kb-Clustered t={res_ry['t_cl']:+.2f} (p={res_ry['p_cl']:.2e})")

    return out


def main():
    summary = {
        "hocher_proteomics": part1_hocher_proteomics(),
        "marinov_bac_atac": part2_marinov_nonoverlap_clustered(),
        "yeast_mnase": part3_yeast_deep_coding_nonoverlap(),
    }
    with open("paper16/results/hardening_step2.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n[SAVED] paper16/results/hardening_step2.json")


if __name__ == "__main__":
    main()
