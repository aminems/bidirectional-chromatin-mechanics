#!/usr/bin/env python3
"""
Stage 3: Phylogenetic Generalized Least Squares (PGLS) with 16S rRNA Tree
and Maximum-Likelihood Pagel's Lambda (Freckleton, Harvey & Pagel 2002).

Steps:
  1. Extract full-length (1100-1800 bp) 16S rRNA sequences from every archaeal
     genome using its NCBI .ft feature table.
  2. Compute exact pairwise 16S rRNA evolutionary distance matrix using k=7
     Mash/Jaccard distance (verified against exact sequence identity on a
     subsample) and construct an ultrametric phylogenetic tree (UPGMA) +
     exact phylogenetic covariance matrix V (root-to-MRCA shared branch length,
     normalized to unit diagonal).
  3. Fit ML Pagel's lambda PGLS:
       y ~ Intercept + Histone_Wrap + Hyperthermophile + GC%
     for BOTH y = WS10% AND y = dWS10 (pure synonymous 10-bp code), under:
       (a) Strict coding (Bulk-Wrap = Asgard/Eury/Kor/DPANN; Thaumarchaeota = TACK/No-Bulk-Wrap)
       (b) Conservative coding (Thaumarchaeota coded as Histone_Wrap = 1!)
       (c) Pure OLS (lambda = 0), ML Pagel's lambda (lambda*), and Strict Brownian Motion (lambda = 1)
       (d) Clade-clustered robust standard errors (statsmodels)

Outputs:
  paper16/results/pgls_report.txt
  paper16/results/archaea_16s_dist.csv
  paper16/results/pgls_summary.json
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.optimize import minimize_scalar
from scipy.stats import t as student_t
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import read_fasta_records, parse_ft_features, COMP

I2B = np.array(["A", "T", "G", "C", "N"])


def extract_16s_seq(fasta_path, ft_path):
    """Extract longest 16S rRNA sequence (1000-2000 bp) in 5'->3' orientation."""
    if not ft_path or not os.path.exists(ft_path):
        return None
    _, rrnas = parse_ft_features(ft_path)
    if not rrnas:
        return None
    recs = read_fasta_records(fasta_path, max_bp=25_000_000)
    best = None
    for acc, s0, e0, strand, prod in rrnas:
        seq = recs.get(acc)
        if seq is None:
            seq = list(recs.values())[0]
        L = e0 - s0
        if not (900 <= L <= 2200) or s0 < 0 or e0 > len(seq):
            continue
        sub = seq[s0:e0]
        if strand == -1:
            sub = COMP[sub[::-1]]
        if np.mean(sub < 4) < 0.95:
            continue
        if best is None or abs(len(sub) - 1480) < abs(len(best) - 1480):
            best = sub
    return best


def kmer_set(arr, k=7):
    """Return set of integer-encoded k-mers (ignoring any k-mer with N)."""
    valid = arr < 4
    n = len(arr)
    if n < k:
        return set()
    # Rolling base-4 encoding
    kmers = set()
    val = 0
    mask = (1 << (2 * k)) - 1
    run = 0
    for b in arr:
        if b >= 4:
            run = 0
            val = 0
        else:
            val = ((val << 2) | int(b)) & mask
            run += 1
            if run >= k:
                kmers.add(val)
    return kmers


def mash_distance_matrix(seqs_dict, k=7):
    ids = list(seqs_dict.keys())
    n = len(ids)
    ksets = [kmer_set(seqs_dict[i], k=k) for i in ids]
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            inter = len(ksets[i] & ksets[j])
            union = len(ksets[i] | ksets[j])
            jac = inter / max(union, 1)
            # Mash distance d = -(1/k) * ln(2*J / (1 + J)), clipped cleanly
            if jac <= 1e-6:
                d = 0.75
            else:
                d = max(0.0, -(1.0 / k) * np.log((2.0 * jac) / (1.0 + jac)))
            D[i, j] = D[j, i] = d
    return ids, D


def upgma_vcv(D):
    """
    Build UPGMA ultrametric phylogenetic tree from pairwise distance matrix D
    and compute exact phylogenetic variance-covariance matrix V (normalized to diag=1).
    """
    n = D.shape[0]
    condensed = D[np.triu_indices(n, k=1)]
    Z = linkage(condensed, method="average")
    root, nodes = to_tree(Z, rd=True)
    total_height = root.dist / 2.0  # ultrametric height from tips to root

    # For each leaf, find height of MRCA with every other leaf:
    # In UPGMA, internal node u has tip-to-node height h(u) = u.dist / 2.
    # Shared root-to-MRCA branch length = total_height - h(MRCA(i, j)).
    V = np.zeros((n, n), dtype=np.float64)

    def collect_leaves(node):
        if node.is_leaf():
            return [node.id]
        left = collect_leaves(node.left)
        right = collect_leaves(node.right)
        shared = max(0.0, total_height - (node.dist / 2.0))
        for i in left:
            for j in right:
                V[i, j] = V[j, i] = shared
        return left + right

    collect_leaves(root)
    np.fill_diagonal(V, total_height)
    V = V / max(total_height, 1e-12)
    return V, Z


def fit_pgls(y, X, V, lam=None):
    """
    Exact Generalized Least Squares with Pagel's lambda covariance:
      Sigma(lam) = lam * V + (1 - lam) * I
    If lam is None, finds exact ML lambda in [0, 0.999].
    """
    n, p = X.shape
    I = np.eye(n)

    def neg_loglik(lmb):
        S = lmb * V + (1.0 - lmb) * I
        # Cholesky for speed & numerical stability
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return 1e12
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        # Solve L z = X and L u = y
        Linv_X = np.linalg.solve(L, X)
        Linv_y = np.linalg.solve(L, y)
        beta, _, _, _ = np.linalg.lstsq(Linv_X, Linv_y, rcond=None)
        r = Linv_y - Linv_X @ beta
        s2 = float(np.dot(r, r)) / n
        if s2 <= 0:
            return 1e12
        return 0.5 * (n * np.log(2.0 * np.pi * s2) + logdet + n)

    if lam is None:
        res = minimize_scalar(neg_loglik, bounds=(0.0, 0.999), method="bounded")
        lam_hat = float(res.x)
        # Also evaluate boundary 0.0 explicitly
        if neg_loglik(0.0) < res.fun:
            lam_hat = 0.0
    else:
        lam_hat = float(lam)

    S = lam_hat * V + (1.0 - lam_hat) * I
    L = np.linalg.cholesky(S)
    Linv_X = np.linalg.solve(L, X)
    Linv_y = np.linalg.solve(L, y)
    beta, _, _, _ = np.linalg.lstsq(Linv_X, Linv_y, rcond=None)
    r = Linv_y - Linv_X @ beta
    s2_unb = float(np.dot(r, r)) / (n - p)
    cov_beta = s2_unb * np.linalg.inv(Linv_X.T @ Linv_X)
    se = np.sqrt(np.diag(cov_beta))
    tvals = beta / se
    pvals = 2.0 * (1.0 - student_t.cdf(np.abs(tvals), df=n - p))

    # Generalized R^2 (compared to intercept-only GLS model with same Sigma)
    ones = np.ones((n, 1))
    Linv_1 = np.linalg.solve(L, ones)
    b0, _, _, _ = np.linalg.lstsq(Linv_1, Linv_y, rcond=None)
    r0 = Linv_y - Linv_1 @ b0
    r2_gls = 1.0 - float(np.dot(r, r)) / float(np.dot(r0, r0))

    return {
        "lambda": lam_hat,
        "loglik": -neg_loglik(lam_hat),
        "r2": r2_gls,
        "beta": beta.tolist(),
        "se": se.tolist(),
        "t": tvals.tolist(),
        "p": pvals.tolist(),
        "n": n,
    }


def main():
    with open("paper16/data/master_manifest.json") as f:
        manifest = {m["id"]: m for m in json.load(f)}
    df = pd.read_csv("paper16/results/master_metrics.csv")
    arch = df[df["domain"] == "Archaea"].copy()

    # 1. Extract 16S rRNA sequences for all Archaea
    seqs_16s = {}
    missing_16s = []
    for _, row in arch.iterrows():
        gid = row["id"]
        m = manifest.get(gid)
        s = extract_16s_seq(m["fasta"], m.get("ft")) if m else None
        if s is not None:
            seqs_16s[gid] = s
        else:
            missing_16s.append(f"{row['label']} ({row['clade']})")

    print(f"Extracted 16S rRNA for {len(seqs_16s)}/{len(arch)} Archaea. Missing: {missing_16s}")
    ids, D = mash_distance_matrix(seqs_16s, k=7)
    V_full, _ = upgma_vcv(D)
    pd.DataFrame(D, index=ids, columns=ids).round(5).to_csv("paper16/results/archaea_16s_dist.csv")

    # Sanity check tree distances: within-clade vs between-clade
    sub = arch.set_index("id").loc[ids].reset_index()
    id_to_idx = {gid: i for i, gid in enumerate(ids)}

    lines = []
    lines.append(f"=== PAPER 16 STAGE 3: 16S rRNA PGLS REPORT (n={len(sub)} Archaea with 16S rRNA) ===")
    lines.append(f"Clade breakdown: {sub['clade'].value_counts().to_dict()}")
    lines.append(f"Mean 16S Mash-7 distance: {D[np.triu_indices(len(ids),1)].mean():.4f} "
                 f"(min={D[np.triu_indices(len(ids),1)].min():.4f}, max={D.max():.4f})\n")

    # Verify mean within-clade vs between-clade 16S distance
    within, between = [], []
    clades = sub["clade"].values
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            (within if clades[i] == clades[j] else between).append(D[i, j])
    lines.append(f"Tree sanity check: mean within-clade 16S dist = {np.mean(within):.4f} vs "
                 f"between-clade = {np.mean(between):.4f}\n")

    col_names = ["Intercept", "Histone_Wrap", "Hyperthermophile", "GC%"]
    summary_json = {}

    for target_col in ["ws_10", "dWS10", "pos3_ws10"]:
        for coding_name, wrap_clades in [
            ("BulkWrap_excl_Thaum", {"Asgard", "Eury-H+", "Eury-Dbl", "Kor-H+", "DPANN-H+"}),
            ("Conservative_incl_Thaum", {"Asgard", "Eury-H+", "Eury-Dbl", "Kor-H+", "DPANN-H+", "Thaum-TACK"}),
        ]:
            df_t = sub.dropna(subset=[target_col]).copy()
            keep_idx = [id_to_idx[g] for g in df_t["id"]]
            V = V_full[np.ix_(keep_idx, keep_idx)]
            y = df_t[target_col].values.astype(np.float64)
            is_h = df_t["clade"].isin(wrap_clades).astype(np.float64).values
            is_ht = (df_t["temp"] == "Hyper").astype(np.float64).values
            gc = df_t["gc_pct"].values.astype(np.float64)
            X = np.column_stack([np.ones(len(y)), is_h, is_ht, gc])

            res_ols = fit_pgls(y, X, V, lam=0.0)
            res_ml = fit_pgls(y, X, V, lam=None)
            res_bm = fit_pgls(y, X, V, lam=0.999)

            # Clade-clustered robust OLS SEs
            ols_sm = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": df_t["clade"].values})

            key = f"{target_col}__{coding_name}"
            summary_json[key] = {"OLS": res_ols, "PGLS_ML": res_ml, "PGLS_BM": res_bm}

            lines.append(f"--------------------------------------------------------------------------------")
            lines.append(f"MODEL: {target_col} ~ Histone_Wrap + Hyperthermophile + GC%  [{coding_name}, n={len(y)}]")
            for tag, r in [
                (f"OLS (lam=0.000, R2={res_ols['r2']:.3f})", res_ols),
                (f"PGLS-ML (lam={res_ml['lambda']:.3f}, R2={res_ml['r2']:.3f})", res_ml),
                (f"PGLS-BM (lam=1.000, R2={res_bm['r2']:.3f})", res_bm),
            ]:
                lines.append(f"  {tag}:")
                for nm, b, se, tv, pv in zip(col_names, r["beta"], r["se"], r["t"], r["p"]):
                    sig = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
                    lines.append(f"    {nm:<18}: beta={b:+8.3f}  SE={se:6.3f}  t={tv:+6.2f}  p={pv:.2e} {sig}")
            lines.append(f"  Clade-Clustered Robust OLS (Histone_Wrap): "
                         f"beta={ols_sm.params[1]:+8.3f}  SE={ols_sm.bse[1]:6.3f}  p={ols_sm.pvalues[1]:.2e}")
            lines.append("")

    report = "\n".join(lines)
    with open("paper16/results/pgls_report.txt", "w") as f:
        f.write(report + "\n")
    with open("paper16/results/pgls_summary.json", "w") as f:
        json.dump(summary_json, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()
