#!/usr/bin/env python3
"""
Step 3: Upgraded Phylogeny & PGLS (Paper 16 Hardening)
Replaces unaligned 7-mer Mash + UPGMA with:
  1. Anchored banded alignment of full-length 16S rRNA sequences -> exact aligned
     Kimura 2-parameter (K2P) evolutionary distance matrix (transitions P, transversions Q).
  2. Non-clock Neighbor-Joining (NJ) tree with midpoint rooting -> phylogenetic VCV matrix V_NJ
     (plus aligned K2P-UPGMA V_UPGMA for sensitivity comparison).
  3. Both Pagel's lambda PGLS AND Ornstein-Uhlenbeck (OU, Martins-Hansen alpha) PGLS
     for binary Bulk-Wrap, non-circular log(1 + n_hist), and 1[n_hist >= 2] predictors
     across WS10, synonymous dWS10, and wobble pos3_ws10.
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import t as student_t

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_pgls import extract_16s_seq, upgma_vcv, fit_pgls


# Base encoding in spectral_core: A=0, T=1, G=2, C=3, N=4
# Transitions: A<->G (0<->2) and T<->C (1<->3); Transversions: all other A/T/G/C mismatches
IS_PURINE = np.array([1, 0, 1, 0, -1], dtype=np.int8)


def anchored_k2p_distance(s1, s2, k=9, band=40):
    """
    Fast, accurate pairwise alignment of 16S rRNA via exact k-mer diagonal anchoring
    + local best-offset alignment in overlapping 60-bp blocks, yielding exact
    Kimura 2-parameter (K2P) distance from aligned nucleotide columns.
    """
    L1, L2 = len(s1), len(s2)
    mask = (1 << (2 * k)) - 1

    def index_kmers(s):
        d = {}
        v = 0
        run = 0
        for i, b in enumerate(s):
            if b >= 4:
                run = 0
                v = 0
            else:
                v = ((v << 2) | int(b)) & mask
                run += 1
                if run >= k:
                    pos = i - k + 1
                    if v not in d:
                        d[v] = pos
                    else:
                        d[v] = -1  # non-unique
        return {kv: p for kv, p in d.items() if p >= 0}

    idx1 = index_kmers(s1)
    idx2 = index_kmers(s2)
    # Find matching unique k-mer anchors sorted along s1
    anchors = []
    for kv, p1 in idx1.items():
        p2 = idx2.get(kv)
        if p2 is not None and abs((p2 - p1) - (L2 - L1) / 2.0) < 250:
            anchors.append((p1, p2))
    anchors.sort()

    # Longest monotonic chain (LIS on p2) to eliminate spurious off-diagonal hits
    if len(anchors) >= 5:
        n_a = len(anchors)
        dp = [1] * n_a
        prev = [-1] * n_a
        for i in range(n_a):
            p1i, p2i = anchors[i]
            for j in range(i):
                p1j, p2j = anchors[j]
                if p1j < p1i and p2j < p2i and abs((p2i - p2j) - (p1i - p1j)) <= 60:
                    if dp[j] + 1 > dp[i]:
                        dp[i] = dp[j] + 1
                        prev[i] = j
        end = int(np.argmax(dp))
        chain = []
        while end >= 0:
            chain.append(anchors[end])
            end = prev[end]
        chain.reverse()
    else:
        # Fallback: global shift maximizing identity
        best_sh, best_m = 0, -1
        for sh in range(-120, 121, 2):
            a0 = max(0, -sh)
            b0 = max(0, sh)
            ln = min(L1 - a0, L2 - b0)
            if ln < 400:
                continue
            m = int(np.sum(s1[a0:a0 + ln] == s2[b0:b0 + ln]))
            if m > best_m:
                best_m, best_sh = m, sh
        chain = [(max(0, -best_sh), max(0, best_sh)), (min(L1, L2 - best_sh) - 1, min(L2, L1 + best_sh) - 1)]

    # Align segments between consecutive anchors using exact local offset matching
    n_sites = 0
    n_ts = 0
    n_tv = 0
    segs = [(0, 0)] + chain + [(L1, L2)]
    for (a0, b0), (a1, b1) in zip(segs[:-1], segs[1:]):
        la, lb = a1 - a0, b1 - b0
        if la <= 0 or lb <= 0:
            continue
        if abs(la - lb) > 80:
            continue
        # Slide shorter segment over longer segment to maximize matches (handles small indels cleanly)
        ln = min(la, lb)
        if la == lb:
            x, y = s1[a0:a1], s2[b0:b1]
        elif la < lb:
            best_o = max(range(lb - la + 1), key=lambda o: int(np.sum(s1[a0:a1] == s2[b0 + o:b0 + o + la])))
            x, y = s1[a0:a1], s2[b0 + best_o:b0 + best_o + la]
        else:
            best_o = max(range(la - lb + 1), key=lambda o: int(np.sum(s1[a0 + o:a0 + o + lb] == s2[b0:b1])))
            x, y = s1[a0 + best_o:a0 + best_o + lb], s2[b0:b1]
        valid = (x < 4) & (y < 4)
        xv, yv = x[valid], y[valid]
        n_sites += len(xv)
        diff = xv != yv
        if np.any(diff):
            ts = IS_PURINE[xv[diff]] == IS_PURINE[yv[diff]]
            n_ts += int(np.sum(ts))
            n_tv += int(np.sum(~ts))

    if n_sites < 300:
        return 0.75, 0.0, n_sites
    P = n_ts / n_sites
    Q = n_tv / n_sites
    p_id = 1.0 - P - Q
    a_term = max(1.0 - 2.0 * P - Q, 1e-4)
    b_term = max(1.0 - 2.0 * Q, 1e-4)
    d_k2p = max(0.0, -0.5 * np.log(a_term) - 0.25 * np.log(b_term))
    return float(d_k2p), float(p_id), int(n_sites)


def neighbor_joining_vcv(D):
    """
    Exact Saitou-Nei Neighbor-Joining (NJ) tree construction + midpoint rooting,
    returning the exact non-clock phylogenetic variance-covariance matrix V_NJ
    (entry V_ij = shared path length from midpoint root to MRCA(i, j)), normalized
    so mean diagonal = 1.0, plus patristic distance matrix D_pat.
    """
    n = D.shape[0]
    # Nodes 0..n-1 are leaves; internal nodes get ids n, n+1, ...
    active = list(range(n))
    dmat = D.copy().astype(np.float64)
    adj = {}  # node -> list of (neighbor, branch_length)
    next_node = n

    # Map active list index -> node id
    while len(active) > 2:
        m = len(active)
        r = dmat.sum(axis=1)
        Q = (m - 2) * dmat - r[:, None] - r[None, :]
        np.fill_diagonal(Q, np.inf)
        idx = int(np.argmin(Q))
        i, j = divmod(idx, m)
        if i > j:
            i, j = j, i
        dij = dmat[i, j]
        li = max(0.0, 0.5 * dij + (r[i] - r[j]) / (2.0 * (m - 2)))
        lj = max(0.0, dij - li)
        u = next_node
        next_node += 1
        ni, nj = active[i], active[j]
        adj.setdefault(u, []).append((ni, li))
        adj.setdefault(ni, []).append((u, li))
        adj.setdefault(u, []).append((nj, lj))
        adj.setdefault(nj, []).append((u, lj))

        # Distances from new node u to remaining k
        keep = [k for k in range(m) if k != i and k != j]
        d_new = np.array([max(0.0, 0.5 * (dmat[i, k] + dmat[j, k] - dij)) for k in keep], dtype=np.float64)
        new_m = len(keep) + 1
        new_d = np.zeros((new_m, new_m), dtype=np.float64)
        sub_d = dmat[np.ix_(keep, keep)]
        new_d[:-1, :-1] = sub_d
        new_d[-1, :-1] = d_new
        new_d[:-1, -1] = d_new
        active = [active[k] for k in keep] + [u]
        dmat = new_d

    # Connect final two nodes
    u, v = active[0], active[1]
    luv = max(0.0, dmat[0, 1])
    adj.setdefault(u, []).append((v, luv))
    adj.setdefault(v, []).append((u, luv))

    # Compute exact patristic distance between all nodes via BFS/DFS from each leaf
    def dists_from(start):
        dist = {start: 0.0}
        parent = {start: None}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nb, w in adj[cur]:
                if nb not in dist:
                    dist[nb] = dist[cur] + w
                    parent[nb] = cur
                    stack.append(nb)
        return dist, parent

    D_pat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        di, _ = dists_from(i)
        for j in range(n):
            D_pat[i, j] = di[j]

    # Midpoint rooting: find farthest leaf pair (a, b) and place root at midpoint of path a..b
    a, b = np.unravel_index(int(np.argmax(D_pat)), D_pat.shape)
    da, par_a = dists_from(int(a))
    half = 0.5 * da[int(b)]
    cur = int(b)
    while par_a[cur] is not None and da[par_a[cur]] > half:
        cur = par_a[cur]
    p_cur = par_a[cur]
    edge_w = da[cur] - da[p_cur]
    d_to_cur = da[cur] - half
    d_to_p = edge_w - d_to_cur

    root = next_node
    # Split edge (cur, p_cur) with root
    adj[cur] = [(nb, w) for nb, w in adj[cur] if nb != p_cur] + [(root, d_to_cur)]
    adj[p_cur] = [(nb, w) for nb, w in adj[p_cur] if nb != cur] + [(root, d_to_p)]
    adj[root] = [(cur, d_to_cur), (p_cur, d_to_p)]

    # Root-to-leaf heights & exact VCV: V_ij = 0.5 * (h_i + h_j - D_pat[i, j])
    dr, _ = dists_from(root)
    h = np.array([dr[i] for i in range(n)], dtype=np.float64)
    V = 0.5 * (h[:, None] + h[None, :] - D_pat)
    V = np.maximum(V, 0.0)
    # Normalize V by mean diagonal so scale matches Pagel's lambda (1-lam)*I cleanly
    scale = float(np.mean(np.diag(V)))
    V_norm = V / max(scale, 1e-12)
    return V_norm, D_pat / max(scale, 1e-12)


def fit_pgls_ou(y, X, D_pat):
    """
    Ornstein-Uhlenbeck + intraspecific nugget (OU+error, Ives et al. 2007) PGLS:
      Sigma(alpha, rho) = rho * exp(-alpha * D_pat) + (1 - rho) * I
    Prevents singularity when sister strains share identical 16S rRNA (D_pat = 0).
    """
    from scipy.optimize import minimize
    n, p = X.shape
    I = np.eye(n)

    def neg_loglik(params):
        log_a, logit_rho = params
        a = np.exp(np.clip(log_a, -6.0, 4.0))
        rho = 1.0 / (1.0 + np.exp(-np.clip(logit_rho, -6.0, 4.5)))
        S = rho * np.exp(-a * D_pat) + (1.0 - rho) * I
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return 1e12
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        Linv_X = np.linalg.solve(L, X)
        Linv_y = np.linalg.solve(L, y)
        beta, _, _, _ = np.linalg.lstsq(Linv_X, Linv_y, rcond=None)
        r = Linv_y - Linv_X @ beta
        s2 = float(np.dot(r, r)) / n
        if s2 <= 0:
            return 1e12
        return 0.5 * (n * np.log(2.0 * np.pi * s2) + logdet + n)

    best_res = None
    for init in [(0.0, 1.5), (1.0, 2.0), (-1.5, 2.5), (0.5, 0.0)]:
        res = minimize(neg_loglik, init, method="Nelder-Mead", options={"maxiter": 600})
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    log_a, logit_rho = best_res.x
    a_hat = float(np.exp(np.clip(log_a, -6.0, 4.0)))
    rho_hat = float(1.0 / (1.0 + np.exp(-np.clip(logit_rho, -6.0, 4.5))))
    S = rho_hat * np.exp(-a_hat * D_pat) + (1.0 - rho_hat) * I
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
    return {
        "alpha": a_hat, "rho": rho_hat, "loglik": float(-best_res.fun),
        "beta": beta.tolist(), "se": se.tolist(), "t": tvals.tolist(), "p": pvals.tolist(),
    }


def main():
    with open("paper16/data/master_manifest.json") as f:
        manifest = {m["id"]: m for m in json.load(f)}
    df_m = pd.read_csv("paper16/results/master_metrics.csv")
    df_c = pd.read_csv("paper16/results/mechanistic_histone_cai.csv")
    arch = df_m[df_m["domain"] == "Archaea"].merge(
        df_c[["id", "n_histfold", "his_cai_pct"]], on="id", how="left"
    )

    seqs_16s = {}
    for _, row in arch.iterrows():
        gid = row["id"]
        m = manifest.get(gid)
        s = extract_16s_seq(m["fasta"], m.get("ft")) if m else None
        if s is not None:
            seqs_16s[gid] = s

    ids = list(seqs_16s.keys())
    n = len(ids)
    print(f"Aligning 16S rRNA across n={n} Archaea ({n*(n-1)//2} pairs)...")
    D_k2p = np.zeros((n, n), dtype=np.float64)
    pid_list, sites_list = [], []
    for i in range(n):
        for j in range(i + 1, n):
            d, pid, ns = anchored_k2p_distance(seqs_16s[ids[i]], seqs_16s[ids[j]])
            D_k2p[i, j] = D_k2p[j, i] = d
            pid_list.append(pid)
            sites_list.append(ns)

    print(f"Aligned K2P stats: mean aligned sites={np.mean(sites_list):.0f}, mean %id={100*np.mean(pid_list):.1f}%, "
          f"mean d_K2P={D_k2p[np.triu_indices(n,1)].mean():.4f} (max={D_k2p.max():.4f})")
    pd.DataFrame(D_k2p, index=ids, columns=ids).round(5).to_csv("paper16/results/archaea_16s_k2p_dist.csv")

    # Compare against old Mash-7 distance matrix
    D_mash = pd.read_csv("paper16/results/archaea_16s_dist.csv", index_col=0).loc[ids, ids].to_numpy()
    iu = np.triu_indices(n, 1)
    r_dist = float(np.corrcoef(D_k2p[iu], D_mash[iu])[0, 1])
    print(f"Correlation between Aligned K2P and Mash-7 distances: r = {r_dist:.4f}")

    # Build non-clock NJ VCV + patristic D AND aligned K2P UPGMA VCV
    V_nj, D_pat_nj = neighbor_joining_vcv(D_k2p)
    V_upgma, _ = upgma_vcv(D_k2p)
    # Check tree goodness of fit (cophenetic correlation)
    r_coph_nj = float(np.corrcoef(D_k2p[iu], D_pat_nj[iu])[0, 1])
    print(f"NJ patristic-vs-K2P cophenetic r = {r_coph_nj:.4f}")

    sub = arch.set_index("id").loc[ids].reset_index()
    # Within-clade vs between-clade K2P check
    clades = sub["clade"].values
    w_d, b_d = [], []
    for i in range(n):
        for j in range(i + 1, n):
            (w_d if clades[i] == clades[j] else b_d).append(D_k2p[i, j])
    print(f"Aligned K2P sanity: within-clade={np.mean(w_d):.4f} vs between-clade={np.mean(b_d):.4f}")

    is_hyper = (sub["temp"] == "Hyper").astype(float).to_numpy()
    gc = sub["gc_pct"].to_numpy()
    bulk_wrap = sub["clade"].isin(["Asgard", "Eury-H+", "Eury-Dbl"]).astype(float).to_numpy()
    log_nhist = np.log1p(sub["n_histfold"].fillna(0).to_numpy())
    ge2_nhist = (sub["n_histfold"].fillna(0) >= 2).astype(float).to_numpy()

    results = {"n": n, "r_k2p_vs_mash": r_dist, "r_nj_cophenetic": r_coph_nj, "models": {}}

    for pred_name, pred_vec in [
        ("log1p_nhist", log_nhist),
        ("ge2_nhist", ge2_nhist),
        ("bulk_wrap", bulk_wrap),
    ]:
        X = np.column_stack([np.ones(n), pred_vec, is_hyper, gc])
        results["models"][pred_name] = {}
        print("\n" + "=" * 92)
        print(f"PREDICTOR: {pred_name}  |  y ~ 1 + {pred_name} + Hyperthermophile + GC%  (n={n})")
        print("=" * 92)
        for targ in ["ws_10", "dWS10", "pos3_ws10"]:
            y = sub[targ].to_numpy()
            # Pagel lambda on NJ VCV (with diag scaled by V_nj diagonal for exact lambda*V + (1-lam)*diag(V))
            # Note: fit_pgls uses lam*V + (1-lam)*I, which is exact when V is normalized to mean(diag)=1
            res_nj_lam = fit_pgls(y, X, V_nj, lam=None)
            res_nj_ou  = fit_pgls_ou(y, X, D_pat_nj)
            res_up_lam = fit_pgls(y, X, V_upgma, lam=None)
            results["models"][pred_name][targ] = {
                "nj_pagel_ml": res_nj_lam,
                "nj_ou_ml": res_nj_ou,
                "upgma_k2p_pagel_ml": res_up_lam,
            }
            print(f"  {targ:<9} | K2P-NJ  Pagel-ML (lam={res_nj_lam['lambda']:.3f}): beta={res_nj_lam['beta'][1]:+6.2f} t={res_nj_lam['t'][1]:+5.2f} p={res_nj_lam['p'][1]:.2e} | Hyper p={res_nj_lam['p'][2]:.2f} | GC p={res_nj_lam['p'][3]:.2f}")
            print(f"  {targ:<9} | K2P-NJ  OU-ML   (alp={res_nj_ou['alpha']:.2f}): beta={res_nj_ou['beta'][1]:+6.2f} t={res_nj_ou['t'][1]:+5.2f} p={res_nj_ou['p'][1]:.2e} | Hyper p={res_nj_ou['p'][2]:.2f} | GC p={res_nj_ou['p'][3]:.2f}")
            print(f"  {targ:<9} | K2P-UPG Pagel-ML (lam={res_up_lam['lambda']:.3f}): beta={res_up_lam['beta'][1]:+6.2f} t={res_up_lam['t'][1]:+5.2f} p={res_up_lam['p'][1]:.2e} | Hyper p={res_up_lam['p'][2]:.2f} | GC p={res_up_lam['p'][3]:.2f}")

    with open("paper16/results/pgls_k2p_upgraded.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n[SAVED] paper16/results/pgls_k2p_upgraded.json")


if __name__ == "__main__":
    main()
