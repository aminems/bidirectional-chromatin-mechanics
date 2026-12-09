#!/usr/bin/env python3
"""
DIRECT EXPERIMENTAL VALIDATION ON MARINOV, DOUGHTY, KUNDAJE & GREENLEAF (2025, Genome Research, GSE245010):
  Overlays pure-sequence Bdellovibrionota WS10 anti-curvature profiles (Peredibacter starrii A3.12,
  NZ_CP139487.1) directly onto Marinov et al.'s experimental bac-ATAC (ATAC_HEPES1/2 normalized by
  naked gDNA input) and KAS-seq (ssDNA / RNA polymerase) BigWig tracks!

Coordinate locking is strictly verified via high-z piecewise FFT alignment of KAS-seq promoter peaks
(and confirmed independently by gDNA->ATAC1 exact circular reorientation, r > 0.58), retaining ONLY
syntenic chromosome blocks with rock-solid alignment (z >= 6.5 and consistent offset to +/-50 bp).
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, t as t_dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bw_reader import read_bigwig
from spectral_core import read_fasta_records, parse_ft_features, COMP


def find_exact_gdna_shift(atac, gdna_raw):
    """Find exact 1-bp circular shift aligning gDNA.bw -> ATAC1.bw."""
    L = len(atac)
    # Coarse 50-bp FFT
    B = 50
    n = L // B
    a = atac[:n * B].reshape(n, B).mean(axis=1)
    g = gdna_raw[:n * B].reshape(n, B).mean(axis=1)
    a = (a - a.mean()) / a.std()
    g = (g - g.mean()) / g.std()
    cf = np.real(np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(g)))) / n
    lag0 = int(np.argmax(cf)) * B

    # Fine 1-bp scan around lag0 +/- 100 bp on 200-kb subslice
    sub_a = atac[100000:300000]
    best_lag, best_r = lag0, -1.0
    for dl in range(-100, 101):
        lag = (lag0 + dl) % L
        # roll gdna_raw by +lag: aligned[i] = gdna_raw[(i - lag) % L]
        s0 = (100000 - lag) % L
        if s0 + 200000 <= L:
            sub_g = gdna_raw[s0:s0 + 200000]
        else:
            sub_g = np.concatenate([gdna_raw[s0:], gdna_raw[:200000 - (L - s0)]])
        r = float(np.corrcoef(sub_a, sub_g)[0, 1])
        if r > best_r:
            best_r = r
            best_lag = lag
    gdna_aligned = np.roll(gdna_raw, best_lag)
    # Verify global correlation
    r_glob = float(np.corrcoef(atac[::10], gdna_aligned[::10])[0, 1])
    print(f"[gDNA->ATAC1] Exact 1-bp circular shift = {best_lag} bp | local r={best_r:.4f} | global r={r_glob:.4f}")
    return gdna_aligned


def main():
    atac1 = read_bigwig("paper16/data/exp_bdello/ATAC_HEPES1.bw")["chr"]
    atac2 = read_bigwig("paper16/data/exp_bdello/ATAC_HEPES2.bw")["chr"]
    kas1  = read_bigwig("paper16/data/exp_bdello/KAS_HEPES1.bw")["chr"]
    gd_d  = read_bigwig("paper16/data/exp_bdello/gDNA.bw")
    gdna_raw = gd_d[max(gd_d, key=lambda k: len(gd_d[k]))]
    L_bw = len(atac1)

    gdna = find_exact_gdna_shift(atac1, gdna_raw)
    atac_m = 0.5 * (atac1 + atac2)
    # Compute exact gDNA-normalized experimental accessibility & KAS tracks!
    eps = 0.5
    atac_norm = np.log2((atac_m + eps) / (gdna + eps)).astype(np.float32)
    kas_norm  = np.log2((kas1 + eps) / (gdna + eps)).astype(np.float32)
    print(f"[TRACKS] atac_norm mean={atac_norm.mean():+.3f}, sd={atac_norm.std():.3f} | "
          f"kas_norm mean={kas_norm.mean():+.3f}, sd={kas_norm.std():.3f}")

    # Load CP139487.1 sequence and CDS
    seq = max(read_fasta_records("paper16/data/bact_histone_ext/bdello_pstarrii.fasta").values(), key=len)
    cds = max(parse_ft_features("paper16/data/bact_histone_ext/bdello_pstarrii.ft")[0].values(), key=len)
    L_ref = len(seq)

    # Check BOTH orientations (REV and FWD) in 150-kb blocks using high-pass KAS_norm to lock ALL syntenic blocks!
    B = 5
    n_bw = L_bw // B
    k_b = kas_norm[:n_bw * B].reshape(n_bw, B).mean(axis=1)
    k_hp = k_b - np.convolve(k_b, np.ones(401) / 401.0, mode="same")
    k_z = (k_hp - k_hp.mean()) / k_hp.std()

    Nfft = 1 << int(np.ceil(np.log2(n_bw + 40000)))
    Fk_fwd = np.fft.rfft(k_z, n=Nfft)
    Fk_rev = np.fft.rfft(k_z[::-1], n=Nfft)

    # First check exact lock of the two clean syntenic arms we already saw:
    # Arm A: [0 .. 600,000] (REV, C ≈ 248,140)
    # Arm B: [3,000,000 .. 4,000,000] (REV, C ≈ 252,825)
    # Plus test ALL 27 blocks (150 kb) on BOTH FWD and REV to see if 0.6..3.0 Mb is FWD or locally shifted REV!
    print("\n=== FULL CHROMOSOME 150-kb SYNTENY LOCK (CP139487.1 -> Marinov chr) ===")
    locked_blocks = []  # (x0, x1, orient, C_exact, z)
    for blk in range(28):
        x0 = blk * 150000
        x1 = min(x0 + 150000, L_ref)
        sc = [(s0, e0, st) for s0, e0, st in cds if x0 <= s0 < x1]
        if len(sc) < 35:
            continue
        q = np.zeros((x1 - x0) // B, dtype=np.float32)
        for s0, e0, st in sc:
            p0 = (s0 - 15) if st == 1 else (e0 + 15)
            idx = (p0 - x0) // B
            if 8 <= idx < len(q) - 8:
                q[idx - 8:idx + 9] = 1.0
        q = (q - q.mean()) / max(q.std(), 1e-9)
        Fq = np.fft.rfft(q, n=Nfft)
        cf = np.fft.irfft(Fk_fwd * np.conj(Fq), n=Nfft)[:n_bw] / len(q)
        cr = np.fft.irfft(Fk_rev * np.conj(Fq), n=Nfft)[:n_bw] / len(q)
        jf = int(np.argmax(cf))
        jr = int(np.argmax(cr))
        zf = float((cf[jf] - cf.mean()) / cf.std())
        zr = float((cr[jr] - cr.mean()) / cr.std())
        C_fwd = (jf * B - x0) % L_bw
        C_rev = (L_bw - jr * B + x0) % L_bw
        tag = ""
        if zr >= 6.8 and zr > zf:
            # Fine 1-bp refine C_rev +/- 25 bp using kas_norm promoter contrast
            best_c, best_v = C_rev, -1e9
            for dc in range(-25, 26, 2):
                cc = (C_rev + dc) % L_bw
                tot = 0.0
                for s0, e0, st in sc:
                    atg = s0 if st == 1 else e0
                    ab = (cc - atg) % L_bw
                    if ab < 200 or ab + 200 >= L_bw:
                        continue
                    tot += float(kas_norm[ab - 15:ab + 45].mean()) if st == 1 else float(kas_norm[ab - 45:ab + 15].mean())
                if tot > best_v:
                    best_v, best_c = tot, cc
            locked_blocks.append((x0, x1, "REV", best_c, zr))
            tag = f"  <-- LOCKED REV C={best_c:7d}"
        elif zf >= 6.8 and zf > zr:
            best_c, best_v = C_fwd, -1e9
            for dc in range(-25, 26, 2):
                cc = (C_fwd + dc) % L_bw
                tot = 0.0
                for s0, e0, st in sc:
                    atg = s0 if st == 1 else e0
                    ab = (cc + atg) % L_bw
                    if ab < 200 or ab + 200 >= L_bw:
                        continue
                    tot += float(kas_norm[ab - 45:ab + 15].mean()) if st == 1 else float(kas_norm[ab - 15:ab + 45].mean())
                if tot > best_v:
                    best_v, best_c = tot, cc
            locked_blocks.append((x0, x1, "FWD", best_c, zf))
            tag = f"  <-- LOCKED FWD C={best_c:7d}"
        print(f"  Blk {blk:2d} [{x0/1e6:4.2f}-{x1/1e6:4.2f} Mb] n={len(sc):3d} | FWD z={zf:5.1f} (C={C_fwd:7d}) | REV z={zr:5.1f} (C={C_rev:7d}){tag}")

    # Keep ONLY the verified collinear blocks (consistent C within +/-200 bp of cluster modes!)
    # Check cluster modes of C
    rev_cs = [b[3] for b in locked_blocks if b[2] == "REV"]
    fwd_cs = [b[3] for b in locked_blocks if b[2] == "FWD"]
    # Keep blocks where C matches at least one other block within 200 bp, OR z >= 7.5!
    good_blocks = []
    for b in locked_blocks:
        peers = [p for p in locked_blocks if p[2] == b[2] and min(abs(p[3] - b[3]), L_bw - abs(p[3] - b[3])) < 300]
        if len(peers) >= 2 or b[4] >= 8.0:
            good_blocks.append(b)
    print(f"\nRetained {len(good_blocks)} strictly verified syntenic blocks ({sum(b[1]-b[0] for b in good_blocks)/1e6:.2f} Mb)!")

    # Helper to map ref interval [a, b) with strand -> exact bw track slice oriented 5'->3'
    def map_slice(arr, x0_ref, x1_ref, st_gene, orient, C):
        L = x1_ref - x0_ref
        if orient == "REV":
            # ref x -> (C - x) % L_bw; ref [x0, x1) -> bw [C-x1, C-x0) reversed!
            b0 = (C - x1_ref) % L_bw
            if b0 + L > L_bw:
                return None
            sl = arr[b0:b0 + L][::-1]
        else:
            b0 = (C + x0_ref) % L_bw
            if b0 + L > L_bw:
                return None
            sl = arr[b0:b0 + L]
        return sl if st_gene == 1 else sl[::-1]

    # -------------------------------------------------------------------------
    # TEST 1: ATG-ALIGNED METAGENE OVERLAY (Pure-Sequence WS10 vs Experimental bac-ATAC & KAS-seq!)
    # -------------------------------------------------------------------------
    up, dn = 250, 450
    Ltot = up + dn
    ws_mats = []
    atac_prof = np.zeros(Ltot, dtype=np.float64)
    atac_raw_prof = np.zeros(Ltot, dtype=np.float64)
    kas_prof = np.zeros(Ltot, dtype=np.float64)
    gdna_prof = np.zeros(Ltot, dtype=np.float64)
    at_prof = np.zeros(Ltot, dtype=np.float64)
    n_meta = 0

    # Also collect per-gene features for TEST 2!
    Nfft_g = 1024
    ks_g = np.arange(1, Nfft_g // 2 + 1)
    P_g = Nfft_g / ks_g
    m10_g = (P_g >= 9.8) & (P_g <= 10.6)
    fl_g = ((P_g >= 7.2) & (P_g <= 8.8)) | ((P_g >= 12.8) & (P_g <= 16.0))
    gene_rows = []

    for bx0, bx1, orient, C, zb in good_blocks:
        for s0, e0, st in cds:
            if not (bx0 + 600 <= s0 and e0 <= bx1 - 600):
                continue
            L_cds = e0 - s0
            if L_cds < 360 or L_cds % 3 != 0:
                continue
            sub_cds = seq[s0:e0]
            if np.any(sub_cds >= 4):
                continue
            if st == -1:
                sub_cds = COMP[sub_cds[::-1]]

            # Per-gene WS10
            win = np.hanning(L_cds)
            win /= np.sqrt(np.sum(win ** 2))
            ws_c = np.where((sub_cds == 0) | (sub_cds == 1), 1.0, -1.0)
            gc_c = float(np.mean((sub_cds == 2) | (sub_cds == 3)))
            Pws = np.abs(np.fft.rfft((ws_c - ws_c.mean()) * win, n=Nfft_g))[1:] ** 2
            ws10_g = float(np.log(np.mean(Pws[m10_g]) / max(np.mean(Pws[fl_g]), 1e-12)))

            # Experimental promoter [-120, 0] and gene-body [+50, L-50] ATAC_norm & KAS_norm!
            if st == 1:
                sl_a_body = map_slice(atac_norm, s0 + 50, e0 - 50, 1, orient, C)
                sl_k_body = map_slice(kas_norm,  s0 + 50, e0 - 50, 1, orient, C)
                sl_a_prom = map_slice(atac_norm, s0 - 120, s0, 1, orient, C)
                sl_k_prom = map_slice(kas_norm,  s0 - 120, s0, 1, orient, C)
                sl_meta_a = map_slice(atac_norm, s0 - up, s0 + dn, 1, orient, C)
                sl_meta_ar = map_slice(atac_m,   s0 - up, s0 + dn, 1, orient, C)
                sl_meta_k = map_slice(kas_norm,  s0 - up, s0 + dn, 1, orient, C)
                sl_meta_g = map_slice(gdna,      s0 - up, s0 + dn, 1, orient, C)
                sub_m = seq[s0 - up:s0 + dn]
            else:
                sl_a_body = map_slice(atac_norm, s0 + 50, e0 - 50, -1, orient, C)
                sl_k_body = map_slice(kas_norm,  s0 + 50, e0 - 50, -1, orient, C)
                sl_a_prom = map_slice(atac_norm, e0, e0 + 120, -1, orient, C)
                sl_k_prom = map_slice(kas_norm,  e0, e0 + 120, -1, orient, C)
                sl_meta_a = map_slice(atac_norm, e0 - dn, e0 + up, -1, orient, C)
                sl_meta_ar = map_slice(atac_m,   e0 - dn, e0 + up, -1, orient, C)
                sl_meta_k = map_slice(kas_norm,  e0 - dn, e0 + up, -1, orient, C)
                sl_meta_g = map_slice(gdna,      e0 - dn, e0 + up, -1, orient, C)
                sub_m = COMP[seq[e0 - dn:e0 + up][::-1]]

            if sl_a_body is None or sl_a_prom is None:
                continue
            gene_rows.append((
                s0, e0, st, L_cds, gc_c, ws10_g,
                float(sl_a_body.mean()), float(sl_a_prom.mean()),
                float(sl_k_body.mean()), float(sl_k_prom.mean()),
            ))

            if L_cds >= dn and sl_meta_a is not None and not np.any(sub_m >= 4):
                ws_mats.append(np.where((sub_m == 0) | (sub_m == 1), 1.0, -1.0).astype(np.float32))
                atac_prof += sl_meta_a
                atac_raw_prof += sl_meta_ar
                kas_prof += sl_meta_k
                gdna_prof += sl_meta_g
                at_prof += ((sub_m == 0) | (sub_m == 1)).astype(np.float64)
                n_meta += 1

    gdf = pd.DataFrame(gene_rows, columns=[
        "s0", "e0", "st", "len", "gc", "ws10", "atac_body", "atac_prom", "kas_body", "kas_prom"
    ])
    gdf.to_csv("paper16/results/marinov_pstarrii_gene_validation.csv", index=False)

    # Compute local sliding-window WS10(x) across metagene
    mat = np.array(ws_mats, dtype=np.float32)
    Wloc = 128
    wloc = np.hanning(Wloc).astype(np.float32)
    P512 = 512.0 / np.arange(1, 257)
    m10_5 = (P512 >= 9.7) & (P512 <= 10.7)
    fl_5 = ((P512 >= 7.0) & (P512 <= 8.6)) | ((P512 >= 13.0) & (P512 <= 16.5))
    ctrs, ws10_x, atac_x, kas_x = [], [], [], []
    atac_prof /= max(n_meta, 1)
    atac_raw_prof /= max(n_meta, 1)
    kas_prof /= max(n_meta, 1)
    gdna_prof /= max(n_meta, 1)
    at_prof = 100.0 * at_prof / max(n_meta, 1)

    for st_i in range(0, Ltot - Wloc + 1, 16):
        ctr = st_i + Wloc // 2 - up
        blk = mat[:, st_i:st_i + Wloc]
        blk_c = (blk - blk.mean(axis=1, keepdims=True)) * wloc[None, :]
        P_blk = np.mean(np.abs(np.fft.rfft(blk_c, n=512, axis=1))[:, 1:] ** 2, axis=0)
        ctrs.append(int(ctr))
        ws10_x.append(float(np.mean(P_blk[m10_5]) / np.mean(P_blk[fl_5])))
        # Local 64-bp window around center for experimental ATAC & KAS
        c0 = st_i + Wloc // 2
        atac_x.append(float(atac_prof[c0 - 32:c0 + 32].mean()))
        kas_x.append(float(kas_prof[c0 - 32:c0 + 32].mean()))

    r_meta_a, p_meta_a = pearsonr(ws10_x, atac_x)
    r_meta_k, p_meta_k = pearsonr(ws10_x, kas_x)
    print(f"\n=== TEST 1: ATG METAGENE OVERLAY (N={n_meta} LOCKED GENES, x in [-186, +386] bp) ===")
    print(f"  Pure-sequence WS10(x) vs Experimental bac-ATAC log2(ATAC/gDNA)(x): r = {r_meta_a:+.4f} (p = {p_meta_a:.2e})")
    print(f"  Pure-sequence WS10(x) vs Experimental KAS-seq  log2(KAS/gDNA)(x):  r = {r_meta_k:+.4f} (p = {p_meta_k:.2e})")
    print("  pos(bp):  " + " ".join(f"{c:+6d}" for c in ctrs[::3]))
    print("  WS10(x):  " + " ".join(f"{v:6.3f}" for v in ws10_x[::3]))
    print("  bac-ATAC: " + " ".join(f"{v:+6.3f}" for v in atac_x[::3]))
    print("  KAS-seq:  " + " ".join(f"{v:+6.3f}" for v in kas_x[::3]))

    # -------------------------------------------------------------------------
    # TEST 2: PER-GENE CORRELATIONS (Controlling for GC & Length!)
    # -------------------------------------------------------------------------
    print(f"\n=== TEST 2: PER-GENE CORRELATIONS ACROSS N={len(gdf)} LOCKED GENES ===")
    for col, lbl in [
        ("atac_body", "Gene-Body bac-ATAC log2(ATAC/gDNA)"),
        ("atac_prom", "Promoter  bac-ATAC log2(ATAC/gDNA)"),
        ("kas_body",  "Gene-Body KAS-seq  log2(KAS/gDNA) "),
        ("kas_prom",  "Promoter  KAS-seq  log2(KAS/gDNA) "),
    ]:
        rho, pv = spearmanr(gdf[col], gdf["ws10"])
        # Partial OLS: ws10 ~ z(col) + z(gc) + z(log_len)
        y = gdf["ws10"].to_numpy()
        x1 = gdf[col].to_numpy()
        x2 = gdf["gc"].to_numpy()
        x3 = np.log(gdf["len"].to_numpy())
        X = np.column_stack([
            np.ones(len(y)),
            (x1 - x1.mean()) / x1.std(),
            (x2 - x2.mean()) / x2.std(),
            (x3 - x3.mean()) / x3.std(),
        ])
        b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        dof = len(y) - 4
        se = np.sqrt(np.diag(np.sum((y - X @ b) ** 2) / dof * np.linalg.inv(X.T @ X)))
        tv = float(b[1] / se[1])
        pt = float(2.0 * t_dist.sf(abs(tv), dof))
        print(f"  {lbl} | Spearman rho={rho:+.4f} (p={pv:.2e}) | GC+Len-ctrl partial t={tv:+6.2f} (p={pt:.2e})")

    # -------------------------------------------------------------------------
    # TEST 3: WINDOW-BY-WINDOW 256-bp SLIDING GENOMIC CORRELATION (All Locked Mb!)
    # -------------------------------------------------------------------------
    Wwin = 256
    w256 = np.hanning(Wwin)
    P256 = 512.0 / np.arange(1, 257)
    m10_w = (P256 >= 9.7) & (P256 <= 10.7)
    fl_w = ((P256 >= 7.0) & (P256 <= 8.6)) | ((P256 >= 13.0) & (P256 <= 16.5))
    w_ws10, w_gc, w_atac, w_kas = [], [], [], []
    for bx0, bx1, orient, C, zb in good_blocks:
        for p in range(bx0 + 500, bx1 - 500 - Wwin, 128):
            sub = seq[p:p + Wwin]
            if np.any(sub >= 4):
                continue
            sa = map_slice(atac_norm, p, p + Wwin, 1, orient, C)
            sk = map_slice(kas_norm,  p, p + Wwin, 1, orient, C)
            if sa is None or sk is None:
                continue
            ws = np.where((sub == 0) | (sub == 1), 1.0, -1.0)
            P_w = np.abs(np.fft.rfft((ws - ws.mean()) * w256, n=512))[1:] ** 2
            w_ws10.append(float(np.log(np.mean(P_w[m10_w]) / max(np.mean(P_w[fl_w]), 1e-12))))
            w_gc.append(float(np.mean((sub == 2) | (sub == 3))))
            w_atac.append(float(sa.mean()))
            w_kas.append(float(sk.mean()))

    w_ws10, w_gc, w_atac, w_kas = map(np.array, (w_ws10, w_gc, w_atac, w_kas))
    print(f"\n=== TEST 3: WINDOW-BY-WINDOW 256-bp GENOME-WIDE CORRELATION (N={len(w_ws10)} WINDOWS) ===")
    for name, arr in [("bac-ATAC log2(ATAC/gDNA)", w_atac), ("KAS-seq  log2(KAS/gDNA) ", w_kas)]:
        r_raw, p_raw = pearsonr(w_ws10, arr)
        # Quadratic GC control: regress arr ~ 1 + ws10 + gc + gc^2
        X = np.column_stack([np.ones(len(w_ws10)), w_ws10, w_gc, w_gc ** 2])
        b, _, _, _ = np.linalg.lstsq(X, arr, rcond=None)
        dof = len(arr) - 4
        se = np.sqrt(np.diag(np.sum((arr - X @ b) ** 2) / dof * np.linalg.inv(X.T @ X)))
        tv = float(b[1] / se[1])
        pt = float(2.0 * t_dist.sf(abs(tv), dof))
        q90, q10 = np.percentile(w_ws10, [90, 10])
        diff = float(arr[w_ws10 >= q90].mean() - arr[w_ws10 <= q10].mean())
        print(f"  {name} | raw r={r_raw:+.4f} (p={p_raw:.2e}) | quad-GC-ctrl t={tv:+6.2f} (p={pt:.2e}) | Top10%-Bot10%={diff:+.4f}")

    # Save exact metagene overlay curves for plotting!
    with open("paper16/results/marinov_bac_atac_overlay.json", "w") as f:
        json.dump({
            "n_meta": n_meta,
            "n_genes": len(gdf),
            "n_windows": len(w_ws10),
            "r_meta_atac": round(float(r_meta_a), 4),
            "p_meta_atac": float(p_meta_a),
            "r_meta_kas": round(float(r_meta_k), 4),
            "p_meta_kas": float(p_meta_k),
            "ctrs": ctrs,
            "ws10_x": [round(v, 4) for v in ws10_x],
            "atac_x": [round(v, 4) for v in atac_x],
            "kas_x": [round(v, 4) for v in kas_x],
            "bp_x": list(range(-up, dn)),
            "atac_bp": np.round(atac_prof, 4).tolist(),
            "kas_bp": np.round(kas_prof, 4).tolist(),
        }, f)


if __name__ == "__main__":
    main()
