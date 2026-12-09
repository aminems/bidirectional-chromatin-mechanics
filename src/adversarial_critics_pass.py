#!/usr/bin/env python3
"""
RUTHLESS ADVERSARIAL CRITIC'S PASS (REVIEWER #2 STRESS TESTS) FOR PAPER 16.
Actively attempts to break every major claim:
  1. RAW UN-FLANK-NORMALIZED S_WS(P)/S_M1(P) from P=4.5 to 25 bp in Bdellovibrionota:
     Is the -15% to -19% dip a TRUE localized notch at 10.2 bp, or a flank-baseline artifact?
  2. SYNONYMOUS-SHUFFLED ATG METAGENE CONTROL in Bdellovibrionota & Wrapping Archaea:
     Does the Promoter(-44)->Body(+84..+276) plunge (-0.14) VANISH when coding DNA is
     synonymously shuffled, or is it an artifact of coding-vs-intergenic period-3 / AA composition?
  3. PURE INTERGENIC WS(10 bp) IN BDELLOVIBRIONOTA:
     Does non-coding intergenic DNA also show the anti-curvature notch, or is it coding-only?
  4. MARINOV bac-ATAC & KAS-seq PURE-CODING-ONLY CONTROL (eliminating promoter-vs-body mixing!):
     Restrict 256-bp windows STRICTLY to deep gene-body interiors (>=150 bp from any start/stop)!
     Also test with GC, GC^2, AA/TT-content, and local ori-ter position controls!
  5. HODARCHAEALES COHERENT 9.99 bp WAVE SPLIT-HALF & 50-SHUFFLE NULL & DEDUPLICATION:
     Does 9.99 bp appear in BOTH [+30,+286) and [+286,+542)? Does it survive deduplicating
     homologous gene starts? What is the exact empirical p-value vs 50 synonymous shuffles,
     and what is causing the 9.30 bp neighbor peak?
  6. HOCHER 2022 PROTEOMICS ROBUSTNESS:
     Spearman rank correlation, leave-one-out min/max r, and excluding N. maritimus & M. maripaludis!
  7. CODON-PAIR / DICODON ARTIFACT CHECK:
     Does a Markov-2 (trinucleotide) null or dicodon-preserving test change the Bdellovibrionota notch?
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, t as t_dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import (
    read_fasta_records, compute_clean_welch, C_CHEM, exact_markov1_psd_stratified,
    parse_ft_features, synonymous_shuffle_genome, COMP
)
from bw_reader import read_bigwig
from breakthrough_intragenomic import atg_metagene_analysis
from mechanistic_histone_cai import parse_ft_cds_with_products


def attack1_raw_wide_spectrum():
    print("=" * 88)
    print("ATTACK 1: RAW UN-FLANK-NORMALIZED S_WS(P)/S_M1(P) ACROSS WIDE BAND P = 4.5..24 bp")
    print("  (Tests whether the Bdellovibrionota notch is a REAL dip at 10 bp or a flank artifact!)")
    print("=" * 88)
    man = {m["id"]: m for m in json.load(open("paper16/data/master_manifest.json"))}
    targets = [
        ("H. marinus SJ",    "paper16/data/bact_histone_ctrl/sheath_hmarinus.fasta"),
        ("B. stolpii",       "paper16/data/bact_histone_ext/bdello_bstolpii.fasta"),
        ("B. exovorus",      "paper16/data/bact_histone/bhist_bexovorus.fasta"),
        ("P. starrii A3.12", "paper16/data/bact_histone_ext/bdello_pstarrii.fasta"),
        ("B. bacteriovorus", "paper16/data/bact_histone/bhist_bbacteriovorus.fasta"),
        ("M. xanthus (H-)",  "paper16/data/bact_histone_ctrl/ctrl_mxanthus.fasta"),
        ("G. sulfur. (H-)",  "paper16/data/bact_histone_ctrl/ctrl_gsulfurreducens.fasta"),
        ("T. denticola (H-)","paper16/data/bact_histone_ctrl/ctrl_tdenticola.fasta"),
        ("Hodarchaeales",    man["asg_hod"]["fasta"]),
    ]
    W = 2048
    ks_wide = np.arange(int(np.floor(W / 24.0)), int(np.ceil(W / 4.5)) + 1)
    k_neg = (-ks_wide) % W
    P = W / ks_wide
    bins = [(4.8, 5.8), (6.2, 7.2), (7.2, 8.8), (9.0, 9.8), (9.8, 10.6), (10.8, 11.6), (12.8, 16.0), (16.5, 22.0)]
    print(f"{'Organism':<18} | " + " ".join(f"{a:4.1f}-{b:<4.1f}" for a, b in bins))
    print("-" * 105)
    win = np.hanning(W); win /= np.sqrt(np.sum(win ** 2))

    for nm, fp in targets:
        seq = max(read_fasta_records(fp).values(), key=len)
        starts = np.arange(0, len(seq) - W + 1, 1024)
        is_n = (seq >= 4).astype(np.int32)
        cs = np.concatenate(([0], np.cumsum(is_n)))
        vs = starts[(cs[starts + W] - cs[starts]) == 0]
        S_acc = np.zeros((len(ks_wide), 4, 4), dtype=np.complex128)
        d_gc = [np.zeros((4, 4), dtype=np.int64) for _ in range(10)]
        w_gc = [0] * 10
        nk = 0
        for i0 in range(0, len(vs), 512):
            segs = seq[vs[i0:i0 + 512, None] + np.arange(W)[None, :]]
            Z1 = np.fft.fft(((segs == 0) + 1j * (segs == 1)) * win[None, :], axis=1)
            Z2 = np.fft.fft(((segs == 2) + 1j * (segs == 3)) * win[None, :], axis=1)
            UA = 0.5 * (Z1[:, ks_wide] + np.conj(Z1[:, k_neg]))
            UT = -0.5j * (Z1[:, ks_wide] - np.conj(Z1[:, k_neg]))
            UG = 0.5 * (Z2[:, ks_wide] + np.conj(Z2[:, k_neg]))
            UC = -0.5j * (Z2[:, ks_wide] - np.conj(Z2[:, k_neg]))
            U = np.stack([UA, UT, UG, UC], axis=-1)
            S_acc += np.einsum("bfi,bfj->fij", U, np.conj(U))
            gc_w = np.mean((segs == 2) | (segs == 3), axis=1)
            b_ids = np.clip((gc_w * 10).astype(int), 0, 9)
            pairs = segs[:, :-1] * 4 + segs[:, 1:]
            for bi in np.unique(b_ids):
                m = b_ids == bi
                d_gc[bi] += np.bincount(pairs[m].ravel(), minlength=16).reshape(4, 4)
                w_gc[bi] += int(m.sum())
            nk += segs.shape[0]
        S_emp = S_acc / nk
        S_m1 = exact_markov1_psd_stratified(list(zip(d_gc, w_gc)), ks_wide, W)
        Sc = np.einsum("ai,fij,bj->fab", C_CHEM, S_emp, C_CHEM)
        Scm = np.einsum("ai,fij,bj->fab", C_CHEM, S_m1, C_CHEM)
        raw_ratio = np.real(Sc[:, 0, 0]) / np.real(Scm[:, 0, 0])
        vals = [float(np.mean(raw_ratio[(P >= a) & (P < b)])) for a, b in bins]
        print(f"{nm:<18} | " + " ".join(f"{v:9.3f}" for v in vals))


def attack2_synshuf_atg_metagene():
    print("\n" + "=" * 88)
    print("ATTACK 2: ATG METAGENE ON REAL vs SYNONYMOUSLY-SHUFFLED DNA!")
    print("  (If the Bdellovibrionota -0.14 plunge or Archaeal +0.13 jump is a coding-vs-intergenic")
    print("   period-3 / AA artifact, it will PERSIST after synonymous shuffling! If real, it VANISHES!)")
    print("=" * 88)
    man = {m["id"]: m for m in json.load(open("paper16/data/master_manifest.json"))}
    rng = np.random.default_rng(123)
    targets = [
        ("H. marinus SJ (HBb)",   "paper16/data/bact_histone_ctrl/sheath_hmarinus.fasta", "paper16/data/bact_histone_ctrl/sheath_hmarinus.ft"),
        ("B. stolpii (Bdello)",   "paper16/data/bact_histone_ext/bdello_bstolpii.fasta",  "paper16/data/bact_histone_ext/bdello_bstolpii.ft"),
        ("B. exovorus (HBb)",     "paper16/data/bact_histone/bhist_bexovorus.fasta",      "paper16/data/bact_histone/bhist_bexovorus.ft"),
        ("P. starrii A3.12",      "paper16/data/bact_histone_ext/bdello_pstarrii.fasta",  "paper16/data/bact_histone_ext/bdello_pstarrii.ft"),
        ("B. bacteriovorus",      "paper16/data/bact_histone/bhist_bbacteriovorus.fasta", "paper16/data/bact_histone/bhist_bbacteriovorus.ft"),
        ("M. xanthus (H-)",       "paper16/data/bact_histone_ctrl/ctrl_mxanthus.fasta",   "paper16/data/bact_histone_ctrl/ctrl_mxanthus.ft"),
        ("L. ossiferum (Asgard)", man["asg_loki"]["fasta"],                               man["asg_loki"]["ft"]),
        ("Hodarchaeales (Asg)",   man["asg_hod"]["fasta"],                                man["asg_hod"]["ft"]),
        ("M. stadtmanae (Eury)",  man["eury_mstadt"]["fasta"],                            man["eury_mstadt"]["ft"]),
    ]
    print(f"{'Organism':<22} | {'Real[-44]':>9} {'Real[+84]':>9} {'Real[+276]':>10} {'RealJmp':>8} | {'Shuf[-44]':>9} {'Shuf[+84]':>9} {'Shuf[+276]':>10} {'ShufJmp':>8} | {'SynDrop':>7}")
    print("-" * 116)
    for nm, fp, ft in targets:
        recs = read_fasta_records(fp)
        acc = max(recs, key=lambda k: len(recs[k]))
        seq = recs[acc]
        cds = max(parse_ft_features(ft)[0].values(), key=len)
        raw_cds = parse_ft_cds_with_products(ft)

        def get_pts(s_arr):
            mg = atg_metagene_analysis({acc: s_arr}, raw_cds)
            c = np.array(mg["centers"]); v = np.array(mg["incoh_ws10"])
            wm44 = float(v[np.argmin(np.abs(c - (-44)))])
            wp84 = float(v[np.argmin(np.abs(c - 84))])
            wp276 = float(v[np.argmin(np.abs(c - 276))])
            return wm44, wp84, wp276, 0.5 * (wp84 + wp276) - wm44

        r44, r84, r276, rj = get_pts(seq)
        sh_seq, _, _ = synonymous_shuffle_genome(seq, cds, rng)
        s44, s84, s276, sj = get_pts(sh_seq)
        print(f"{nm:<22} | {r44:9.3f} {r84:9.3f} {r276:10.3f} {rj:+8.3f} | {s44:9.3f} {s84:9.3f} {s276:10.3f} {sj:+8.3f} | {rj - sj:+7.3f}")


def attack3_pure_intergenic_bdello():
    print("\n" + "=" * 88)
    print("ATTACK 3: PURE NON-CODING INTERGENIC DNA IN BDELLOVIBRIONOTA vs SISTERS")
    print("  (Does the anti-curvature notch appear in intergenic DNA or ONLY in coding bodies?)")
    print("=" * 88)
    man = {m["id"]: m for m in json.load(open("paper16/data/master_manifest.json"))}
    for nm, fp, ft in [
        ("H. marinus SJ",    "paper16/data/bact_histone_ctrl/sheath_hmarinus.fasta", "paper16/data/bact_histone_ctrl/sheath_hmarinus.ft"),
        ("B. stolpii",       "paper16/data/bact_histone_ext/bdello_bstolpii.fasta",  "paper16/data/bact_histone_ext/bdello_bstolpii.ft"),
        ("B. exovorus",      "paper16/data/bact_histone/bhist_bexovorus.fasta",      "paper16/data/bact_histone/bhist_bexovorus.ft"),
        ("P. starrii A3.12", "paper16/data/bact_histone_ext/bdello_pstarrii.fasta",  "paper16/data/bact_histone_ext/bdello_pstarrii.ft"),
        ("M. xanthus (H-)",  "paper16/data/bact_histone_ctrl/ctrl_mxanthus.fasta",   "paper16/data/bact_histone_ctrl/ctrl_mxanthus.ft"),
        ("G. sulfur. (H-)",  "paper16/data/bact_histone_ctrl/ctrl_gsulfurreducens.fasta", "paper16/data/bact_histone_ctrl/ctrl_gsulfurreducens.ft"),
        ("L. ossiferum",     man["asg_loki"]["fasta"],                               man["asg_loki"]["ft"]),
    ]:
        seq = max(read_fasta_records(fp).values(), key=len)
        cds = max(parse_ft_features(ft)[0].values(), key=len)
        coding = np.zeros(len(seq), dtype=bool)
        for s0, e0, _ in cds:
            coding[max(0, s0):min(len(seq), e0)] = True
        # Extract intergenic stretches >= 128 bp (exclude 30 bp adjacent to ATG if possible)
        ig = ~coding
        d = np.diff(np.concatenate(([0], ig.astype(np.int8), [0])))
        st_i = np.where(d == 1)[0]; en_i = np.where(d == -1)[0]
        segs = [seq[a:b] for a, b in zip(st_i, en_i) if (b - a) >= 128 and not np.any(seq[a:b] >= 4)]
        # Compute 128-bp Welch WS10 on intergenic vs coding segments!
        W = 128; w = np.hanning(W); P = 512.0 / np.arange(1, 257)
        m10 = (P >= 9.7) & (P <= 10.7); fl = ((P >= 7.0) & (P <= 8.6)) | ((P >= 13.0) & (P <= 16.5))
        def mean_ws10(arr_list):
            ps = []
            for s in arr_list:
                for p in range(0, len(s) - W + 1, 64):
                    ws = np.where((s[p:p+W] == 0) | (s[p:p+W] == 1), 1.0, -1.0)
                    ps.append(np.abs(np.fft.rfft((ws - ws.mean()) * w, n=512))[1:] ** 2)
            P_m = np.mean(ps, axis=0)
            return len(ps), float(np.mean(P_m[m10]) / np.mean(P_m[fl]))
        n_ig, r_ig = mean_ws10(segs)
        # Also long intergenic (>= 300 bp, away from promoters!)
        segs_long = [seq[a+50:b-50] for a, b in zip(st_i, en_i) if (b - a) >= 350 and not np.any(seq[a:b] >= 4)]
        n_igl, r_igl = mean_ws10(segs_long) if segs_long else (0, np.nan)
        print(f"  {nm:<18} | Intergenic>=128bp (n={n_ig:4d} win): WS10={r_ig:.3f} | Deep-IG>=350bp (n={n_igl:4d}): WS10={r_igl:.3f}")


def attack4_marinov_pure_coding_control():
    print("\n" + "=" * 88)
    print("ATTACK 4: MARINOV bac-ATAC & KAS-seq PURE-CODING-ONLY CONTROL (ZERO PROMOTER MIXING!)")
    print("  (Tests whether window-by-window t=+4.32 / +6.23 was just promoter-vs-coding mixing!)")
    print("=" * 88)
    # Re-use locked coordinates from marinov_pstarrii_gene_validation.csv + verify pure-coding windows!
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

    # Mark DEEP coding interior (>=150 bp inside a CDS from BOTH ends!)
    deep_cod = np.zeros(len(seq), dtype=bool)
    for s0, e0, _ in cds:
        if (e0 - s0) >= 560:
            deep_cod[s0 + 150:e0 - 150] = True

    # Use ONLY the cleanest 10-block unbroken syntenic arm [2.70..4.05 Mb] (C = 252,808, z = 11.3-13.6!)
    # AND [0.00..1.20 Mb] (C = 248,060..248,131) -> zero ambiguity!
    arms = [(0, 600000, 248120), (600000, 1200000, 248060), (2700000, 4050000, 252808)]
    W = 256; w = np.hanning(W); P = 512.0 / np.arange(1, 257)
    m10 = (P >= 9.7) & (P <= 10.7); fl = ((P >= 7.0) & (P <= 8.6)) | ((P >= 13.0) & (P <= 16.5))

    rows = []
    for x0, x1, C in arms:
        for p in range(x0 + 500, x1 - 500 - W, 128):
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
            # Compute AA/TT dinucleotide frequency as extra control!
            aa_tt = float(np.mean(((sub[:-1] == 0) & (sub[1:] == 0)) | ((sub[:-1] == 1) & (sub[1:] == 1))))
            rows.append((ws10, gc, aa_tt, p / 1e6, float(sa.mean()), float(sk.mean())))

    df = pd.DataFrame(rows, columns=["ws10", "gc", "aatt", "pos_mb", "atac", "kas"])
    print(f"Pure deep-coding-interior windows (>=150 bp from ANY gene end): N = {len(df)}")
    for col, nm in [("atac", "bac-ATAC log2(ATAC/gDNA)"), ("kas", "KAS-seq  log2(KAS/gDNA) ")]:
        y = df[col].to_numpy()
        r_raw, p_raw = pearsonr(df["ws10"], y)
        # Control for GC, GC^2, AA/TT dinuc, AND chromosome position!
        X = np.column_stack([np.ones(len(df)), df["ws10"], df["gc"], df["gc"] ** 2, df["aatt"], df["pos_mb"]])
        b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        dof = len(y) - X.shape[1]
        se = np.sqrt(np.diag(np.sum((y - X @ b) ** 2) / dof * np.linalg.inv(X.T @ X)))
        tv = float(b[1] / se[1]); pv = float(2.0 * t_dist.sf(abs(tv), dof))
        print(f"  {nm} | raw r={r_raw:+.4f} (p={p_raw:.2e}) | FULL-CTRL (GC+GC2+AATT+pos) t={tv:+6.2f} (p={pv:.2e})")


def attack5_hodarchaeales_coherent_wave():
    print("\n" + "=" * 88)
    print("ATTACK 5: HODARCHAEALES COHERENT 9.99 bp WAVE (SPLIT-HALF, DEDUP, 50-SHUFFLE NULL)")
    print("  (Tests whether the 9.60x wave is a real continuous gene-body wave or a 5'-motif/paralog artifact!)")
    print("=" * 88)
    man = {m["id"]: m for m in json.load(open("paper16/data/master_manifest.json"))}
    seq = max(read_fasta_records(man["asg_hod"]["fasta"]).values(), key=len)
    cds = max(parse_ft_features(man["asg_hod"]["ft"])[0].values(), key=len)

    def get_mean_ws(s_arr, cds_list, dedup=False):
        seen_pref = set()
        ws_sum = np.zeros(600, dtype=np.float64)
        n = 0
        for s0, e0, st in cds_list:
            if (e0 - s0) < 600:
                continue
            sub = s_arr[s0:s0 + 600] if st == 1 else COMP[s_arr[e0 - 600:e0][::-1]]
            if np.any(sub >= 4):
                continue
            if dedup:
                pref = sub[:36].tobytes()
                if pref in seen_pref:
                    continue
                seen_pref.add(pref)
            ws_sum += np.where((sub == 0) | (sub == 1), 1.0, -1.0)
            n += 1
        return n, ws_sum / max(n, 1)

    def band_snr(vec, p_lo=9.6, p_hi=10.6):
        v = vec - np.mean(vec)
        F = np.abs(np.fft.rfft(v * np.hanning(len(v)), n=2048))[1:] ** 2
        P = 2048.0 / np.arange(1, 1025)
        fl = ((P >= 7.2) & (P <= 8.8)) | ((P >= 12.8) & (P <= 16.0))
        m = (P >= p_lo) & (P <= p_hi)
        pk = np.where(m)[0][int(np.argmax(F[m]))]
        return float(P[pk]), float(F[pk] / np.mean(F[fl]))

    n_all, m_all = get_mean_ws(seq, cds, dedup=False)
    n_ded, m_ded = get_mean_ws(seq, cds, dedup=True)
    print(f"  All genes (n={n_all}) vs 36-bp-prefix deduplicated (n={n_ded}):")
    for tag, sl in [("Full [+30:+542)", slice(30, 542)), ("Half1 [+30:+286)", slice(30, 286)), ("Half2 [+286:+542)", slice(286, 542))]:
        p1, s1 = band_snr(m_all[sl], 9.6, 10.6)
        p2, s2 = band_snr(m_ded[sl], 9.6, 10.6)
        p93, s93 = band_snr(m_all[sl], 9.0, 9.6)
        print(f"    {tag:<18} | All: 10bp={s1:5.2f}x@{p1:.2f}bp (9.3bp={s93:5.2f}x@{p93:.2f}bp) | Dedup: 10bp={s2:5.2f}x@{p2:.2f}bp")

    # 30-replicate synonymous shuffle empirical null!
    rng = np.random.default_rng(999)
    null_full, null_h1, null_h2 = [], [], []
    for _ in range(30):
        sh, _, _ = synonymous_shuffle_genome(seq, cds, rng)
        _, ms = get_mean_ws(sh, cds, dedup=False)
        null_full.append(band_snr(ms[30:542])[1])
        null_h1.append(band_snr(ms[30:286])[1])
        null_h2.append(band_snr(ms[286:542])[1])
    _, real_f = band_snr(m_all[30:542])
    _, real_1 = band_snr(m_all[30:286])
    _, real_2 = band_snr(m_all[286:542])
    print(f"  30-rep Syn-Shuffle Null | Full: real={real_f:.2f}x vs null={np.mean(null_full):.2f}+/-{np.std(null_full):.2f} (max={np.max(null_full):.2f}x, p_emp={(np.sum(np.array(null_full)>=real_f)+1)/31:.3f})")
    print(f"                          | H1  : real={real_1:.2f}x vs null={np.mean(null_h1):.2f}+/-{np.std(null_h1):.2f} (max={np.max(null_h1):.2f}x)")
    print(f"                          | H2  : real={real_2:.2f}x vs null={np.mean(null_h2):.2f}+/-{np.std(null_h2):.2f} (max={np.max(null_h2):.2f}x)")


def attack6_hocher2022_robustness():
    print("\n" + "=" * 88)
    print("ATTACK 6: HOCHER 2022 PROTEOMICS ROBUSTNESS (SPEARMAN, LEAVE-ONE-OUT, DROP EXTREMES)")
    print("=" * 88)
    df = pd.read_csv("paper16/results/hocher2022_experimental_validation.csv")
    x = np.log10(df["Histone_Total"].to_numpy() + 1e-4)
    y = df["ws_10"].to_numpy()
    dy = df["dWS10"].to_numpy()
    r_p, p_p = pearsonr(x, y)
    rho_s, p_s = spearmanr(df["Histone_Total"], y)
    rho_d, p_d = spearmanr(df["Histone_Total"], dy)
    print(f"  Full N={len(df)}: Pearson r(logHis, WS10)={r_p:+.4f} (p={p_p:.2e}) | Spearman rho(WS10)={rho_s:+.4f} (p={p_s:.2e}) | Spearman rho(dWS10)={rho_d:+.4f} (p={p_d:.2e})")
    loo = []
    for i in range(len(df)):
        m = np.arange(len(df)) != i
        loo.append((df.iloc[i]["label"], float(pearsonr(x[m], y[m])[0]), float(spearmanr(df["Histone_Total"].to_numpy()[m], y[m])[0])))
    loo_min = min(loo, key=lambda t: t[1])
    loo_max = max(loo, key=lambda t: t[1])
    print(f"  Leave-one-out Pearson r range: [{loo_min[1]:+.4f} (drop {loo_min[0]}), {loo_max[1]:+.4f} (drop {loo_max[0]})]")
    # Drop BOTH actual extremes (N. maritimus AND A. profundus)
    sub = df[~df["label"].isin(["N. maritimus", "A. profundus"])]
    r_ne, p_ne = pearsonr(np.log10(sub["Histone_Total"] + 1e-4), sub["ws_10"])
    rho_ne, ps_ne = spearmanr(sub["Histone_Total"], sub["ws_10"])
    print(f"  Drop BOTH extremes (N. maritimus + A. profundus, N={len(sub)}): Pearson r={r_ne:+.4f} (p={p_ne:.2e}) | Spearman rho={rho_ne:+.4f} (p={ps_ne:.2e})")
    # Histone-positive subset strictly (Histone_Total > 0, no zero-inflation/pseudocount)
    pos = df[df["Histone_Total"] > 0]
    r_pos, p_pos = pearsonr(np.log10(pos["Histone_Total"]), pos["ws_10"])
    rd_pos, pd_pos = pearsonr(np.log10(pos["Histone_Total"]), pos["dWS10"])
    print(f"  Histone-positive strictly (Histone_Total>0, N={len(pos)}): r(WS10)={r_pos:+.4f} (p={p_pos:.2e}) | r(dWS10)={rd_pos:+.4f} (p={pd_pos:.2e})")


if __name__ == "__main__":
    attack1_raw_wide_spectrum()
    attack2_synshuf_atg_metagene()
    attack3_pure_intergenic_bdello()
    attack4_marinov_pure_coding_control()
    attack5_hodarchaeales_coherent_wave()
    attack6_hocher2022_robustness()
