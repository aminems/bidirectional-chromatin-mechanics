#!/usr/bin/env python3
"""
Step 4 Investigations:
  A. Diagnose the Hodarchaeales 9.31 bp coherent twin peak (Fig 7a) vs the 9.99 bp rotational peak:
     - Position-resolved coherent spectrum across [+30..+542)
     - Codon-frame (pos1, pos2, pos3) coherent FFT decomposition of <WS(x)> and <RY(x)>
     - Dicodon-preserving vs monocodon synonymous shuffle on both 9.31 bp and 9.99 bp!
     - Signal-peptide / hydrophobic N-terminus stratification (hydrophobic vs hydrophilic N-termini)
  B. Solve the Plasmodium falciparum (-21.1% WS10 notch) mystery:
     - Parse p_falciparum_full.fasta + p_falciparum.gff (multi-exon CDS stitching!)
     - Wide un-flank-normalized raw spectrum (4.8..22 bp)
     - Monocodon AND dicodon-preserving synonymous shuffles (dWS10_mono, dWS10_dicod, pos1/pos2/pos3)
     - Low-complexity / poly-A/T/Asn masking control (excluding windows/genes with >=6-bp homopolymers)
     - ATG-aligned metagene profile (Promoter -> Body Jump) & per-gene WS10 vs CAI (GC+length controlled)
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as t_dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import (
    read_fasta_records, compute_clean_welch, analyze_helical_band,
    parse_ft_features, synonymous_shuffle_genome, exact_markov1_psd_stratified,
    C_CHEM, COMP, CODON_TABLE_11
)
from dicodon_kill_test import dicodon_preserving_shuffle_genome
from mechanistic_histone_cai import compute_cai_weights, gene_cai, I2B


def part_a_hodarchaeales_931_diagnosis():
    print("=" * 90)
    print("PART A: DIAGNOSING HODARCHAEALES 9.31 bp vs 9.99 bp COHERENT PEAKS (Fig 7a)")
    print("=" * 90)
    man = {m["id"]: m for m in json.load(open("paper16/data/master_manifest.json"))}
    seq = max(read_fasta_records(man["asg_hod"]["fasta"]).values(), key=len)
    cds = max(parse_ft_features(man["asg_hod"]["ft"])[0].values(), key=len)

    def extract_mat(s_arr, cds_list, min_len=600):
        ws_rows, ry_rows, hyd_n = [], [], []
        hydro_aa = set("AILMFWV")
        for s0, e0, st in cds_list:
            if (e0 - s0) < min_len or (e0 - s0) % 3 != 0:
                continue
            sub = s_arr[s0:s0 + min_len] if st == 1 else COMP[s_arr[e0 - min_len:e0][::-1]]
            if np.any(sub >= 4):
                continue
            ws_rows.append(np.where((sub == 0) | (sub == 1), 1.0, -1.0))
            ry_rows.append(np.where((sub == 0) | (sub == 2), 1.0, -1.0))
            # Check N-terminal hydrophobicity (codons 1..25 = 75 bp, classic TM/signal peptide)
            cods = ["".join(I2B[b] for b in sub[i:i + 3]) for i in range(3, 78, 3)]
            aas = [CODON_TABLE_11.get(c, "X") for c in cods]
            hyd_n.append(np.mean([a in hydro_aa for a in aas]))
        return np.array(ws_rows, dtype=np.float64), np.array(ry_rows, dtype=np.float64), np.array(hyd_n)

    def snr_at(vec, p_lo, p_hi):
        v = vec - np.mean(vec)
        F = np.abs(np.fft.rfft(v * np.hanning(len(v)), n=2048))[1:] ** 2
        P = 2048.0 / np.arange(1, 1025)
        fl = ((P >= 7.2) & (P <= 8.8)) | ((P >= 12.8) & (P <= 16.0))
        m = (P >= p_lo) & (P <= p_hi)
        pk = np.where(m)[0][int(np.argmax(F[m]))]
        return float(P[pk]), float(F[pk] / np.mean(F[fl]))

    ws_m, ry_m, hyd = extract_mat(seq, cds, 600)
    m_ws = ws_m.mean(axis=0)
    m_ry = ry_m.mean(axis=0)
    print(f"Hodarchaeales genes (L>=600): N={len(ws_m)}")

    # 1. WS vs RY at 9.3 bp vs 10.0 bp across Full, H1, H2, and sliding windows
    for tag, sl in [
        ("Full [+30:+542)", slice(30, 542)),
        ("Early [+30:+158)", slice(30, 158)),
        ("Half1 [+30:+286)", slice(30, 286)),
        ("Mid  [+158:+414)", slice(158, 414)),
        ("Half2 [+286:+542)", slice(286, 542)),
    ]:
        p93w, s93w = snr_at(m_ws[sl], 9.0, 9.6)
        p10w, s10w = snr_at(m_ws[sl], 9.6, 10.6)
        p93r, s93r = snr_at(m_ry[sl], 9.0, 9.6)
        p10r, s10r = snr_at(m_ry[sl], 9.6, 10.6)
        print(f"  {tag:<17} | WS: 9.3={s93w:5.2f}x@{p93w:.2f}  10bp={s10w:5.2f}x@{p10w:.2f} | "
              f"RY: 9.3={s93r:5.2f}x@{p93r:.2f}  10bp={s10r:5.2f}x@{p10r:.2f}")

    # 2. Codon-frame decomposition of the COHERENT mean <WS(x)> in [+30:+542)!
    # Because x=0 is ATG base 0, x%3 == 0 is pos1, x%3 == 1 is pos2, x%3 == 2 is pos3!
    # Wait: period P bp in 1-base-per-codon stream = P/3 codons!
    # For P in [9.0, 9.6] bp -> [3.00, 3.20] codons; for P in [9.6, 10.6] bp -> [3.20, 3.53] codons!
    print("\nCodon-frame coherent <WS> decomposition (Full [+30:+542), N_cod=170):")
    for pos_idx, pos_name in [(0, "Pos1"), (1, "Pos2"), (2, "Pos3 (wobble)")]:
        sub_v = m_ws[30 + pos_idx:542:3]
        v = sub_v - sub_v.mean()
        F = np.abs(np.fft.rfft(v * np.hanning(len(v)), n=1024))[1:] ** 2
        P_bp = 3.0 * 1024.0 / np.arange(1, 513)
        fl = ((P_bp >= 7.2) & (P_bp <= 8.6)) | ((P_bp >= 12.8) & (P_bp <= 16.0))
        m93 = (P_bp >= 9.0) & (P_bp <= 9.6)
        m10 = (P_bp >= 9.6) & (P_bp <= 10.6)
        pk93 = np.where(m93)[0][int(np.argmax(F[m93]))]
        pk10 = np.where(m10)[0][int(np.argmax(F[m10]))]
        print(f"  {pos_name:<15}: 9.3bp={F[pk93]/np.mean(F[fl]):5.2f}x @{P_bp[pk93]:.2f}bp | "
              f"10bp={F[pk10]/np.mean(F[fl]):5.2f}x @{P_bp[pk10]:.2f}bp")

    # 3. Real vs Monocodon-Shuffled vs Dicodon-Shuffled (10 reps each) for BOTH 9.31 bp and 9.99 bp!
    rng = np.random.default_rng(777)
    mono93, mono10, di93, di10 = [], [], [], []
    for _ in range(10):
        sh_m, _, _ = synonymous_shuffle_genome(seq, cds, rng)
        wm, _, _ = extract_mat(sh_m, cds, 600)
        mm = wm.mean(axis=0)[30:542]
        mono93.append(snr_at(mm, 9.0, 9.6)[1])
        mono10.append(snr_at(mm, 9.6, 10.6)[1])

        sh_d = dicodon_preserving_shuffle_genome(seq, cds, rng)
        wd, _, _ = extract_mat(sh_d, cds, 600)
        md = wd.mean(axis=0)[30:542]
        di93.append(snr_at(md, 9.0, 9.6)[1])
        di10.append(snr_at(md, 9.6, 10.6)[1])

    real93 = snr_at(m_ws[30:542], 9.0, 9.6)[1]
    real10 = snr_at(m_ws[30:542], 9.6, 10.6)[1]
    print(f"\n10-rep Shuffles on Full [+30:+542):")
    print(f"  9.31 bp: Real={real93:5.2f}x | MonoShuf={np.mean(mono93):.2f}+/-{np.std(mono93):.2f}x | DiCodShuf={np.mean(di93):.2f}+/-{np.std(di93):.2f}x")
    print(f"  9.99 bp: Real={real10:5.2f}x | MonoShuf={np.mean(mono10):.2f}+/-{np.std(mono10):.2f}x | DiCodShuf={np.mean(di10):.2f}+/-{np.std(di10):.2f}x")

    # 4. Split genes by N-terminal hydrophobicity (TM/SP candidates top 25% vs soluble bottom 75%)
    q75 = np.percentile(hyd, 75)
    for label, mask in [("Soluble N-term (bot 75%)", hyd < q75), ("Hydrophobic N-term (top 25%)", hyd >= q75)]:
        mv = ws_m[mask].mean(axis=0)[30:542]
        p93, s93 = snr_at(mv, 9.0, 9.6)
        p10, s10 = snr_at(mv, 9.6, 10.6)
        print(f"  {label:<30} (N={mask.sum():4d}): 9.3={s93:5.2f}x@{p93:.2f} | 10bp={s10:5.2f}x@{p10:.2f}")

    # 5. Also check the exact period-3 aliasing: in a 3-bp coding frame, 10.0 bp (f=0.100) has a beat/alias
    # or check whether the 9.31 bp peak is simply a finite-window / multi-modal envelope!
    # Check 3-bp smoothed (removing period-3 completely!)
    m_ws_smooth = np.convolve(m_ws, np.ones(3) / 3.0, mode="same")
    p93s, s93s = snr_at(m_ws_smooth[30:542], 9.0, 9.6)
    p10s, s10s = snr_at(m_ws_smooth[30:542], 9.6, 10.6)
    print(f"  3-bp boxcar smoothed <WS> (zero period-3): 9.3={s93s:5.2f}x@{p93s:.2f} | 10bp={s10s:5.2f}x@{p10s:.2f}")

    return {
        "real_931": real93, "real_999": real10,
        "mono_931": float(np.mean(mono93)), "mono_999": float(np.mean(mono10)),
        "dicod_931": float(np.mean(di93)), "dicod_999": float(np.mean(di10)),
    }


def parse_gff_cds_exons(gff_path):
    """
    Parse eukaryotic GFF3 CDS exons grouped by Parent mRNA/transcript.
    Returns dict: seqid -> list of (strand, [(s0, e0), ...]) sorted 5'->3' in genomic coords,
    plus flat single-exon CDS intervals for masking.
    """
    by_parent = {}
    products = {}
    with open(gff_path) as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip():
                continue
            p = ln.rstrip("\n").split("\t")
            if len(p) < 9 or p[2] != "CDS":
                continue
            seqid, s0, e0, st = p[0], int(p[3]) - 1, int(p[4]), (1 if p[6] == "+" else -1)
            attrs = dict(kv.split("=", 1) for kv in p[8].split(";") if "=" in kv)
            par = attrs.get("Parent", attrs.get("ID", f"{seqid}:{s0}:{e0}"))
            prod = attrs.get("product", "")
            by_parent.setdefault((seqid, par, st), []).append((s0, e0))
            if prod:
                products[(seqid, par, st)] = prod
    out = {}
    for (seqid, par, st), exs in by_parent.items():
        exs.sort()
        out.setdefault(seqid, []).append((st, exs, products.get((seqid, par, st), "")))
    return out


def part_b_pfalciparum_mystery():
    print("\n" + "=" * 90)
    print("PART B: SOLVING THE PLASMODIUM FALCIPARUM (-21.1% WS10 NOTCH) MYSTERY")
    print("=" * 90)
    recs = read_fasta_records("data/genomes/p_falciparum_full.fasta", max_bp=30_000_000)
    gff = parse_gff_cds_exons("data/genomes/p_falciparum.gff")
    # Match nuclear chromosomes (longest 14)
    chrs = sorted(recs.keys(), key=lambda k: len(recs[k]), reverse=True)[:14]
    print(f"Loaded {len(chrs)} P. falciparum nuclear chromosomes ({sum(len(recs[c]) for c in chrs)/1e6:.2f} Mb), GFF seqids matched: {sum(c in gff for c in chrs)}")

    # 1. Wide un-flank-normalized raw spectrum S_WS(P)/S_M1(P) from 4.8..22 bp
    W = 2048
    ks_wide = np.arange(int(np.floor(W / 24.0)), int(np.ceil(W / 4.5)) + 1)
    k_neg = (-ks_wide) % W
    P = W / ks_wide
    bins = [(4.8, 5.8), (6.2, 7.2), (7.2, 8.8), (9.0, 9.8), (9.8, 10.6), (10.8, 11.6), (12.8, 16.0), (16.5, 22.0)]
    win = np.hanning(W); win /= np.sqrt(np.sum(win ** 2))

    def wide_spectrum(seq_list, mask_homopol=False):
        S_acc = np.zeros((len(ks_wide), 4, 4), dtype=np.complex128)
        d_gc = [np.zeros((4, 4), dtype=np.int64) for _ in range(10)]
        w_gc = [0] * 10
        nk = 0
        for seq in seq_list:
            if len(seq) < W:
                continue
            starts = np.arange(0, len(seq) - W + 1, 1024)
            is_n = (seq >= 4).astype(np.int32)
            cs = np.concatenate(([0], np.cumsum(is_n)))
            vs = starts[(cs[starts + W] - cs[starts]) == 0]
            for i0 in range(0, len(vs), 512):
                segs = seq[vs[i0:i0 + 512, None] + np.arange(W)[None, :]]
                if mask_homopol:
                    # Exclude windows with any >=8-bp A or T homopolymer tract or extreme repeat spike
                    has_poly = np.zeros(len(segs), dtype=bool)
                    for r_i, sg in enumerate(segs):
                        # Fast check for >=8 consecutive A or T
                        a_run = np.convolve((sg == 0).astype(np.int8), np.ones(8, dtype=np.int8), mode="valid")
                        t_run = np.convolve((sg == 1).astype(np.int8), np.ones(8, dtype=np.int8), mode="valid")
                        if (a_run.max() >= 8) or (t_run.max() >= 8):
                            has_poly[r_i] = True
                    segs = segs[~has_poly]
                    if len(segs) == 0:
                        continue
                Z1 = np.fft.fft(((segs == 0) + 1j * (segs == 1)) * win[None, :], axis=1)
                Z2 = np.fft.fft(((segs == 2) + 1j * (segs == 3)) * win[None, :], axis=1)
                P_chk = np.abs(Z1[:, int(W/25):int(W/4)])**2 + np.abs(Z2[:, int(W/25):int(W/4)])**2
                keep = (np.max(P_chk, axis=1) / np.maximum(np.median(P_chk, axis=1), 1e-12)) < 15.0
                segs = segs[keep]; Z1 = Z1[keep]; Z2 = Z2[keep]
                if len(segs) == 0:
                    continue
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
                nk += len(segs)
        S_emp = S_acc / max(nk, 1)
        S_m1 = exact_markov1_psd_stratified(list(zip(d_gc, w_gc)), ks_wide, W)
        Sc = np.einsum("ai,fij,bj->fab", C_CHEM, S_emp, C_CHEM)
        Scm = np.einsum("ai,fij,bj->fab", C_CHEM, S_m1, C_CHEM)
        raw = np.real(Sc[:, 0, 0]) / np.real(Scm[:, 0, 0])
        return nk, [float(np.mean(raw[(P >= a) & (P < b)])) for a, b in bins]

    seqs_nuc = [recs[c] for c in chrs]
    nk_all, vals_all = wide_spectrum(seqs_nuc, mask_homopol=False)
    nk_np, vals_np = wide_spectrum(seqs_nuc, mask_homopol=True)
    print("Wide raw S_WS(P)/S_M1(P):  " + " ".join(f"{a:4.1f}-{b:<4.1f}" for a, b in bins))
    print(f"  P.falc ALL (n={nk_all:5d}) :  " + " ".join(f"{v:9.3f}" for v in vals_all))
    print(f"  P.falc NoPolyAT(n={nk_np:3d}):  " + " ".join(f"{v:9.3f}" for v in vals_np))

    # 2. Extract spliced CDS (concatenated exons per transcript) -> test Real vs Monocodon vs Dicodon Shuffle!
    # Also separate pure Coding exons vs pure Intergenic/Intronic DNA!
    spliced_cds = []
    single_exon_cds_by_chr = {}
    ribo_counts = {}
    cds_meta = []  # (chr, atg_pos, st, L_first_exon, sub_cds, gc, is_ribo, has_polyN)
    for c in chrs:
        seq = recs[c]
        for st, exs, prod in gff.get(c, []):
            parts = [seq[s0:e0] for s0, e0 in exs if 0 <= s0 < e0 <= len(seq)]
            if not parts:
                continue
            full = np.concatenate(parts)
            if st == -1:
                full = COMP[full[::-1]]
            if len(full) < 180 or len(full) % 3 != 0 or np.any(full >= 4):
                continue
            cods = ["".join(I2B[b] for b in full[i:i + 3]) for i in range(0, len(full), 3)]
            aas = [CODON_TABLE_11.get(cd, "X") for cd in cods[:-1]]
            if "*" in aas or "X" in aas:
                continue
            spliced_cds.append((full, cods, aas))
            is_ribo = ("ribosomal protein" in prod.lower())
            if is_ribo:
                for cd in cods[:-1]:
                    ribo_counts[cd] = ribo_counts.get(cd, 0) + 1
            # Single-exon or long first-exon >= 450 bp for ATG metagene
            fe_s, fe_e = (exs[0] if st == 1 else exs[-1])
            has_poly_asn = ("NNNNNN" in "".join(aas))
            cds_meta.append((c, fe_s, fe_e, st, full, cods[:-1], has_poly_asn))

    print(f"\nParsed {len(spliced_cds)} valid spliced P. falciparum CDS (ribo genes={sum('ribosomal' in x[2].lower() for c in chrs for x in gff.get(c, []))}).")

    # Concatenate spliced CDS with N-spacers (so windows don't cross gene boundaries? Better: run Welch on each CDS >= 2048 OR concatenate with W=1024!)
    # Even cleaner: run exact Welch (W=1024, hop=512) directly on individual CDS >= 1024 bp!
    long_cds = [x[0] for x in spliced_cds if len(x[0]) >= 1024]
    # Build dicodon Markov table across all spliced CDS
    trans, uni = {}, {}
    for _, cods, aas in spliced_cds:
        for i in range(len(aas)):
            c_cur, a_cur = cods[i], aas[i]
            uni.setdefault(a_cur, {})
            uni[a_cur][c_cur] = uni[a_cur].get(c_cur, 0) + 1
            if i > 0:
                k = (cods[i - 1], a_cur)
                trans.setdefault(k, {})
                trans[k][c_cur] = trans[k].get(c_cur, 0) + 1
    trans_p = {k: (list(d.keys()), np.array(list(d.values()), float) / sum(d.values())) for k, d in trans.items()}
    uni_p = {a: (list(d.keys()), np.array(list(d.values()), float) / sum(d.values())) for a, d in uni.items()}

    B2I = {"A": 0, "T": 1, "G": 2, "C": 3}
    rng = np.random.default_rng(2026)

    def eval_cds_set(arr_list, label):
        ks, S, Sm1, nk, nt, gc = compute_clean_welch(arr_list, W=1024, hop=512)
        res = analyze_helical_band(ks, S, Sm1, W=1024)
        print(f"  {label:<28} (n_win={nk:5d}, GC={gc:4.1f}%): WS10={res['ws_10']:+6.2f}% | WS11={res['ws_11']:+6.2f}% | RY%={res['ry_pct']:+6.2f}%")
        return res

    # Real CDS (>=1024 bp), Monocodon-shuffled CDS, Dicodon-shuffled CDS, and Non-polyAsn CDS!
    mono_cds, dicod_cds, no_polyN_cds = [], [], []
    for full, cods, aas in spliced_cds:
        if len(full) < 1024:
            continue
        if "NNNNNN" not in "".join(aas):
            no_polyN_cds.append(full)
        # Monocodon per-gene shuffle
        by_aa = {}
        for i, a in enumerate(aas):
            by_aa.setdefault(a, []).append(cods[i])
        for a in by_aa:
            rng.shuffle(by_aa[a])
        ptr = {a: 0 for a in by_aa}
        mc = []
        for a in aas:
            mc.append(by_aa[a][ptr[a]])
            ptr[a] += 1
        mc.append(cods[-1])
        mono_cds.append(np.fromiter((B2I[ch] for cd in mc for ch in cd), dtype=np.uint8, count=len(full)))
        # Dicodon-preserving Markov shuffle
        dc = [cods[0]]
        for i in range(1, len(aas)):
            k = (dc[i - 1], aas[i])
            cs, ps = trans_p.get(k, uni_p[aas[i]])
            dc.append(cs[0] if len(cs) == 1 else cs[int(rng.choice(len(cs), p=ps))])
        dc.append(cods[-1])
        dicod_cds.append(np.fromiter((B2I[ch] for cd in dc for ch in cd), dtype=np.uint8, count=len(full)))

    r_real = eval_cds_set(long_cds, "P.falc Coding REAL")
    r_npn  = eval_cds_set(no_polyN_cds, "P.falc Coding NO-polyAsn")
    r_mono = eval_cds_set(mono_cds, "P.falc Coding MonoShuf")
    r_dicd = eval_cds_set(dicod_cds, "P.falc Coding DiCodShuf")

    # Pure Non-coding (intergenic + intronic) stretches >= 1024 bp!
    noncod = []
    for c in chrs:
        seq = recs[c]
        cod = np.zeros(len(seq), dtype=bool)
        for st, exs, _ in gff.get(c, []):
            for s0, e0 in exs:
                cod[max(0, s0):min(len(seq), e0)] = True
        d = np.diff(np.concatenate(([0], (~cod).astype(np.int8), [0])))
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if (b - a) >= 1024:
                noncod.append(seq[a:b])
    r_nc = eval_cds_set(noncod, "P.falc Non-Coding (IG+Int)")

    # Codon-position 1, 2, 3 WS10 in P. falciparum!
    Wcod = 256
    wcod = np.hanning(Wcod); wcod /= np.sqrt(np.sum(wcod ** 2))
    ks_c = np.arange(1, Wcod // 2 + 1)
    P_bp = 3.0 * Wcod / ks_c
    m10c = (P_bp >= 9.8) & (P_bp <= 10.6)
    flc = ((P_bp >= 7.2) & (P_bp <= 8.8)) | ((P_bp >= 12.8) & (P_bp <= 16.0))
    pos_vals = {}
    for pi in range(3):
        P_acc = np.zeros(len(ks_c))
        n_w = 0
        for full in long_cds:
            st_pos = full[pi::3]
            for j in range(0, len(st_pos) - Wcod + 1, 128):
                ws = np.where((st_pos[j:j + Wcod] == 0) | (st_pos[j:j + Wcod] == 1), 1.0, -1.0)
                P_acc += np.abs(np.fft.rfft((ws - ws.mean()) * wcod))[1:] ** 2
                n_w += 1
        P_acc /= max(n_w, 1)
        coef = np.polyfit(ks_c[flc], P_acc[flc], 1)
        base = np.polyval(coef, ks_c)
        pos_vals[f"pos{pi+1}"] = float(100.0 * (np.mean(P_acc[m10c] / base[m10c]) - 1.0))
    print(f"  P.falc Codon-Frame WS10: pos1={pos_vals['pos1']:+.2f}%, pos2={pos_vals['pos2']:+.2f}%, pos3={pos_vals['pos3']:+.2f}%")

    # ATG-aligned metagene Jump (Promoter -44 -> Body +84/+276) & CAI expression slope!
    up, dn = 250, 450
    mats = []
    for c, fe_s, fe_e, st, full, cods, _ in cds_meta:
        if (fe_e - fe_s) < dn:
            continue
        seq = recs[c]
        if st == 1:
            if fe_s - up < 0 or fe_s + dn > len(seq): continue
            sub = seq[fe_s - up:fe_s + dn]
        else:
            if fe_e - dn < 0 or fe_e + up > len(seq): continue
            sub = COMP[seq[fe_e - dn:fe_e + up][::-1]]
        if np.any(sub >= 4): continue
        mats.append(np.where((sub == 0) | (sub == 1), 1.0, -1.0))
    mat = np.array(mats, dtype=np.float32)
    Wloc = 128; wloc = np.hanning(Wloc); P5 = 512.0 / np.arange(1, 257)
    m10_5 = (P5 >= 9.7) & (P5 <= 10.7); fl_5 = ((P5 >= 7.0) & (P5 <= 8.6)) | ((P5 >= 13.0) & (P5 <= 16.5))
    ctrs, vals = [], []
    for st_i in range(0, up + dn - Wloc + 1, 32):
        ctr = st_i + Wloc // 2 - up
        blk = mat[:, st_i:st_i + Wloc]
        blk_c = (blk - blk.mean(1, keepdims=True)) * wloc[None, :]
        Pm = np.mean(np.abs(np.fft.rfft(blk_c, n=512, axis=1))[:, 1:] ** 2, axis=0)
        ctrs.append(ctr)
        vals.append(float(np.mean(Pm[m10_5]) / np.mean(Pm[fl_5])))
    ctrs = np.array(ctrs); vals = np.array(vals)
    v_m44 = float(vals[np.argmin(np.abs(ctrs - (-44)))])
    v_p84 = float(vals[np.argmin(np.abs(ctrs - 84))])
    v_p276 = float(vals[np.argmin(np.abs(ctrs - 276))])
    jmp = 0.5 * (v_p84 + v_p276) - v_m44
    print(f"\n  P.falc ATG Metagene (N={len(mat)} genes): [-44]={v_m44:.3f}, [+84]={v_p84:.3f}, [+276]={v_p276:.3f} -> Jump={jmp:+.3f}")

    # CAI -> WS10 partial t (GC + logL controlled)
    w_log = {cd: np.log(v) for cd, v in compute_cai_weights(ribo_counts).items()}
    Nfft = 1024; Pg = Nfft / np.arange(1, Nfft // 2 + 1)
    m10g = (Pg >= 9.8) & (Pg <= 10.6); flg = ((Pg >= 7.2) & (Pg <= 8.8)) | ((Pg >= 12.8) & (Pg <= 16.0))
    grows = []
    for _, _, _, _, full, cods, _ in cds_meta:
        if len(full) < 360: continue
        cai = gene_cai(cods, w_log)
        if np.isnan(cai): continue
        ws = np.where((full == 0) | (full == 1), 1.0, -1.0)
        wn = np.hanning(len(ws)); wn /= np.sqrt(np.sum(wn ** 2))
        Pw = np.abs(np.fft.rfft((ws - ws.mean()) * wn, n=Nfft))[1:] ** 2
        ws10 = float(np.log(np.mean(Pw[m10g]) / max(np.mean(Pw[flg]), 1e-12)))
        gc = float(np.mean((full == 2) | (full == 3)))
        grows.append((ws10, cai, gc, np.log(len(full))))
    gdf = pd.DataFrame(grows, columns=["ws10", "cai", "gc", "logL"])
    X = np.column_stack([np.ones(len(gdf)), (gdf["cai"] - gdf["cai"].mean()) / gdf["cai"].std(),
                         (gdf["gc"] - gdf["gc"].mean()) / gdf["gc"].std(),
                         (gdf["logL"] - gdf["logL"].mean()) / gdf["logL"].std()])
    y = gdf["ws10"].to_numpy()
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    se = np.sqrt(np.diag(np.sum((y - X @ b) ** 2) / (len(y) - 4) * np.linalg.inv(X.T @ X)))
    t_cai = float(b[1] / se[1]); p_cai = float(2.0 * t_dist.sf(abs(t_cai), len(y) - 4))
    print(f"  P.falc CAI -> WS10 (N={len(gdf)} genes, GC+len ctrl): partial t={t_cai:+.2f} (p={p_cai:.2e})")

    return {
        "coding_real_ws10": r_real["ws_10"],
        "coding_no_polyAsn_ws10": r_npn["ws_10"],
        "coding_mono_shuf_ws10": r_mono["ws_10"],
        "coding_dicod_shuf_ws10": r_dicd["ws_10"],
        "dWS10_mono": r_real["ws_10"] - r_mono["ws_10"],
        "dWS10_dicod": r_real["ws_10"] - r_dicd["ws_10"],
        "noncoding_ws10": r_nc["ws_10"],
        "codon_frame": pos_vals,
        "atg_jump": jmp,
        "cai_partial_t": t_cai,
        "cai_partial_p": p_cai,
    }


def main():
    out = {
        "hodarchaeales_931": part_a_hodarchaeales_931_diagnosis(),
        "pfalciparum_notch": part_b_pfalciparum_mystery(),
    }
    with open("paper16/results/step4_investigations.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n[SAVED] paper16/results/step4_investigations.json")


if __name__ == "__main__":
    main()
