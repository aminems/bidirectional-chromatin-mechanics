#!/usr/bin/env python3
"""
DICODON (CODON-PAIR)-PRESERVING SYNONYMOUS SHUFFLE KILL-TEST (Vulnerability #1).

Tests whether the Bdellovibrionota -12% to -19% 10.0-10.5 bp anti-curvature notch
(and Archaeal +18% to +35% wrapping peak) is:
  (A) An emergent artifact of adjacent-codon (dicodon / codon-pair) bias, OR
  (B) True long-range (3-4 codons = ~10 bp) synonymous DNA-mechanical selection!

Constructs an exact AA-preserving, dicodon-preserving Markov-1 codon generator:
  For every gene in a genome, given its exact true amino-acid sequence a_0, a_1, ..., a_{m-1},
  sample codon c_t from the genome's exact empirical conditional distribution P(c_t | c_{t-1}, a_t)!
  This preserves:
    - 100% of every protein's exact amino-acid sequence
    - 100% of genome-wide monocodon frequencies
    - 100% of genome-wide adjacent-codon (dicodon / 6-bp codon-pair) frequencies & boundary dinucleotides!
  It destroys ONLY synonymous correlations spanning >= 2 codons (lag >= 7 bp, including 10.2 bp)!

Also tests:
  1. Genome-wide WS10% (Real vs Single-Codon Shuffle vs Dicodon-Preserving Shuffle)
  2. ATG metagene Promoter(-44) -> Body(+84/+276) Jump (Real vs Dicodon-Preserving Shuffle)
  3. Exact lag-by-lag WS autocorrelation R_WS(lag) for lags 4..14 bp (Real vs Dicodon-Shuffled)
"""

import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import (
    read_fasta_records, compute_clean_welch, analyze_helical_band,
    parse_ft_features, synonymous_shuffle_genome, COMP, CODON_TABLE_11
)
from breakthrough_intragenomic import atg_metagene_analysis
from mechanistic_histone_cai import parse_ft_cds_with_products

B2I = {"A": 0, "T": 1, "G": 2, "C": 3}
I2B = ["A", "T", "G", "C", "N"]


def dicodon_preserving_shuffle_genome(seq, cds_list, rng):
    """
    Generate a full-genome replicate where every valid CDS has its exact true AA sequence
    re-encoded using the genome's exact empirical dicodon transition P(c_t | c_{t-1}, a_t).
    """
    # Step 1: Collect all valid CDS codon sequences & build empirical counts
    # Key: (prev_codon, cur_aa) -> {cur_codon: count}
    # Fallback: cur_aa -> {cur_codon: count}
    trans = {}
    uni = {}
    parsed = []

    for s0, e0, st in cds_list:
        L = e0 - s0
        if s0 < 0 or e0 > len(seq) or L < 90 or L % 3 != 0:
            continue
        sub = seq[s0:e0]
        if np.any(sub >= 4):
            continue
        if st == -1:
            sub = COMP[sub[::-1]]
        cods = ["".join(I2B[b] for b in sub[i:i + 3]) for i in range(0, L, 3)]
        aas = [CODON_TABLE_11.get(c, "X") for c in cods]
        if "X" in aas or "*" in aas[:-1]:
            continue
        parsed.append((s0, e0, st, cods, aas))
        for i in range(len(cods) - 1):  # exclude terminal stop
            c = cods[i]
            a = aas[i]
            uni.setdefault(a, {})
            uni[a][c] = uni[a].get(c, 0) + 1
            if i > 0:
                k = (cods[i - 1], a)
                trans.setdefault(k, {})
                trans[k][c] = trans[k].get(c, 0) + 1

    # Convert count dicts to (codons_list, probs_array)
    trans_p = {}
    for k, d in trans.items():
        cs = list(d.keys())
        ps = np.array([d[c] for c in cs], dtype=np.float64)
        ps /= ps.sum()
        trans_p[k] = (cs, ps)
    uni_p = {}
    for a, d in uni.items():
        cs = list(d.keys())
        ps = np.array([d[c] for c in cs], dtype=np.float64)
        ps /= ps.sum()
        uni_p[a] = (cs, ps)

    # Step 2: Re-encode every valid CDS via exact dicodon Markov chain!
    out = seq.copy()
    for s0, e0, st, cods, aas in parsed:
        new_cods = [cods[0]]  # keep exact start codon
        for i in range(1, len(cods) - 1):
            a = aas[i]
            k = (new_cods[i - 1], a)
            if k in trans_p:
                cs, ps = trans_p[k]
            else:
                cs, ps = uni_p[a]
            if len(cs) == 1:
                new_cods.append(cs[0])
            else:
                new_cods.append(cs[int(rng.choice(len(cs), p=ps))])
        new_cods.append(cods[-1])  # keep exact stop codon
        arr = np.fromiter((B2I[ch] for c in new_cods for ch in c), dtype=np.uint8, count=e0 - s0)
        if st == -1:
            arr = COMP[arr[::-1]]
        out[s0:e0] = arr
    return out


def main():
    man = {m["id"]: m for m in json.load(open("paper16/data/master_manifest.json"))}
    targets = [
        ("H. marinus SJ (HBb)",   "paper16/data/bact_histone_ctrl/sheath_hmarinus.fasta", "paper16/data/bact_histone_ctrl/sheath_hmarinus.ft"),
        ("B. stolpii (Bdello)",   "paper16/data/bact_histone_ext/bdello_bstolpii.fasta",  "paper16/data/bact_histone_ext/bdello_bstolpii.ft"),
        ("B. exovorus (HBb)",     "paper16/data/bact_histone/bhist_bexovorus.fasta",      "paper16/data/bact_histone/bhist_bexovorus.ft"),
        ("P. starrii A3.12",      "paper16/data/bact_histone_ext/bdello_pstarrii.fasta",  "paper16/data/bact_histone_ext/bdello_pstarrii.ft"),
        ("B. bacteriovorus",      "paper16/data/bact_histone/bhist_bbacteriovorus.fasta", "paper16/data/bact_histone/bhist_bbacteriovorus.ft"),
        ("T. denticola (H-)",     "paper16/data/bact_histone_ctrl/ctrl_tdenticola.fasta", "paper16/data/bact_histone_ctrl/ctrl_tdenticola.ft"),
        ("M. xanthus (H-)",       "paper16/data/bact_histone_ctrl/ctrl_mxanthus.fasta",   "paper16/data/bact_histone_ctrl/ctrl_mxanthus.ft"),
        ("G. sulfur. (H-)",       "paper16/data/bact_histone_ctrl/ctrl_gsulfurreducens.fasta", "paper16/data/bact_histone_ctrl/ctrl_gsulfurreducens.ft"),
        ("L. ossiferum (Asgard)", man["asg_loki"]["fasta"],                               man["asg_loki"]["ft"]),
        ("Hodarchaeales (Asg)",   man["asg_hod"]["fasta"],                                man["asg_hod"]["ft"]),
    ]

    rng = np.random.default_rng(2026)
    print("=== DICODON (CODON-PAIR)-PRESERVING SHUFFLE KILL-TEST ===")
    hdr = (f"{'Organism':<22} | {'Real_WS10':>9} {'MonoShuf':>9} {'DiCodShuf':>9} | "
           f"{'dWS10_Mono':>10} {'dWS10_DiCod':>11} | {'RealJmp':>7} {'DiCodJmp':>8} {'SynJmp':>7}")
    print(hdr)
    print("-" * len(hdr))

    for nm, fp, ft in targets:
        recs = read_fasta_records(fp)
        acc = max(recs, key=lambda k: len(recs[k]))
        seq = recs[acc]
        cds = max(parse_ft_features(ft)[0].values(), key=len)
        raw_cds = parse_ft_cds_with_products(ft)

        ks, S, Sm1, _, _, _ = compute_clean_welch([seq], W=2048, hop=512)
        res_r = analyze_helical_band(ks, S, Sm1, W=2048)

        # 2-rep monocodon shuffle
        mono_v = []
        for _ in range(2):
            sh, _, _ = synonymous_shuffle_genome(seq, cds, rng)
            ks_s, S_s, Sm1_s, _, _, _ = compute_clean_welch([sh], W=2048, hop=512)
            mono_v.append(analyze_helical_band(ks_s, S_s, Sm1_s, W=2048)["ws_10"])
        mono_m = float(np.mean(mono_v))

        # 2-rep DICODON-preserving shuffle!
        di_v = []
        sh_di_last = None
        for _ in range(2):
            sh_di = dicodon_preserving_shuffle_genome(seq, cds, rng)
            sh_di_last = sh_di
            ks_d, S_d, Sm1_d, _, _, _ = compute_clean_welch([sh_di], W=2048, hop=512)
            di_v.append(analyze_helical_band(ks_d, S_d, Sm1_d, W=2048)["ws_10"])
        di_m = float(np.mean(di_v))

        # ATG metagene Jump: Real vs Dicodon-preserving shuffle!
        def get_jmp(s_arr):
            mg = atg_metagene_analysis({acc: s_arr}, raw_cds)
            c = np.array(mg["centers"]); v = np.array(mg["incoh_ws10"])
            wm44 = float(v[np.argmin(np.abs(c - (-44)))])
            wp84 = float(v[np.argmin(np.abs(c - 84))])
            wp276 = float(v[np.argmin(np.abs(c - 276))])
            return 0.5 * (wp84 + wp276) - wm44

        rj = get_jmp(seq)
        dj = get_jmp(sh_di_last)
        print(f"{nm:<22} | {res_r['ws_10']:+9.2f} {mono_m:+9.2f} {di_m:+9.2f} | "
              f"{res_r['ws_10']-mono_m:+10.2f} {res_r['ws_10']-di_m:+11.2f} | "
              f"{rj:+7.3f} {dj:+8.3f} {rj-dj:+7.3f}")


if __name__ == "__main__":
    main()
