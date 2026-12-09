#!/usr/bin/env python3
"""
Breakthrough Tests B & C:
  B. Bacterial Sheathing Histones (Bdellovibrio bacteriovorus Bd0055, B. exovorus,
     Leptospira interrogans, L. biflexa, L. borgpetersenii; Hocher, Luger & Warnecke
     2023 Nature Microbiology) vs. Hyperthermophilic non-histone bacterium Aquifex aeolicus!
     Tests whether high-abundance STRAIGHT-DNA SHEATHING histones imprint the 10-bp code
     (prediction: NO! Curvature/wrapping, not mere histone abundance, is required!).
  C. Coherent ATG-Aligned Rotational Wave Synonymous-Shuffle Verification:
     Proves whether the 9.6x coherent 9.99-bp wave downstream of ATG in Hodarchaeales
     (4,497 genes), 4.1x 10.19-bp wave in L. ossiferum (3,708 genes), and 5.2x/23.9x
     wave in M. maripaludis vanishes under synonymous codon shuffling!
"""

import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import (
    read_fasta_records, compute_clean_welch, analyze_helical_band,
    parse_ft_features, synonymous_shuffle_genome, codon_position_ws_helical, COMP
)
from mechanistic_histone_cai import parse_ft_cds_with_products, compute_cai_weights, gene_cai, I2B


def run_bacterial_histones():
    targets = [
        ("bhist_bbacteriovorus",  "B. bacteriovorus", "Sheath-H+ (Bd0055)"),
        ("bhist_bexovorus",       "B. exovorus",      "Sheath-H+"),
        ("bhist_linterrogans",    "L. interrogans",   "Sheath-H+"),
        ("bhist_lbiflexa",        "L. biflexa",       "Sheath-H+"),
        ("bhist_lborgpetersenii", "L. borgpetersenii","Sheath-H+"),
        ("bhist_aaeolicus",       "A. aeolicus",      "Hyper-Bact (H-)"),
    ]
    rng = np.random.default_rng(77)
    print("=== BREAKTHROUGH TEST B: BACTERIAL SHEATHING HISTONES (Hocher/Luger/Warnecke 2023) ===")
    hdr = (f"{'Organism':<18} {'Type':<19} {'GC%':>5} | {'P_WS':>5} {'WS10%':>6} {'WS11%':>6} {'RY%':>6} | "
           f"{'dWS10':>6} {'dWS11':>6} | {'Pos2':>6} {'Pos3':>6} | {'His_CAI%':>8}")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for stem, lbl, typ in targets:
        fp = f"paper16/data/bact_histone/{stem}.fasta"
        ft = f"paper16/data/bact_histone/{stem}.ft"
        if not os.path.exists(fp) or not os.path.exists(ft):
            print(f"{lbl:<18} [MISSING]")
            continue
        recs = read_fasta_records(fp)
        seq = list(recs.values())[0]
        ks, S, Sm1, nk, nt, gc = compute_clean_welch([seq], W=2048, hop=512)
        res = analyze_helical_band(ks, S, Sm1, W=2048)

        cds_map, _ = parse_ft_features(ft)
        cds = max(cds_map.values(), key=len)
        s10, s11 = [], []
        for _ in range(3):
            shuf, mask, n_s = synonymous_shuffle_genome(seq, cds, rng)
            ks_s, S_s, Sm1_s, _, _, _ = compute_clean_welch([shuf], W=2048, hop=512)
            rs = analyze_helical_band(ks_s, S_s, Sm1_s, W=2048)
            s10.append(rs["ws_10"])
            s11.append(rs["ws_11"])
        dw10 = res["ws_10"] - float(np.mean(s10))
        dw11 = res["ws_11"] - float(np.mean(s11))
        cp, _ = codon_position_ws_helical(seq, cds)

        # Find bacterial histone CAI% (including Bd0055 / short histone-family proteins)
        cds_p = parse_ft_cds_with_products(ft)
        ribo_c = {}
        genes = []
        for acc, s0, e0, st, pr in cds_p:
            if s0 < 0 or e0 > len(seq) or (e0 - s0) < 120 or (e0 - s0) % 3 != 0:
                continue
            sub = seq[s0:e0]
            if np.any(sub >= 4):
                continue
            if st == -1:
                sub = COMP[sub[::-1]]
            cods = ["".join(I2B[b] for b in sub[i:i + 3]) for i in range(0, len(sub), 3)][:-1]
            if "ribosomal protein" in pr.lower() and "methyl" not in pr.lower():
                for c in cods:
                    ribo_c[c] = ribo_c.get(c, 0) + 1
            genes.append((pr, len(cods), cods))
        w_log = {c: np.log(v) for c, v in compute_cai_weights(ribo_c).items()}
        cais = np.array([gene_cai(g[2], w_log) for g in genes])
        vc = cais[~np.isnan(cais)]
        his_pcts = [
            100.0 * np.mean(vc <= cais[i])
            for i, g in enumerate(genes)
            if "histone" in g[0].lower() and "deacetyl" not in g[0].lower() and g[1] < 160 and not np.isnan(cais[i])
        ]
        hp_str = f"{max(his_pcts):7.1f}%" if his_pcts else "    n/a "
        print(f"{lbl:<18} {typ:<19} {gc:5.1f} | {res['P_ws']:5.2f} {res['ws_10']:+6.1f} {res['ws_11']:+6.1f} {res['ry_pct']:+6.1f} | "
              f"{dw10:+6.1f} {dw11:+6.1f} | {cp['pos2_ws10']:+6.1f} {cp['pos3_ws10']:+6.1f} | {hp_str}")
        rows.append({
            "label": lbl, "type": typ, "gc_pct": round(gc, 2),
            "P_ws": round(res["P_ws"], 2), "ws_10": round(res["ws_10"], 2),
            "ws_11": round(res["ws_11"], 2), "ry_pct": round(res["ry_pct"], 2),
            "dWS10": round(dw10, 2), "dWS11": round(dw11, 2),
            "pos2_ws10": round(cp["pos2_ws10"], 2), "pos3_ws10": round(cp["pos3_ws10"], 2),
            "his_cai_pct": round(max(his_pcts), 1) if his_pcts else np.nan,
        })
    pd.DataFrame(rows).to_csv("paper16/results/bacterial_sheathing_histones.csv", index=False)


def run_coherent_atg_shuffle_control():
    with open("paper16/data/master_manifest.json") as f:
        man = {m["id"]: m for m in json.load(f)}
    rng = np.random.default_rng(2026)

    print("\n=== BREAKTHROUGH TEST C: COHERENT ATG-LOCKED 10-bp ROTATIONAL WAVE (REAL vs SYNONYMOUS-SHUFFLED!) ===")
    hdr = f"{'Organism':<18} {'N_genes':>7} | {'Real_P':>6} {'Real_SNR':>8} | {'Shuf_SNR':>8} {'Syn_Drop':>8} | {'Wave_Amp(bp)':>12}"
    print(hdr)
    print("-" * len(hdr))

    def measure_coh_dn(seq, cds_list, up=100, dn=550):
        ws_sum = np.zeros(up + dn)
        n = 0
        for s0, e0, st in cds_list:
            if (e0 - s0) < dn:
                continue
            if st == 1:
                if s0 - up < 0 or s0 + dn > len(seq):
                    continue
                sub = seq[s0 - up:s0 + dn]
            else:
                if e0 - dn < 0 or e0 + up > len(seq):
                    continue
                sub = COMP[seq[e0 - dn:e0 + up][::-1]]
            if np.any(sub >= 4):
                continue
            ws_sum += np.where((sub == 0) | (sub == 1), 1.0, -1.0)
            n += 1
        m = ws_sum / max(n, 1)
        v = m[up + 30:up + 542] - np.mean(m[up + 30:up + 542])
        # Compute coherent FFT on [+30, +542) (pure coding interior, excluding ATG!)
        F = np.abs(np.fft.rfft(v * np.hanning(len(v)), n=2048))[1:] ** 2
        P = 2048.0 / np.arange(1, 1025)
        fl = ((P >= 7.2) & (P <= 8.8)) | ((P >= 12.8) & (P <= 16.0))
        m10 = (P >= 9.6) & (P <= 10.6)
        base = float(np.mean(F[fl]))
        pk_i = np.where(m10)[0][int(np.argmax(F[m10]))]
        return n, float(P[pk_i]), float(F[pk_i] / max(base, 1e-12)), float(np.sqrt(F[pk_i]) / len(v))

    for gid, lbl in [
        ("asg_hod",       "Hodarchaeales"),
        ("asg_loki",      "L. ossiferum"),
        ("asg_heimdall",  "Heimdallarchaeia"),
        ("asg_prometheo", "P. syntrophicum"),
        ("eury_mmarip",   "M. maripaludis"),
        ("eury_mvann",    "M. vannielii"),
        ("cren_sacid",    "S. acidocaldarius"),
    ]:
        m = man[gid]
        recs = read_fasta_records(m["fasta"])
        seq = list(recs.values())[0]
        cds_map, _ = parse_ft_features(m["ft"])
        cds = max(cds_map.values(), key=len)
        n_r, p_r, snr_r, amp_r = measure_coh_dn(seq, cds)
        shuf_snrs = []
        for _ in range(5):
            shuf_seq, _, _ = synonymous_shuffle_genome(seq, cds, rng)
            _, _, snr_s, _ = measure_coh_dn(shuf_seq, cds)
            shuf_snrs.append(snr_s)
        sh_m = float(np.mean(shuf_snrs))
        print(f"{lbl:<18} {n_r:7d} | {p_r:5.2f}bp {snr_r:7.2f}x | {sh_m:7.2f}x {snr_r - sh_m:+7.2f}x | {amp_r:12.5f}")


if __name__ == "__main__":
    run_bacterial_histones()
    run_coherent_atg_shuffle_control()
