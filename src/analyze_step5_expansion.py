#!/usr/bin/env python3
"""
Step 5 Expansion Analysis:
  1. Predatory-lifestyle negative control: Micavibrio aeruginosavorus (Alphaproteobacteria, H-)
     Tests whether Bdellovibrionota anti-curvature notch is caused by predatory lifestyle vs HBb.
  2. Additional independent bacterial histone clades:
     - Cyanobacteria (Nostoc sp. PCC 7120, Synechocystis sp. PCC 6803, Synechococcus elongatus PCC 7942)
     - Planctomycetota (Planctopirus limnophila, Rhodopirellula baltica SH 1)
     - Thermophilic Spirochaete (Spirochaeta thermophila DSM 6192)
  Runs full Welch WS10/WS11, monocodon AND dicodon-preserving dWS10, codon-frame pos1/2/3,
  ATG metagene Jump, GC+length-controlled CAI -> WS10 slope, and histone/DUF1931 proteome scan.
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import (
    read_fasta_records, compute_clean_welch, analyze_helical_band,
    parse_ft_features, synonymous_shuffle_genome, COMP, CODON_TABLE_11
)
from dicodon_kill_test import dicodon_preserving_shuffle_genome
from breakthrough_intragenomic import atg_metagene_analysis
from mechanistic_histone_cai import parse_ft_cds_with_products, compute_cai_weights, gene_cai, I2B

# Reference bacterial histone-fold cores (HBb, H. marinus HBb, Leptospira HLp, Cyanobacterial DUF1931/histone)
BACT_SEEDS = [
    ("HBb", "MAEVLVVTSKVKKLIKEKGQMNTSAETIDVLSKAIEQLCLKGVESAKADGRKTVMARDIVIDHL"),
    ("Hmar", "EMLLVGSKTKEALKGKGYNVSSDTLEAMNNYVYWLIEQAQKKCTANGRKTIRPYDILA"),
    ("HLp", "MKKELKIPKAKVEEILKKAGAERVSKEAAKVLTEYLEKYALEIAKKAVEIAKHAGRKTVKAEDIKLA"),
]

TARGETS = [
    ("pred_micavibrio",  "M. aeruginosavorus", "Alpha-Predator (H-)"),
    ("cyano_nostoc7120", "Nostoc PCC 7120",    "Cyanobacteria"),
    ("cyano_synech6803", "Synechocystis 6803", "Cyanobacteria"),
    ("cyano_synech7942", "Synechococcus 7942", "Cyanobacteria"),
    ("plancto_plimno",   "P. limnophila",      "Planctomycetota"),
    ("plancto_rbaltica", "R. baltica SH 1",    "Planctomycetota"),
    ("spiro_sthermo",    "S. thermophila",     "Spirochaete (Therm)"),
]


def sw_score(a, b, gap=-4):
    m, n = len(a), len(b)
    H = np.zeros((m + 1, n + 1), dtype=np.int32)
    cls = {}
    for ch in "ILVMFYW": cls[ch] = 0
    for ch in "AGSTC": cls[ch] = 1
    for ch in "NQ": cls[ch] = 2
    for ch in "KRH": cls[ch] = 3
    for ch in "DE": cls[ch] = 4
    cls["P"] = 5
    for i in range(1, m + 1):
        ca = cls.get(a[i - 1], -1)
        for j in range(1, n + 1):
            s = 4 if a[i - 1] == b[j - 1] else (1 if ca == cls.get(b[j - 1], -2) else -2)
            H[i, j] = max(0, H[i - 1, j - 1] + s, H[i - 1, j] + gap, H[i, j - 1] + gap)
    return int(H.max())


def codon_pos_ws10(seq, cds_list):
    Wcod = 256
    wcod = np.hanning(Wcod); wcod /= np.sqrt(np.sum(wcod ** 2))
    ks_c = np.arange(1, Wcod // 2 + 1)
    P_bp = 3.0 * Wcod / ks_c
    m10c = (P_bp >= 9.8) & (P_bp <= 10.6)
    flc = ((P_bp >= 7.2) & (P_bp <= 8.8)) | ((P_bp >= 12.8) & (P_bp <= 16.0))
    out = {}
    for pi in range(3):
        P_acc = np.zeros(len(ks_c))
        n_w = 0
        for s0, e0, st in cds_list:
            L = e0 - s0
            if s0 < 0 or e0 > len(seq) or L < Wcod * 3 or L % 3 != 0:
                continue
            sub = seq[s0:e0]
            if np.any(sub >= 4):
                continue
            if st == -1:
                sub = COMP[sub[::-1]]
            st_pos = sub[pi::3]
            for j in range(0, len(st_pos) - Wcod + 1, 128):
                ws = np.where((st_pos[j:j + Wcod] == 0) | (st_pos[j:j + Wcod] == 1), 1.0, -1.0)
                P_acc += np.abs(np.fft.rfft((ws - ws.mean()) * wcod))[1:] ** 2
                n_w += 1
        P_acc /= max(n_w, 1)
        coef = np.polyfit(ks_c[flc], P_acc[flc], 1)
        base = np.polyval(coef, ks_c)
        out[f"pos{pi+1}"] = float(100.0 * (np.mean(P_acc[m10c] / base[m10c]) - 1.0))
    return out


def main():
    rng = np.random.default_rng(2026)
    rows = []
    print("=" * 118)
    print("STEP 5 EXPANSION: PREDATOR CONTROL + INDEPENDENT BACTERIAL HISTONE CLADES")
    print("=" * 118)
    hdr = f"{'Organism':<20} {'Group':<20} | {'GC%':>5} {'WS10':>6} {'dMono':>6} {'dDiCod':>7} {'Pos3':>6} {'WS11':>6} | {'Jump':>6} {'t_CAI':>6} | {'HistHit'}"
    print(hdr)
    print("-" * len(hdr))

    for gid, label, grp in TARGETS:
        fp = f"paper16/data/bact_histone_step5/{gid}.fasta"
        ft = f"paper16/data/bact_histone_step5/{gid}.ft"
        if not (os.path.exists(fp) and os.path.exists(ft) and os.path.getsize(fp) > 10000 and os.path.getsize(ft) > 5000):
            print(f"{label:<20} [MISSING/INCOMPLETE]")
            continue

        recs = read_fasta_records(fp)
        acc = max(recs, key=lambda k: len(recs[k]))
        seq = recs[acc]
        cds_dict, _ = parse_ft_features(ft)
        if not cds_dict:
            print(f"{label:<20} [NO CDS]")
            continue
        cds = max(cds_dict.values(), key=len)
        raw_cds = parse_ft_cds_with_products(ft)

        # 1. Welch WS10 / WS11
        ks, S, Sm1, nk, nt, gc = compute_clean_welch([seq], W=2048, hop=512)
        res = analyze_helical_band(ks, S, Sm1, W=2048)

        # 2. Monocodon & Dicodon-preserving shuffles (2 reps each)
        m_vals, d_vals = [], []
        for _ in range(2):
            shm, _, _ = synonymous_shuffle_genome(seq, cds, rng)
            k1, S1, Sm11, *_ = compute_clean_welch([shm], W=2048, hop=512)
            m_vals.append(analyze_helical_band(k1, S1, Sm11, W=2048)["ws_10"])
            shd = dicodon_preserving_shuffle_genome(seq, cds, rng)
            k2, S2, Sm12, *_ = compute_clean_welch([shd], W=2048, hop=512)
            d_vals.append(analyze_helical_band(k2, S2, Sm12, W=2048)["ws_10"])
        d_mono = res["ws_10"] - float(np.mean(m_vals))
        d_dicod = res["ws_10"] - float(np.mean(d_vals))

        # 3. Codon pos3
        pos = codon_pos_ws10(seq, cds)

        # 4. ATG metagene Jump
        mg = atg_metagene_analysis({acc: seq}, raw_cds)
        c = np.array(mg["centers"]); v = np.array(mg["incoh_ws10"])
        jmp = 0.5 * (float(v[np.argmin(np.abs(c - 84))]) + float(v[np.argmin(np.abs(c - 276))])) - float(v[np.argmin(np.abs(c - (-44)))])

        # 5. Per-gene CAI -> WS10 + Histone proteome scan
        ribo, genes = {}, []
        for _, s0, e0, st, prod in raw_cds:
            if s0 < 0 or e0 > len(seq) or (e0 - s0) < 90 or (e0 - s0) % 3 != 0:
                continue
            sub = seq[s0:e0]
            if np.any(sub >= 4):
                continue
            if st == -1:
                sub = COMP[sub[::-1]]
            cods = ["".join(I2B[b] for b in sub[i:i + 3]) for i in range(0, len(sub), 3)]
            aa = "".join(CODON_TABLE_11.get(cd, "X") for cd in cods[:-1])
            if "*" in aa or "X" in aa:
                continue
            pr_l = prod.lower()
            if "ribosomal protein" in pr_l and not any(k in pr_l for k in ("methyl", "acetyl", "kinase")):
                for cd in cods[:-1]:
                    ribo[cd] = ribo.get(cd, 0) + 1
            genes.append((prod, aa, cods[:-1], sub))

        w_log = {cd: np.log(v) for cd, v in compute_cai_weights(ribo).items()}
        cais = np.array([gene_cai(g[2], w_log) for g in genes])
        vc = cais[~np.isnan(cais)]

        # Histone/DUF1931 scan
        hist_hits = []
        Nfft = 1024; Pg = Nfft / np.arange(1, Nfft // 2 + 1)
        m10g = (Pg >= 9.8) & (Pg <= 10.6); flg = ((Pg >= 7.2) & (Pg <= 8.8)) | ((Pg >= 12.8) & (Pg <= 16.0))
        grows = []
        for (prod, aa, cods, sub), cv in zip(genes, cais):
            pr_l = prod.lower()
            is_ann_hist = ("histone" in pr_l and "deacetyl" not in pr_l and "methyl" not in pr_l) or ("duf1931" in pr_l)
            best_sw = 0; best_tag = ""
            if len(aa) <= 220:
                for tag, sd in BACT_SEEDS:
                    sc = sw_score(aa, sd)
                    if sc > best_sw:
                        best_sw, best_tag = sc, tag
            if is_ann_hist or best_sw >= 70:
                pct = float(100.0 * np.mean(vc <= cv)) if not np.isnan(cv) else np.nan
                hist_hits.append((best_sw, pct, len(aa), best_tag, prod[:35]))
            if len(sub) >= 360 and not np.isnan(cv):
                ws = np.where((sub == 0) | (sub == 1), 1.0, -1.0)
                wn = np.hanning(len(ws)); wn /= np.sqrt(np.sum(wn ** 2))
                Pw = np.abs(np.fft.rfft((ws - ws.mean()) * wn, n=Nfft))[1:] ** 2
                ws10_g = float(np.log(np.mean(Pw[m10g]) / max(np.mean(Pw[flg]), 1e-12)))
                gc_g = float(np.mean((sub == 2) | (sub == 3)))
                grows.append((ws10_g, cv, gc_g, np.log(len(sub))))

        gdf = pd.DataFrame(grows, columns=["ws10", "cai", "gc", "logL"])
        X = np.column_stack([
            np.ones(len(gdf)),
            (gdf["cai"] - gdf["cai"].mean()) / gdf["cai"].std(),
            (gdf["gc"] - gdf["gc"].mean()) / gdf["gc"].std(),
            (gdf["logL"] - gdf["logL"].mean()) / gdf["logL"].std(),
        ])
        y = gdf["ws10"].to_numpy()
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        se = np.sqrt(np.diag(np.sum((y - X @ b) ** 2) / (len(y) - 4) * np.linalg.inv(X.T @ X)))
        t_cai = float(b[1] / se[1])

        hist_hits.sort(reverse=True)
        h_str = f"{hist_hits[0][3]}(SW={hist_hits[0][0]},CAI={hist_hits[0][1]:.0f}%,{hist_hits[0][4]})" if hist_hits else "None"
        print(f"{label:<20} {grp:<20} | {gc:5.1f} {res['ws_10']:+6.1f} {d_mono:+6.1f} {d_dicod:+7.1f} {pos['pos3']:+6.1f} {res['ws_11']:+6.1f} | {jmp:+6.3f} {t_cai:+6.2f} | {h_str}")
        rows.append({
            "id": gid, "label": label, "group": grp, "gc_pct": round(gc, 2),
            "ws_10": round(res["ws_10"], 2), "dWS10_mono": round(d_mono, 2),
            "dWS10_dicod": round(d_dicod, 2), "pos3_ws10": round(pos["pos3"], 2),
            "ws_11": round(res["ws_11"], 2), "jump": round(jmp, 4),
            "t_cai": round(t_cai, 2), "n_hist_hits": len(hist_hits), "top_hist": h_str,
        })

    pd.DataFrame(rows).to_csv("paper16/results/step5_bacterial_expansion.csv", index=False)
    print("\n[SAVED] paper16/results/step5_bacterial_expansion.csv")


if __name__ == "__main__":
    main()
