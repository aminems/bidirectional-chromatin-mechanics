#!/usr/bin/env python3
"""
DEFINITIVE TEST OF THE BIDIRECTIONAL CHROMATIN MECHANICS LAW:
  Wrapping Histones (Archaea n>=2)       -> POSITIVE 10.1 bp synonymous peak (+dWS10),
                                            POSITIVE Promoter->Body jump (NDR_jump > 0),
                                            NEGATIVE Expression->WS10 slope (rho(CAI,WS10) < 0)
  Sheathing Histones (Bdellovibrionota)  -> NEGATIVE 10.1 bp synonymous NOTCH (-dWS10),
                                            NEGATIVE Promoter->Body plunge (NDR_jump < 0),
                                            POSITIVE Expression->WS10 slope (high CAI relaxes toward 0!)
  Histone-Lacking Sisters (Myxo/Delta)   -> Neutral/no promoter-body polarity, no CAI gradient.

Tests ALL downloaded Bdellovibrionota (HBb+), Elusimicrobiota, Leptospiraceae (HLp+),
Myxococcota/Deltaproteobacteria (H-), Spirochaetes (H-), and Panel Bacteria (H-).
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import (
    read_fasta_records, compute_clean_welch, analyze_helical_band, C_CHEM,
    parse_ft_features, synonymous_shuffle_genome, codon_position_ws_helical,
    COMP, CODON_TABLE_11
)
from mechanistic_histone_cai import parse_ft_cds_with_products, compute_cai_weights, gene_cai, I2B
from breakthrough_intragenomic import per_gene_ws10_and_cai, atg_metagene_analysis
from deepen_asgard_intragenomic import partial_ols_cai

# Verified bacterial histone reference sequences (Bd0055/HBb, H. marinus HBb, Leptospira HLp)
SEEDS = [
    ("HBb_Bb", "MAEVLVVTSKVKKLIKEKGQMNTSAETIDVLSKAIEQLCLKGVESAKADGRKTVMARDIVIDHL"),
    ("HBb_Hm", "EMLLVGSKTKEALKGKGYNVSSDTLEAMNNYVYWLIEQAQKKCTANGRKTIRPYDILA"),
    ("HLp_Lb", "MSEEQTETTSKDSLIVTSKVKAYIKSKGFMTSGDAIDGINEEIYRLIDKALERTSANKRTTVRSTDF"),
]


def best_ungapped_id(aa, ref):
    best = 0.0
    for sh in range(-25, 26):
        m = n = 0
        for i, c in enumerate(ref):
            j = i + sh
            if 0 <= j < len(aa):
                n += 1
                if aa[j] == c:
                    m += 1
        if n >= 40:
            best = max(best, m / n)
    return best


def detect_bact_histone_seq(seq, raw_cds):
    ribo_c = {}
    all_c = {}
    genes = []
    for acc, s0, e0, st, pr in raw_cds:
        L = e0 - s0
        if s0 < 0 or e0 > len(seq) or L < 120 or L % 3 != 0:
            continue
        sub = seq[s0:e0]
        if np.any(sub >= 4):
            continue
        if st == -1:
            sub = COMP[sub[::-1]]
        cods = ["".join(I2B[b] for b in sub[i:i + 3]) for i in range(0, L, 3)][:-1]
        pr_l = pr.lower()
        if "ribosomal protein" in pr_l and not any(x in pr_l for x in ["methyl", "acetyl", "kinase"]):
            for c in cods:
                ribo_c[c] = ribo_c.get(c, 0) + 1
        for c in cods:
            all_c[c] = all_c.get(c, 0) + 1
        aa = "".join(CODON_TABLE_11.get(c, "X") for c in cods) if len(cods) <= 160 else ""
        genes.append((pr, aa, cods))

    ref = ribo_c if sum(ribo_c.values()) > 2000 else all_c
    w_log = {c: np.log(v) for c, v in compute_cai_weights(ref).items()}
    cais = np.array([gene_cai(g[2], w_log) for g in genes])
    vc = cais[~np.isnan(cais)]

    hits = []
    for i, (pr, aa, cods) in enumerate(genes):
        if not aa or len(aa) < 45 or len(aa) > 150:
            continue
        best_sc = 0.0
        best_kind = ""
        for kind, saa in SEEDS:
            sc = best_ungapped_id(aa, saa)
            if sc > best_sc:
                best_sc = sc
                best_kind = kind
        # Also allow explicit RefSeq bacterial histone annotation if not HU/H-NS
        pr_l = pr.lower()
        is_ann = ("histone" in pr_l and not any(x in pr_l for x in ["deacetyl", "acetyl", "methyl", "kinase", "h-ns", "hu ", "integration host", "bacterial dna-binding"]))
        if best_sc >= 0.30 or (is_ann and best_sc >= 0.22):
            pct = float(100.0 * np.mean(vc <= cais[i])) if not np.isnan(cais[i]) else np.nan
            hits.append((best_sc, pct, best_kind, len(aa), pr[:36], aa[:70]))
    hits.sort(reverse=True)
    if hits:
        return len(hits), hits[0][0], hits[0][1], hits[0][2], hits[0][5]
    return 0, 0.0, np.nan, "", ""


def get_ws_curve(ks, S_emp, S_m1, W=2048):
    P = W / ks
    fl = ((P >= 7.2) & (P <= 8.8)) | ((P >= 12.8) & (P <= 16.0))
    Sc = np.einsum("ai,fij,bj->fab", C_CHEM, S_emp, C_CHEM)
    Scm = np.einsum("ai,fij,bj->fab", C_CHEM, S_m1, C_CHEM)
    rat = np.real(Sc[:, 0, 0]) / np.real(Scm[:, 0, 0])
    base = np.polyval(np.polyfit(ks[fl], rat[fl], 1), ks)
    return P, 100.0 * (rat / base - 1.0)


def main():
    rng = np.random.default_rng(2026)

    CANDIDATES = [
        # --- Bdellovibrionota (HBb sheathing histones) ---
        ("B. bacteriovorus HD100", "Bdellovibrionota", "paper16/data/bact_histone/bhist_bbacteriovorus"),
        ("B. bacteriovorus W",     "Bdellovibrionota", "paper16/data/bact_histone_ext/bdello_bact_w"),
        ("B. exovorus JSS",        "Bdellovibrionota", "paper16/data/bact_histone/bhist_bexovorus"),
        ("Bdellovibrio sp.",       "Bdellovibrionota", "paper16/data/bact_histone_ext/bdello_sp_nc01"),
        ("H. marinus SJ",          "Bdellovibrionota", "paper16/data/bact_histone_ctrl/sheath_hmarinus"),
        ("Halobacteriovorax sp.",  "Bdellovibrionota", "paper16/data/bact_histone_ext/bdello_halo_sp"),
        ("B. stolpii DSM 12778",   "Bdellovibrionota", "paper16/data/bact_histone_ext/bdello_bstolpii"),
        ("P. starrii A3.12",       "Bdellovibrionota", "paper16/data/bact_histone_ext/bdello_pstarrii"),
        ("Silvanigrella sp.",      "Bdellovibrionota", "paper16/data/bact_histone_ext/bdello_silvanig"),

        # --- Elusimicrobiota (bacterial histones per Schwab/Dame 2024) ---
        ("E. minutum Pei191",      "Elusimicrobia",    "paper16/data/bact_histone_ext/elusi_eminutum"),
        ("E. proavitum Rsa215",    "Elusimicrobia",    "paper16/data/bact_histone_ext/elusi_eproavitum"),

        # --- Leptospiraceae (HLp bacterial histones) ---
        ("L. interrogans",         "Leptospiraceae",   "paper16/data/bact_histone/bhist_linterrogans"),
        ("L. biflexa",             "Leptospiraceae",   "paper16/data/bact_histone/bhist_lbiflexa"),
        ("L. borgpetersenii",      "Leptospiraceae",   "paper16/data/bact_histone/bhist_lborgpetersenii"),

        # --- Sister Myxococcota / Deltaproteobacteria (H-) ---
        ("M. xanthus DK1622",      "Myxo/Delta-H-",    "paper16/data/bact_histone_ctrl/ctrl_mxanthus"),
        ("G. sulfurreducens",      "Myxo/Delta-H-",    "paper16/data/bact_histone_ctrl/ctrl_gsulfurreducens"),
        ("D. vulgaris",            "Myxo/Delta-H-",    "paper16/data/bact_histone_ctrl/ctrl_dvulgaris"),
        ("S. cellulosum",          "Myxo/Delta-H-",    "paper16/data/bact_histone_ctrl/ctrl_scellulosum"),
        ("A. dehalogenans",        "Myxo/Delta-H-",    "paper16/data/bact_histone_ext/ctrl_anmyxobacter"),
        ("P. carbinolicus",        "Myxo/Delta-H-",    "paper16/data/bact_histone_ext/ctrl_pelobacter"),
        ("S. aciditrophicus",      "Myxo/Delta-H-",    "paper16/data/bact_histone_ext/ctrl_syntrophus"),
        ("D. psychrophila",        "Myxo/Delta-H-",    "paper16/data/bact_histone_ext/ctrl_desulfotalea"),

        # --- Sister Spirochaetes (H-) ---
        ("B. burgdorferi",         "Spirochaete-H-",   "paper16/data/bact_histone_ctrl/ctrl_bburgdorferi"),
        ("T. pallidum",            "Spirochaete-H-",   "paper16/data/bact_histone_ctrl/ctrl_tpallidum"),
        ("T. denticola",           "Spirochaete-H-",   "paper16/data/bact_histone_ctrl/ctrl_tdenticola"),
        ("B. hyodysenteriae",      "Spirochaete-H-",   "paper16/data/bact_histone_ctrl/ctrl_bhyodysenteriae"),

        # --- Hyperthermophilic H- Bacterium ---
        ("A. aeolicus",            "Other-Bact-H-",    "paper16/data/bact_histone/bhist_aaeolicus"),
    ]

    rows = []
    curves = {}
    hdr = (f"{'Organism':<22} {'Group':<16} {'GC%':>5} | {'WS10%':>6} {'dWS10':>6} {'Pos3':>6} {'dWS11':>6} | "
           f"{'NDRjmp':>6} {'t_CAI':>6} | {'nH':>2} {'id%':>4} {'HisCAI':>6}")
    print(hdr)
    print("-" * len(hdr))

    for lbl, grp, pre in CANDIDATES:
        fp, ft = pre + ".fasta", pre + ".ft"
        if not (os.path.exists(fp) and os.path.exists(ft) and os.path.getsize(fp) > 500000 and os.path.getsize(ft) > 10000):
            continue
        recs = read_fasta_records(fp)
        seq = max(recs.values(), key=len)
        header = open(fp).readline().strip()[:72]
        ks, S, Sm1, _, _, gc = compute_clean_welch([seq], W=2048, hop=512)
        res = analyze_helical_band(ks, S, Sm1, W=2048)
        P, curve_real = get_ws_curve(ks, S, Sm1, W=2048)

        cds_map, _ = parse_ft_features(ft)
        if not cds_map:
            continue
        cds = max(cds_map.values(), key=len)
        s10, s11, curve_shufs = [], [], []
        for _ in range(3):
            shuf, _, _ = synonymous_shuffle_genome(seq, cds, rng)
            ks_s, S_s, Sm1_s, _, _, _ = compute_clean_welch([shuf], W=2048, hop=512)
            rs = analyze_helical_band(ks_s, S_s, Sm1_s, W=2048)
            s10.append(rs["ws_10"])
            s11.append(rs["ws_11"])
            _, cs = get_ws_curve(ks_s, S_s, Sm1_s, W=2048)
            curve_shufs.append(cs)
        dw10 = res["ws_10"] - float(np.mean(s10))
        dw11 = res["ws_11"] - float(np.mean(s11))
        curve_shuf = np.mean(curve_shufs, axis=0)

        cp, _ = codon_position_ws_helical(seq, cds)
        raw_cds = parse_ft_cds_with_products(ft)
        nh, best_id, his_cai, his_kind, his_aa = detect_bact_histone_seq(seq, raw_cds)

        gdf = per_gene_ws10_and_cai(recs, raw_cds).dropna(subset=["cai", "ws10"])
        rho_cai, p_rho = spearmanr(gdf["cai"], gdf["ws10"]) if len(gdf) > 50 else (np.nan, np.nan)
        _, t_cai, p_cai = partial_ols_cai(gdf) if len(gdf) > 50 else (np.nan, np.nan, np.nan)

        mg = atg_metagene_analysis(recs, raw_cds)
        if mg:
            ctrs = np.array(mg["centers"])
            inc = np.array(mg["incoh_ws10"])
            w_m44 = float(inc[np.argmin(np.abs(ctrs - (-44)))])
            w_p84 = float(inc[np.argmin(np.abs(ctrs - 84))])
            w_p276 = float(inc[np.argmin(np.abs(ctrs - 276))])
            ndr_jump = w_p84 - w_m44
            body_jump = 0.5 * (w_p84 + w_p276) - w_m44
        else:
            w_m44 = w_p84 = w_p276 = ndr_jump = body_jump = np.nan

        hc_s = f"{his_cai:5.1f}%" if not np.isnan(his_cai) else "   n/a"
        id_s = f"{best_id*100:4.0f}" if nh > 0 else "   -"
        print(f"{lbl:<22} {grp:<16} {gc:5.1f} | {res['ws_10']:+6.1f} {dw10:+6.1f} {cp['pos3_ws10']:+6.1f} {dw11:+6.1f} | "
              f"{body_jump:+6.2f} {t_cai:+6.2f} | {nh:2d} {id_s} {hc_s}")

        rows.append({
            "label": lbl, "group": grp, "header": header, "gc_pct": round(gc, 2),
            "ws_10": round(res["ws_10"], 2), "ws_11": round(res["ws_11"], 2),
            "dWS10": round(dw10, 2), "dWS11": round(dw11, 2),
            "pos3_ws10": round(cp["pos3_ws10"], 2), "pos3_ws11": round(cp["pos3_ws11"], 2),
            "ws_m44": round(w_m44, 4), "ws_p84": round(w_p84, 4), "ws_p276": round(w_p276, 4),
            "ndr_jump": round(ndr_jump, 4), "body_jump": round(body_jump, 4),
            "rho_cai": round(float(rho_cai), 4), "t_cai": round(float(t_cai), 2), "p_cai": float(p_cai),
            "n_his": nh, "his_id": round(best_id * 100, 1), "his_cai_pct": round(his_cai, 1) if not np.isnan(his_cai) else np.nan,
            "his_kind": his_kind, "his_aa": his_aa,
        })
        curves[lbl] = {
            "group": grp,
            "P": np.round(P, 3).tolist(),
            "real": np.round(curve_real, 3).tolist(),
            "shuf": np.round(curve_shuf, 3).tolist(),
            "diff": np.round(curve_real - curve_shuf, 3).tolist(),
            "atg_centers": mg["centers"] if mg else [],
            "atg_incoh": np.round(mg["incoh_ws10"], 4).tolist() if mg else [],
        }

    df = pd.DataFrame(rows)
    df.to_csv("paper16/results/bidirectional_bact_law.csv", index=False)
    with open("paper16/results/bidirectional_bact_curves.json", "w") as f:
        json.dump(curves, f)

    print("\n=== DEFINITIVE STATISTICAL TESTS: BDELLOVIBRIONOTA (HBb+) vs SISTER MYXO/DELTA (H-) ===")
    bd = df[(df["group"] == "Bdellovibrionota") & (df["n_his"] >= 1)]
    sis = df[df["group"] == "Myxo/Delta-H-"]
    all_hneg = df[df["group"].isin(["Myxo/Delta-H-", "Spirochaete-H-", "Other-Bact-H-"])]
    for col, desc in [
        ("ws_10",     "Genome-wide WS10% (10.0-10.5 bp)"),
        ("dWS10",     "Synonymous dWS10% (Real - Shuf)"),
        ("pos3_ws10", "Wobble Codon Pos3 WS10%"),
        ("body_jump", "Promoter(-44)->Body(+84/+276) Jump"),
        ("t_cai",     "GC+Len-controlled Partial t(CAI->WS10)"),
        ("dWS11",     "Synonymous dWS11% (11-bp supercoil)"),
    ]:
        a = bd[col].dropna()
        b = sis[col].dropna()
        c = all_hneg[col].dropna()
        p_sis = mannwhitneyu(a, b).pvalue
        p_all = mannwhitneyu(a, c).pvalue
        print(f"  {desc:<40} | Bdello HBb+ (N={len(a):2d}) med={a.median():+7.2f} | "
              f"Myxo/Delta H- (N={len(b):2d}) med={b.median():+7.2f} (p={p_sis:.2e}) | "
              f"All H- (N={len(c):2d}) med={c.median():+7.2f} (p={p_all:.2e})")


if __name__ == "__main__":
    main()
