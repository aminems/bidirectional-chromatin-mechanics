#!/usr/bin/env python3
"""
BREAKTHROUGH KILL-SHOT: Bacterial Sheathing/Bending Histones vs. Sister-Taxon Non-Histone Controls!

Tests whether the NEGATIVE synonymous 10-bp WS signature (anti-curvature / DNA-straightening
code!) observed in Bdellovibrionota (Bdellovibrio bacteriovorus, B. exovorus, Halobacteriovorax
marinus) and Leptospiraceae (Leptospira interrogans, L. biflexa, L. borgpetersenii) is:
  (A) SPECIFIC to histone-encoding bacteria compared to their closest histone-LACKING sister taxa:
      - Spirochaetes (H-): Borreliella burgdorferi, Treponema pallidum, T. denticola, Brachyspira hyodysenteriae
      - Deltaproteobacteria / Myxococcota (H-): Myxococcus xanthus, Geobacter sulfurreducens,
        Desulfovibrio vulgaris, Sorangium cellulosum
      - General Bacteria (H-) from our main panel + hyperthermophilic Aquifex aeolicus
  OR
  (B) A general clade/GC baseline of Spirochaetes / Deltaproteobacteria (which would honestly falsify
      the sign-inversion hypothesis while still confirming absence of positive wrapping code).

Also inspects the actual bacterial histone protein sequences (Bd0055/HBb, HLp) and their CAI%
in every bacterial genome so we verify histone presence/absence directly from the proteome!
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import (
    read_fasta_records, compute_clean_welch, analyze_helical_band,
    parse_ft_features, synonymous_shuffle_genome, codon_position_ws_helical, COMP
)
from mechanistic_histone_cai import parse_ft_cds_with_products, compute_cai_weights, gene_cai, I2B


def detect_bact_histones_and_cai(seq, ft_path):
    """Detect annotated bacterial histones (HBb/Bd0055/HLp/DUF1931/histone-family) + compute CAI%."""
    cds_p = parse_ft_cds_with_products(ft_path)
    ribo_c = {}
    all_c = {}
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
        pr_l = pr.lower()
        if "ribosomal protein" in pr_l and not any(x in pr_l for x in ["methyl", "acetyl", "kinase"]):
            for c in cods:
                ribo_c[c] = ribo_c.get(c, 0) + 1
        for c in cods:
            all_c[c] = all_c.get(c, 0) + 1
        genes.append((pr, len(cods), cods))
    ref = ribo_c if sum(ribo_c.values()) > 2000 else all_c
    w_log = {c: np.log(v) for c, v in compute_cai_weights(ref).items()}
    cais = np.array([gene_cai(g[2], w_log) for g in genes])
    vc = cais[~np.isnan(cais)]
    hits = []
    for i, (pr, L, cods) in enumerate(genes):
        pr_l = pr.lower()
        if ("histone" in pr_l or "duf1931" in pr_l) and not any(
            x in pr_l for x in ["deacetyl", "acetyl", "methyl", "kinase", "h-ns", "hu ", "integration host"]
        ) and L < 160 and not np.isnan(cais[i]):
            pct = float(100.0 * np.mean(vc <= cais[i]))
            hits.append((pct, L, pr))
    hits.sort(reverse=True)
    return len(hits), (hits[0][0] if hits else np.nan), (hits[0][2][:40] if hits else "")


def analyze_one(label, group, subgroup, fp, ft, rng):
    if not os.path.exists(fp) or not os.path.exists(ft):
        return None
    recs = read_fasta_records(fp)
    seq = max(recs.values(), key=len)
    hdr_line = open(fp).readline().strip()[:70]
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
    n_his, his_cai, his_prod = detect_bact_histones_and_cai(seq, ft)

    return {
        "label": label, "group": group, "subgroup": subgroup,
        "header": hdr_line, "size_mb": round(len(seq) / 1e6, 2), "gc_pct": round(gc, 2),
        "P_ws": round(res["P_ws"], 2), "ws_10": round(res["ws_10"], 2),
        "ws_11": round(res["ws_11"], 2), "ry_pct": round(res["ry_pct"], 2),
        "dWS10": round(dw10, 2), "dWS11": round(dw11, 2),
        "pos1_ws10": round(cp["pos1_ws10"], 2), "pos2_ws10": round(cp["pos2_ws10"], 2),
        "pos3_ws10": round(cp["pos3_ws10"], 2), "pos3_ws11": round(cp["pos3_ws11"], 2),
        "n_bact_his": n_his, "his_cai_pct": round(his_cai, 1) if not np.isnan(his_cai) else np.nan,
        "his_prod": his_prod,
    }


def main():
    rng = np.random.default_rng(2026)
    targets = [
        # --- Group 1: Bacterial Histone+ (Bdellovibrionota sheathing HBb + Leptospiraceae HLp) ---
        ("B. bacteriovorus",   "Bact-Hist+", "Bdellovibrionota", "paper16/data/bact_histone/bhist_bbacteriovorus"),
        ("B. exovorus",        "Bact-Hist+", "Bdellovibrionota", "paper16/data/bact_histone/bhist_bexovorus"),
        ("H. marinus SJ",      "Bact-Hist+", "Bdellovibrionota", "paper16/data/bact_histone_ctrl/sheath_hmarinus"),
        ("L. interrogans",     "Bact-Hist+", "Leptospiraceae",   "paper16/data/bact_histone/bhist_linterrogans"),
        ("L. biflexa",         "Bact-Hist+", "Leptospiraceae",   "paper16/data/bact_histone/bhist_lbiflexa"),
        ("L. borgpetersenii",  "Bact-Hist+", "Leptospiraceae",   "paper16/data/bact_histone/bhist_lborgpetersenii"),

        # --- Group 2: Sister-Taxon Histone-LACKING Spirochaetes (same phylum as Leptospira!) ---
        ("B. burgdorferi",     "Sister-H-",  "Spirochaete-H-",   "paper16/data/bact_histone_ctrl/ctrl_bburgdorferi"),
        ("T. pallidum",        "Sister-H-",  "Spirochaete-H-",   "paper16/data/bact_histone_ctrl/ctrl_tpallidum"),
        ("T. denticola",       "Sister-H-",  "Spirochaete-H-",   "paper16/data/bact_histone_ctrl/ctrl_tdenticola"),
        ("B. hyodysenteriae",  "Sister-H-",  "Spirochaete-H-",   "paper16/data/bact_histone_ctrl/ctrl_bhyodysenteriae"),

        # --- Group 3: Sister-Taxon Histone-LACKING Deltaproteo/Myxococcota (closest to Bdellovibrio!) ---
        ("M. xanthus",         "Sister-H-",  "Myxo/Delta-H-",    "paper16/data/bact_histone_ctrl/ctrl_mxanthus"),
        ("G. sulfurreducens",  "Sister-H-",  "Myxo/Delta-H-",    "paper16/data/bact_histone_ctrl/ctrl_gsulfurreducens"),
        ("D. vulgaris",        "Sister-H-",  "Myxo/Delta-H-",    "paper16/data/bact_histone_ctrl/ctrl_dvulgaris"),
        ("S. cellulosum",      "Sister-H-",  "Myxo/Delta-H-",    "paper16/data/bact_histone_ctrl/ctrl_scellulosum"),

        # --- Group 4: Hyperthermophilic Non-Histone Bacterium ---
        ("A. aeolicus",        "Other-Bact", "Hyper-Bact-H-",    "paper16/data/bact_histone/bhist_aaeolicus"),
    ]

    rows = []
    print("=== BACTERIAL HISTONE+ vs. SISTER-TAXON HISTONE-LACKING CONTROLS (KILL-SHOT TEST) ===")
    hdr = (f"{'Organism':<19} {'Subgroup':<17} {'GC%':>5} | {'WS10%':>6} {'WS11%':>6} | "
           f"{'dWS10':>6} {'dWS11':>6} | {'Pos3_10':>7} {'Pos3_11':>7} | {'nH':>2} {'HisCAI':>6}")
    print(hdr)
    print("-" * len(hdr))
    for lbl, grp, subg, prefix in targets:
        r = analyze_one(lbl, grp, subg, f"{prefix}.fasta", f"{prefix}.ft", rng)
        if r is None:
            print(f"{lbl:<19} {subg:<17} [MISSING]")
            continue
        rows.append(r)
        hc = f"{r['his_cai_pct']:5.1f}%" if not np.isnan(r["his_cai_pct"]) else "   n/a"
        print(f"{r['label']:<19} {r['subgroup']:<17} {r['gc_pct']:5.1f} | {r['ws_10']:+6.1f} {r['ws_11']:+6.1f} | "
              f"{r['dWS10']:+6.1f} {r['dWS11']:+6.1f} | {r['pos3_ws10']:+7.1f} {r['pos3_ws11']:+7.1f} | {r['n_bact_his']:2d} {hc}")

    # Append existing 8 Bacteria from master_metrics.csv for completeness
    mm = pd.read_csv("paper16/results/master_metrics.csv")
    bact_main = mm[mm["domain"] == "Bacteria"]
    print("\n--- Existing 8 Panel Bacteria (H-, for reference) ---")
    for _, br in bact_main.iterrows():
        rows.append({
            "label": br["label"], "group": "Other-Bact", "subgroup": "Panel-Bact-H-",
            "header": br["acc"], "size_mb": br["size_mb"], "gc_pct": br["gc_pct"],
            "P_ws": br["P_ws"], "ws_10": br["ws_10"], "ws_11": br["ws_11"], "ry_pct": br["ry_pct"],
            "dWS10": br["dWS10"], "dWS11": br["dWS11"],
            "pos1_ws10": br["pos1_ws10"], "pos2_ws10": br["pos2_ws10"],
            "pos3_ws10": br["pos3_ws10"], "pos3_ws11": br["pos3_ws11"],
            "n_bact_his": 0, "his_cai_pct": np.nan, "his_prod": "",
        })
        print(f"{br['label']:<19} {'Panel-Bact-H-':<17} {br['gc_pct']:5.1f} | {br['ws_10']:+6.1f} {br['ws_11']:+6.1f} | "
              f"{br['dWS10']:+6.1f} {br['dWS11']:+6.1f} | {br['pos3_ws10']:+7.1f} {br['pos3_ws11']:+7.1f} |  0    n/a")

    df = pd.DataFrame(rows)
    df.to_csv("paper16/results/bacterial_histone_killshot.csv", index=False)

    print("\n=== STATISTICAL VERDICT: BACTERIAL HISTONE+ vs SISTER-TAXON H- vs ALL BACTERIA H- ===")
    bh = df[df["group"] == "Bact-Hist+"]
    sis = df[df["group"] == "Sister-H-"]
    all_hneg = df[df["group"] != "Bact-Hist+"]
    bdello = df[df["subgroup"] == "Bdellovibrionota"]
    delta_s = df[df["subgroup"] == "Myxo/Delta-H-"]
    lepto = df[df["subgroup"] == "Leptospiraceae"]
    spiro_s = df[df["subgroup"] == "Spirochaete-H-"]

    for col in ["ws_10", "dWS10", "pos3_ws10", "ws_11", "dWS11"]:
        u1, p1 = mannwhitneyu(bh[col], sis[col])
        u2, p2 = mannwhitneyu(bh[col], all_hneg[col])
        print(f"  {col:<10} | Bact-Hist+ (n={len(bh)}) med={bh[col].median():+6.2f}% | "
              f"Sister-H- (n={len(sis)}) med={sis[col].median():+6.2f}% (p={p1:.4f}) | "
              f"All-Bact-H- (n={len(all_hneg)}) med={all_hneg[col].median():+6.2f}% (p={p2:.4f})")

    print("\n--- Clade-Matched Sister Pairings ---")
    for name, a, b in [
        ("Bdellovibrionota (H+) vs Myxo/Delta (H-)", bdello, delta_s),
        ("Leptospiraceae (H+) vs Spirochaetes (H-)", lepto, spiro_s),
    ]:
        if len(a) > 0 and len(b) > 0:
            p10 = mannwhitneyu(a["dWS10"], b["dWS10"]).pvalue
            p11 = mannwhitneyu(a["dWS11"], b["dWS11"]).pvalue
            print(f"  {name}:")
            print(f"    dWS10: {a['dWS10'].median():+6.2f}% vs {b['dWS10'].median():+6.2f}% (MW p={p10:.4f}) | "
                  f"dWS11: {a['dWS11'].median():+6.2f}% vs {b['dWS11'].median():+6.2f}% (MW p={p11:.4f})")


if __name__ == "__main__":
    main()
