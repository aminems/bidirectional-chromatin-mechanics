#!/usr/bin/env python3
"""
Stage 2: Full Multichannel Cross-Spectral Analysis of the Paper 16 Master Panel.

Computes for every genome in paper16/data/master_manifest.json:
  1. Repeat-trimmed Welch 4x4 cross-spectral matrix -> {WS, RY, KM} excess over
     exact GC-stratified analytical Markov-1 null + flanking continuum
  2. Signed correlation shifts dAT, dGC, dAG
  3. Full WS and RY spectral curves (8.5 to 12.5 bp in 0.25 bp bins)
  4. For every genome with .ft / .gff annotation:
     - Per-gene amino-acid-preserving synonymous codon shuffle (3 independent
       random replicates -> mean & SD of dWS10, dWS11, dRY!)
     - Codon-position-resolved WS helical periodicity (pos1, pos2, pos3!)
     - Pure intergenic helical autocorrelation excess over Markov-1

Outputs:
  paper16/results/master_metrics.csv
  paper16/results/spectral_curves.json
  paper16/results/stage2_summary.txt
"""

import json
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import (
    read_fasta_records,
    compute_clean_welch,
    analyze_helical_band,
    parse_ft_features,
    parse_gff_cds,
    synonymous_shuffle_genome,
    codon_position_ws_helical,
    intergenic_ws_autocorr,
)


def main():
    t0 = time.time()
    with open("paper16/data/master_manifest.json") as f:
        manifest = json.load(f)

    rows = []
    curves = {}
    rng = np.random.default_rng(20261121)

    print(f"Analyzing {len(manifest)} genomes (W=2048, hop=512, Hann window, GC-stratified Markov-1)...")
    for idx, entry in enumerate(manifest, 1):
        gid = entry["id"]
        lbl = entry["label"]
        dom = entry["domain"]
        clade = entry["clade"]
        his = entry["his"]
        temp = entry["temp"]
        fpath = entry["fasta"]
        ftpath = entry.get("ft")

        if not os.path.exists(fpath):
            continue

        recs = read_fasta_records(fpath, max_bp=25_000_000)
        seqs = list(recs.values())
        tot_bp = sum(len(s) for s in seqs)
        ks, S_emp, S_m1, n_kept, n_tot, gc = compute_clean_welch(seqs, W=2048, hop=512)
        if n_kept < 25:
            print(f"  [{idx:02d}] SKIP {lbl} (n_kept={n_kept})")
            continue
        res = analyze_helical_band(ks, S_emp, S_m1, W=2048)

        row = {
            "id": gid, "label": lbl, "domain": dom, "clade": clade,
            "his": his, "temp": temp, "acc": entry.get("acc", ""),
            "size_mb": round(tot_bp / 1e6, 3), "gc_pct": round(gc, 2),
            "n_win_kept": n_kept, "kept_pct": round(100.0 * n_kept / max(n_tot, 1), 1),
            "P_ws": round(res["P_ws"], 3), "ws_pct": round(res["ws_pct"], 2), "z_ws": round(res["z_ws"], 2),
            "P_ry": round(res["P_ry"], 3), "ry_pct": round(res["ry_pct"], 2), "z_ry": round(res["z_ry"], 2),
            "km_pct": round(res["km_pct"], 2),
            "ws_10": round(res["ws_10"], 2), "ws_11": round(res["ws_11"], 2),
            "ry_10": round(res["ry_10"], 2), "ry_11": round(res["ry_11"], 2),
            "dAT": round(res["dAT"], 5), "dGC": round(res["dGC"], 5), "dAG": round(res["dAG"], 5),
            "dom_mode": res["dom"],
            # Annotation-dependent fields
            "n_cds": np.nan, "shuf_ws10": np.nan, "dWS10": np.nan, "dWS10_sd": np.nan,
            "syn_share_pct": np.nan, "shuf_ws11": np.nan, "dWS11": np.nan,
            "shuf_ry_pct": np.nan, "ry_retained_pct": np.nan,
            "pos1_ws10": np.nan, "pos2_ws10": np.nan, "pos3_ws10": np.nan,
            "pos1_ws11": np.nan, "pos2_ws11": np.nan, "pos3_ws11": np.nan,
            "intg_kb": np.nan, "intg_dR10": np.nan, "intg_hel_ac": np.nan,
        }

        # Run synonymous shuffle + codon pos1/2/3 + intergenic on annotated single-chromosome prokaryotes & viruses
        if ftpath and os.path.exists(ftpath) and dom in ("Archaea", "Virus", "Bacteria"):
            if ftpath.endswith(".ft"):
                cds_map, _ = parse_ft_features(ftpath)
            else:
                cds_map = parse_gff_cds(ftpath)

            # Match primary chromosome
            main_id = list(recs.keys())[0]
            seq0 = recs[main_id]
            cds_list = cds_map.get(main_id, [])
            if not cds_list and cds_map:
                # Fallback to largest CDS list in file
                cds_list = max(cds_map.values(), key=len)

            if len(cds_list) >= 100:
                # 3 independent synonymous-shuffle replicates for tight precision
                s_ws10, s_ws11, s_ry = [], [], []
                mask0 = None
                n_shuf0 = 0
                for rep in range(3):
                    shuf_seq, mask, n_shuf = synonymous_shuffle_genome(seq0, cds_list, rng)
                    if rep == 0:
                        mask0, n_shuf0 = mask, n_shuf
                    ks_s, S_s, Sm1_s, _, _, _ = compute_clean_welch([shuf_seq], W=2048, hop=512)
                    rs = analyze_helical_band(ks_s, S_s, Sm1_s, W=2048)
                    s_ws10.append(rs["ws_10"])
                    s_ws11.append(rs["ws_11"])
                    s_ry.append(rs["ry_pct"])

                sh_w10 = float(np.mean(s_ws10))
                sh_w11 = float(np.mean(s_ws11))
                sh_ry = float(np.mean(s_ry))
                dw10 = res["ws_10"] - sh_w10
                dw11 = res["ws_11"] - sh_w11

                row["n_cds"] = n_shuf0
                row["shuf_ws10"] = round(sh_w10, 2)
                row["dWS10"] = round(dw10, 2)
                row["dWS10_sd"] = round(float(np.std(s_ws10)), 2)
                if res["ws_10"] > 8.0:
                    row["syn_share_pct"] = round(100.0 * dw10 / res["ws_10"], 1)
                row["shuf_ws11"] = round(sh_w11, 2)
                row["dWS11"] = round(dw11, 2)
                row["shuf_ry_pct"] = round(sh_ry, 2)
                if res["ry_pct"] > 8.0:
                    row["ry_retained_pct"] = round(100.0 * sh_ry / res["ry_pct"], 1)

                # Codon-position-resolved WS helical power (pos1, pos2, pos3)
                cp, n_cw = codon_position_ws_helical(seq0, cds_list, W_cod=256, hop_cod=128)
                if cp is not None:
                    for k_cp, v_cp in cp.items():
                        row[k_cp] = round(v_cp, 2)

                # Pure intergenic helical autocorrelation
                if mask0 is not None:
                    ig, ig_bp = intergenic_ws_autocorr(seq0, mask0)
                    row["intg_kb"] = round(ig_bp / 1000.0, 1)
                    if ig is not None:
                        row["intg_dR10"] = round(ig["dR10"], 5)
                        row["intg_hel_ac"] = round(ig["hel_ac"], 5)

        rows.append(row)
        curves[gid] = {
            "label": lbl, "domain": dom, "clade": clade, "his": his, "temp": temp,
            "gc_pct": round(gc, 2), "ws_curve": res["ws_curve"], "ry_curve": res["ry_curve"],
        }
        dw_str = f"dWS10={row['dWS10']:+5.1f} pos3={row['pos3_ws10']:+5.1f}" if not pd.isna(row["dWS10"]) else ""
        print(f"  [{idx:02d}/{len(manifest)}] {lbl:<20} {clade:<12} GC={gc:4.1f}% "
              f"P_WS={res['P_ws']:5.2f} WS10={res['ws_10']:+5.1f}% RY={res['ry_pct']:+5.1f}% {dw_str}")

    df = pd.DataFrame(rows)
    df.to_csv("paper16/results/master_metrics.csv", index=False)
    with open("paper16/results/spectral_curves.json", "w") as f:
        json.dump(curves, f, indent=2)

    # Generate concise stage2 summary report
    lines = []
    lines.append(f"=== PAPER 16 STAGE 2 SUMMARY (N={len(df)} genomes, elapsed={time.time()-t0:.1f}s) ===\n")
    for dom in ["Archaea", "Virus", "Bacteria", "Eukarya", "Alveolata"]:
        sub = df[df["domain"] == dom]
        if sub.empty:
            continue
        lines.append(f"\n--- {dom.upper()} (n={len(sub)}) ---")
        grp = sub.groupby("clade").agg(
            n=("ws_10", "count"),
            gc_mean=("gc_pct", "mean"),
            P_ws_med=("P_ws", "median"),
            WS10_mean=("ws_10", "mean"),
            WS10_med=("ws_10", "median"),
            WS11_mean=("ws_11", "mean"),
            RY_mean=("ry_pct", "mean"),
            dWS10_mean=("dWS10", "mean"),
            pos1_mean=("pos1_ws10", "mean"),
            pos2_mean=("pos2_ws10", "mean"),
            pos3_mean=("pos3_ws10", "mean"),
            ry_ret_mean=("ry_retained_pct", "mean"),
        ).round(2)
        lines.append(grp.to_string())

    # Key non-parametric tests
    arch = df[df["domain"] == "Archaea"]
    wrap_strict = arch[arch["clade"].isin(["Asgard", "Eury-H+", "Eury-Dbl", "Kor-H+", "DPANN-H+"])]
    nowrap_strict = arch[arch["clade"].isin(["Cren-H-", "Thermopl-H-", "Halo-Min", "Thaum-TACK"])]
    wrap_incl_thm = arch[arch["clade"].isin(["Asgard", "Eury-H+", "Eury-Dbl", "Kor-H+", "DPANN-H+", "Thaum-TACK"])]
    nowrap_excl_thm = arch[arch["clade"].isin(["Cren-H-", "Thermopl-H-", "Halo-Min"])]

    lines.append("\n\n=== NON-PARAMETRIC MANN-WHITNEY TESTS ===")
    for desc, a, b in [
        ("Archaea WS10%: Bulk-Wrap (excl Thaum) vs No-Wrap (incl Thaum)", wrap_strict["ws_10"], nowrap_strict["ws_10"]),
        ("Archaea WS10%: Histone+ (incl Thaum) vs Loss/No-H (excl Thaum)", wrap_incl_thm["ws_10"], nowrap_excl_thm["ws_10"]),
        ("Archaea dWS10 (Synonymous!): Bulk-Wrap vs No-Wrap", wrap_strict["dWS10"].dropna(), nowrap_strict["dWS10"].dropna()),
        ("Archaea pos3_ws10 (Wobble!): Bulk-Wrap vs No-Wrap", wrap_strict["pos3_ws10"].dropna(), nowrap_strict["pos3_ws10"].dropna()),
        ("Within-Euryarchaeota Loss WS10%: Eury-H+/Dbl vs Thermopl+Halo",
         arch[arch["clade"].isin(["Eury-H+", "Eury-Dbl"])]["ws_10"],
         arch[arch["clade"].isin(["Thermopl-H-", "Halo-Min"])]["ws_10"]),
        ("2x2 Refutation WS10%: Mesophile Asgard+Eury-H+ vs Hyperthermophile Cren-H-",
         arch[(arch["clade"].isin(["Asgard", "Eury-H+"])) & (arch["temp"] == "Meso")]["ws_10"],
         arch[(arch["clade"] == "Cren-H-") & (arch["temp"] == "Hyper")]["ws_10"]),
        ("Giant Viruses WS10%: GV-H+ vs GV-H-",
         df[df["clade"] == "GV-H+"]["ws_10"], df[df["clade"] == "GV-H-"]["ws_10"]),
    ]:
        if len(a) >= 2 and len(b) >= 2:
            u, p = mannwhitneyu(a, b, alternative="two-sided")
            lines.append(f"  {desc}:\n    n1={len(a)} (med={a.median():+.1f}%, mean={a.mean():+.1f}%) vs "
                         f"n2={len(b)} (med={b.median():+.1f}%, mean={b.mean():+.1f}%) -> U={u:.1f}, p={p:.3e}")

    report = "\n".join(lines)
    with open("paper16/results/stage2_summary.txt", "w") as f:
        f.write(report + "\n")
    print("\n" + report)


if __name__ == "__main__":
    main()
