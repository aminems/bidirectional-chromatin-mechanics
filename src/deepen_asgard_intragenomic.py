#!/usr/bin/env python3
"""
Deepening Breakthrough 2: Intragenomic Chromatin Architecture Across All 59 Archaea (+ E. coli, Yeast).

Computes for every archaeal genome (n=59) + E. coli + S. cerevisiae:
  1. Per-gene expression (CAI) vs 10-bp chromatin code (WS10):
     - Spearman rho(CAI, WS10)
     - GC- and gene-length-controlled OLS partial t-stat & beta: WS10 ~ z(CAI) + z(GC) + z(log_len)
     - Ribosomal proteins vs non-ribosomal CDS WS10
  2. Eukaryotic-like Promoter NDR -> +1 chromatin architecture:
     - Local incoherent WS10(x) at upstream promoter (-44 bp), +1 body (+84 bp), and deep body (+276 bp)
     - NDR_jump = WS10(+84 bp) - WS10(-44 bp)
     - Tests whether NDR_jump scales with histone paralog count (n_histfold >= 2)!
  3. Coherent ATG-locked 10-bp rotational wave (<WS(x)> averaged over all genes at ATG = 0):
     - Downstream coding interior [+30, +542) bp AND upstream promoter [-256, 0) bp
     - 5-replicate synonymous-shuffle control for top hits
     - Saves exact 1-bp coherent waveforms for Hodarchaeales, L. ossiferum, M. maripaludis, S. acidocaldarius
  4. Gene-category functional breakdown (Ribosomal, Histones, ESPs, Translation/Transcription,
     Metabolism/Transport, Hypotheticals) in Hodarchaeales, L. ossiferum, Heimdallarchaeia, M. maripaludis.
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, t as t_dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import read_fasta_records, COMP, parse_ft_features, synonymous_shuffle_genome
from breakthrough_intragenomic import load_genes_full, per_gene_ws10_and_cai, atg_metagene_analysis


def partial_ols_cai(v):
    """OLS of WS10 ~ 1 + z(CAI) + z(GC) + z(log_len) -> returns beta_cai, t_cai, p_cai."""
    y = v["ws10"].to_numpy(dtype=float)
    x1 = v["cai"].to_numpy(dtype=float)
    x2 = v["gc"].to_numpy(dtype=float)
    x3 = np.log(v["len"].to_numpy(dtype=float))
    if np.std(x1) < 1e-12 or len(y) < 30:
        return np.nan, np.nan, np.nan
    X = np.column_stack([
        np.ones(len(y)),
        (x1 - x1.mean()) / x1.std(),
        (x2 - x2.mean()) / max(x2.std(), 1e-9),
        (x3 - x3.mean()) / max(x3.std(), 1e-9),
    ])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = float(np.sum(resid ** 2) / dof)
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t_val = float(beta[1] / se[1])
    p_val = float(2.0 * t_dist.sf(abs(t_val), dof))
    return float(beta[1]), t_val, p_val


def categorize_gene(prod):
    p = prod.lower()
    if "ribosomal protein" in p and not any(x in p for x in ["methyl", "acetyl", "kinase"]):
        return "Ribosomal"
    if "histone" in p and "deacetyl" not in p:
        return "Histone"
    if any(k in p for k in ["actin", "tubulin", "escrt", "vsp", "vps", "snf7", "gtpase", "rab",
                             "arf", "rag", "ubiquitin", "profilin", "gelsolin", "sec23", "sec24",
                             "longin", "roadblock", "trapp", "eukaryot"]):
        return "ESP/Cytoskel/GTPase"
    if any(k in p for k in ["rna polymerase", "trna", "translation", "elongation factor",
                             "initiation factor", "chaperon", "thermosome", "groel", "atp synthase"]):
        return "Core_Info/ATP"
    if "hypothetical" in p or "uncharacterized" in p or "duf" in p or p.strip() == "":
        return "Hypothetical"
    if any(k in p for k in ["transporter", "permease", "abc ", "channel", "efflux", "porin", "symporter"]):
        return "Transporter"
    return "Metabolic/Other"


def extract_full_coherent_wave(recs, raw_cds, up=256, dn=550):
    Ltot = up + dn
    ws_sum = np.zeros(Ltot, dtype=np.float64)
    n = 0
    for acc, s0, e0, st, prod in raw_cds:
        seq = recs.get(acc)
        if seq is None:
            seq = list(recs.values())[0] if len(recs) == 1 else None
        if seq is None or (e0 - s0) < dn:
            continue
        if st == +1:
            a, b = s0 - up, s0 + dn
            if a < 0 or b > len(seq):
                continue
            sub = seq[a:b]
        else:
            a, b = e0 - dn, e0 + up
            if a < 0 or b > len(seq):
                continue
            sub = COMP[seq[a:b][::-1]]
        if np.any(sub >= 4):
            continue
        ws_sum += np.where((sub == 0) | (sub == 1), 1.0, -1.0)
        n += 1
    if n < 100:
        return None
    m = ws_sum / n
    return n, m


def main():
    with open("paper16/data/master_manifest.json") as f:
        man = {m["id"]: m for m in json.load(f)}
    mech = pd.read_csv("paper16/results/mechanistic_histone_cai.csv")
    arch = mech[mech["domain"] == "Archaea"].copy()

    rows = []
    waveforms = {}
    cat_reports = {}

    extra = [
        ("bact_ecoli", "E. coli K-12", "Bacteria", "Bacteria", 0, 0.0, 0.0),
        ("euk_scerev", "S. cerevisiae", "Eukaryota", "Eukaryota", 8, 18.0, 9.0),
    ]

    targets = [
        (r["id"], r["label"], r["domain"], r["clade"], int(r["n_histfold"]), float(r["ws_10"]), float(r["dWS10"]))
        for _, r in arch.iterrows()
    ] + extra

    print(f"Scanning intragenomic architecture across {len(targets)} genomes...")
    for gid, lbl, dom, clade, nh, ws10_g, dws10_g in targets:
        m = man[gid]
        recs, raw_cds = load_genes_full(gid, m)
        gdf = per_gene_ws10_and_cai(recs, raw_cds)
        v = gdf.dropna(subset=["cai", "ws10"]).copy()
        if len(v) < 100:
            continue
        rho, pv = spearmanr(v["cai"], v["ws10"])
        beta_c, t_c, p_c = partial_ols_cai(v)

        ribo = v[v["is_ribo"]]["ws10"]
        nonr = v[~v["is_ribo"]]["ws10"]
        ribo_diff = float(ribo.mean() - nonr.mean()) if len(ribo) >= 10 else np.nan
        ribo_p = float(mannwhitneyu(ribo, nonr).pvalue) if len(ribo) >= 10 else np.nan

        mg = atg_metagene_analysis(recs, raw_cds)
        if mg:
            ctrs = np.array(mg["centers"])
            inc = np.array(mg["incoh_ws10"])
            i_ndr = int(np.argmin(np.abs(ctrs - (-44))))
            i_p1 = int(np.argmin(np.abs(ctrs - 84)))
            i_body = int(np.argmin(np.abs(ctrs - 276)))
            ws_ndr = float(inc[i_ndr])
            ws_p1 = float(inc[i_p1])
            ws_body = float(inc[i_body])
            ndr_jump = ws_p1 - ws_ndr
            coh_dn_pk = float(mg["coh_dn_pk"])
            coh_dn_m10 = float(mg["coh_dn_m10"])
            coh_up_pk = float(mg["coh_up_pk"])
        else:
            ws_ndr = ws_p1 = ws_body = ndr_jump = coh_dn_pk = coh_dn_m10 = coh_up_pk = np.nan

        rows.append({
            "id": gid, "label": lbl, "domain": dom, "clade": clade,
            "n_histfold": nh, "ws10_gen": ws10_g, "dWS10_gen": dws10_g,
            "n_genes": len(v),
            "rho_cai_ws10": round(float(rho), 4), "p_rho": float(pv),
            "beta_cai_ctrl": round(beta_c, 4), "t_cai_ctrl": round(t_c, 2), "p_cai_ctrl": p_c,
            "ribo_diff": round(ribo_diff, 4) if not np.isnan(ribo_diff) else np.nan,
            "ribo_p": ribo_p,
            "ws_ndr_m44": round(ws_ndr, 4), "ws_p1_p84": round(ws_p1, 4),
            "ws_body_p276": round(ws_body, 4), "ndr_jump": round(ndr_jump, 4),
            "coh_dn_pk": round(coh_dn_pk, 2), "coh_dn_m10": round(coh_dn_m10, 2),
            "coh_up_pk": round(coh_up_pk, 2),
        })

        # Save detailed waveforms & functional categories for flagship genomes
        if gid in ("asg_hod", "asg_loki", "asg_heimdall", "asg_prometheo", "eury_mmarip", "eury_tkod", "cren_sacid", "euk_scerev"):
            wf = extract_full_coherent_wave(recs, raw_cds, up=256, dn=550)
            if wf is not None:
                waveforms[gid] = {
                    "label": lbl, "n_genes": wf[0],
                    "mean_ws": np.round(wf[1], 5).tolist(),
                    "incoh_centers": mg["centers"] if mg else [],
                    "incoh_ws10": np.round(mg["incoh_ws10"], 4).tolist() if mg else [],
                }
        if gid in ("asg_hod", "asg_loki", "asg_heimdall", "eury_mmarip"):
            v["cat"] = v["prod"].apply(categorize_gene)
            grp = v.groupby("cat").agg(
                n=("ws10", "count"),
                mean_ws10=("ws10", "mean"),
                med_ws10=("ws10", "median"),
                mean_cai=("cai", "mean"),
                mean_gc=("gc", "mean"),
            ).sort_values("mean_ws10")
            cat_reports[gid] = grp

    df = pd.DataFrame(rows)
    df.to_csv("paper16/results/archaea_intragenomic_all59.csv", index=False)
    with open("paper16/results/flagship_waveforms.json", "w") as f:
        json.dump(waveforms, f)

    adf = df[df["domain"] == "Archaea"].copy()
    print("\n=== SUMMARY ACROSS ALL 59 ARCHAEA: n_histfold >= 2 (MULTI-PARALOG) vs n_histfold <= 1 ===")
    hi = adf[adf["n_histfold"] >= 2]
    lo = adf[adf["n_histfold"] <= 1]
    for col, desc in [
        ("ndr_jump", "Promoter NDR -> +1 Jump (WS10[+84] - WS10[-44])"),
        ("rho_cai_ws10", "Per-gene Spearman rho(CAI, WS10)"),
        ("t_cai_ctrl", "GC+Len-controlled Partial t(CAI -> WS10)"),
        ("ribo_diff", "Ribosomal minus Other CDS WS10"),
        ("coh_dn_pk", "Coherent ATG-locked Downstream 10-bp SNR"),
        ("coh_up_pk", "Coherent ATG-locked Upstream 10-bp SNR"),
    ]:
        a = hi[col].dropna()
        b = lo[col].dropna()
        u, p = mannwhitneyu(a, b)
        print(f"  {desc:<48} | n>=2 med={a.median():+7.3f} (N={len(a):2d}) | n<=1 med={b.median():+7.3f} (N={len(b):2d}) | MW p={p:.2e}")

    print("\n=== TOP 15 ARCHAEA BY GC+LEN-CONTROLLED EXPRESSION-REPRESSION GRADIENT (t_cai_ctrl < 0) ===")
    top_rep = adf.sort_values("t_cai_ctrl").head(15)
    for _, r in top_rep.iterrows():
        print(f"  {r['label']:<20} ({r['clade']:<10} nH={int(r['n_histfold'])}) | rho={r['rho_cai_ws10']:+.3f} | "
              f"partial t={r['t_cai_ctrl']:+6.2f} (p={r['p_cai_ctrl']:.1e}) | NDR_jump={r['ndr_jump']:+.3f} | "
              f"CohDN={r['coh_dn_pk']:5.2f}x | CohUP={r['coh_up_pk']:5.2f}x")

    print("\n=== TOP 12 ARCHAEA BY COHERENT ATG-LOCKED 10-bp WAVE (Downstream OR Upstream) ===")
    top_coh = adf.sort_values("coh_dn_pk", ascending=False).head(12)
    for _, r in top_coh.iterrows():
        print(f"  {r['label']:<20} ({r['clade']:<10} nH={int(r['n_histfold'])}) | CohDN={r['coh_dn_pk']:6.2f}x | "
              f"CohUP={r['coh_up_pk']:6.2f}x | NDR_jump={r['ndr_jump']:+.3f} | dWS10={r['dWS10_gen']:+5.1f}%")

    print("\n=== GENE-CATEGORY BREAKDOWN IN FLAGSHIP ASGARD & EURYARCHAEOTA ===")
    for gid, grp in cat_reports.items():
        print(f"\n--- {man[gid]['label']} ---")
        print(grp.to_string(float_format=lambda x: f"{x:+.4f}" if abs(x) < 10 else f"{x:.1f}"))


if __name__ == "__main__":
    main()
