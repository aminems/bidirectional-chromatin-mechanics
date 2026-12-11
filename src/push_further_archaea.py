#!/usr/bin/env python3
"""
Paper 16 Deep Mechanistic Validation Suite (push_further_archaea.py):
Executes five referee-proof mechanistic analyses directly from local data (zero hardcoded literals),
logs all numerical results to results/push_further_archaea.json, and renders the 4-panel
publication figure figures/fig9_deep_mechanistic_validation.{pdf,png} strictly from that JSON.

Analyses:
  1. Leave-One-Clade-Out (LOCO) GTDB r226 ar53 PGLS robustness (Pagel-lambda & OU+nugget)
     for log1p(n_hist_pfam) and 1[n_hist_pfam >= 2] -> WS10 & dWS10 (Hyper + GC% controlled).
  2. Histone Tail Length & Domain Architecture GTDB r226 PGLS test (all Pfam & canonical
     PF00125/PF00808 tails, basic N-terminal tails, and fused doublets above paralog dosage).
  3. 18-Amino-Acid-Family Synonymous Codon Dissection across 8 representative genomes
     (Crown Asgard, Euryarchaeota H+, Bdellovibrionota sheathing, and P. falciparum spliced CDS),
     including single-family ablation, 2/3-fold vs 4/6-fold wobble classes, concordant-sign
     binomial test, effective family count N_eff, and correlation with proteome AA abundance.
  4. All-38-Bacteria Specificity (GC-controlled OLS) & Prespecified Joint Quadrant-IV
     Classifier (-WS10, -Jump, +t_CAI; unweighted z-score, LOO z-score, scale-free rank-sum,
     and strict Quadrant-IV Fisher test) separating Bdellovibrionota from the 4 overlapping taxa.
  5. High-Resolution Rotational Phasing Diagnostic on Kaplan et al. (2009) Yeast MNase-seq
     (in vitro GSM351491 & in vivo YPD GSM351492): tests both dyad-peak coherent 10.2-bp
     WS vs RY oscillation and 147-bp core incoherent power, honestly reporting outcomes and
     quantifying the coverage-smoothing plateau jitter.

Usage:
  python src/push_further_archaea.py            # Run all 5 analyses + save JSON + render Fig 9
  python src/push_further_archaea.py --plot-only # Re-render Fig 9 strictly from saved JSON
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import (
    binomtest,
    chi2,
    fisher_exact,
    mannwhitneyu,
    pearsonr,
    spearmanr,
    t as t_dist,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from spectral_core import (
    AA2ID,
    AAS,
    CODON2AA,
    CODON_TABLE_11,
    COMP,
    STOP_ID,
    analyze_helical_band,
    compute_clean_welch,
    parse_ft_features,
    read_fasta_records,
)
from run_pgls import fit_pgls
from upgrade_pgls_k2p import fit_pgls_ou
from run_gtdb_pgls import (
    compute_vcv_and_patristic,
    index_leaves_and_depths,
    parse_newick,
)
from investigate_step4 import parse_gff_cds_exons


def pjoin(*parts):
    """Resolve paths relative to paper16 root (works inside monorepo and standalone release_repo)."""
    cand = os.path.join(ROOT, *parts)
    if os.path.exists(cand):
        return cand
    parent_cand = os.path.join(os.path.dirname(ROOT), *parts)
    if os.path.exists(parent_cand):
        return parent_cand
    return cand


def resolve_manifest_path(raw_path):
    """Resolve a path recorded in master_manifest.json from either monorepo or paper16 root."""
    if not raw_path:
        return None
    if os.path.exists(raw_path):
        return raw_path
    # Strip leading paper16/ if running inside paper16 or release_repo
    rel = raw_path[len("paper16/"):] if raw_path.startswith("paper16/") else raw_path
    c1 = os.path.join(ROOT, rel)
    if os.path.exists(c1):
        return c1
    c2 = os.path.join(os.path.dirname(ROOT), raw_path)
    if os.path.exists(c2):
        return c2
    return raw_path


def _clean_pgls_entry(r, pred_idx=1):
    """Extract clean scalar statistics for predictor column pred_idx from a PGLS result dict."""
    beta = float(r["beta"][pred_idx])
    se = float(r["se"][pred_idx])
    tval = float(r["t"][pred_idx])
    pval = float(r["p"][pred_idx])
    out = {
        "beta": beta,
        "se": se,
        "ci95_lo": beta - 1.96 * se,
        "ci95_hi": beta + 1.96 * se,
        "t": tval,
        "p": pval,
        "loglik": float(r["loglik"]),
    }
    if "r2" in r:
        out["r2_gls"] = float(r["r2"])
    if "lambda" in r:
        out["lambda"] = float(r["lambda"])
    if "alpha" in r:
        out["alpha"] = float(r["alpha"])
    if "rho" in r:
        out["rho"] = float(r["rho"])
    return out


# ==============================================================================
# ANALYSIS 1: Leave-One-Clade-Out (LOCO) GTDB r226 ar53 PGLS Robustness
# ==============================================================================
def run_analysis1_loco_pgls(sub_uniq, leaves):
    print("=" * 96)
    print("ANALYSIS 1: LEAVE-ONE-CLADE-OUT (LOCO) GTDB r226 ar53 PGLS ROBUSTNESS")
    print("=" * 96)

    clade_drops = [
        ("Full (all clades)",     "None",               np.ones(len(sub_uniq), dtype=bool)),
        ("Drop Asgard",           "Asgard",             sub_uniq["clade"] != "Asgard"),
        ("Drop Eury-Wrap",        "Eury-H+/Dbl",        ~sub_uniq["clade"].isin(["Eury-H+", "Eury-Dbl"])),
        ("Drop All Euryarchaeota","All Euryarchaeota",  ~sub_uniq["clade"].isin(["Eury-H+", "Eury-Dbl", "Halo-Min", "Thermopl-H-"])),
        ("Drop Crenarchaeota",    "Cren-H-",            sub_uniq["clade"] != "Cren-H-"),
        ("Drop Thaumarchaeota",   "Thaum-TACK",         sub_uniq["clade"] != "Thaum-TACK"),
        ("Drop Thermoplasmatales","Thermopl-H-",        sub_uniq["clade"] != "Thermopl-H-"),
        ("Drop Halobacteria",     "Halo-Min",           sub_uniq["clade"] != "Halo-Min"),
    ]

    rows = []
    for label, dropped, mask in clade_drops:
        df = sub_uniq[mask].reset_index(drop=True)
        n_dropped = int((~mask).sum())
        V, D = compute_vcv_and_patristic([leaves[a] for a in df["gtdb_leaf"]])
        is_hyper = (df["temp"] == "Hyper").astype(float).to_numpy()
        gc = df["gc_pct"].to_numpy()
        log_pfam = np.log1p(df["n_hist_pfam"].fillna(0).to_numpy())
        ge2_pfam = (df["n_hist_pfam"].fillna(0) >= 2).astype(float).to_numpy()

        rec = {
            "subset": label,
            "dropped_clade": dropped,
            "n_tips": int(len(df)),
            "n_dropped": n_dropped,
            "models": {},
        }
        for pred_name, pred_vec in [("log1p_n_hist_pfam", log_pfam), ("ge2_n_hist_pfam", ge2_pfam)]:
            X = np.column_stack([np.ones(len(df)), pred_vec, is_hyper, gc])
            rec["models"][pred_name] = {}
            for targ in ["ws_10", "dWS10"]:
                y = df[targ].to_numpy()
                r_ols = fit_pgls(y, X, V, lam=0.0)
                r_lam = fit_pgls(y, X, V, lam=None)
                r_ou = fit_pgls_ou(y, X, D)
                rec["models"][pred_name][targ] = {
                    "ols": _clean_pgls_entry(r_ols, 1),
                    "pagel_ml": _clean_pgls_entry(r_lam, 1),
                    "ou_ml": _clean_pgls_entry(r_ou, 1),
                }
        rows.append(rec)

        m_ws = rec["models"]["log1p_n_hist_pfam"]["ws_10"]
        m_dw = rec["models"]["log1p_n_hist_pfam"]["dWS10"]
        print(
            f"  {label:<24} (n={len(df):2d}, -{n_dropped:2d}) | "
            f"WS10 Pagel b={m_ws['pagel_ml']['beta']:+5.2f} (p={m_ws['pagel_ml']['p']:.2e}) "
            f"OU b={m_ws['ou_ml']['beta']:+5.2f} (p={m_ws['ou_ml']['p']:.2e}) | "
            f"dWS10 Pagel b={m_dw['pagel_ml']['beta']:+5.2f} (p={m_dw['pagel_ml']['p']:.2e}) "
            f"OU b={m_dw['ou_ml']['beta']:+5.2f} (p={m_dw['ou_ml']['p']:.2e})"
        )

    loco_only = [r for r in rows if r["dropped_clade"] != "None"]
    max_p_ws_pagel = max(r["models"]["log1p_n_hist_pfam"]["ws_10"]["pagel_ml"]["p"] for r in loco_only)
    max_p_ws_ou = max(r["models"]["log1p_n_hist_pfam"]["ws_10"]["ou_ml"]["p"] for r in loco_only)
    max_p_dw_pagel = max(r["models"]["log1p_n_hist_pfam"]["dWS10"]["pagel_ml"]["p"] for r in loco_only)
    max_p_dw_ou = max(r["models"]["log1p_n_hist_pfam"]["dWS10"]["ou_ml"]["p"] for r in loco_only)
    min_b_ws_pagel = min(r["models"]["log1p_n_hist_pfam"]["ws_10"]["pagel_ml"]["beta"] for r in loco_only)
    max_b_ws_pagel = max(r["models"]["log1p_n_hist_pfam"]["ws_10"]["pagel_ml"]["beta"] for r in loco_only)
    min_b_dw_pagel = min(r["models"]["log1p_n_hist_pfam"]["dWS10"]["pagel_ml"]["beta"] for r in loco_only)
    max_b_dw_pagel = max(r["models"]["log1p_n_hist_pfam"]["dWS10"]["pagel_ml"]["beta"] for r in loco_only)

    return {
        "n_unique_tips_full": int(len(sub_uniq)),
        "clade_counts": {str(k): int(v) for k, v in sub_uniq["clade"].value_counts().items()},
        "subsets": rows,
        "summary": {
            "all_loco_survive_p005": bool(max(max_p_ws_pagel, max_p_ws_ou, max_p_dw_pagel, max_p_dw_ou) < 0.005),
            "max_p_ws10_pagel": float(max_p_ws_pagel),
            "max_p_ws10_ou": float(max_p_ws_ou),
            "max_p_dws10_pagel": float(max_p_dw_pagel),
            "max_p_dws10_ou": float(max_p_dw_ou),
            "beta_range_ws10_pagel": [float(min_b_ws_pagel), float(max_b_ws_pagel)],
            "beta_range_dws10_pagel": [float(min_b_dw_pagel), float(max_b_dw_pagel)],
        },
    }


# ==============================================================================
# ANALYSIS 2: Histone Tail Length & Domain Architecture Test (GTDB PGLS)
# ==============================================================================
def run_analysis2_tail_architecture(sub_uniq, leaves):
    print("\n" + "=" * 96)
    print("ANALYSIS 2: HISTONE TAIL LENGTH & DOMAIN ARCHITECTURE (GTDB r226 PGLS)")
    print("=" * 96)

    s2_path = pjoin("supplement", "Table_S2_pfam_hmmer_histone_inventory.csv")
    if not os.path.exists(s2_path):
        s2_path = pjoin("results", "pfam_hmmer_hits_tableS2.csv")
    s2 = pd.read_csv(s2_path)
    a2 = s2[s2["domain"] == "Archaea"].copy()
    a2["tail_aa"] = np.maximum(0, a2["aa_len"] - 65 * a2["n_domains"])
    a2["nterm_kr25"] = a2["aa_seq"].fillna("").apply(lambda s: sum(1 for ch in s[:25] if ch in ("K", "R")))

    # Canonical core histones: PF00125 or PF00808, aa_len <= 180 (excludes 362-aa NFYB TF & 153-aa DUF1931)
    a2_can = a2[(a2["pfam_best"].isin(["PF00125", "PF00808"])) & (a2["aa_len"] <= 180)].copy()

    def agg_hits(df_h, pref):
        g = df_h.groupby("genome_id").agg(
            max_tail=("tail_aa", "max"),
            mean_tail=("tail_aa", "mean"),
            n_tailed_ge10=("tail_aa", lambda x: int((x >= 10).sum())),
            has_doublet=("n_domains", lambda x: int((x >= 2).any())),
            max_nterm_kr25=("nterm_kr25", "max"),
            max_aa_len=("aa_len", "max"),
        ).reset_index().rename(columns={"genome_id": "id"})
        g.columns = ["id"] + [f"{pref}_{c}" for c in g.columns[1:]]
        return g

    df2 = sub_uniq.merge(agg_hits(a2, "all"), on="id", how="left").merge(
        agg_hits(a2_can, "can"), on="id", how="left"
    )
    for col in [c for c in df2.columns if c.startswith("all_") or c.startswith("can_")]:
        df2[col] = df2[col].fillna(0.0)

    # Clade-level descriptive summary of canonical tail lengths & doublets
    clade_desc = {}
    for cl, grp in df2[df2["n_hist_pfam"] >= 1].groupby("clade"):
        clade_desc[str(cl)] = {
            "n_genomes": int(len(grp)),
            "median_max_tail_canon": float(grp["can_max_tail"].median()),
            "median_mean_tail_canon": float(grp["can_mean_tail"].median()),
            "n_with_tailed_ge10": int((grp["can_n_tailed_ge10"] >= 1).sum()),
            "n_with_doublet": int((grp["all_has_doublet"] >= 1).sum()),
            "median_max_nterm_kr25": float(grp["can_max_nterm_kr25"].median()),
        }

    out = {"clade_architecture_summary": clade_desc, "subsets": {}}

    for sub_key, mask in [
        ("all_archaea_n56", np.ones(len(df2), dtype=bool)),
        ("histone_pos_n38", df2["n_hist_pfam"].fillna(0) >= 1),
    ]:
        sub = df2[mask].reset_index(drop=True)
        Vs, Ds = compute_vcv_and_patristic([leaves[a] for a in sub["gtdb_leaf"]])
        is_hyper = (sub["temp"] == "Hyper").astype(float).to_numpy()
        gc = sub["gc_pct"].to_numpy()
        log_pfam = np.log1p(sub["n_hist_pfam"].fillna(0).to_numpy())
        X_base = np.column_stack([np.ones(len(sub)), log_pfam, is_hyper, gc])

        base_fits = {}
        for targ in ["ws_10", "dWS10"]:
            y = sub[targ].to_numpy()
            base_fits[targ] = {
                "pagel_ml": _clean_pgls_entry(fit_pgls(y, X_base, Vs, lam=None), 1),
                "ou_ml": _clean_pgls_entry(fit_pgls_ou(y, X_base, Ds), 1),
            }

        features = [
            ("log1p_max_tail_all",    "Max tail (all Pfam)",     np.log1p(sub["all_max_tail"].to_numpy())),
            ("log1p_max_tail_canon",  "Max tail (canonical)",    np.log1p(sub["can_max_tail"].to_numpy())),
            ("mean_tail_canon",       "Mean tail (canonical)",   sub["can_mean_tail"].to_numpy()),
            ("n_tailed_canon_ge10",   "N tailed (>=10 aa)",      sub["can_n_tailed_ge10"].to_numpy()),
            ("max_nterm_kr25_canon",  "N-term K+R (first 25aa)", sub["can_max_nterm_kr25"].to_numpy()),
            ("has_doublet",           "Fused doublet (2-dom)",   sub["all_has_doublet"].to_numpy()),
        ]

        feat_results = []
        print(f"\n  [{sub_key}] (n={len(sub)} unique GTDB tips):")
        for fkey, flbl, fvec in features:
            X = np.column_stack([X_base, fvec])
            entry = {"feature": fkey, "label": flbl, "targets": {}}
            for targ in ["ws_10", "dWS10"]:
                y = sub[targ].to_numpy()
                r_lam = fit_pgls(y, X, Vs, lam=None)
                r_ou = fit_pgls_ou(y, X, Ds)
                # Likelihood-ratio test vs base model (1 df)
                lrt_lam = max(0.0, 2.0 * (float(r_lam["loglik"]) - base_fits[targ]["pagel_ml"]["loglik"]))
                p_lrt_lam = float(chi2.sf(lrt_lam, df=1))
                lrt_ou = max(0.0, 2.0 * (float(r_ou["loglik"]) - base_fits[targ]["ou_ml"]["loglik"]))
                p_lrt_ou = float(chi2.sf(lrt_ou, df=1))
                entry["targets"][targ] = {
                    "pagel_ml": {
                        "dosage": _clean_pgls_entry(r_lam, 1),
                        "arch_feature": _clean_pgls_entry(r_lam, 4),
                        "lrt_stat": float(lrt_lam),
                        "lrt_p": p_lrt_lam,
                    },
                    "ou_ml": {
                        "dosage": _clean_pgls_entry(r_ou, 1),
                        "arch_feature": _clean_pgls_entry(r_ou, 4),
                        "lrt_stat": float(lrt_ou),
                        "lrt_p": p_lrt_ou,
                    },
                }
            feat_results.append(entry)
            dw_p = entry["targets"]["dWS10"]["pagel_ml"]
            dw_o = entry["targets"]["dWS10"]["ou_ml"]
            print(
                f"    {flbl:<24} | dWS10 Pagel: dosage t={dw_p['dosage']['t']:+5.2f} (p={dw_p['dosage']['p']:.1e}), "
                f"feat t={dw_p['arch_feature']['t']:+5.2f} (p={dw_p['arch_feature']['p']:.3f}, LRT p={dw_p['lrt_p']:.3f}) | "
                f"OU: feat t={dw_o['arch_feature']['t']:+5.2f} (p={dw_o['arch_feature']['p']:.3f})"
            )

        out["subsets"][sub_key] = {
            "n_tips": int(len(sub)),
            "base_model": base_fits,
            "architecture_tests": feat_results,
        }

    return out


# ==============================================================================
# ANALYSIS 3: 18-AA-Family Synonymous Codon Dissection (Zero-Artifact Proof)
# ==============================================================================
def _build_degen_groups():
    aa_to_cods = {}
    for cod, aa in CODON_TABLE_11.items():
        if aa != "*":
            aa_to_cods.setdefault(aa, []).append(cod)
    degen = sorted([aa for aa, cs in aa_to_cods.items() if len(cs) >= 2])
    two_three = sorted([aa for aa in degen if len(aa_to_cods[aa]) in (2, 3)])
    four_six = sorted([aa for aa in degen if len(aa_to_cods[aa]) in (4, 6)])
    return degen, two_three, four_six, aa_to_cods


def _prep_prok_cache(seq, cds_list):
    cache = []
    aa_counts = np.zeros(len(AAS), dtype=np.int64)
    w_counts = np.zeros(len(AAS), dtype=np.int64)
    for s, e, strand in cds_list:
        if s < 0 or e > len(seq) or (e - s) < 90 or (e - s) % 3 != 0:
            continue
        sub = seq[s:e]
        if np.any(sub >= 4):
            continue
        if strand == -1:
            sub = COMP[sub[::-1]]
        codons = sub.reshape(-1, 3).copy()
        c_idx = codons[:, 0].astype(np.int32) * 16 + codons[:, 1].astype(np.int32) * 4 + codons[:, 2].astype(np.int32)
        aa_ids = CODON2AA[c_idx]
        if np.any(aa_ids[:-1] == STOP_ID):
            continue
        is_w3 = (codons[:-1, 2] == 0) | (codons[:-1, 2] == 1)
        pos_by_aa = {}
        for aa_i in np.unique(aa_ids[:-1]):
            p = np.where(aa_ids[:-1] == aa_i)[0]
            if len(p) > 1:
                pos_by_aa[int(aa_i)] = p
            aa_counts[int(aa_i)] += len(p)
            w_counts[int(aa_i)] += int(np.sum(is_w3[p]))
        cache.append((s, e, strand, codons, pos_by_aa))
    return cache, aa_counts, w_counts


def _ablate_prok(seq, cache, aa_id_set, rng):
    out = seq.copy()
    for s, e, strand, codons, pos_by_aa in cache:
        shuf = None
        for aa in aa_id_set:
            p = pos_by_aa.get(aa)
            if p is not None:
                if shuf is None:
                    shuf = codons.copy()
                shuf[p] = codons[rng.permutation(p)]
        if shuf is not None:
            flat = shuf.ravel()
            if strand == -1:
                flat = COMP[flat[::-1]]
            out[s:e] = flat
    return out


def _prep_pfalc_spliced_cache(fasta_path, gff_path):
    recs = read_fasta_records(fasta_path, max_bp=30_000_000)
    gff = parse_gff_cds_exons(gff_path)
    chrs = sorted(recs.keys(), key=lambda k: len(recs[k]), reverse=True)[:14]
    cds_seqs = []
    cache = []
    aa_counts = np.zeros(len(AAS), dtype=np.int64)
    w_counts = np.zeros(len(AAS), dtype=np.int64)
    for c in chrs:
        seq = recs[c]
        for st, exs, _ in gff.get(c, []):
            parts = [seq[s0:e0] for s0, e0 in exs if 0 <= s0 < e0 <= len(seq)]
            if not parts:
                continue
            sub = np.concatenate(parts)
            if len(sub) < 2100 or len(sub) % 3 != 0 or np.any(sub >= 4):
                continue
            if st == -1:
                sub = COMP[sub[::-1]]
            codons = sub.reshape(-1, 3).copy()
            c_idx = codons[:, 0].astype(np.int32) * 16 + codons[:, 1].astype(np.int32) * 4 + codons[:, 2].astype(np.int32)
            aa_ids = CODON2AA[c_idx]
            if np.any(aa_ids[:-1] == STOP_ID):
                continue
            is_w3 = (codons[:-1, 2] == 0) | (codons[:-1, 2] == 1)
            pos_by_aa = {}
            for aa_i in np.unique(aa_ids[:-1]):
                p = np.where(aa_ids[:-1] == aa_i)[0]
                if len(p) > 1:
                    pos_by_aa[int(aa_i)] = p
                aa_counts[int(aa_i)] += len(p)
                w_counts[int(aa_i)] += int(np.sum(is_w3[p]))
            cds_seqs.append(sub)
            cache.append((codons, pos_by_aa))
    return cds_seqs, cache, aa_counts, w_counts


def _ablate_spliced(cache, aa_id_set, rng):
    out_list = []
    for codons, pos_by_aa in cache:
        shuf = None
        for aa in aa_id_set:
            p = pos_by_aa.get(aa)
            if p is not None:
                if shuf is None:
                    shuf = codons.copy()
                shuf[p] = codons[rng.permutation(p)]
        out_list.append(codons.ravel() if shuf is None else shuf.ravel())
    return out_list


def _ws10_from_seqs(seq_list, hop=512):
    ks, S, Sm1, _, _, _ = compute_clean_welch(seq_list, W=2048, hop=hop)
    return float(analyze_helical_band(ks, S, Sm1, W=2048)["ws_10"])


def run_analysis3_codon_family_dissection(n_reps=3):
    print("\n" + "=" * 96)
    print("ANALYSIS 3: 18-AA-FAMILY SYNONYMOUS CODON DISSECTION (ZERO-ARTIFACT PROOF)")
    print("=" * 96)

    degen, two_three, four_six, _ = _build_degen_groups()
    all_ids = [AA2ID[a] for a in degen]
    id_23 = [AA2ID[a] for a in two_three]
    id_46 = [AA2ID[a] for a in four_six]

    man = {m["id"]: m for m in json.load(open(pjoin("data", "master_manifest.json")))}
    targets = [
        ("asg_hod",        "Hodarchaeales",        "Asgard (Wrap)",    "prok",
         resolve_manifest_path(man["asg_hod"]["fasta"]), resolve_manifest_path(man["asg_hod"]["ft"])),
        ("asg_loki",       "L. ossiferum",         "Asgard (Wrap)",    "prok",
         resolve_manifest_path(man["asg_loki"]["fasta"]), resolve_manifest_path(man["asg_loki"]["ft"])),
        ("eury_mmarip",    "M. maripaludis",       "Eury-H+ (Wrap)",   "prok",
         resolve_manifest_path(man["eury_mmarip"]["fasta"]), resolve_manifest_path(man["eury_mmarip"]["ft"])),
        ("eury_pfur",      "P. furiosus",          "Eury-H+ (Wrap)",   "prok",
         resolve_manifest_path(man["eury_pfur"]["fasta"]), resolve_manifest_path(man["eury_pfur"]["ft"])),
        ("bdello_hmar",    "H. marinus SJ",        "Bdello (Sheath)",  "prok",
         pjoin("data", "bact_histone_ctrl", "sheath_hmarinus.fasta"),
         pjoin("data", "bact_histone_ctrl", "sheath_hmarinus.ft")),
        ("bdello_bstolpii","B. stolpii",           "Bdello (Sheath)",  "prok",
         pjoin("data", "bact_histone_ext", "bdello_bstolpii.fasta"),
         pjoin("data", "bact_histone_ext", "bdello_bstolpii.ft")),
        ("bdello_pstarrii","P. starrii",           "Bdello (Sheath)",  "prok",
         pjoin("data", "bact_histone_ext", "bdello_pstarrii.fasta"),
         pjoin("data", "bact_histone_ext", "bdello_pstarrii.ft")),
        ("alv_pfalc",      "P. falciparum (CDS)",  "Euk AT-Notch",     "spliced",
         resolve_manifest_path(man["alv_pfalc"]["fasta"]), resolve_manifest_path(man["alv_pfalc"]["ft"])),
    ]

    rng = np.random.default_rng(202604)
    genomes_out = []

    for gid, label, group, mode, fa_path, ann_path in targets:
        t0 = time.time()
        if mode == "prok":
            seq = max(read_fasta_records(fa_path).values(), key=len)
            cds = max(parse_ft_features(ann_path)[0].values(), key=len)
            cache, aa_cnt, w_cnt = _prep_prok_cache(seq, cds)
            w_real = _ws10_from_seqs([seq], hop=512)
            ablate_fn = lambda id_set: _ws10_from_seqs([_ablate_prok(seq, cache, id_set, rng)], hop=512)
            n_cds = len(cache)
        else:
            cds_seqs, cache, aa_cnt, w_cnt = _prep_pfalc_spliced_cache(fa_path, ann_path)
            w_real = _ws10_from_seqs(cds_seqs, hop=512)
            ablate_fn = lambda id_set: _ws10_from_seqs(_ablate_spliced(cache, id_set, rng), hop=512)
            n_cds = len(cache)

        w_all = float(np.mean([ablate_fn(all_ids) for _ in range(n_reps)]))
        d_all = float(w_real - w_all)
        w_23 = float(np.mean([ablate_fn(id_23) for _ in range(n_reps)]))
        d_23 = float(w_real - w_23)
        w_46 = float(np.mean([ablate_fn(id_46) for _ in range(n_reps)]))
        d_46 = float(w_real - w_46)

        per_aa = {}
        per_aa_frac = {}
        tot_codons = float(np.sum(aa_cnt))
        aa_freq = {}
        aa_wobble_var = {}
        for a in degen:
            aid = AA2ID[a]
            wa = float(np.mean([ablate_fn([aid]) for _ in range(n_reps)]))
            da = float(w_real - wa)
            per_aa[a] = da
            per_aa_frac[a] = float(da / d_all) if abs(d_all) > 1e-6 else 0.0
            f_a = float(aa_cnt[aid] / max(tot_codons, 1.0))
            p_w = float(w_cnt[aid] / max(aa_cnt[aid], 1))
            aa_freq[a] = f_a
            aa_wobble_var[a] = float(f_a * 4.0 * p_w * (1.0 - p_w))

        sgn = 1.0 if d_all >= 0 else -1.0
        n_conc = int(sum(1 for a in degen if per_aa[a] * sgn > 0))
        p_binom = float(binomtest(n_conc, len(degen), 0.5, alternative="greater").pvalue)
        pos_w = np.array([max(0.0, per_aa[a] * sgn) for a in degen], dtype=np.float64)
        p_norm = pos_w / max(float(np.sum(pos_w)), 1e-12)
        n_eff = float(1.0 / max(float(np.sum(p_norm ** 2)), 1e-12))

        top_a, top_v = max(per_aa.items(), key=lambda kv: kv[1] * sgn)
        top_share_pct = float(100.0 * top_v / d_all) if abs(d_all) > 1e-6 else 0.0
        signed_vec = np.array([per_aa[a] * sgn for a in degen])
        freq_vec = np.array([aa_freq[a] for a in degen])
        var_vec = np.array([aa_wobble_var[a] for a in degen])
        r_freq, p_freq = pearsonr(signed_vec, freq_vec)
        r_var, p_var = pearsonr(signed_vec, var_vec)

        rec = {
            "id": gid,
            "label": label,
            "group": group,
            "mode": mode,
            "n_cds": int(n_cds),
            "ws10_real": float(w_real),
            "ws10_shuf_all": float(w_all),
            "dWS10_all": float(d_all),
            "dWS10_2_3fold": float(d_23),
            "pct_2_3fold": float(100.0 * d_23 / d_all) if abs(d_all) > 1e-6 else 0.0,
            "dWS10_4_6fold": float(d_46),
            "pct_4_6fold": float(100.0 * d_46 / d_all) if abs(d_all) > 1e-6 else 0.0,
            "n_concordant_of_18": n_conc,
            "p_binom_concordant": p_binom,
            "n_eff_families": n_eff,
            "top_aa": top_a,
            "top_aa_delta": float(top_v),
            "top_aa_share_pct": top_share_pct,
            "r_delta_vs_aa_freq": float(r_freq),
            "p_delta_vs_aa_freq": float(p_freq),
            "r_delta_vs_wobble_var": float(r_var),
            "p_delta_vs_wobble_var": float(p_var),
            "per_aa_delta": per_aa,
            "per_aa_share_of_total": per_aa_frac,
            "per_aa_freq": aa_freq,
        }
        genomes_out.append(rec)
        print(
            f"  {label:<20} ({group:<15}, {time.time()-t0:4.1f}s) | "
            f"real={w_real:+6.2f}% dAll={d_all:+6.2f}% | 2/3f={rec['pct_2_3fold']:4.1f}% 4/6f={rec['pct_4_6fold']:4.1f}% | "
            f"conc={n_conc:2d}/18 (p={p_binom:.1e}) N_eff={n_eff:4.1f} top={top_a}({top_share_pct:4.1f}%) r(var)={r_var:+.2f}"
        )

    return {
        "degenerate_aas": degen,
        "two_three_fold_aas": two_three,
        "four_six_fold_aas": four_six,
        "n_reps": int(n_reps),
        "genomes": genomes_out,
    }


# ==============================================================================
# ANALYSIS 4: All-38-Bacteria Specificity & Prespecified Joint Quadrant-IV Classifier
# ==============================================================================
def _roc_curve_points(y_true, scores):
    """Exact ROC curve (FPR, TPR) and Mann-Whitney AUC."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    u, p = mannwhitneyu(pos, neg, alternative="greater")
    auc = float(u / (len(pos) * len(neg)))
    thresh = np.unique(s)[::-1]
    fprs = [0.0]
    tprs = [0.0]
    for th in thresh:
        tprs.append(float(np.mean(pos >= th)))
        fprs.append(float(np.mean(neg >= th)))
    fprs.append(1.0)
    tprs.append(1.0)
    return auc, float(p), fprs, tprs


def run_analysis4_bacteria_specificity():
    print("\n" + "=" * 96)
    print("ANALYSIS 4: ALL-38-BACTERIA SPECIFICITY & JOINT QUADRANT-IV CLASSIFIER")
    print("=" * 96)

    s1 = pd.read_csv(pjoin("supplement", "Table_S1_all_127_genomes.csv"))
    bact = s1[s1["domain"] == "Bacteria"].copy().reset_index(drop=True)
    bact["is_bdello"] = bact["clade"].str.contains("Bdello", na=False).astype(int)

    # 1. All-38 bacteria: WS10 alone AUC + exact GC-controlled OLS (WS10 ~ 1 + is_bdello + GC%)
    y38 = bact["is_bdello"].to_numpy()
    auc_ws38, p_ws38, fpr_ws38, tpr_ws38 = _roc_curve_points(y38, -bact["ws_10"].to_numpy())
    X38 = np.column_stack([np.ones(len(bact)), bact["is_bdello"].to_numpy(), bact["gc_pct"].to_numpy()])
    yv = bact["ws_10"].to_numpy()
    b, *_ = np.linalg.lstsq(X38, yv, rcond=None)
    res = yv - X38 @ b
    dof = len(bact) - 3
    se = np.sqrt(np.diag((np.sum(res ** 2) / dof) * np.linalg.inv(X38.T @ X38)))
    t_bd = float(b[1] / se[1])
    p_bd = float(2.0 * t_dist.sf(abs(t_bd), dof))
    t_gc = float(b[2] / se[2])
    p_gc = float(2.0 * t_dist.sf(abs(t_gc), dof))

    # Also test quadratic GC control
    X38q = np.column_stack([X38, bact["gc_pct"].to_numpy() ** 2])
    bq, *_ = np.linalg.lstsq(X38q, yv, rcond=None)
    resq = yv - X38q @ bq
    dofq = len(bact) - 4
    seq = np.sqrt(np.diag((np.sum(resq ** 2) / dofq) * np.linalg.inv(X38q.T @ X38q)))
    t_bdq = float(bq[1] / seq[1])
    p_bdq = float(2.0 * t_dist.sf(abs(t_bdq), dofq))

    print(
        f"  All 38 bacteria (7 Bdello vs 31 other): -WS10 AUC={auc_ws38:.4f} (p={p_ws38:.2e}) | "
        f"GC-ctrl OLS Bdello beta={b[1]:+.2f}% (t={t_bd:+.2f}, p={p_bd:.2e}; quad-GC beta={bq[1]:+.2f}%, p={p_bdq:.2e})"
    )

    # 2. All 32 annotated bacteria with WS10, ATG Jump, and t_CAI
    b_ann = bact.dropna(subset=["atg_jump", "t_cai_ctrl"]).copy().reset_index(drop=True)
    y32 = b_ann["is_bdello"].to_numpy()
    ws = b_ann["ws_10"].to_numpy()
    jp = b_ann["atg_jump"].to_numpy()
    tc = b_ann["t_cai_ctrl"].to_numpy()

    # Single features
    classifiers = {}
    for cname, sc in [
        ("neg_ws10_all38", None),
        ("neg_ws10_ann32", -ws),
        ("neg_jump_ann32", -jp),
        ("pos_tcai_ann32", +tc),
    ]:
        if sc is None:
            classifiers[cname] = {"n": int(len(bact)), "auc": auc_ws38, "p_mwu": p_ws38, "fpr": fpr_ws38, "tpr": tpr_ws38}
            continue
        auc, p, fpr, tpr = _roc_curve_points(y32, sc)
        classifiers[cname] = {"n": int(len(b_ann)), "auc": auc, "p_mwu": p, "fpr": fpr, "tpr": tpr}

    # Prespecified unweighted joint z-scores (zero fitted weights!)
    z_ws = -(ws - ws.mean()) / ws.std(ddof=1)
    z_jp = -(jp - jp.mean()) / jp.std(ddof=1)
    z_tc = +(tc - tc.mean()) / tc.std(ddof=1)
    joint_z2 = (z_ws + z_jp) / 2.0
    joint_z3 = (z_ws + z_jp + z_tc) / 3.0

    # Strict Leave-One-Out standardized joint z-score (mean/sd computed strictly excluding genome i)
    loo_z3 = np.zeros(len(b_ann), dtype=np.float64)
    loo_z2 = np.zeros(len(b_ann), dtype=np.float64)
    for i in range(len(b_ann)):
        m = np.arange(len(b_ann)) != i
        zw_i = -(ws[i] - ws[m].mean()) / ws[m].std(ddof=1)
        zj_i = -(jp[i] - jp[m].mean()) / jp[m].std(ddof=1)
        zt_i = +(tc[i] - tc[m].mean()) / tc[m].std(ddof=1)
        loo_z2[i] = 0.5 * (zw_i + zj_i)
        loo_z3[i] = (zw_i + zj_i + zt_i) / 3.0

    # Prespecified scale-free unweighted rank-sum (immune to single-axis outliers like M. aeruginosavorus & Synechocystis)
    r_ws = pd.Series(-ws).rank().to_numpy() / len(b_ann)
    r_jp = pd.Series(-jp).rank().to_numpy() / len(b_ann)
    r_tc = pd.Series(+tc).rank().to_numpy() / len(b_ann)
    joint_rank2 = (r_ws + r_jp) / 2.0
    joint_rank3 = (r_ws + r_jp + r_tc) / 3.0

    for cname, sc in [
        ("joint_z2_ws_jump", joint_z2),
        ("joint_z3_ws_jump_tcai", joint_z3),
        ("loo_joint_z2", loo_z2),
        ("loo_joint_z3", loo_z3),
        ("joint_rank2_ws_jump", joint_rank2),
        ("joint_rank3_ws_jump_tcai", joint_rank3),
    ]:
        auc, p, fpr, tpr = _roc_curve_points(y32, sc)
        classifiers[cname] = {"n": int(len(b_ann)), "auc": auc, "p_mwu": p, "fpr": fpr, "tpr": tpr}
        print(f"  Classifier {cname:<26}: AUC={auc:.4f}, MWU p={p:.2e}")

    # Prespecified Quadrant-IV gate: WS10 < -5% AND atg_jump < -0.05
    in_q4 = (ws < -5.0) & (jp < -0.05)
    tp = int(np.sum(in_q4 & (y32 == 1)))
    fn = int(np.sum((~in_q4) & (y32 == 1)))
    fp = int(np.sum(in_q4 & (y32 == 0)))
    tn = int(np.sum((~in_q4) & (y32 == 0)))
    _, p_fisher_q4 = fisher_exact([[tp, fn], [fp, tn]], alternative="greater")
    print(f"  Quadrant-IV gate (WS10 < -5% & Jump < -0.05): Bdello {tp}/{tp+fn}, Other {fp}/{fp+tn} (Fisher p={p_fisher_q4:.2e})")

    b_ann["joint_z2"] = joint_z2
    b_ann["joint_z3"] = joint_z3
    b_ann["joint_rank3"] = joint_rank3
    b_ann["in_q4"] = in_q4

    # Track the 4 overlapping global-WS10 non-Bdello bacteria specifically
    overlap_mask = b_ann["label"].str.contains("baltica|proavitum|denticola|hyodysenteriae", regex=True)
    overlap_rows = []
    for _, r in b_ann[overlap_mask].iterrows():
        overlap_rows.append({
            "label": str(r["label"]),
            "clade": str(r["clade"]),
            "gc_pct": float(r["gc_pct"]),
            "ws_10": float(r["ws_10"]),
            "atg_jump": float(r["atg_jump"]),
            "t_cai_ctrl": float(r["t_cai_ctrl"]),
            "joint_z3": float(r["joint_z3"]),
            "joint_rank3": float(r["joint_rank3"]),
            "in_q4": bool(r["in_q4"]),
        })

    # Per-genome table for plotting Panel D cleanly from JSON
    genome_records = []
    for _, r in b_ann.iterrows():
        genome_records.append({
            "id": str(r["id"]),
            "label": str(r["label"]),
            "clade": str(r["clade"]),
            "is_bdello": int(r["is_bdello"]),
            "gc_pct": float(r["gc_pct"]),
            "ws_10": float(r["ws_10"]),
            "dWS10_mono": float(r["dWS10_mono"]) if pd.notna(r["dWS10_mono"]) else None,
            "atg_jump": float(r["atg_jump"]),
            "t_cai_ctrl": float(r["t_cai_ctrl"]),
            "joint_z3": float(r["joint_z3"]),
            "joint_rank3": float(r["joint_rank3"]),
            "in_q4": bool(r["in_q4"]),
        })

    return {
        "n_all_bacteria": int(len(bact)),
        "n_bdello": int(bact["is_bdello"].sum()),
        "n_other_all": int((1 - bact["is_bdello"]).sum()),
        "n_annotated_bacteria": int(len(b_ann)),
        "n_other_annotated": int((1 - b_ann["is_bdello"]).sum()),
        "ols_all38_gc_ctrl": {
            "beta_bdello": float(b[1]),
            "se_bdello": float(se[1]),
            "t_bdello": t_bd,
            "p_bdello": p_bd,
            "beta_gc": float(b[2]),
            "t_gc": t_gc,
            "p_gc": p_gc,
            "quad_gc_beta_bdello": float(bq[1]),
            "quad_gc_t_bdello": t_bdq,
            "quad_gc_p_bdello": p_bdq,
        },
        "classifiers": classifiers,
        "quadrant_iv_gate": {
            "rule": "WS10 < -5.0% and ATG_jump < -0.05",
            "bdello_pass": tp,
            "bdello_total": tp + fn,
            "other_pass": fp,
            "other_total": fp + tn,
            "fisher_p": float(p_fisher_q4),
        },
        "overlapping_4_bacteria": overlap_rows,
        "annotated_32_records": genome_records,
    }


# ==============================================================================
# ANALYSIS 5: High-Resolution Rotational Phasing Diagnostic on Yeast MNase-seq
# ==============================================================================
def run_analysis5_yeast_dyads():
    print("\n" + "=" * 96)
    print("ANALYSIS 5: KAPLAN (2009) YEAST MNase-seq DYAD-CENTERED ROTATIONAL PHASING DIAGNOSTIC")
    print("=" * 96)

    fa_path = pjoin("data", "genomes", "s_cerevisiae.fasta")
    gff_path = pjoin("data", "genomes", "s_cerevisiae_R64.gff")
    tracks = [
        ("InVitro", pjoin("data", "yeast_nucleosome", "GSM351491_InVitro_normalized.tab")),
        ("InVivo_YPD", pjoin("data", "yeast_nucleosome", "GSM351492_YPD_normalized.tab")),
    ]
    if not (os.path.exists(fa_path) and os.path.exists(gff_path) and all(os.path.exists(p) for _, p in tracks)):
        print("  [SKIP] Local yeast MNase-seq files not found.")
        return {"available": False}

    recs = read_fasta_records(fa_path, max_bp=25_000_000)
    acc_map = {
        "NC_001133.9": 1, "NC_001134.8": 2, "NC_001135.5": 3, "NC_001136.10": 4,
        "NC_001137.3": 5, "NC_001138.5": 6, "NC_001139.9": 7, "NC_001140.6": 8,
        "NC_001141.2": 9, "NC_001142.9": 10, "NC_001143.9": 11, "NC_001144.5": 12,
        "NC_001145.3": 13, "NC_001146.8": 14, "NC_001147.6": 15, "NC_001148.4": 16,
    }
    ch_to_acc = {v: k for k, v in acc_map.items()}
    cds_mask = {ch: np.zeros(len(recs[acc]), dtype=bool) for ch, acc in ch_to_acc.items() if acc in recs}
    with open(gff_path) as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip():
                continue
            p = ln.split("\t")
            if len(p) >= 5 and p[2] == "CDS" and p[0] in acc_map:
                cds_mask[acc_map[p[0]]][int(p[3]) - 1:int(p[4])] = True

    half_w = 100
    min_sep = 147
    w147 = np.hanning(147)
    w147 /= np.sqrt(np.sum(w147 ** 2))
    Nfft_inc = 512
    P_inc = Nfft_inc / np.arange(1, Nfft_inc // 2 + 1)
    m10_inc = (P_inc >= 9.7) & (P_inc <= 10.7)
    fl_inc = ((P_inc >= 7.0) & (P_inc <= 8.6)) | ((P_inc >= 13.0) & (P_inc <= 16.5))

    x_core = np.arange(-73, 74)
    w_coh = np.hanning(len(x_core))
    Nfft_coh = 2048
    P_coh = Nfft_coh / np.arange(1, Nfft_coh // 2 + 1)
    m10_coh = (P_coh >= 9.7) & (P_coh <= 10.7)
    fl_coh = ((P_coh >= 7.0) & (P_coh <= 8.6)) | ((P_coh >= 13.0) & (P_coh <= 16.5))

    out = {"available": True, "tracks": {}}

    for tag, tpath in tracks:
        occ = pd.read_csv(tpath, sep="\t", names=["chr", "pos", "val"], skiprows=1)
        zdiff_list = []
        ws_sum = np.zeros(2 * half_w + 1, dtype=np.float64)
        ry_sum = np.zeros(2 * half_w + 1, dtype=np.float64)
        km_sum = np.zeros(2 * half_w + 1, dtype=np.float64)
        n_dyads = 0
        inc_rows = []

        for ch, grp in occ.groupby("chr"):
            if ch not in ch_to_acc or ch_to_acc[ch] not in recs:
                continue
            seq = recs[ch_to_acc[ch]]
            L = len(seq)
            cm = cds_mask[ch]
            arr = np.full(L, np.nan, dtype=np.float32)
            pos = grp["pos"].to_numpy() - 1
            vld = (pos >= 0) & (pos < L)
            arr[pos[vld]] = grp["val"].to_numpy()[vld]

            dv = np.diff(grp["val"].to_numpy())
            zdiff_list.append(float(np.mean(dv == 0)))

            af = np.where(~np.isnan(arr), arr, -1e9)
            cand = (
                np.where(
                    (af[half_w:-half_w] > 0.0)
                    & (af[half_w:-half_w] >= af[half_w - 1:-half_w - 1])
                    & (af[half_w:-half_w] > af[half_w + 1:-half_w + 1])
                )[0]
                + half_w
            )
            cand = cand[cm[cand]]
            if len(cand) == 0:
                continue
            order = cand[np.argsort(af[cand])[::-1]]
            taken = np.zeros(L, dtype=bool)
            peaks = []
            for p in order:
                if not taken[p]:
                    peaks.append(p)
                    taken[max(0, p - min_sep + 1):min(L, p + min_sep)] = True
            # Keep top 50% strongest coding nucleosome peaks
            peaks = peaks[:max(1, len(peaks) // 2)]

            for p in peaks:
                sub = seq[p - half_w:p + half_w + 1]
                if np.any(sub >= 4):
                    continue
                ws = np.where((sub == 0) | (sub == 1), 1.0, -1.0)
                ry = np.where((sub == 0) | (sub == 2), 1.0, -1.0)
                km = np.where((sub == 1) | (sub == 2), 1.0, -1.0)
                ws_sum += ws
                ry_sum += ry
                km_sum += km
                n_dyads += 1

                # Phase-invariant incoherent 147-bp core power
                s147 = sub[half_w - 73:half_w + 74]
                ws147 = ws[half_w - 73:half_w + 74]
                ry147 = ry[half_w - 73:half_w + 74]
                Pw = np.abs(np.fft.rfft((ws147 - ws147.mean()) * w147, n=Nfft_inc))[1:] ** 2
                Pr = np.abs(np.fft.rfft((ry147 - ry147.mean()) * w147, n=Nfft_inc))[1:] ** 2
                w10 = float(np.log(np.mean(Pw[m10_inc]) / max(np.mean(Pw[fl_inc]), 1e-12)))
                r10 = float(np.log(np.mean(Pr[m10_inc]) / max(np.mean(Pr[fl_inc]), 1e-12)))
                gc = float(np.mean((s147 == 2) | (s147 == 3)))
                inc_rows.append((float(arr[p]), w10, r10, gc))

        ws_prof = ws_sum / max(n_dyads, 1)
        ry_prof = ry_sum / max(n_dyads, 1)
        km_prof = km_sum / max(n_dyads, 1)

        # Coherent rotational phasing FFT inside [-73, +73] after degree-4 smooth GC-dome detrending
        coh_res = {}
        for ch_nm, prof in [("WS", ws_prof), ("RY", ry_prof), ("KM", km_prof)]:
            core = prof[half_w - 73:half_w + 74]
            detr = core - np.polyval(np.polyfit(x_core, core, 4), x_core)
            F = np.abs(np.fft.rfft(detr * w_coh, n=Nfft_coh))[1:] ** 2
            pk = np.where(m10_coh)[0][int(np.argmax(F[m10_coh]))]
            coh_res[ch_nm] = {
                "peak_P_bp": float(P_coh[pk]),
                "snr_10bp": float(F[pk] / np.mean(F[fl_coh])),
            }

        # Macro-scale GC dome: GC at dyad (0) vs linker (+/-80 bp)
        gc_dyad = float(50.0 * (1.0 - ws_prof[half_w]))
        gc_linker80 = float(50.0 * (1.0 - 0.5 * (ws_prof[half_w - 80] + ws_prof[half_w + 80])))
        d_gc_dome = gc_dyad - gc_linker80

        # Incoherent 147-bp core occupancy vs WS10 / RY10 (GC + GC^2 controlled)
        idf = pd.DataFrame(inc_rows, columns=["occ", "ws10", "ry10", "gc"])
        Xg = np.column_stack([np.ones(len(idf)), idf["gc"], idf["gc"] ** 2])
        ro = idf["occ"].to_numpy() - Xg @ np.linalg.lstsq(Xg, idf["occ"].to_numpy(), rcond=None)[0]
        rw = idf["ws10"].to_numpy() - Xg @ np.linalg.lstsq(Xg, idf["ws10"].to_numpy(), rcond=None)[0]
        rr = idf["ry10"].to_numpy() - Xg @ np.linalg.lstsq(Xg, idf["ry10"].to_numpy(), rcond=None)[0]
        r_ws_inc, p_ws_inc = pearsonr(ro, rw)
        r_ry_inc, p_ry_inc = pearsonr(ro, rr)

        frac_zero_diff = float(np.mean(zdiff_list))
        ws_specific_pass = bool(
            (coh_res["WS"]["snr_10bp"] >= 3.0 and coh_res["WS"]["snr_10bp"] > 2.0 * coh_res["RY"]["snr_10bp"])
            or (r_ws_inc > 0 and p_ws_inc < 0.01 and r_ws_inc > r_ry_inc)
        )

        out["tracks"][tag] = {
            "n_coding_dyads": int(n_dyads),
            "frac_adjacent_zero_diff": frac_zero_diff,
            "gc_pct_at_dyad": gc_dyad,
            "gc_pct_at_linker_pm80": gc_linker80,
            "macro_gc_dome_pct": d_gc_dome,
            "coherent_10bp_fft": coh_res,
            "incoherent_147bp_gc_ctrl": {
                "ws10_r": float(r_ws_inc),
                "ws10_p": float(p_ws_inc),
                "ry10_r": float(r_ry_inc),
                "ry10_p": float(p_ry_inc),
            },
            "ws_specific_rotational_validated": ws_specific_pass,
        }
        print(
            f"  {tag:<11} (N={n_dyads:6,d} CDS peaks, zero-grad={100*frac_zero_diff:4.1f}%) | "
            f"Macro GC dome={d_gc_dome:+5.2f}% | "
            f"Coherent 10bp SNR: WS={coh_res['WS']['snr_10bp']:.2f}x vs RY={coh_res['RY']['snr_10bp']:.2f}x | "
            f"Incoh 147bp GC-ctrl r: WS10={r_ws_inc:+.4f} (p={p_ws_inc:.1e}) vs RY10={r_ry_inc:+.4f} (p={p_ry_inc:.1e}) | "
            f"PASS={ws_specific_pass}"
        )

    domes = [v["macro_gc_dome_pct"] for v in out["tracks"].values()]
    zgrads = [100.0 * v["frac_adjacent_zero_diff"] for v in out["tracks"].values()]
    any_pass = any(v["ws_specific_rotational_validated"] for v in out["tracks"].values())
    if not any_pass:
        out["overall_verdict"] = (
            f"NULL_SMOOTHED_TRACK: Kaplan (2009) 147-bp extended MNase-seq coverage tracks recover the strong "
            f"macro-scale GC dome ({min(domes):+.2f}% to {max(domes):+.2f}% at peak centers vs +/-80 bp linkers) "
            f"but do NOT validate a WS-specific ~10.2-bp rotational oscillation (neither in coherent dyad alignment "
            f"nor in 147-bp incoherent core power, where RY equals or exceeds WS). Quantitatively, "
            f"{min(zgrads):.1f}%-{max(zgrads):.1f}% of adjacent bp have zero occupancy gradient, smearing peak "
            f"centers across flat plateaus and attenuating phase-coherent 10-bp power; single-bp chemical-cleavage "
            f"dyad maps are required for yeast."
        )
    else:
        out["overall_verdict"] = "WS_SPECIFIC_ROTATIONAL_VALIDATED"
    return out


# ==============================================================================
# FIGURE 9: 4-Panel Publication-Grade Deep Mechanistic Validation Figure
# ==============================================================================
def plot_fig9(results, out_pdf, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(14.4, 10.4), dpi=300)
    gs = fig.add_gridspec(2, 2, wspace=0.34, hspace=0.34, left=0.165, right=0.965, top=0.93, bottom=0.07)

    # --------------------------------------------------------------------------
    # PANEL A: Leave-One-Clade-Out (LOCO) GTDB r226 ar53 PGLS Forest Plot
    # --------------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    loco_rows = results["analysis1_loco_gtdb_pgls"]["subsets"]
    y_pos = np.arange(len(loco_rows))[::-1]

    full_dw = loco_rows[0]["models"]["log1p_n_hist_pfam"]["dWS10"]["pagel_ml"]
    axA.axvspan(full_dw["ci95_lo"], full_dw["ci95_hi"], color="#D6EAF8", alpha=0.55, zorder=0, label="Full 95% CI (Pagel-ML)")
    axA.axvline(0.0, color="#444444", lw=1.0, ls="--", zorder=1)

    short_sub = {
        "Full (all clades)":      "Full (all clades)",
        "Drop Asgard":            "Drop Asgard",
        "Drop Eury-Wrap":         "Drop Eury-Wrap",
        "Drop All Euryarchaeota": "Drop All Eury.",
        "Drop Crenarchaeota":     "Drop Crenarch.",
        "Drop Thaumarchaeota":    "Drop Thaumarch.",
        "Drop Thermoplasmatales": "Drop Thermoplasm.",
        "Drop Halobacteria":      "Drop Halobacteria",
    }

    for yi, row in zip(y_pos, loco_rows):
        m_p = row["models"]["log1p_n_hist_pfam"]["dWS10"]["pagel_ml"]
        m_o = row["models"]["log1p_n_hist_pfam"]["dWS10"]["ou_ml"]
        is_full = row["dropped_clade"] == "None"
        col_p = "#1B4F72" if is_full else "#2874A6"
        col_o = "#B03A2E" if is_full else "#D35400"

        axA.errorbar(
            m_p["beta"], yi + 0.14, xerr=1.96 * m_p["se"],
            fmt="o", color=col_p, markersize=5.2, elinewidth=1.4, capsize=2.5,
            label="GTDB Pagel-$\\lambda$ ML" if yi == y_pos[0] else None, zorder=3,
        )
        axA.errorbar(
            m_o["beta"], yi - 0.14, xerr=1.96 * m_o["se"],
            fmt="s", color=col_o, markersize=4.6, elinewidth=1.4, capsize=2.5,
            label="GTDB OU+nugget ML" if yi == y_pos[0] else None, zorder=3,
        )
        p_txt = f"p={m_p['p']:.1e}" if m_p["p"] < 0.01 else f"p={m_p['p']:.3f}"
        axA.text(13.85, yi, p_txt, va="center", ha="left", fontsize=7.2, color="#1B4F72", fontweight="bold" if is_full else "normal")

    ylabels_A = [f"{short_sub.get(r['subset'], r['subset'])} (n={r['n_tips']})" for r in loco_rows]
    axA.set_yticks(y_pos)
    axA.set_yticklabels(ylabels_A)
    axA.set_xlim(-0.8, 18.2)
    axA.set_xlabel(r"GTDB r226 PGLS slope $\beta$ for $\log(1+n_{\mathrm{hist}}) \rightarrow \Delta\mathrm{WS}_{10}$ (%)")
    axA.set_title("A. Leave-One-Clade-Out GTDB r226 PGLS Robustness", loc="left", fontweight="bold", pad=8)
    axA.legend(loc="lower left", bbox_to_anchor=(0.04, 0.02), frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.7)
    axA.grid(axis="x", ls=":", alpha=0.4)

    # --------------------------------------------------------------------------
    # PANEL B: Histone Paralog Dosage vs. Tail Length & Domain Architecture
    # --------------------------------------------------------------------------
    axB = fig.add_subplot(gs[0, 1])
    a2_all = results["analysis2_tail_architecture"]["subsets"]["all_archaea_n56"]
    a2_pos = results["analysis2_tail_architecture"]["subsets"]["histone_pos_n38"]

    # Collect dosage base + each architecture feature's partial t-stat in joint Pagel-ML model (dWS10)
    b_labels = ["Paralog dosage\nlog(1 + n_hist)"]
    t_all_p = [a2_all["base_model"]["dWS10"]["pagel_ml"]["t"]]
    t_pos_p = [a2_pos["base_model"]["dWS10"]["pagel_ml"]["t"]]
    p_all_list = [a2_all["base_model"]["dWS10"]["pagel_ml"]["p"]]

    for fa, fp in zip(a2_all["architecture_tests"], a2_pos["architecture_tests"]):
        b_labels.append(fa["label"])
        t_all_p.append(fa["targets"]["dWS10"]["pagel_ml"]["arch_feature"]["t"])
        t_pos_p.append(fp["targets"]["dWS10"]["pagel_ml"]["arch_feature"]["t"])
        p_all_list.append(fa["targets"]["dWS10"]["pagel_ml"]["arch_feature"]["p"])

    yb = np.arange(len(b_labels))[::-1]
    axB.axvspan(-1.96, 1.96, color="#EAECEE", alpha=0.85, zorder=0, label="Null band (|t| < 1.96, n.s.)")
    axB.axvline(0.0, color="#444444", lw=0.9, ls="--", zorder=1)
    axB.axvline(1.96, color="#888888", lw=0.8, ls=":", zorder=1)
    axB.axvline(-1.96, color="#888888", lw=0.8, ls=":", zorder=1)

    h = 0.32
    axB.barh(yb + h / 2, t_all_p, height=h, color=["#1F618D"] + ["#7F8C8D"] * (len(b_labels) - 1),
             edgecolor="white", lw=0.6, label=f"All Archaea (n={a2_all['n_tips']})", zorder=3)
    axB.barh(yb - h / 2, t_pos_p, height=h, color=["#2E86C1"] + ["#BDC3C7"] * (len(b_labels) - 1),
             edgecolor="#444444", lw=0.4, hatch="///", label=f"Histone+ only (n={a2_pos['n_tips']})", zorder=3)

    for idx_i, (yi, ta, tp_, pa) in enumerate(zip(yb, t_all_p, t_pos_p, p_all_list)):
        x_txt = max(ta, tp_, 0.0) + 0.18
        ptxt = f"p={pa:.1e}" if pa < 0.001 else f"p={pa:.2f}"
        axB.text(
            x_txt, yi + 0.02, ptxt, va="center", ha="left", fontsize=7.2,
            fontweight="bold" if idx_i == 0 else "normal",
            color="#1B4F72" if idx_i == 0 else "#444444",
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.82) if idx_i > 0 else None,
            zorder=4,
        )

    axB.set_yticks(yb)
    axB.set_yticklabels(b_labels)
    axB.set_xlim(-2.5, 8.4)
    axB.set_xlabel(r"Partial $t$-statistic in GTDB r226 Pagel-$\lambda$ PGLS ($\Delta\mathrm{WS}_{10}$)")
    axB.set_title("B. Dosage Drives the Code; Tails & Doublets Add No Signal", loc="left", fontweight="bold", pad=8)
    axB.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=7.0)
    axB.grid(axis="x", ls=":", alpha=0.35)

    # --------------------------------------------------------------------------
    # PANEL C: 18-AA-Family Synonymous Codon Ablation Heatmap
    # --------------------------------------------------------------------------
    axC = fig.add_subplot(gs[1, 0])
    a3 = results["analysis3_codon_family_dissection"]
    degen = a3["degenerate_aas"]
    two_three_set = set(a3["two_three_fold_aas"])
    g_list = a3["genomes"]

    # Sort AAs by mean signed fractional contribution across all 8 genomes (largest on left)
    mean_contrib = {}
    for a in degen:
        vals = [g["per_aa_share_of_total"][a] for g in g_list]
        mean_contrib[a] = float(np.mean(vals))
    aa_order = sorted(degen, key=lambda a: mean_contrib[a], reverse=True)

    # Build matrix of exact per-AA delta WS10 (%)
    mat = np.array([[g["per_aa_delta"][a] for a in aa_order] for g in g_list], dtype=np.float64)
    vmax = float(np.percentile(np.abs(mat), 98))
    vmax = max(vmax, 3.0)

    im = axC.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
    axC.axhline(3.5, color="#111111", lw=1.6)

    axC.set_xticks(np.arange(len(aa_order)))
    axC.set_xticklabels(aa_order, fontsize=7.8, fontweight="bold")
    # Color x-tick labels subtly by degeneracy class (4/6-fold dark, 2/3-fold teal)
    for tick, aa in zip(axC.get_xticklabels(), aa_order):
        tick.set_color("#1B4F72" if aa in two_three_set else "#111111")

    axC.set_yticks(np.arange(len(g_list)))
    axC.set_yticklabels([f"{g['label']}" for g in g_list], fontsize=7.8)

    # Annotate concordant count & N_eff on right side cleanly
    for gi, g in enumerate(g_list):
        axC.text(
            len(aa_order) - 0.35, gi,
            f" {g['n_concordant_of_18']}/18 (N_eff={g['n_eff_families']:.1f})",
            va="center", ha="left", fontsize=6.9, color="#222222",
        )

    axC.set_xlim(-0.5, len(aa_order) - 0.5)
    cbar = fig.colorbar(im, ax=axC, fraction=0.036, pad=0.25, aspect=22)
    cbar.set_label(r"Single-AA ablation $\Delta\mathrm{WS}_{10}$ (%)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7.0)

    axC.set_xlabel("Degenerate amino acid family (black: 4/6-fold; blue: 2/3-fold)")
    axC.set_title("C. Broad 18-Family Synonymous Distribution (Zero Single-AA Artifact)", loc="left", fontweight="bold", pad=8)

    # --------------------------------------------------------------------------
    # PANEL D: All-32-Annotated-Bacteria Quadrant-IV Specificity + ROC Inset
    # --------------------------------------------------------------------------
    axD = fig.add_subplot(gs[1, 1])
    a4 = results["analysis4_bacteria_specificity"]
    recs = a4["annotated_32_records"]

    # Shade Quadrant-IV gate (WS10 < -5% and ATG jump < -0.05)
    axD.add_patch(Rectangle((-24.0, -0.27), 19.0, 0.22, facecolor="#D6EAF8", alpha=0.45, edgecolor="#2874A6", ls="--", lw=1.0, zorder=0))
    axD.axhline(0.0, color="#666666", lw=0.8, ls=":", zorder=1)
    axD.axvline(0.0, color="#666666", lw=0.8, ls=":", zorder=1)

    bd_pts = [r for r in recs if r["is_bdello"] == 1]
    myx_pts = [r for r in recs if r["is_bdello"] == 0 and "Myxo" in r["clade"]]
    oth_pts = [r for r in recs if r["is_bdello"] == 0 and "Myxo" not in r["clade"]]

    axD.scatter([r["ws_10"] for r in oth_pts], [r["atg_jump"] for r in oth_pts],
                s=36, c="#95A5A6", edgecolors="#2C3E50", lw=0.6, alpha=0.88, label=f"Other bacteria (n={len(oth_pts)})", zorder=3)
    axD.scatter([r["ws_10"] for r in myx_pts], [r["atg_jump"] for r in myx_pts],
                s=44, c="#27AE60", marker="^", edgecolors="#145A32", lw=0.7, alpha=0.92, label=f"Myxo/Delta H- sisters (n={len(myx_pts)})", zorder=4)
    axD.scatter([r["ws_10"] for r in bd_pts], [r["atg_jump"] for r in bd_pts],
                s=64, c="#C0392B", marker="D", edgecolors="#641E16", lw=0.8, label=f"Bdellovibrionota HBb+ (n={len(bd_pts)})", zorder=5)

    # Smart non-overlapping label offsets for the 4 global-WS10 overlapping bacteria + M. aeruginosavorus
    ann_cfg = {
        "R. baltica SH 1":     ((-22.3,  0.036), "R. baltica",                   "left"),
        "E. proavitum Rsa215": ((-16.2,  0.095), "E. proavitum",                 "left"),
        "T. denticola":        ((-10.8,  0.012), "T. denticola",                 "left"),
        "B. hyodysenteriae":   (( -8.2,  0.108), "B. hyodysenteriae",            "left"),
        "M. aeruginosavorus":  ((  2.4, -0.178), "M. aeruginosavorus\n(H- predator)", "right"),
    }
    for r in recs:
        if r["label"] in ann_cfg:
            (tx, ty), short_lbl, ha_mode = ann_cfg[r["label"]]
            axD.annotate(
                short_lbl,
                xy=(r["ws_10"], r["atg_jump"]),
                xytext=(tx, ty),
                ha=ha_mode,
                fontsize=6.6,
                color="#2C3E50",
                arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.6, shrinkA=1, shrinkB=3),
                zorder=6,
            )

    q4 = a4["quadrant_iv_gate"]
    axD.text(
        -22.8, -0.258,
        f"Quadrant-IV gate: {q4['bdello_pass']}/{q4['bdello_total']} Bdello vs {q4['other_pass']}/{q4['other_total']} other\n(Fisher p = {q4['fisher_p']:.1e})",
        fontsize=6.9, fontweight="bold", color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2874A6", alpha=0.92),
        zorder=7,
    )

    axD.set_xlim(-23.5, 22.0)
    axD.set_ylim(-0.275, 0.145)
    axD.set_xlabel(r"Genome-wide $\mathrm{WS}_{10}$ (%)")
    axD.set_ylabel(r"Promoter$\rightarrow$Body ATG Jump ($\Delta\mathrm{WS}_{10}^{\mathrm{incoh}}$)")
    axD.set_title("D. All-Bacteria Specificity & Joint Quadrant-IV Separation", loc="left", fontweight="bold", pad=8)
    axD.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.6)
    axD.grid(ls=":", alpha=0.35)

    # Clean ROC inset positioned in empty lower-right quadrant (zero obscured data points or x-ticks)
    ax_roc = axD.inset_axes([0.66, 0.11, 0.32, 0.37])
    ax_roc.set_facecolor("white")
    cls = a4["classifiers"]
    for key, lbl, col, ls in [
        ("neg_ws10_all38",           f"-WS10 all-38 ({cls['neg_ws10_all38']['auc']:.3f})", "#7F8C8D", "--"),
        ("neg_jump_ann32",           f"-Jump ({cls['neg_jump_ann32']['auc']:.3f})",        "#E67E22", "-."),
        ("joint_z3_ws_jump_tcai",    f"Joint z3 ({cls['joint_z3_ws_jump_tcai']['auc']:.3f})", "#2874A6", "-"),
        ("joint_rank3_ws_jump_tcai", f"Rank-3 ({cls['joint_rank3_ws_jump_tcai']['auc']:.3f})", "#C0392B", "-"),
    ]:
        ax_roc.plot(cls[key]["fpr"], cls[key]["tpr"], color=col, ls=ls, lw=1.35, label=lbl)
    ax_roc.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.7, ls=":")
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.05)
    ax_roc.set_xticks([0, 0.5, 1])
    ax_roc.set_yticks([0, 0.5, 1])
    ax_roc.tick_params(labelsize=6.0, length=2, pad=1.5)
    ax_roc.set_xlabel("FPR", fontsize=6.4, labelpad=1)
    ax_roc.set_ylabel("TPR", fontsize=6.4, labelpad=1)
    ax_roc.set_title("ROC (AUC)", fontsize=6.7, fontweight="bold", pad=2)
    ax_roc.legend(loc="lower right", fontsize=5.5, frameon=True, framealpha=0.92, handlelength=1.3, labelspacing=0.18, borderpad=0.22)

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"\n[SAVED] {out_pdf}")
    print(f"[SAVED] {out_png}")


def main():
    parser = argparse.ArgumentParser(description="Paper 16 Deep Mechanistic Validation Suite")
    parser.add_argument("--plot-only", action="store_true", help="Re-render Fig 9 strictly from saved JSON")
    parser.add_argument("--n-reps", type=int, default=3, help="Shuffle replicates per AA family in Analysis 3")
    args = parser.parse_args()

    out_json = os.path.join(ROOT, "results", "push_further_archaea.json")
    fig_dir = (
        os.path.join(ROOT, "paper", "figures")
        if os.path.isdir(os.path.join(ROOT, "paper", "figures"))
        else os.path.join(ROOT, "figures")
    )
    out_pdf = os.path.join(fig_dir, "fig9_deep_mechanistic_validation.pdf")
    out_png = os.path.join(fig_dir, "fig9_deep_mechanistic_validation.png")

    if args.plot_only:
        with open(out_json) as f:
            results = json.load(f)
        plot_fig9(results, out_pdf, out_png)
        return

    t_start = time.time()

    # Load GTDB r226 ar53 tree + archaeal unique tips once for Analyses 1 & 2
    root = parse_newick(open(pjoin("data", "gtdb", "ar53_r226.tree")).read())
    leaves = index_leaves_and_depths(root)
    mm = pd.read_csv(pjoin("results", "master_metrics.csv"))
    pf = pd.read_csv(pjoin("results", "pfam_hmmer_summary.csv"))
    mp = pd.read_csv(pjoin("results", "archaea_gtdb_r226_mapping.csv"))
    arch = (
        mm[mm["domain"] == "Archaea"]
        .merge(pf[["id", "n_hist_pfam", "n_hist_domains_pfam", "his_cai_pct_pfam", "n_alba_pfam"]], on="id", how="left")
        .merge(mp, on="id", how="inner")
    )
    sub_uniq = arch.drop_duplicates(subset=["gtdb_leaf"], keep="first").reset_index(drop=True)

    results = {
        "analysis1_loco_gtdb_pgls": run_analysis1_loco_pgls(sub_uniq, leaves),
        "analysis2_tail_architecture": run_analysis2_tail_architecture(sub_uniq, leaves),
        "analysis3_codon_family_dissection": run_analysis3_codon_family_dissection(n_reps=args.n_reps),
        "analysis4_bacteria_specificity": run_analysis4_bacteria_specificity(),
        "analysis5_yeast_dyad_phasing": run_analysis5_yeast_dyads(),
    }

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] {out_json} (total runtime {time.time() - t_start:.1f}s)")

    plot_fig9(results, out_pdf, out_png)


if __name__ == "__main__":
    main()
