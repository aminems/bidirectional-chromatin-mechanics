#!/usr/bin/env python3
"""
Experimental Validation 1: Cross-check Paper 16 sequence-only spectral metrics
(WS10%, dWS10, pos3_ws10, n_histfold, his_cai_pct) directly against
Hocher et al. (2022, Nature Microbiology) experimental mass-spectrometry
proteome abundance (%) of Histone, Alba, Cren7, Total NAPs, and continuous
Optimal Growth Temperature (OGT °C) across 15 matched Archaeal species!
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

pf = pd.read_csv("paper16/data/hocher2022/Hocher_2022_Revisions_PerSpeciePFAM_abundancy.txt", sep="\t")
ogt = pd.read_csv("paper16/data/hocher2022/Annotated_genomes_info_OperonsMapped_and_Phenotypes.txt", sep="\t")
ours = pd.read_csv("paper16/results/mechanistic_histone_cai.csv")

MATCH_MAP = {
    "Archaeoglobus fulgidus":                 "eury_afulg",
    "Archaeoglobus profundus":                "eury_aprof",
    "Cuniculiplasma divulgatum":              "thpl_cdiv",
    "Ferroglobus placidus":                   "eury_fplac",
    "Halobacterium sp":                       "halo_hsal",
    "Mathanocaldococcus jannaschii":          "eury_mjann",
    "Methanopyrus kandleri":                  "eury_mkand",
    "Methanosarcina barkeri":                 "eury_mbark",
    "Methanothermobacter thermautotrophicus": "eury_mtherm",
    "Nitrosopumilus^maritimus^SCM1":          "thaum_nmar",
    "Picrophilus torridus":                   "thpl_ptorr",
    "Sulfolobus acidocaldicarius":            "cren_sacid",
    "Thermococcus^kodakarensis^KOD1":         "eury_tkod",
    "Thermoplasma acidophilum":               "thpl_tacid",
    "Thermoplasma volcanium":                 "thpl_tvolc",
}

pf["id"] = pf["Specie"].map(MATCH_MAP)
pf_m = pf.dropna(subset=["id"]).copy()

# Merge OGT_Manual
ogt_map = dict(zip(ogt["Specie_name_orig_dataset"], ogt["OGT_Manual"]))
pf_m["OGT_C"] = pf_m["Specie"].map(ogt_map)
# Fill any missing OGT from Assembly match
ogt_asm = dict(zip(ogt["Assembly"], ogt["OGT_Manual"]))
pf_m["OGT_C"] = pf_m["OGT_C"].fillna(pf_m["Assembly"].map(ogt_asm))

# Fill NA PFAM abundance with 0.0 (not present / not detected in proteome)
for col in ["Histone", "CBFD_NFYB_HMF", "Alba", "Cren7", "PercentNAP"]:
    if col in pf_m.columns:
        pf_m[col] = pd.to_numeric(pf_m[col], errors="coerce").fillna(0.0)
    else:
        pf_m[col] = 0.0

# Non-overlapping histone-fold proteome abundance: max(PF00125 Histone, PF00808 CBFD_NFYB_HMF)
# avoids double-counting proteins matching both overlapping Pfam models while capturing M. kandleri HMk & N. maritimus!
pf_m["Histone_Total"] = np.maximum(pf_m["Histone"], pf_m["CBFD_NFYB_HMF"])

m = ours.merge(pf_m[["id", "Specie", "Histone", "CBFD_NFYB_HMF", "Histone_Total", "Alba", "Cren7", "PercentNAP", "OGT_C"]], on="id", how="inner")
m["log_Histone_MS"] = np.log10(m["Histone_Total"] + 1e-4)
m.to_csv("paper16/results/hocher2022_experimental_validation.csv", index=False)

print(f"=== EXPERIMENTAL PROTEOMICS VALIDATION (Hocher et al. 2022 Nature Microb., n={len(m)} Archaea) ===")
show = m[["label", "clade", "OGT_C", "Histone_Total", "Alba", "PercentNAP", "n_histfold", "his_cai_pct", "ws_10", "dWS10", "pos3_ws10"]].sort_values("Histone_Total", ascending=False)
print(show.to_string(index=False))

print("\n=== CORRELATIONS WITH EXPERIMENTAL MASS-SPEC HISTONE % OF PROTEOME ===")
for exp_col in ["Histone_Total", "log_Histone_MS", "Alba", "PercentNAP", "OGT_C"]:
    print(f"\n  Experimental variable: {exp_col}")
    for seq_col in ["ws_10", "dWS10", "pos3_ws10", "n_histfold", "his_cai_pct"]:
        sub = m[[exp_col, seq_col]].dropna()
        rp, pp = pearsonr(sub[exp_col], sub[seq_col])
        rs, ps = spearmanr(sub[exp_col], sub[seq_col])
        print(f"    vs {seq_col:<12}: Pearson r={rp:+.3f} (p={pp:.2e}) | Spearman rho={rs:+.3f} (p={ps:.2e})")

# Partial OLS: WS10% ~ log10(Histone_MS + 1e-4) + OGT_C + gc_pct
import statsmodels.api as sm
sub_reg = m.dropna(subset=["OGT_C", "ws_10", "dWS10"]).copy()
for targ in ["ws_10", "dWS10", "pos3_ws10"]:
    X = sm.add_constant(sub_reg[["log_Histone_MS", "OGT_C", "gc_pct"]])
    fit = sm.OLS(sub_reg[targ], X).fit()
    print(f"\n=== EXPERIMENTAL OLS: {targ} ~ log10(Histone_MS) + OGT_C + GC% (n={len(sub_reg)}, R2={fit.rsquared:.3f}) ===")
    for nm in ["log_Histone_MS", "OGT_C", "gc_pct"]:
        print(f"  {nm:<16}: beta={fit.params[nm]:+8.3f}  t={fit.tvalues[nm]:+6.2f}  p={fit.pvalues[nm]:.2e}")
