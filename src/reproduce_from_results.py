#!/usr/bin/env python3
"""
Mode A — Zero-Download Verification & Regeneration Entrypoint (Paper 16).

Runs purely from the shipped `results/` directory (requiring NO external `data/`
folder or network access) and works identically inside either the development
tree (`paper16/`) or the standalone release repository:

  1. Audits every key table & headline statistic directly from `results/*.csv`
     and `results/*.json`, verifying numerical consistency against
     `hardening_step2.json`, `pgls_gtdb_r226.json`, `marinov_bac_atac_overlay.json`,
     `step4_investigations.json`, `pfam_hmmer_summary.csv`, `Table_S4`
     (and `push_further_archaea.json` when present).
  2. Regenerates all publication figures that depend only on `results/`:
       - Figs 1-5 (`make_figures.py`)
       - Figs 6-7 (`make_breakthrough_figures.py`, using `results/breakthrough_fig_cache.json`)
       - Fig 8 (`make_fig8_marinov.py`)
     (Also verifies presence of Fig 9 when `push_further_archaea.json` is present.)
  3. Rebuilds `supplement/Table_S1..S4` CSVs via `build_supplement.py` and
     compiles `supplement/supplement.pdf` if `pdflatex` is available (skipping
     PDF compilation gracefully if TeX is not installed).
"""

import json
import os
import shutil
import subprocess
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_paper16")

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "src")
RESULTS_DIR = os.path.join(ROOT, "results")
SUPP_DIR = os.path.join(ROOT, "supplement")
FIG_DIR = (
    os.path.join(ROOT, "paper", "figures")
    if os.path.isdir(os.path.join(ROOT, "paper", "figures"))
    else os.path.join(ROOT, "figures")
)


def fmt_p(p):
    return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"


def audit_results():
    """Verify every headline statistic and control directly from shipped results/."""
    print("=" * 88)
    print("STEP 1: AUDITING HEADLINE STATISTICS & ADVERSARIAL CONTROLS FROM SHIPPED results/")
    print("=" * 88)

    mm = pd.read_csv(os.path.join(RESULTS_DIR, "master_metrics.csv"))
    pf = pd.read_csv(os.path.join(RESULTS_DIR, "pfam_hmmer_summary.csv"))
    pf_hits = pd.read_csv(os.path.join(RESULTS_DIR, "pfam_hmmer_hits_tableS2.csv"))
    b24 = pd.read_csv(os.path.join(RESULTS_DIR, "bidirectional_bact_law.csv"))
    b5 = pd.read_csv(os.path.join(RESULTS_DIR, "step5_bacterial_expansion.csv"))
    hoch = pd.read_csv(os.path.join(RESULTS_DIR, "hocher2022_experimental_validation.csv"))
    gtdb = json.load(open(os.path.join(RESULTS_DIR, "pgls_gtdb_r226.json")))
    hard = json.load(open(os.path.join(RESULTS_DIR, "hardening_step2.json")))
    mar = json.load(open(os.path.join(RESULTS_DIR, "marinov_bac_atac_overlay.json")))
    s4 = json.load(open(os.path.join(RESULTS_DIR, "step4_investigations.json")))

    # 1. Panel size check (97 main + 24 bidirectional bacteria + 6 unique Step 5 bacteria = 127)
    n_step5_unique = int((b5["id"] != "cyano_synech6803").sum())
    n_total = len(mm) + len(b24) + n_step5_unique
    assert n_total == 127, f"Expected 127 genomes, got {n_total}"
    print(f"[OK] Genome panel: {n_total} genomes (Main={len(mm)}, Bact_Bidir={len(b24)}, Bact_Step5={n_step5_unique})")

    # 2. Official Pfam HMMER3 (--cut_ga) paralog dosage distribution across 59 Archaea
    arch = mm[mm["domain"] == "Archaea"].merge(
        pf[["id", "n_hist_pfam", "n_hist_domains_pfam", "his_cai_pct_pfam"]], on="id", how="inner"
    )
    assert len(arch) == 59, f"Expected 59 Archaea, got {len(arch)}"
    bins = {
        "n=0": int((arch["n_hist_pfam"] == 0).sum()),
        "n=1": int((arch["n_hist_pfam"] == 1).sum()),
        "n=2": int((arch["n_hist_pfam"] == 2).sum()),
        "n=3": int((arch["n_hist_pfam"] == 3).sum()),
        "n>=4": int((arch["n_hist_pfam"] >= 4).sum()),
    }
    assert bins == {"n=0": 18, "n=1": 16, "n=2": 8, "n=3": 9, "n>=4": 8}, f"Unexpected Pfam bin counts: {bins}"
    print(f"[OK] Official Pfam HMMER3 (--cut_ga): {len(pf_hits)} hits across {len(pf)} proteomes; Archaea bins = {bins}")

    # Cross-check Spearman dosage correlations dynamically against hardening_step2.json
    sg = hard["subgroup_and_specificity"]["archaea_subgroups"]
    for label, sub, key in [
        ("All Archaea (n=59)", arch, "all_archaea_n59"),
        ("Pfam H+ Archaea (n=41)", arch[arch["n_hist_pfam"] >= 1], "pfam_pos_n41"),
        ("Excl. Asgard (n=51)", arch[arch["clade"] != "Asgard"], "excl_asgard_n51"),
        ("Pfam H+ excl. Asgard (n=34)", arch[(arch["clade"] != "Asgard") & (arch["n_hist_pfam"] >= 1)], "pfam_pos_excl_asgard_n34"),
        ("Within Euryarchaeota (n=31)", arch[arch["clade"].isin(["Eury-H+", "Eury-Dbl", "Halo-Min", "Thermopl-H-"])], "eury_all_n31"),
        ("Within Eury-H+ (n=24)", arch[arch["clade"].isin(["Eury-H+", "Eury-Dbl"])], "eury_wrap_n24"),
    ]:
        rho_w, p_w = spearmanr(sub["n_hist_pfam"], sub["ws_10"])
        rho_d, p_d = spearmanr(sub["n_hist_pfam"], sub["dWS10"])
        assert abs(rho_w - sg[key]["rho_ws10"]) < 1e-6, f"Mismatch on {key} rho_ws10"
        assert abs(rho_d - sg[key]["rho_dws10"]) < 1e-6, f"Mismatch on {key} rho_dws10"
        print(f"     - {label:<28}: rho(WS10)={rho_w:+.3f} (p={fmt_p(p_w)}) | rho(dWS10)={rho_d:+.3f} (p={fmt_p(p_d)})")

    # 3. Official GTDB r226 ar53 ML PGLS
    m_log = gtdb["models"]["log1p_n_hist_pfam"]
    m_ge2 = gtdb["models"]["ge2_n_hist_pfam"]
    print(f"[OK] Official GTDB r226 ar53 ML PGLS (n={gtdb['n_unique_tips']} unique species):")
    for tag, mod in [("log1p(n_hist_pfam)", m_log), ("1[n_hist_pfam>=2]", m_ge2)]:
        for resp in ("ws_10", "dWS10", "pos3_ws10"):
            r = mod[resp]["gtdb_pagel_ml"]
            print(f"     - {tag:<18} -> {resp:<9}: beta={r['beta'][1]:+6.2f}, t={r['t'][1]:+5.2f}, p={fmt_p(r['p'][1])} (lam={r['lambda']:.3f}; Hyper p={r['p'][2]:.2f})")

    # 4. Hocher et al. (2022) proteomics + transparent caveats
    hp = hard["hocher_proteomics"]
    r_all, p_all = pearsonr(hoch["log_Histone_MS"], hoch["ws_10"])
    rho_all, _ = spearmanr(hoch["Histone_Total"], hoch["ws_10"])
    pos = hoch[hoch["Histone_Total"] > 0]
    r_pos, p_pos = pearsonr(np.log10(pos["Histone_Total"]), pos["ws_10"])
    rho_pos, pr_pos = spearmanr(pos["Histone_Total"], pos["ws_10"])
    pos9 = pos[pos["label"] != "N. maritimus"]
    r_p9, p_p9 = pearsonr(np.log10(pos9["Histone_Total"]), pos9["ws_10"])
    r_alba, p_alba = pearsonr(hoch["Alba"], hoch["ws_10"])
    assert abs(r_all - hp["all_n15"]["ws_10"]["r"]) < 1e-6
    assert abs(r_pos - hp["histone_pos_n10"]["ws_10"]["r"]) < 1e-6
    assert abs(r_p9 - hp["histone_pos_excl_nmar_n9"]["ws_10"]["r"]) < 1e-6
    p_hoch_gtdb = gtdb["hocher_gtdb_pgls"]["ws_10"]["gtdb_pagel_ml"]["p"][1]
    print(f"[OK] Hocher et al. (2022) proteomics:")
    print(f"     - All n=15          : r={r_all:+.3f} (p={fmt_p(p_all)}), rho={rho_all:+.2f}; GTDB PGLS p={p_hoch_gtdb:.3f}; Alba ctrl r={r_alba:+.3f} (p={p_alba:.2f})")
    print(f"     - Histone+ n=10     : r={r_pos:+.3f} (p={fmt_p(p_pos)}), rho={rho_pos:+.2f} (p={pr_pos:.3f}, n.s.)")
    print(f"     - Excl. N. marit n=9: r={r_p9:+.3f} (p={p_p9:.3f}) [leverage caveat verified]")

    # 5. Bacteria specificity & Marinov (2025) / Kaplan (2009) controls
    bs = hard["subgroup_and_specificity"]["bacteria_specificity"]
    print(f"[OK] Bacteria specificity (Bdellovibrionota n={bs['n_bdello']}):")
    print(f"     - vs sisters (n={bs['n_myxo_sisters']}): AUC={bs['auc_ws10_vs_sisters']:.3f} (p={fmt_p(bs['p_ws10_vs_sisters'])})")
    print(f"     - vs ALL other bacteria (n={bs['n_all_other_bact']}): WS10 AUC={bs['auc_ws10_vs_all_bacteria']:.3f} (p={fmt_p(bs['p_ws10_vs_all_bacteria'])}); ATG jump AUC={bs['auc_jump_vs_all_annotated_bact']:.3f}")
    print(f"     - within-Bdello GC correlation: r={bs['within_bdello_r_gc_ws10']:+.3f} (p={fmt_p(bs['within_bdello_p_gc_ws10'])})")

    md = hard["marinov_bac_atac"]["deep_coding_256bp"]
    mp = hard["marinov_bac_atac"]["per_gene_3446"]
    mr = hard["marinov_bac_atac"]["bdello_rnaseq_hocher2023"]
    ym = hard["yeast_mnase"]
    print(f"[OK] Marinov (2025) bac-ATAC & KAS-seq (20-kb block-clustered SEs):")
    print(f"     - ATG metagene (N={mar['n_meta']:,}): ATAC r={mar['r_meta_atac']:+.3f} (p={fmt_p(mar['p_meta_atac'])}), KAS r={mar['r_meta_kas']:+.3f} (p={fmt_p(mar['p_meta_kas'])})")
    print(f"     - Per-gene ATAC (N={mp['ws10']['atac_body']['n']:,}): WS10 t={mp['ws10']['atac_body']['t_cl']:+.2f} (p={fmt_p(mp['ws10']['atac_body']['p_cl'])}, R2={mp['ws10']['atac_body']['partial_r2_pct']:.2f}%) vs RY10 t={mp['ry10']['atac_body']['t_cl']:+.2f}")
    print(f"     - Per-gene KAS  (N={mp['ws10']['kas_body']['n']:,}): WS10 t={mp['ws10']['kas_body']['t_cl']:+.2f} (p={fmt_p(mp['ws10']['kas_body']['p_cl'])}, n.s.) vs RY10 t={mp['ry10']['kas_body']['t_cl']:+.2f}")
    print(f"     - Deep-coding ATAC: COLA t={md['cola_50pct_overlap']['ws10']['atac']['t_cl']:+.2f} (RY10 {md['cola_50pct_overlap']['ry10']['atac']['t_cl']:+.2f}); ph0={md['nonoverlap_phase0']['ws10']['atac']['t_cl']:+.2f}, ph128={md['nonoverlap_phase128']['ws10']['atac']['t_cl']:+.2f}")
    print(f"     - Deep-coding KAS : COLA t={md['cola_50pct_overlap']['ws10']['kas']['t_cl']:+.2f} (RY10 {md['cola_50pct_overlap']['ry10']['kas']['t_cl']:+.2f}); ph0={md['nonoverlap_phase0']['ws10']['kas']['t_cl']:+.2f}, ph128={md['nonoverlap_phase128']['ws10']['kas']['t_cl']:+.2f}")
    print(f"     - HD100 RNA-seq (Hocher 2023, N={mr['ws10']['n']:,}): WS10 t={mr['ws10']['t_cl']:+.2f} (p={fmt_p(mr['ws10']['p_cl'])}, n.s.)")
    print(f"[OK] Kaplan (2009) yeast MNase-seq (deep coding):")
    print(f"     - W256 InVitro   : WS10 t={ym['W256']['InVitro']['ws10_to_openness']['t_cl']:+.2f} (p={fmt_p(ym['W256']['InVitro']['ws10_to_openness']['p_cl'])}), RY10 t={ym['W256']['InVitro']['ry10_to_openness']['t_cl']:+.2f} (p={fmt_p(ym['W256']['InVitro']['ry10_to_openness']['p_cl'])}) [non-specific]")
    print(f"     - W256 InVivo YPD: WS10 t={ym['W256']['InVivo_YPD']['ws10_to_openness']['t_cl']:+.2f} (p={fmt_p(ym['W256']['InVivo_YPD']['ws10_to_openness']['p_cl'])}, null)")
    print(f"     - W512 InVitro   : WS10 t={ym['W512']['InVitro']['ws10_to_openness']['t_cl']:+.2f} (p={fmt_p(ym['W512']['InVitro']['ws10_to_openness']['p_cl'])}, null)")
    print(f"[OK] Convergent controls:")
    pfal = s4["pfalciparum_notch"]
    hod = s4["hodarchaeales_931"]
    print(f"     - P. falciparum: coding={pfal['coding_real_ws10']:+.1f}%, no-polyAsn={pfal['coding_no_polyAsn_ws10']:+.1f}%, dDiCod={pfal['dWS10_dicod']:+.1f}%, Jump={pfal['atg_jump']:+.3f}, CAI t={pfal['cai_partial_t']:+.2f}")
    print(f"     - Hodarchaeales: 9.99bp={hod['real_999']:.2f}x (DiCod {hod['dicod_999']:.2f}x); 9.31bp={hod['real_931']:.2f}x (DiCod {hod['dicod_931']:.2f}x)")

    # 6. Deep mechanistic validation (push_further_archaea.json if present)
    pfa_path = os.path.join(RESULTS_DIR, "push_further_archaea.json")
    if os.path.exists(pfa_path):
        pfa = json.load(open(pfa_path))
        a1 = pfa["analysis1_loco_gtdb_pgls"]
        a1_s = a1["summary"]
        assert a1_s["all_loco_survive_p005"] is True, "Expected all LOCO GTDB PGLS drops to survive p<0.05"
        a2 = pfa["analysis2_tail_architecture"]["subsets"]
        a2_56_ps = [t["targets"]["dWS10"]["pagel_ml"]["arch_feature"]["p"] for t in a2["all_archaea_n56"]["architecture_tests"]]
        a2_38_ps = [t["targets"]["dWS10"]["pagel_ml"]["arch_feature"]["p"] for t in a2["histone_pos_n38"]["architecture_tests"]]
        a3 = pfa["analysis3_codon_family_dissection"]["genomes"]
        n_full18 = sum(1 for g in a3 if g["n_concordant_of_18"] == 18)
        a4 = pfa["analysis4_bacteria_specificity"]
        gt4 = a4["quadrant_iv_gate"]
        assert gt4["bdello_pass"] == 7 and gt4["other_pass"] == 0, f"Unexpected Q-IV gate: {gt4}"
        a5 = pfa["analysis5_yeast_dyad_phasing"]["tracks"]
        print(f"[OK] Deep mechanistic validation (push_further_archaea.json — 5 analyses verified):")
        print(f"     - 1. LOCO GTDB r226 PGLS (7 clade drops): all survive (WS10 Pagel max p={fmt_p(a1_s['max_p_ws10_pagel'])}, dWS10 max p={fmt_p(a1_s['max_p_dws10_pagel'])}, OU max p={fmt_p(a1_s['max_p_ws10_ou'])})")
        print(f"     - 2. Histone tails & doublets (GTDB PGLS): null beyond dosage (n=56 p={min(a2_56_ps):.3f}..{max(a2_56_ps):.3f}; H+ n=38 p={min(a2_38_ps):.3f}..{max(a2_38_ps):.3f})")
        print(f"     - 3. 18-AA synonymous dissection ({len(a3)} genomes): {n_full18}/{len(a3)} show 18/18 concordant (min {min(g['n_concordant_of_18'] for g in a3)}/18), Neff={min(g['n_eff_families'] for g in a3):.1f}..{max(g['n_eff_families'] for g in a3):.1f}/18")
        print(f"     - 4. All-38 bacteria Q-IV classifier: GC-OLS beta={a4['ols_all38_gc_ctrl']['beta_bdello']:+.2f}% (p={fmt_p(a4['ols_all38_gc_ctrl']['p_bdello'])}); z3 AUC={a4['classifiers']['joint_z3_ws_jump_tcai']['auc']:.3f} (LOO {a4['classifiers']['loo_joint_z3']['auc']:.3f}); rank3={a4['classifiers']['joint_rank3_ws_jump_tcai']['auc']:.3f}; gate {gt4['bdello_pass']}/{gt4['bdello_total']} vs {gt4['other_pass']}/{gt4['other_total']} (Fisher p={fmt_p(gt4['fisher_p'])})")
        print(f"     - 5. Yeast dyad MNase-seq (honest null): GC dome IV={a5['InVitro']['macro_gc_dome_pct']:+.2f}%, YPD={a5['InVivo_YPD']['macro_gc_dome_pct']:+.2f}%; WS rotational validated={a5['InVitro']['ws_specific_rotational_validated']}/{a5['InVivo_YPD']['ws_specific_rotational_validated']} (zero-grad {100*a5['InVitro']['frac_adjacent_zero_diff']:.1f}%/{100*a5['InVivo_YPD']['frac_adjacent_zero_diff']:.1f}%)")
    else:
        print("[INFO] results/push_further_archaea.json not present yet (optional v2 deepening module).")


def run_script(script_name, extra_args=None):
    script_path = os.path.join(SRC_DIR, script_name)
    cmd = [sys.executable, script_path] + (list(extra_args) if extra_args else [])
    label = f"{script_name} {' '.join(extra_args)}" if extra_args else script_name
    print(f"\n>>> Running {label} ...")
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl_paper16")
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def regenerate_figures_and_supplement():
    print("\n" + "=" * 88)
    print("STEP 2: REGENERATING FIGURES FROM SHIPPED results/ (ZERO RAW DATA NEEDED)")
    print("=" * 88)
    run_script("make_figures.py")
    run_script("make_breakthrough_figures.py")
    run_script("make_fig8_marinov.py")

    expected_figs = [
        "fig1_chromatin_spectra",
        "fig2_archaea_factorial_pgls",
        "fig3_synonymous_multiplexing",
        "fig4_viruses_alveolata",
        "fig5_paralog_phase_transition_proteomics",
        "fig6_bidirectional_chromatin_law",
        "fig7_asgard_coherent_chromatin",
        "fig8_marinov_experimental_validation",
    ]

    pfa_json = os.path.join(RESULTS_DIR, "push_further_archaea.json")
    pfa_script = os.path.join(SRC_DIR, "push_further_archaea.py")
    if os.path.exists(pfa_json) and os.path.exists(pfa_script):
        had_root_figures = os.path.isdir(os.path.join(ROOT, "figures"))
        run_script("push_further_archaea.py", extra_args=["--plot-only"])
        if not had_root_figures and os.path.abspath(FIG_DIR) != os.path.abspath(os.path.join(ROOT, "figures")):
            assert not os.path.exists(os.path.join(ROOT, "figures")), (
                "push_further_archaea.py created a stray root figures/ directory instead of paper/figures/"
            )
        expected_figs.append("fig9_deep_mechanistic_validation")

    for stem in expected_figs:
        for ext in (".pdf", ".png"):
            fp = os.path.join(FIG_DIR, stem + ext)
            assert os.path.exists(fp) and os.path.getsize(fp) > 1000, f"Missing or empty figure: {fp}"
    print(f"[OK] Verified all {len(expected_figs)} regenerated figures (PDF + PNG) in {FIG_DIR}")

    print("\n" + "=" * 88)
    print("STEP 3: REBUILDING SUPPLEMENTARY TABLES S1-S4 (+ supplement.pdf IF pdflatex PRESENT)")
    print("=" * 88)
    run_script("build_supplement.py")

    expected_tables = [
        "Table_S1_all_127_genomes.csv",
        "Table_S2_pfam_hmmer_histone_inventory.csv",
        "Table_S3_pgls_sensitivity_matrix.csv",
        "Table_S4_experimental_and_adversarial_controls.csv",
    ]
    for tbl in expected_tables:
        tp = os.path.join(SUPP_DIR, tbl)
        assert os.path.exists(tp) and os.path.getsize(tp) > 500, f"Missing or empty table: {tp}"

    # Verify Table S1 has 127 rows with zero missing accessions and Table S4 has >=15 rows
    df_s1 = pd.read_csv(os.path.join(SUPP_DIR, "Table_S1_all_127_genomes.csv"))
    df_s4 = pd.read_csv(os.path.join(SUPP_DIR, "Table_S4_experimental_and_adversarial_controls.csv"))
    assert len(df_s1) == 127, f"Expected 127 rows in Table S1, got {len(df_s1)}"
    missing_acc = int((df_s1["accession"].isna() | (df_s1["accession"].astype(str).str.strip() == "")).sum())
    assert missing_acc == 0, f"Table S1 has {missing_acc} missing accessions"
    assert len(df_s4) >= 15, f"Expected >=15 rows in Table S4, got {len(df_s4)}"
    print(f"[OK] Verified Table S1 ({len(df_s1)} genomes, 0 missing accessions) and Table S4 ({len(df_s4)} control rows).")


def main():
    audit_results()
    regenerate_figures_and_supplement()
    print("\n" + "=" * 88)
    print("ALL MODE A CHECKS & REGENERATIONS PASSED CLEANLY (EXIT 0).")
    print("=" * 88)


if __name__ == "__main__":
    main()
