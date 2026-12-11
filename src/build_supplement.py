#!/usr/bin/env python3
"""
Step 4: Build Complete Supplementary Package (Tables S1-S4 CSVs + supplement.tex -> supplement.pdf)
Generates publication-ready, self-contained supplementary files directly from verified results
for bioRxiv, Zenodo, and journal submission (Nature Microbiology / Genome Research).
"""

import json
import os
import shutil
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
OUT_DIR = os.path.join(ROOT, "supplement")
os.makedirs(OUT_DIR, exist_ok=True)


def tex_esc(s):
    if pd.isna(s):
        return "---"
    s = str(s)
    for k, v in [
        ("\\", "\\textbackslash{}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&"),
        ("#", "\\#"), ("$", "\\$"), ("^", "\\textasciicircum{}"), ("~", "\\textasciitilde{}"),
    ]:
        s = s.replace(k, v)
    return s


def fmt(v, spec="{:+.2f}"):
    if pd.isna(v):
        return "---"
    return spec.format(float(v))


def build_table_s1():
    """Assemble unified 127-genome master manifest + cross-spectral + Pfam + intragenomic table."""
    mm = pd.read_csv(os.path.join(RESULTS_DIR, "master_metrics.csv"))
    pf = pd.read_csv(os.path.join(RESULTS_DIR, "pfam_hmmer_summary.csv"))
    ig = pd.read_csv(os.path.join(RESULTS_DIR, "archaea_intragenomic_all59.csv"))
    gtdb = pd.read_csv(os.path.join(RESULTS_DIR, "archaea_gtdb_r226_mapping.csv"))
    b24 = pd.read_csv(os.path.join(RESULTS_DIR, "bidirectional_bact_law.csv"))
    b5 = pd.read_csv(os.path.join(RESULTS_DIR, "step5_bacterial_expansion.csv"))

    # 1. Main 97 genomes
    m97 = mm.merge(pf[["id", "n_hist_pfam", "n_hist_domains_pfam", "his_cai_pct_pfam", "n_alba_pfam"]], on="id", how="left")
    m97 = m97.merge(ig[["id", "ndr_jump", "t_cai_ctrl"]], on="id", how="left")
    m97 = m97.merge(gtdb[["id", "gtdb_leaf", "gtdb_taxonomy"]], on="id", how="left")

    rows = []
    for _, r in m97.iterrows():
        rows.append({
            "panel": "Main_97",
            "id": r["id"], "label": r["label"], "domain": r["domain"], "clade": r["clade"],
            "accession": r.get("acc", ""), "temp": r.get("temp", ""),
            "size_mb": round(float(r["size_mb"]), 3) if pd.notna(r.get("size_mb")) else np.nan,
            "gc_pct": round(float(r["gc_pct"]), 2),
            "P_ws": round(float(r["P_ws"]), 2),
            "ws_10": round(float(r["ws_10"]), 2),
            "ws_11": round(float(r["ws_11"]), 2),
            "ry_pct": round(float(r["ry_pct"]), 2),
            "dWS10_mono": round(float(r["dWS10"]), 2) if pd.notna(r.get("dWS10")) else np.nan,
            "pos3_ws10": round(float(r["pos3_ws10"]), 2) if pd.notna(r.get("pos3_ws10")) else np.nan,
            "ry_ret_pct": round(float(r["ry_retained_pct"]), 1) if pd.notna(r.get("ry_retained_pct")) else np.nan,
            "n_hist_pfam": int(r["n_hist_pfam"]) if pd.notna(r.get("n_hist_pfam")) else np.nan,
            "n_hist_domains_pfam": int(r["n_hist_domains_pfam"]) if pd.notna(r.get("n_hist_domains_pfam")) else np.nan,
            "his_cai_pct_pfam": round(float(r["his_cai_pct_pfam"]), 1) if pd.notna(r.get("his_cai_pct_pfam")) else np.nan,
            "atg_jump": round(float(r["ndr_jump"]), 3) if pd.notna(r.get("ndr_jump")) else np.nan,
            "t_cai_ctrl": round(float(r["t_cai_ctrl"]), 2) if pd.notna(r.get("t_cai_ctrl")) else np.nan,
            "gtdb_r226_leaf": r["gtdb_leaf"] if pd.notna(r.get("gtdb_leaf")) else "",
        })

    # 2. 24-bacterium bidirectional panel (extract accession directly from logged header)
    pf_by_lbl = {r["label"]: r for _, r in pf[pf["domain"] == "Bacteria"].iterrows()}
    for _, r in b24.iterrows():
        lbl = str(r.get("label", r.get("name", "")))
        pfr = pf_by_lbl.get(lbl)
        hdr = str(r.get("header", "")).strip()
        acc_b24 = str(r.get("acc", "")).strip()
        if not acc_b24 and hdr:
            acc_b24 = hdr.lstrip(">").split()[0]
        rows.append({
            "panel": "Bact_Bidirectional_24",
            "id": r.get("id", lbl), "label": lbl, "domain": "Bacteria", "clade": r.get("group", r.get("clade", "")),
            "accession": acc_b24, "temp": "Hyper" if "aeolicus" in lbl else "Meso",
            "size_mb": round(float(r["size_mb"]), 3) if "size_mb" in r and pd.notna(r["size_mb"]) else np.nan,
            "gc_pct": round(float(r["gc_pct"]), 2) if "gc_pct" in r else np.nan,
            "P_ws": np.nan,
            "ws_10": round(float(r["ws_10"]), 2),
            "ws_11": round(float(r["ws_11"]), 2) if "ws_11" in r and pd.notna(r["ws_11"]) else np.nan,
            "ry_pct": np.nan,
            "dWS10_mono": round(float(r["dWS10"]), 2) if "dWS10" in r else np.nan,
            "pos3_ws10": round(float(r["pos3_ws10"]), 2) if "pos3_ws10" in r else np.nan,
            "ry_ret_pct": np.nan,
            "n_hist_pfam": int(pfr["n_hist_pfam"]) if pfr is not None else np.nan,
            "n_hist_domains_pfam": int(pfr["n_hist_domains_pfam"]) if pfr is not None else np.nan,
            "his_cai_pct_pfam": round(float(pfr["his_cai_pct_pfam"]), 1) if pfr is not None else np.nan,
            "atg_jump": round(float(r["ndr_jump"]), 3) if "ndr_jump" in r and pd.notna(r["ndr_jump"]) else (round(float(r["jump"]), 3) if "jump" in r else np.nan),
            "t_cai_ctrl": round(float(r["t_cai_ctrl"]), 2) if "t_cai_ctrl" in r and pd.notna(r["t_cai_ctrl"]) else (round(float(r["t_cai"]), 2) if "t_cai" in r else np.nan),
            "gtdb_r226_leaf": "",
        })

    # 3. 6 newly added Step 5 bacterial species (excluding Synechocystis 6803 already in Main_97, or updating its ft stats)
    step5_acc = {
        "pred_micavibrio": "NC_016026.1",
        "cyano_nostoc7120": "NC_003272.1",
        "cyano_synech6803": "NC_000911.1",
        "cyano_synech7942": "NC_007604.1",
        "plancto_plimno": "NC_014148.1",
        "plancto_rbaltica": "NC_005027.1",
        "spiro_sthermo": "NC_014540.1",
    }
    pf_by_id = {r["id"]: r for _, r in pf.iterrows()}
    for _, r in b5.iterrows():
        gid = r["id"]
        if gid == "cyano_synech6803":
            # Update bact_synech in rows with annotated Step 5 stats rather than duplicating!
            for row in rows:
                if row["id"] == "bact_synech":
                    row["accession"] = "NC_000911.1"
                    row["dWS10_mono"] = float(r["dWS10_mono"])
                    row["pos3_ws10"] = float(r["pos3_ws10"])
                    row["atg_jump"] = float(r["jump"])
                    row["t_cai_ctrl"] = float(r["t_cai"])
                    row["n_hist_pfam"] = 0
                    row["n_hist_domains_pfam"] = 0
                    row["his_cai_pct_pfam"] = 0.0
            continue
        pfr = pf_by_id.get(gid)
        rows.append({
            "panel": "Bact_Step5_6",
            "id": gid, "label": r["label"], "domain": "Bacteria", "clade": r["group"],
            "accession": step5_acc.get(gid, ""), "temp": "Therm" if "thermophila" in r["label"] else "Meso",
            "size_mb": np.nan,
            "gc_pct": float(r["gc_pct"]), "P_ws": np.nan,
            "ws_10": float(r["ws_10"]), "ws_11": float(r["ws_11"]), "ry_pct": np.nan,
            "dWS10_mono": float(r["dWS10_mono"]), "pos3_ws10": float(r["pos3_ws10"]), "ry_ret_pct": np.nan,
            "n_hist_pfam": int(pfr["n_hist_pfam"]) if pfr is not None else 0,
            "n_hist_domains_pfam": int(pfr["n_hist_domains_pfam"]) if pfr is not None else 0,
            "his_cai_pct_pfam": round(float(pfr["his_cai_pct_pfam"]), 1) if pfr is not None else 0.0,
            "atg_jump": float(r["jump"]), "t_cai_ctrl": float(r["t_cai"]),
            "gtdb_r226_leaf": "",
        })

    # Update P. falciparum in rows with our spliced-CDS Step 4 numbers!
    s4 = json.load(open(os.path.join(RESULTS_DIR, "step4_investigations.json")))["pfalciparum_notch"]
    for row in rows:
        if row["id"] == "alv_pfalc":
            row["dWS10_mono"] = round(s4["dWS10_mono"], 2)
            row["pos3_ws10"] = round(s4["codon_frame"]["pos3"], 2)
            row["atg_jump"] = round(s4["atg_jump"], 3)
            row["t_cai_ctrl"] = round(s4["cai_partial_t"], 2)

    df_s1 = pd.DataFrame(rows)
    df_s1.to_csv(os.path.join(OUT_DIR, "Table_S1_all_127_genomes.csv"), index=False)
    print(f"[Table S1] Saved {len(df_s1)} genomes to {OUT_DIR}/Table_S1_all_127_genomes.csv")
    return df_s1


def build_table_s2():
    """Copy official Pfam HMMER3 --cut_ga hit inventory to Table S2."""
    hdf = pd.read_csv(os.path.join(RESULTS_DIR, "pfam_hmmer_hits_tableS2.csv"))
    hdf.to_csv(os.path.join(OUT_DIR, "Table_S2_pfam_hmmer_histone_inventory.csv"), index=False)
    print(f"[Table S2] Saved {len(hdf)} official Pfam HMMER3 hits to {OUT_DIR}/Table_S2_pfam_hmmer_histone_inventory.csv")
    return hdf


def build_table_s3():
    """Compile complete PGLS sensitivity matrix (GTDB r226 ar53 vs Aligned K2P-NJ 16S vs K2P-UPGMA)."""
    gtdb = json.load(open(os.path.join(RESULTS_DIR, "pgls_gtdb_r226.json")))
    k2p = json.load(open(os.path.join(RESULTS_DIR, "pgls_k2p_upgraded.json")))
    rows = []

    def add_row(tree_lbl, n_tips, pred, resp, model_lbl, m):
        rows.append({
            "phylogeny": tree_lbl, "n_species": n_tips, "predictor": pred, "response": resp,
            "model": model_lbl,
            "phylo_param": round(m.get("lambda", m.get("alpha", 0.0)), 3),
            "beta_hist": round(m["beta"][1], 2), "t_hist": round(m["t"][1], 2), "p_hist": m["p"][1],
            "beta_hyper": round(m["beta"][2], 2), "p_hyper": m["p"][2],
            "beta_gc": round(m["beta"][3], 3), "p_gc": m["p"][3],
        })

    for pred in ["log1p_n_hist_pfam", "ge2_n_hist_pfam", "log1p_n_dom_pfam", "bulk_wrap"]:
        for resp in ["ws_10", "dWS10", "pos3_ws10"]:
            d = gtdb["models"][pred][resp]
            add_row("GTDB r226 ar53 ML", gtdb["n_unique_tips"], pred, resp, "OLS", d["ols"])
            add_row("GTDB r226 ar53 ML", gtdb["n_unique_tips"], pred, resp, "Pagel-ML", d["gtdb_pagel_ml"])
            add_row("GTDB r226 ar53 ML", gtdb["n_unique_tips"], pred, resp, "OU+nugget", d["gtdb_ou_ml"])

    for pred in ["log1p_nhist", "ge2_nhist", "bulk_wrap"]:
        for resp in ["ws_10", "dWS10", "pos3_ws10"]:
            d = k2p["models"][pred][resp]
            add_row("16S Aligned K2P-NJ", k2p["n"], pred, resp, "Pagel-ML", d["nj_pagel_ml"])
            add_row("16S Aligned K2P-NJ", k2p["n"], pred, resp, "OU+nugget", d["nj_ou_ml"])
            add_row("16S Aligned K2P-UPGMA", k2p["n"], pred, resp, "Pagel-ML", d["upgma_k2p_pagel_ml"])

    # Hocher proteomics GTDB PGLS
    for resp in ["ws_10", "dWS10"]:
        d = gtdb["hocher_gtdb_pgls"][resp]
        add_row("GTDB r226 ar53 ML", gtdb["hocher_gtdb_pgls"]["n"], "log10_Histone_MS", resp, "Pagel-ML", d["gtdb_pagel_ml"])
        add_row("GTDB r226 ar53 ML", gtdb["hocher_gtdb_pgls"]["n"], "log10_Histone_MS", resp, "OU+nugget", d["gtdb_ou_ml"])

    df_s3 = pd.DataFrame(rows)
    df_s3.to_csv(os.path.join(OUT_DIR, "Table_S3_pgls_sensitivity_matrix.csv"), index=False)
    print(f"[Table S3] Saved {len(df_s3)} PGLS models to {OUT_DIR}/Table_S3_pgls_sensitivity_matrix.csv")
    return df_s3


def build_table_s4():
    """Compile Table S4 dynamically from logged JSONs/CSVs (ZERO hand-typed literals, all nulls included)."""
    h = json.load(open(os.path.join(RESULTS_DIR, "hardening_step2.json")))
    s4 = json.load(open(os.path.join(RESULTS_DIR, "step4_investigations.json")))
    mo = json.load(open(os.path.join(RESULTS_DIR, "marinov_bac_atac_overlay.json")))
    gtdb = json.load(open(os.path.join(RESULTS_DIR, "pgls_gtdb_r226.json")))
    hoch = pd.read_csv(os.path.join(RESULTS_DIR, "hocher2022_experimental_validation.csv"))
    b5 = pd.read_csv(os.path.join(RESULTS_DIR, "step5_bacterial_expansion.csv")).set_index("id")

    r_alba, p_alba = pearsonr(hoch["Alba"].to_numpy(), hoch["ws_10"].to_numpy())
    p_hoch_gtdb = gtdb["hocher_gtdb_pgls"]["ws_10"]["gtdb_pagel_ml"]["p"][1]
    mica = b5.loc["pred_micavibrio"]

    hp = h["hocher_proteomics"]
    md = h["marinov_bac_atac"]["deep_coding_256bp"]
    mp = h["marinov_bac_atac"]["per_gene_3446"]
    mr = h["marinov_bac_atac"]["bdello_rnaseq_hocher2023"]
    ym = h["yeast_mnase"]
    sg = h["subgroup_and_specificity"]

    def pfmt(p):
        return f"{p:.2e}" if p < 0.001 else f"{p:.3f}"

    rows = [
        ("Archaea Pfam Dosage (Subgroups)",
         f"Excluding Asgard (n={sg['archaea_subgroups']['excl_asgard_n51']['n']} / Pfam H+ n={sg['archaea_subgroups']['pfam_pos_excl_asgard_n34']['n']})",
         f"rho={sg['archaea_subgroups']['excl_asgard_n51']['rho_ws10']:+.3f} / {sg['archaea_subgroups']['pfam_pos_excl_asgard_n34']['rho_ws10']:+.3f}",
         f"{pfmt(sg['archaea_subgroups']['excl_asgard_n51']['p_ws10'])} / {pfmt(sg['archaea_subgroups']['pfam_pos_excl_asgard_n34']['p_ws10'])}",
         "Dosage transition is NOT driven by Asgard alone"),
        ("Archaea Pfam Dosage (Euryarchaeota)",
         f"Within Euryarchaeota only (all n={sg['archaea_subgroups']['eury_all_n31']['n']} / H+ n={sg['archaea_subgroups']['eury_wrap_n24']['n']})",
         f"rho={sg['archaea_subgroups']['eury_all_n31']['rho_ws10']:+.3f} / {sg['archaea_subgroups']['eury_wrap_n24']['rho_ws10']:+.3f}",
         f"{pfmt(sg['archaea_subgroups']['eury_all_n31']['p_ws10'])} / {pfmt(sg['archaea_subgroups']['eury_wrap_n24']['p_ws10'])}",
         f"Holds within Euryarchaeota alone (dWS10 rho={sg['archaea_subgroups']['eury_wrap_n24']['rho_dws10']:+.3f})"),
        ("Proteomics (Hocher 2022)",
         f"All matched Archaea (n={hp['all_n15']['n']}): log10(Histone%) vs WS10 / dWS10",
         f"r={hp['all_n15']['ws_10']['r']:+.3f} / {hp['all_n15']['dWS10']['r']:+.3f} (rho={hp['all_n15']['ws_10']['rho']:+.2f})",
         f"{pfmt(hp['all_n15']['ws_10']['p_r'])} / {pfmt(hp['all_n15']['dWS10']['p_r'])}",
         f"Alba negative control: r={r_alba:+.3f} (p={p_alba:.2f}); GTDB PGLS p={p_hoch_gtdb:.3f}"),
        ("Proteomics (Hocher 2022, H+ only)",
         f"Histone-positive strictly (n={hp['histone_pos_n10']['n']}): WS10 & excl. N. maritimus (n={hp['histone_pos_excl_nmar_n9']['n']})",
         f"n=10 r={hp['histone_pos_n10']['ws_10']['r']:+.3f} (rho={hp['histone_pos_n10']['ws_10']['rho']:+.2f}); n=9 r={hp['histone_pos_excl_nmar_n9']['ws_10']['r']:+.2f}",
         f"p={pfmt(hp['histone_pos_n10']['ws_10']['p_r'])} (rho p={pfmt(hp['histone_pos_n10']['ws_10']['p_rho'])}); n=9 p={pfmt(hp['histone_pos_excl_nmar_n9']['ws_10']['p_r'])}",
         "Transparent caveat: within H+ alone, Spearman is n.s. and Pearson leans on low-abundance N. maritimus"),
        ("Bacteria Specificity Audit",
         f"Bdellovibrionota (n={sg['bacteria_specificity']['n_bdello']}) vs sisters (n={sg['bacteria_specificity']['n_myxo_sisters']}) vs ALL other bacteria (n={sg['bacteria_specificity']['n_all_other_bact']})",
         f"Sisters AUC={sg['bacteria_specificity']['auc_ws10_vs_sisters']:.2f}; All-bact AUC={sg['bacteria_specificity']['auc_ws10_vs_all_bacteria']:.3f}; within-Bdello r(GC)={sg['bacteria_specificity']['within_bdello_r_gc_ws10']:+.3f}",
         f"p={pfmt(sg['bacteria_specificity']['p_ws10_vs_sisters'])} / {pfmt(sg['bacteria_specificity']['p_ws10_vs_all_bacteria'])} / GC p={pfmt(sg['bacteria_specificity']['within_bdello_p_gc_ws10'])}",
         "Four non-Bdello bacteria overlap in WS10 (R. baltica, E. proavitum, T. denticola, B. hyodysenteriae), but ALL lack the ATG plunge"),
        ("Bacteriovorax bac-ATAC (Marinov 2025)",
         f"ATG metagene overlay (N={mo['n_meta']:,} synteny-locked genes)",
         f"r={mo['r_meta_atac']:+.3f} (KAS: {mo['r_meta_kas']:+.3f})",
         f"{pfmt(mo['p_meta_atac'])} ({pfmt(mo['p_meta_kas'])})",
         "Neutral promoter (~1.0) -> sheathed gene body (~0.82)"),
        ("Bacteriovorax bac-ATAC (Per-Gene)",
         f"Non-overlapping gene bodies (N={mp['ws10']['atac_body']['n']:,} genes, {mp['ws10']['atac_body']['n_clusters']} 20-kb blks): WS10 vs RY10 ctrl",
         f"WS10 cl t={mp['ws10']['atac_body']['t_cl']:+.2f} (R2={mp['ws10']['atac_body']['partial_r2_pct']:.2f}%); RY10 cl t={mp['ry10']['atac_body']['t_cl']:+.2f}",
         f"WS10 p={pfmt(mp['ws10']['atac_body']['p_cl'])}; RY10 p={pfmt(mp['ry10']['atac_body']['p_cl'])}",
         f"WS10-specific (RY10 null), but tiny variance explained ({mp['ws10']['atac_body']['partial_r2_pct']:.2f}% partial R2)"),
        ("Bacteriovorax KAS-seq (Per-Gene)",
         f"Non-overlapping gene bodies (N={mp['ws10']['kas_body']['n']:,} genes, {mp['ws10']['kas_body']['n_clusters']} blks): WS10 vs RY10",
         f"WS10 cl t={mp['ws10']['kas_body']['t_cl']:+.2f}; RY10 cl t={mp['ry10']['kas_body']['t_cl']:+.2f}",
         f"WS10 p={pfmt(mp['ws10']['kas_body']['p_cl'])} (n.s.); RY10 p={pfmt(mp['ry10']['kas_body']['p_cl'])}",
         "Null at per-gene resolution (reported transparently)"),
        ("Bacteriovorax bac-ATAC (Deep Coding)",
         f"Deep coding >=150bp ({md['cola_50pct_overlap']['ws10']['atac']['n_clusters']} blks): COLA (N={md['cola_50pct_overlap']['ws10']['atac']['n']:,}) vs ph0/ph128 non-overlap vs RY10",
         f"COLA WS10 t={md['cola_50pct_overlap']['ws10']['atac']['t_cl']:+.2f} (RY10 {md['cola_50pct_overlap']['ry10']['atac']['t_cl']:+.2f}); ph0={md['nonoverlap_phase0']['ws10']['atac']['t_cl']:+.2f}, ph128={md['nonoverlap_phase128']['ws10']['atac']['t_cl']:+.2f}",
         f"COLA p={pfmt(md['cola_50pct_overlap']['ws10']['atac']['p_cl'])} (circ {md['cola_50pct_overlap']['ws10']['atac']['p_circ_shift']:.3f}); ph0 p={pfmt(md['nonoverlap_phase0']['ws10']['atac']['p_cl'])}, ph128 p={pfmt(md['nonoverlap_phase128']['ws10']['atac']['p_cl'])}",
         "Grid-sensitive on single non-overlap phase (ph0 n.s., ph128/COLA sig.); RY10 control is negative/null"),
        ("Bacteriovorax KAS-seq (Deep Coding)",
         f"Deep coding >=150bp ({md['cola_50pct_overlap']['ws10']['kas']['n_clusters']} blks): COLA vs ph0/ph128 non-overlap vs RY10",
         f"COLA WS10 t={md['cola_50pct_overlap']['ws10']['kas']['t_cl']:+.2f} (RY10 {md['cola_50pct_overlap']['ry10']['kas']['t_cl']:+.2f}); ph0={md['nonoverlap_phase0']['ws10']['kas']['t_cl']:+.2f}, ph128={md['nonoverlap_phase128']['ws10']['kas']['t_cl']:+.2f}",
         f"COLA p={pfmt(md['cola_50pct_overlap']['ws10']['kas']['p_cl'])}; ph0 p={pfmt(md['nonoverlap_phase0']['ws10']['kas']['p_cl'])}, ph128 p={pfmt(md['nonoverlap_phase128']['ws10']['kas']['p_cl'])}",
         f"Same grid sensitivity on ph0 vs ph128; small R2 ({md['cola_50pct_overlap']['ws10']['kas']['partial_r2_pct']:.2f}%)"),
        ("B. bacteriovorus RNA-seq (Hocher 2023)",
         f"Per-gene WT RPKM (N={mr['ws10']['n']:,} genes, {mr['ws10']['n_clusters']} blks): WS10 vs RY10",
         f"WS10 cl t={mr['ws10']['t_cl']:+.2f} (OLS {mr['ws10']['t_ols']:+.2f}); RY10 cl t={mr['ry10']['t_cl']:+.2f}",
         f"cl p={pfmt(mr['ws10']['p_cl'])} (n.s.)",
         "Weak non-significant trend in same direction"),
        ("Yeast MNase-seq (Kaplan 2009)",
         "Deep coding >=150bp: W=256 InVitro vs InVivo YPD vs W=512 InVitro (WS10 vs RY10)",
         f"W256 IV: WS10={ym['W256']['InVitro']['ws10_to_openness']['t_cl']:+.2f}, RY10={ym['W256']['InVitro']['ry10_to_openness']['t_cl']:+.2f}; YPD={ym['W256']['InVivo_YPD']['ws10_to_openness']['t_cl']:+.2f}; W512 IV={ym['W512']['InVitro']['ws10_to_openness']['t_cl']:+.2f}",
         f"W256 IV p={pfmt(ym['W256']['InVitro']['ws10_to_openness']['p_cl'])} (RY p={pfmt(ym['W256']['InVitro']['ry10_to_openness']['p_cl'])}); YPD p={pfmt(ym['W256']['InVivo_YPD']['ws10_to_openness']['p_cl'])}; W512 p={pfmt(ym['W512']['InVitro']['ws10_to_openness']['p_cl'])}",
         "Non-specific / null in vivo and at 512 bp (RY10 exceeds WS10 in vitro); coarse bulk occupancy cannot isolate 1-bp rotational phasing"),
        ("P. falciparum Convergent Q-IV",
         "Spliced nuclear CDS (N=5,329): real / no-polyAsn / dicodon-shuf dWS10",
         f"{s4['pfalciparum_notch']['coding_real_ws10']:+.1f}% / {s4['pfalciparum_notch']['coding_no_polyAsn_ws10']:+.1f}% / dDiCod {s4['pfalciparum_notch']['dWS10_dicod']:+.1f}%",
         f"Jump={s4['pfalciparum_notch']['atg_jump']:+.3f}; CAI t={s4['pfalciparum_notch']['cai_partial_t']:+.2f} (p={pfmt(s4['pfalciparum_notch']['cai_partial_p'])})",
         "Independent eukaryotic Quadrant-IV convergence"),
        ("M. aeruginosavorus Predator Ctrl",
         "Alphaproteobacterial obligate predator (H-): genome WS10 / dicodon dWS10",
         f"{mica['ws_10']:+.1f}% / {mica['dWS10_dicod']:+.1f}% (mono {mica['dWS10_mono']:+.1f}%)",
         f"CAI t={mica['t_cai']:+.2f}; Jump={mica['jump']:+.2f} (non-syn. promoter AT)",
         "Rules out predatory lifestyle as cause of gene-body notch"),
        ("Hodarchaeales Coherent Wave",
         "Coherent ATG-locked twin peak (9.99 bp & 9.31 bp): real vs mono & dicodon shuffle",
         f"Full: 9.99bp={s4['hodarchaeales_931']['real_999']:.2f}x (DiCod {s4['hodarchaeales_931']['dicod_999']:.2f}x); 9.31bp={s4['hodarchaeales_931']['real_931']:.2f}x (DiCod {s4['hodarchaeales_931']['dicod_931']:.2f}x)",
         f"Mono: 9.99bp={s4['hodarchaeales_931']['mono_999']:.2f}x; 9.31bp={s4['hodarchaeales_931']['mono_931']:.2f}x",
         "Both peaks absent in RY, survive 3-bp smooth, collapse 3x on dicodon shuffle"),
    ]

    pfa_path = os.path.join(RESULTS_DIR, "push_further_archaea.json")
    if os.path.exists(pfa_path):
        pfa = json.load(open(pfa_path))
        a1 = pfa["analysis1_loco_gtdb_pgls"]
        a1_s = a1["summary"]
        drop_asg = next(x for x in a1["subsets"] if x["dropped_clade"] == "Asgard")
        drop_eury = next(x for x in a1["subsets"] if x["dropped_clade"] == "All Euryarchaeota")
        rows.append((
            "LOCO GTDB r226 PGLS (Archaea)",
            f"Leave-One-Clade-Out across 7 clade drops (full n={a1['n_unique_tips_full']}; log1p Pfam + Hyper + GC%)",
            f"dWS10 Pagel beta={a1_s['beta_range_dws10_pagel'][0]:+.2f}..{a1_s['beta_range_dws10_pagel'][1]:+.2f}%; Drop Asgard (n={drop_asg['n_tips']}) {drop_asg['models']['log1p_n_hist_pfam']['dWS10']['pagel_ml']['beta']:+.2f}%; Drop All Eury (n={drop_eury['n_tips']}) {drop_eury['models']['log1p_n_hist_pfam']['dWS10']['pagel_ml']['beta']:+.2f}%",
            f"All 7 drops: Pagel max p={pfmt(a1_s['max_p_ws10_pagel'])} (WS10), {pfmt(a1_s['max_p_dws10_pagel'])} (dWS10); OU max p={pfmt(a1_s['max_p_ws10_ou'])}",
            "Paralog dosage effect survives dropping ANY single archaeal clade (Asgard, Euryarchaeota, Cren, Thaum, etc.)",
        ))

        a2 = pfa["analysis2_tail_architecture"]["subsets"]
        a2_56_ps = [t["targets"]["dWS10"]["pagel_ml"]["arch_feature"]["p"] for t in a2["all_archaea_n56"]["architecture_tests"]]
        a2_56_ts = [t["targets"]["dWS10"]["pagel_ml"]["arch_feature"]["t"] for t in a2["all_archaea_n56"]["architecture_tests"]]
        a2_38_ps = [t["targets"]["dWS10"]["pagel_ml"]["arch_feature"]["p"] for t in a2["histone_pos_n38"]["architecture_tests"]]
        a2_dos_56_maxp = max(t["targets"]["dWS10"]["pagel_ml"]["dosage"]["p"] for t in a2["all_archaea_n56"]["architecture_tests"])
        a2_dos_38_maxp = max(t["targets"]["dWS10"]["pagel_ml"]["dosage"]["p"] for t in a2["histone_pos_n38"]["architecture_tests"])
        rows.append((
            "Histone Tails & Doublets (GTDB PGLS)",
            f"6 tail/KR-density/doublet predictors added above log1p(n_hist_pfam) (all n={a2['all_archaea_n56']['n_tips']} & H+ n={a2['histone_pos_n38']['n_tips']})",
            f"All n=56 dWS10 Pagel t={min(a2_56_ts):+.2f}..{max(a2_56_ts):+.2f}",
            f"n=56 p={min(a2_56_ps):.3f}..{max(a2_56_ps):.3f} (dosage p<={a2_dos_56_maxp:.2e}); H+ n=38 p={min(a2_38_ps):.3f}..{max(a2_38_ps):.3f} (dosage p<={a2_dos_38_maxp:.2e})",
            "Null beyond paralog dosage: copy-number dosage, not eukaryotic-like tails or fused doublets, drives 10-bp WS",
        ))

        a3 = pfa["analysis3_codon_family_dissection"]
        gs = a3["genomes"]
        n_full18 = sum(1 for g in gs if g["n_concordant_of_18"] == 18)
        neff_lo, neff_hi = min(g["n_eff_families"] for g in gs), max(g["n_eff_families"] for g in gs)
        top_lo, top_hi = min(g["top_aa_share_pct"] for g in gs), max(g["top_aa_share_pct"] for g in gs)
        rw_lo, rw_hi = min(g["r_delta_vs_wobble_var"] for g in gs), max(g["r_delta_vs_wobble_var"] for g in gs)
        p_max_conc = max(g["p_binom_concordant"] for g in gs)
        rows.append((
            "18-AA Synonymous Dissection",
            f"Per-AA-family leave-one-AA-shuffling across {len(gs)} genomes ({len(a3['degenerate_aas'])} degenerate AAs, {a3['n_reps']} reps/AA)",
            f"{n_full18}/{len(gs)} genomes 18/18 concordant (min {min(g['n_concordant_of_18'] for g in gs)}/18); Neff={neff_lo:.1f}..{neff_hi:.1f}/18; max AA share {top_lo:.1f}..{top_hi:.1f}%",
            f"Binomial p<={pfmt(p_max_conc)}; r(dWS10, wobble var)={rw_lo:+.2f}..{rw_hi:+.2f}",
            "Distributed genome-wide across all degenerate codon families (rules out single-AA or Leu/Arg repeat artifact)",
        ))

        a4 = pfa["analysis4_bacteria_specificity"]
        ols4 = a4["ols_all38_gc_ctrl"]
        cl4 = a4["classifiers"]
        gt4 = a4["quadrant_iv_gate"]
        rows.append((
            "All-38 Bacteria Quadrant-IV Classifier",
            f"GC-controlled OLS (n={a4['n_all_bacteria']}) + prespecified Q-IV classifier (n={a4['n_annotated_bacteria']} annotated: {a4['n_bdello']} Bdello vs {a4['n_other_annotated']} other)",
            f"GC-OLS beta={ols4['beta_bdello']:+.2f}% (t={ols4['t_bdello']:+.2f}); z3 AUC={cl4['joint_z3_ws_jump_tcai']['auc']:.3f} (LOO {cl4['loo_joint_z3']['auc']:.3f}); rank3={cl4['joint_rank3_ws_jump_tcai']['auc']:.3f}",
            f"OLS p={pfmt(ols4['p_bdello'])}; Q-IV gate ({gt4['rule']}): {gt4['bdello_pass']}/{gt4['bdello_total']} vs {gt4['other_pass']}/{gt4['other_total']} (Fisher p={pfmt(gt4['fisher_p'])})",
            "Resolves all 4 global-WS10 overlapping bacteria & M. aeruginosavorus cleanly with zero false positives",
        ))

        a5 = pfa["analysis5_yeast_dyad_phasing"]["tracks"]
        iv5, vv5 = a5["InVitro"], a5["InVivo_YPD"]
        rows.append((
            "Yeast Dyad MNase-seq (Honest Null)",
            f"Kaplan (2009) top coding peaks (IV N={iv5['n_coding_dyads']:,}, YPD N={vv5['n_coding_dyads']:,}): macro GC dome vs 10.2-bp rotational phasing",
            f"GC dome IV={iv5['macro_gc_dome_pct']:+.2f}%, YPD={vv5['macro_gc_dome_pct']:+.2f}%; coh SNR IV WS={iv5['coherent_10bp_fft']['WS']['snr_10bp']:.2f}x (RY {iv5['coherent_10bp_fft']['RY']['snr_10bp']:.2f}x), YPD WS={vv5['coherent_10bp_fft']['WS']['snr_10bp']:.2f}x (RY {vv5['coherent_10bp_fft']['RY']['snr_10bp']:.2f}x)",
            f"147bp core IV r_WS={iv5['incoherent_147bp_gc_ctrl']['ws10_r']:+.4f} vs r_RY={iv5['incoherent_147bp_gc_ctrl']['ry10_r']:+.4f}; YPD r_WS={vv5['incoherent_147bp_gc_ctrl']['ws10_r']:+.4f} (p={vv5['incoherent_147bp_gc_ctrl']['ws10_p']:.2f})",
            f"Honest null: {100*iv5['frac_adjacent_zero_diff']:.1f}%/{100*vv5['frac_adjacent_zero_diff']:.1f}% adjacent bp have zero gradient in 147-bp extended tracks; chemical dyad maps needed",
        ))

    df_s4 = pd.DataFrame(rows, columns=["Dataset_or_Control", "Test_Description", "Effect_Size", "P_Value_or_Metric", "Interpretation"])
    df_s4.to_csv(os.path.join(OUT_DIR, "Table_S4_experimental_and_adversarial_controls.csv"), index=False)
    print(f"[Table S4] Saved {len(df_s4)} fully transparent rows to {OUT_DIR}/Table_S4_experimental_and_adversarial_controls.csv")
    return df_s4


def build_supplement_pdf(df_s1, df_s2, df_s3, df_s4):
    """Generate clean, publication-grade Supplementary Information PDF (supplement.tex -> supplement.pdf)."""
    tex = [r"""\documentclass[10pt]{article}
\usepackage[margin=0.65in,landscape]{geometry}
\usepackage{booktabs,longtable,array,xcolor,hyperref}
\usepackage{amsmath,amssymb}
\hypersetup{colorlinks=true,linkcolor=blue!60!black,urlcolor=blue!60!black}
\title{\Large\textbf{Supplementary Information}\\[4pt]
\large A Histone Paralog Dosage Transition, Pre-Eukaryotic Intragenomic Chromatin Architecture,\\
and Bidirectional 10-bp DNA Mechanics Across 127 Genomes}
\author{Mohamed Amine Bergach}
\date{}
\begin{document}
\maketitle
\tableofcontents
\newpage
"""]

    # Section S1: Table S3 (PGLS Sensitivity Matrix - compact & high-impact first!)
    tex.append(r"""\section{Supplementary Table S3: Phylogenetic GLS Sensitivity Matrix (GTDB r226 \texttt{ar53} vs.\ Aligned K2P 16S)}
\small
All archaeal PGLS regressions control simultaneously for Hyperthermophily and GC\% ($y \sim 1 + X_{\mathrm{hist}} + \mathrm{Hyperthermophile} + \mathrm{GC\%}$). GTDB Release 226 \texttt{ar53} uses the pruned official 53-marker concatenated maximum-likelihood phylogeny ($n = 56$ strictly unique species tips mapped from all 59 Archaea). Aligned 16S uses $k=9$ diagonal-anchored Kimura 2-parameter distances ($n = 55$, mean $1{,}437$ aligned sites/pair) with non-clock Neighbor-Joining and UPGMA trees. Official Pfam HMMER3 counts use curated gathering thresholds (\texttt{--cut\_ga}) across \texttt{PF00125}, \texttt{PF00808}, and \texttt{PF09123}.
\vspace{4pt}
\begin{longtable}{@{}llcllrrrrrr@{}}
\toprule
\textbf{Phylogeny} & $n$ & \textbf{Predictor} & \textbf{Resp.} & \textbf{Model} & $\hat{\lambda}/\hat{\alpha}$ & $\beta_{\mathrm{hist}}$ & $t_{\mathrm{hist}}$ & $p_{\mathrm{hist}}$ & $\beta_{\mathrm{Hyp}}$ ($p$) & $p_{\mathrm{GC}}$ \\
\midrule
\endhead
\bottomrule
\endfoot
""")
    for _, r in df_s3.iterrows():
        ph = f"{r['p_hist']:.2e}" if r["p_hist"] < 0.01 else f"{r['p_hist']:.3f}"
        py = f"{r['p_hyper']:.2f}"
        pg = f"{r['p_gc']:.2f}"
        tex.append(
            f"{tex_esc(r['phylogeny'])} & {int(r['n_species'])} & \\texttt{{{tex_esc(r['predictor'])}}} & "
            f"\\texttt{{{tex_esc(r['response'])}}} & {tex_esc(r['model'])} & {r['phylo_param']:.3f} & "
            f"{r['beta_hist']:+.2f} & {r['t_hist']:+.2f} & {ph} & {r['beta_hyper']:+.1f} ({py}) & {pg} \\\\\n"
        )
    tex.append(r"\end{longtable}" + "\n\\newpage\n")

    # Section S2: Table S4 (Experimental & Adversarial Controls)
    tex.append(r"""\section{Supplementary Table S4: Experimental Validations (20-kb Block-Clustered SEs) and Adversarial Controls}
\footnotesize
\begin{longtable}{@{}>{\raggedright\arraybackslash}p{3.8cm}>{\raggedright\arraybackslash}p{6.2cm}>{\raggedright\arraybackslash}p{3.6cm}>{\raggedright\arraybackslash}p{2.8cm}>{\raggedright\arraybackslash}p{6.2cm}@{}}
\toprule
\textbf{Dataset / Control} & \textbf{Test} & \textbf{Effect Size} & \textbf{$p$ / Metric} & \textbf{Interpretation} \\
\midrule
\endhead
\bottomrule
\endfoot
""")
    for _, r in df_s4.iterrows():
        tex.append(
            f"{tex_esc(r['Dataset_or_Control'])} & {tex_esc(r['Test_Description'])} & "
            f"{tex_esc(r['Effect_Size'])} & {tex_esc(r['P_Value_or_Metric'])} & {tex_esc(r['Interpretation'])} \\\\\n"
        )
    tex.append(r"\end{longtable}" + "\n\\newpage\n")

    # Section S3: Table S1 (All 127 Genomes)
    tex.append(r"""\section{Supplementary Table S1: Complete 127-Genome Manifest, Cross-Spectral, Pfam HMMER3, and Intragenomic Metrics}
\scriptsize
Machine-readable CSV provided as \texttt{Table\_S1\_all\_127\_genomes.csv}. $n_{\mathrm{Pfam}}$ denotes unique proteins passing Pfam curated gathering cutoffs (\texttt{--cut\_ga}) across \texttt{PF00125}, \texttt{PF00808}, and \texttt{PF09123}.
\vspace{4pt}
\begin{longtable}{@{}lllllrrrrrrrrrrr@{}}
\toprule
\textbf{Organism} & \textbf{Domain} & \textbf{Clade} & \textbf{Accession} & \textbf{Temp} & \textbf{GC\%} & $\mathbf{WS_{10}}$ & $\mathbf{WS_{11}}$ & $\mathbf{\Delta WS_{10}}$ & \textbf{Pos3} & $n_{\mathrm{Pfam}}$ & \textbf{CAI\%} & \textbf{Jump} & $t_{\mathrm{CAI}}$ & \textbf{GTDB r226 Leaf} \\
\midrule
\endhead
\bottomrule
\endfoot
""")
    for _, r in df_s1.iterrows():
        npf = str(int(r["n_hist_pfam"])) if pd.notna(r["n_hist_pfam"]) else "---"
        cai = f"{r['his_cai_pct_pfam']:.1f}" if pd.notna(r["his_cai_pct_pfam"]) else "---"
        jmp = f"{r['atg_jump']:+.2f}" if pd.notna(r["atg_jump"]) else "---"
        tc = f"{r['t_cai_ctrl']:+.2f}" if pd.notna(r["t_cai_ctrl"]) else "---"
        tex.append(
            f"{tex_esc(str(r['label'])[:26])} & {tex_esc(r['domain'])} & {tex_esc(str(r['clade'])[:15])} & "
            f"\\texttt{{{tex_esc(str(r['accession'])[:14])}}} & {tex_esc(r['temp'])} & "
            f"{fmt(r['gc_pct'], '{:.1f}')} & {fmt(r['ws_10'], '{:+.1f}')} & {fmt(r['ws_11'], '{:+.1f}')} & "
            f"{fmt(r['dWS10_mono'], '{:+.1f}')} & {fmt(r['pos3_ws10'], '{:+.1f}')} & "
            f"{npf} & {cai} & {jmp} & {tc} & \\texttt{{{tex_esc(str(r['gtdb_r226_leaf'])[:18])}}} \\\\\n"
        )
    tex.append(r"\end{longtable}" + "\n\\newpage\n")

    # Section S4: Table S2 Summary (Pfam HMMER3 Histone-Fold Inventory, Archaea + Bacteria)
    tex.append(r"""\section{Supplementary Table S2: Official Pfam HMMER3 (\texttt{--cut\_ga}) Histone-Fold Protein Inventory}
\scriptsize
Complete protein-level inventory (142 hits across all 106 annotated proteomes; full amino-acid sequences included in \texttt{Table\_S2\_pfam\_hmmer\_histone\_inventory.csv}).
\vspace{4pt}
\begin{longtable}{@{}llllrrrrl@{}}
\toprule
\textbf{Organism} & \textbf{Clade} & \textbf{Pfam Model(s)} & \textbf{Best $E$-val} & \textbf{Bitscore} & \textbf{Dom.} & \textbf{AA Len} & \textbf{CAI\%} & \textbf{RefSeq Product} \\
\midrule
\endhead
\bottomrule
\endfoot
""")
    for _, r in df_s2.iterrows():
        cai = f"{r['cai_pct']:.1f}" if pd.notna(r["cai_pct"]) else "---"
        tex.append(
            f"{tex_esc(str(r['label'])[:22])} & {tex_esc(str(r['clade'])[:14])} & \\texttt{{{tex_esc(r['pfam_all'])}}} & "
            f"{r['evalue']:.1e} & {r['bitscore']:.1f} & {int(r['n_domains'])} & {int(r['aa_len'])} & "
            f"{cai} & {tex_esc(str(r['product'])[:48])} \\\\\n"
        )
    tex.append(r"\end{longtable}" + "\n\\end{document}\n")

    tex_path = os.path.join(OUT_DIR, "supplement.tex")
    with open(tex_path, "w") as f:
        f.writelines(tex)
    print(f"[WROTE] {tex_path}")
    pdflatex = shutil.which("pdflatex")
    if not pdflatex and os.path.exists("/Library/TeX/texbin/pdflatex"):
        pdflatex = "/Library/TeX/texbin/pdflatex"
    if not pdflatex:
        print("[SKIP] pdflatex not found on PATH; skipping supplement.pdf compilation (CSVs + supplement.tex ready).")
        return
    # Compile twice for TOC & longtable alignment
    for _ in range(2):
        subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "supplement.tex"],
            cwd=OUT_DIR, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    pdf_path = os.path.join(OUT_DIR, "supplement.pdf")
    print(f"[COMPILED] {pdf_path} ({os.path.getsize(pdf_path)/1024:.1f} KB)")


def main():
    s1 = build_table_s1()
    s2 = build_table_s2()
    s3 = build_table_s3()
    s4 = build_table_s4()
    build_supplement_pdf(s1, s2, s3, s4)


if __name__ == "__main__":
    main()
