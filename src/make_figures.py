#!/usr/bin/env python3
"""
Stage 4: Publication-Quality Figures for Paper 16.
Reads ONLY verified outputs from results/ (master_metrics.csv,
spectral_curves.json, pgls_summary.json, pfam_hmmer_summary.csv,
hocher2022_experimental_validation.csv) and writes PDF + PNG figures.
"""

import json
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_paper16")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = (
    os.path.join(ROOT, "paper", "figures")
    if os.path.isdir(os.path.join(ROOT, "paper", "figures"))
    else os.path.join(ROOT, "figures")
)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

def save_fig(fig, stem):
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"[SAVED] {FIG_DIR}/{stem}.pdf & .png")


def make_fig1(df, curves):
    """Fig 1: WS vs RY spectral curves across clades (8.5 - 12.5 bp)."""
    edges = np.arange(8.5, 12.75, 0.25)
    x = 0.5 * (edges[:-1] + edges[1:])

    groups = [
        ("Asgard Archaea (n={n})",      lambda r: r["clade"] == "Asgard",                   "#1b7837", "-",  2.4),
        ("Euryarchaeota H+ (n={n})",    lambda r: r["clade"] in ("Eury-H+", "Eury-Dbl"),    "#2166ac", "-",  2.0),
        ("Eukarya Nuc.* (n={n})",       lambda r: r["id"] in ("euk_celeg", "euk_drerio", "euk_scerev", "euk_athal", "alv_cparv", "alv_ttherm"), "#762a83", "-", 2.0),
        ("Bacteria H- (n={n})",         lambda r: r["clade"] == "Bact-H-" and r["temp"] == "Meso", "#d95f02", "--", 1.9),
        ("Crenarchaeota H- (n={n})",    lambda r: r["clade"] == "Cren-H-",                  "#e31a1c", ":",  2.0),
        ("Thaumarchaeota (n={n})",      lambda r: r["clade"] == "Thaum-TACK",               "#8c510a", "-.", 1.8),
        ("Thermoplasmatales HTa (n={n})",lambda r: r["clade"] == "Thermopl-H-",             "#636363", "--", 1.6),
        ("Giant Viruses H+ (n={n})",    lambda r: r["clade"] == "GV-H+",                    "#e7298a", ":",  1.9),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharex=True)
    for ax_i, (mode_key, title, ylabel) in enumerate([
        ("ws_curve", "(a) Weak/Strong (WS, RC-even): Chromatin & Supercoiling", "WS Power / Markov-1 Null"),
        ("ry_curve", "(b) Purine/Pyrimidine (RY, RC-odd): Protein $\\alpha$-Helices", "RY Power / Markov-1 Null"),
    ]):
        ax = axes[ax_i]
        ax.axvspan(9.8, 10.6, color="#d9f0d3", alpha=0.45, zorder=0, label="Histone band (9.8–10.6 bp)" if ax_i == 0 else None)
        ax.axvspan(10.8, 11.6, color="#fee0b6", alpha=0.35, zorder=0, label="Neg. supercoil / $\\alpha$-helix" if ax_i == 0 else None)
        ax.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.5)

        for tmpl, pred, col, ls, lw in groups:
            sub_ids = [r["id"] for _, r in df.iterrows() if pred(r) and r["id"] in curves]
            if not sub_ids:
                continue
            mat = np.array([curves[i][mode_key] for i in sub_ids])
            med = np.median(mat, axis=0)
            q25, q75 = np.percentile(mat, [25, 75], axis=0)
            lbl = tmpl.format(n=len(sub_ids))
            ax.plot(x, med, color=col, ls=ls, lw=lw, label=lbl)
            if "Asgard" in tmpl or "Crenarchaeota" in tmpl:
                ax.fill_between(x, q25, q75, color=col, alpha=0.14)

        ax.set_title(title)
        ax.set_xlabel("Period (base pairs)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(8.6, 12.4)
        ax.set_ylim(0.84, 1.68 if ax_i == 0 else 1.48)
        if ax_i == 0:
            ax.legend(loc="upper right", frameon=True, framealpha=0.92, ncol=1, fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, "fig1_chromatin_spectra")


def make_fig2(df, pgls):
    """Fig 2: (a) Archaea clade WS10% colored by temperature; (b) OLS vs PGLS forest plot."""
    arch = df[df["domain"] == "Archaea"].copy()
    clade_order = ["Asgard", "Eury-H+", "Eury-Dbl", "Halo-Min", "Thermopl-H-", "Thaum-TACK", "Cren-H-"]
    clade_labels = {
        "Asgard": "Asgard\n(Histone+)",
        "Eury-H+": "Euryarch.\n(Histone+)",
        "Eury-Dbl": "M. kandleri\n(Doublet H+)",
        "Halo-Min": "Halobact.\n(HpyA TF)",
        "Thermopl-H-": "Thermopl.\n(HTa loss)",
        "Thaum-TACK": "Thaumarch.\n(TACK)",
        "Cren-H-": "Crenarch.\n(Histone−)",
    }
    temp_colors = {"Meso": "#2166ac", "Therm": "#f1a340", "Hyper": "#b2182b"}
    temp_markers = {"Meso": "o", "Therm": "s", "Hyper": "^"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel (a)
    ax1.axhline(0, color="black", lw=0.8, ls="--", alpha=0.5)
    ax1.axvline(2.5, color="gray", lw=1.0, ls=":", alpha=0.7)
    ax1.text(1.0, 71, "Bulk Histone Wrapping", ha="center", fontsize=8.5, fontweight="bold", color="#1b7837")
    ax1.text(4.5, 71, "No Bulk Wrapping / Loss / TACK", ha="center", fontsize=8.5, fontweight="bold", color="#b2182b")

    rng = np.random.default_rng(42)
    positions = []
    for ci, cl in enumerate(clade_order):
        sub = arch[arch["clade"] == cl]
        if sub.empty:
            continue
        vals = sub["ws_10"].values
        if len(vals) >= 3:
            bp = ax1.boxplot([vals], positions=[ci], widths=0.48, patch_artist=True,
                             showfliers=False, medianprops={"color": "black", "lw": 1.6},
                             boxprops={"facecolor": "#f0f0f0", "edgecolor": "#777777", "lw": 0.9},
                             whiskerprops={"color": "#777777"}, capprops={"color": "#777777"})
        for _, r in sub.iterrows():
            jx = ci + rng.uniform(-0.16, 0.16)
            t = r["temp"]
            ax1.scatter(jx, r["ws_10"], color=temp_colors.get(t, "gray"),
                        marker=temp_markers.get(t, "o"), s=42, edgecolor="white", linewidth=0.5, zorder=4)
        positions.append(ci)

    # Custom legend for temperature
    for t, nm in [("Meso", "Mesophile (no rev. gyrase)"), ("Therm", "Thermophile"), ("Hyper", "Hyperthermophile (rev. gyrase)")]:
        ax1.scatter([], [], color=temp_colors[t], marker=temp_markers[t], s=48, label=nm)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.90), frameon=True, framealpha=0.94, fontsize=7.5)

    ax1.set_xticks(range(len(clade_order)))
    ax1.set_xticklabels([f"{clade_labels[c]}\n(n={len(arch[arch['clade']==c])})" for c in clade_order], fontsize=7.8)
    ax1.set_ylabel("Helical WS Excess in 9.8–10.6 bp (WS10%)")
    ax1.set_title("(a) 10-bp WS Chromatin Resonance Across Archaea (n=59)")
    ax1.set_ylim(-14, 78)

    # Panel (b): Forest plot for OLS, PGLS-ML, PGLS-BM on WS10% and dWS10
    ax2.axvline(0, color="black", lw=0.9, ls="--", alpha=0.6)
    entries = []
    # Predictors indices: 1=Histone_Wrap, 2=Hyperthermophile, 3=GC% (scaled x10% for readability? Keep per-10% GC!)
    specs = [
        ("ws_10__BulkWrap_excl_Thaum",     "OLS",     "WS10% — OLS",       "#4daf4a"),
        ("ws_10__BulkWrap_excl_Thaum",     "PGLS_ML", "WS10% — PGLS (ML $\\lambda$)", "#1b7837"),
        ("ws_10__Conservative_incl_Thaum", "PGLS_ML", "WS10% — PGLS (Thaum=1)", "#66a61e"),
        ("dWS10__BulkWrap_excl_Thaum",     "PGLS_ML", "dWS10 (Syn.) — PGLS (ML)", "#2166ac"),
        ("pos3_ws10__BulkWrap_excl_Thaum", "PGLS_ML", "Codon Pos3 — PGLS (ML)", "#762a83"),
    ]
    y_pos = 0
    yticks, ylabels = [], []
    for pred_idx, pred_nm, scale in [(1, "Histone Wrapping\n(effect in %)", 1.0),
                                     (2, "Hyperthermophily\n(effect in %)", 1.0),
                                     (3, "GC Content\n(per +10% GC)", 10.0)]:
        block_ys = []
        for s_i, (k_mod, k_fit, lbl, col) in enumerate(specs):
            if k_mod not in pgls:
                continue
            r = pgls[k_mod][k_fit]
            b = r["beta"][pred_idx] * scale
            se = r["se"][pred_idx] * scale
            pv = r["p"][pred_idx]
            ci95 = 1.96 * se
            ax2.errorbar(b, y_pos, xerr=ci95, fmt="o", color=col, capsize=3, lw=1.5, ms=5.5,
                         label=lbl if pred_idx == 1 else None)
            if pv < 0.01:
                star = "***" if pv < 0.001 else "**"
                ax2.text(b + ci95 + 0.8, y_pos, star, va="center", fontsize=8.5, color=col, fontweight="bold")
            block_ys.append(y_pos)
            y_pos += 1
        yticks.append(np.mean(block_ys))
        ylabels.append(pred_nm)
        y_pos += 1.2

    ax2.set_yticks(yticks)
    ax2.set_yticklabels(ylabels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Effect Size ($\\beta \\pm 95\\%$ CI, % excess WS power)")
    ax2.set_title("(b) 16S rRNA PGLS Controls for Phylogeny, Temp & GC")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)

    fig.tight_layout()
    save_fig(fig, "fig2_archaea_factorial_pgls")


def make_fig3(df):
    """Fig 3: (a) Synonymous dWS10 vs dWS11; (b) Codon position 1/2/3 WS10% breakdown."""
    sub = df.dropna(subset=["dWS10", "pos3_ws10"]).copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))

    clade_style = {
        "Asgard":      ("#1b7837", "o", "Asgard Archaea"),
        "Eury-H+":     ("#2166ac", "s", "Euryarchaeota H+"),
        "Eury-Dbl":    ("#08306b", "D", "M. kandleri (Dbl H+)"),
        "Cren-H-":     ("#e31a1c", "^", "Crenarchaeota H−"),
        "Thaum-TACK":  ("#8c510a", "v", "Thaumarchaeota"),
        "Thermopl-H-": ("#636363", "P", "Thermoplasmatales (HTa)"),
        "Halo-Min":    ("#ff7f00", "X", "Halobacteria (HpyA)"),
        "GV-H+":       ("#e7298a", "*", "Giant Viruses H+"),
        "GV-H-":       ("#f781bf", "p", "Giant Viruses H−"),
        "Bact-H-":     ("#d95f02", "h", "Bacteria (E. coli / Salm. / Mtb)"),
    }

    # Panel (a): dWS10 vs dWS11
    ax1.axhline(0, color="gray", lw=0.7, ls="--", alpha=0.6)
    ax1.axvline(0, color="gray", lw=0.7, ls="--", alpha=0.6)
    for cl, (col, mk, lbl) in clade_style.items():
        s = sub[sub["clade"] == cl]
        if s.empty:
            continue
        ax1.scatter(s["dWS10"], s["dWS11"], color=col, marker=mk, s=55 if mk != "*" else 85,
                    edgecolor="white", lw=0.5, label=f"{lbl} ({len(s)})", zorder=4)

    # Annotate key landmarks cleanly (zero overlap)
    for gid, dx, dy in [("asg_heimdall", -1.5, 2.8), ("asg_hod", -7.0, 2.2), ("eury_mmarip", -9.5, -2.5),
                        ("bact_ecoli", 1.4, 0.3), ("gv_medusa", 2.2, -0.5), ("halo_hsal", 1.4, 0.3)]:
        r = sub[sub["id"] == gid]
        if not r.empty:
            r0 = r.iloc[0]
            ax1.annotate(r0["label"], (r0["dWS10"], r0["dWS11"]),
                         xytext=(r0["dWS10"] + dx, r0["dWS11"] + dy),
                         fontsize=7.2, color="#222222",
                         arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.5})

    ax1.set_xlim(-7.2, 39.5)
    ax1.set_ylim(-7.0, 14.5)
    ax1.set_xlabel("Synonymous 10-bp Chromatin Code (dWS10, %)")
    ax1.set_ylabel("Synonymous 11-bp Supercoiling Code (dWS11, %)")
    ax1.set_title("(a) Synonymous Codon Multiplexing: 10 bp vs 11 bp")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9, ncol=1)

    # Panel (b): Codon pos1, pos2, pos3 WS10% grouped bars across major clades
    bar_clades = [
        ("Asgard",      "Asgard\n(H+)"),
        ("Eury-H+",     "Eury.\n(H+)"),
        ("Thaum-TACK",  "Thaum.\n(TACK)"),
        ("Thermopl-H-", "Thermopl.\n(HTa)"),
        ("Halo-Min",    "Halo.\n(HpyA)"),
        ("Cren-H-",     "Cren.\n(H−)"),
        ("GV-H+",       "Giant V.\n(H+)"),
        ("Bact-H-",     "Bacteria\n(H−)"),
    ]
    xs = np.arange(len(bar_clades))
    w = 0.26
    pos_cols = [("pos1_ws10", "Codon Pos 1", "#a6cee3"),
                ("pos2_ws10", "Codon Pos 2", "#1f78b4"),
                ("pos3_ws10", "Codon Pos 3 (Wobble)", "#1b7837")]
    ax2.axhline(0, color="black", lw=0.8, ls="--", alpha=0.5)
    for pi, (col_nm, lbl, col) in enumerate(pos_cols):
        means, sems = [], []
        for cl, _ in bar_clades:
            vals = sub[sub["clade"] == cl][col_nm].dropna().values
            means.append(np.mean(vals) if len(vals) else 0.0)
            sems.append(np.std(vals) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0)
        ax2.bar(xs + (pi - 1) * w, means, width=w, yerr=sems, capsize=2.5,
                color=col, edgecolor="white", lw=0.5, label=lbl)

    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{lbl}\n(n={len(sub[sub['clade']==cl])})" for cl, lbl in bar_clades], fontsize=7.6)
    ax2.set_ylabel("Mean 10-bp WS Excess by Codon Frame (%)")
    ax2.set_title("(b) Chromatin Signal Concentrates at Wobble Position 3")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig3_synonymous_multiplexing")


def make_fig4(df, curves):
    """Fig 4: (a) Giant Viruses vs GC-matched Archaea; (b) Alveolata curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel (a): WS10% vs GC% for Giant Viruses vs Archaea Histone+
    ax1.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.6)
    for cl, col, mk, lbl in [
        ("Asgard",   "#1b7837", "o", "Asgard Archaea (H+)"),
        ("Eury-H+",  "#2166ac", "s", "Euryarchaeota (H+)"),
        ("Eury-Dbl", "#08306b", "D", "M. kandleri (Cellular Doublet H+)"),
        ("GV-H+",    "#e7298a", "*", "Giant Viruses H+ (Marseille/Medusa/Clandest.)"),
        ("GV-H-",    "#999999", "^", "Giant Viruses H− (Mimi/Pitho/PBCV/Pandora)"),
    ]:
        s = df[df["clade"] == cl]
        if s.empty:
            continue
        ax1.scatter(s["gc_pct"], s["ws_10"], color=col, marker=mk, s=95 if mk == "*" else 52,
                    edgecolor="white", lw=0.5, label=f"{lbl} ({len(s)})", zorder=4)

    for gid, dx, dy in [("eury_mkand", -10, 5.5), ("gv_medusa", -8.0, 6.5), ("gv_pando_sal", -9.5, -4.5),
                        ("gv_marseille", -11.5, -1.5), ("gv_clandest", -11.5, -5.5), ("asg_hod", 1.5, 2.0)]:
        r = df[df["id"] == gid]
        if not r.empty:
            r0 = r.iloc[0]
            ax1.annotate(r0["label"], (r0["gc_pct"], r0["ws_10"]),
                         xytext=(r0["gc_pct"] + dx, r0["ws_10"] + dy),
                         fontsize=7.3, arrowprops={"arrowstyle": "-", "color": "gray", "lw": 0.6})

    ax1.set_xlabel("Genome GC Content (%)")
    ax1.set_ylabel("Helical WS Excess in 9.8–10.6 bp (WS10%)")
    ax1.set_title("(a) Giant Viruses vs. GC-Matched Histone+ Archaea")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.0)

    # Panel (b): Alveolata WS curves
    edges = np.arange(8.5, 12.75, 0.25)
    x = 0.5 * (edges[:-1] + edges[1:])
    ax2.axvspan(9.8, 10.6, color="#d9f0d3", alpha=0.45, zorder=0)
    ax2.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.5)

    alv_specs = [
        ("alv_cparv",  "C. parvum (Apic. Nuc, 30% GC)",    "#1b7837", "-",  2.2),
        ("alv_ttherm", "T. thermophila (Cil. Nuc, 23% GC)","#2166ac", "-",  2.2),
        ("alv_ptetr",  "P. tetraurelia (Cil. Nuc, 27% GC)","#6baed6", "--", 1.6),
        ("alv_pfalc",  "P. falciparum (Apic. Nuc, 19% GC)","#762a83", "-.", 2.0),
        ("alv_tgond",  "T. gondii (Apic. Nuc, 52% GC)",    "#9970ab", ":",  1.9),
        ("alv_bmin",   "B. minutum (Dino. DVNP, 44% GC)",  "#e31a1c", "-",  1.9),
        ("alv_pglac",  "P. glacialis (Dino. DVNP, 46% GC)","#fb6a4a", "--", 1.7),
        ("alv_smic",   "S. microadr. (Dino. DVNP, 51% GC)","#cb181d", ":",  1.7),
    ]
    for gid, lbl, col, ls, lw in alv_specs:
        if gid in curves:
            ax2.plot(x, curves[gid]["ws_curve"], color=col, ls=ls, lw=lw, label=lbl)

    ax2.set_xlim(8.6, 12.4)
    ax2.set_ylim(0.64, 1.38)
    ax2.set_xlabel("Period (base pairs)")
    ax2.set_ylabel("WS Power / Markov-1 Null")
    ax2.set_title("(b) Alveolata: Dinoflagellate DVNP Loss vs. Sister Clades")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.8, ncol=2)

    fig.tight_layout()
    save_fig(fig, "fig4_viruses_alveolata")


def make_fig5():
    """
    Fig 5: (a) Official Pfam HMMER3 (--cut_ga) histone paralog dosage transition
           (n_hist_pfam = 0, 1, 2, 3, >=4) across 59 Archaea;
           (b) Direct experimental validation against Hocher et al. (2022, Nature Microb.)
           mass-spec histone % of cellular proteome (computed dynamically from logged tables).
    """
    from scipy.stats import pearsonr, spearmanr
    mm = pd.read_csv(os.path.join(RESULTS_DIR, "master_metrics.csv"))
    pf = pd.read_csv(os.path.join(RESULTS_DIR, "pfam_hmmer_summary.csv"))
    arch = mm[mm["domain"] == "Archaea"].merge(
        pf[["id", "n_hist_pfam", "his_cai_pct_pfam"]], on="id", how="inner"
    )
    hoch = pd.read_csv(os.path.join(RESULTS_DIR, "hocher2022_experimental_validation.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Panel (a): Official Pfam HMMER3 (--cut_ga) paralog count bins vs WS10%, dWS10, and CAI%
    bins_order = ["0", "1", "2", "3", "≥4"]
    arch["hbin"] = arch["n_hist_pfam"].apply(
        lambda k: "0" if k == 0 else ("1" if k == 1 else ("2" if k == 2 else ("3" if k == 3 else "≥4")))
    )
    xs = np.arange(len(bins_order))
    w = 0.34
    ws_med = [arch[arch["hbin"] == b]["ws_10"].median() for b in bins_order]
    ws_iqr_lo = [ws_med[i] - np.percentile(arch[arch["hbin"] == b]["ws_10"], 25) for i, b in enumerate(bins_order)]
    ws_iqr_hi = [np.percentile(arch[arch["hbin"] == b]["ws_10"], 75) - ws_med[i] for i, b in enumerate(bins_order)]
    dw_med = [arch[arch["hbin"] == b]["dWS10"].median() for b in bins_order]
    dw_iqr_lo = [dw_med[i] - np.percentile(arch[arch["hbin"] == b]["dWS10"], 25) for i, b in enumerate(bins_order)]
    dw_iqr_hi = [np.percentile(arch[arch["hbin"] == b]["dWS10"], 75) - dw_med[i] for i, b in enumerate(bins_order)]
    cai_med = [arch[arch["hbin"] == b]["his_cai_pct_pfam"].median() for b in bins_order]
    ns = [len(arch[arch["hbin"] == b]) for b in bins_order]

    ax1.axvline(1.5, color="#b2182b", lw=1.2, ls="--", alpha=0.75)
    ax1.text(1.56, 40.0, "Paralog dosage\ntransition ($n\\geq 2$)", fontsize=7.8, color="#b2182b", fontweight="bold", va="top")

    ax1.bar(xs - w / 2, ws_med, width=w, yerr=[ws_iqr_lo, ws_iqr_hi], capsize=3,
            color="#1b7837", alpha=0.88, edgecolor="white", label="Median WS10% (IQR)")
    ax1.bar(xs + w / 2, dw_med, width=w, yerr=[dw_iqr_lo, dw_iqr_hi], capsize=3,
            color="#2166ac", alpha=0.88, edgecolor="white", label="Median Synonymous dWS10 (IQR)")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(xs, cai_med, color="#d95f02", marker="D", ms=6.5, lw=2.0, ls="-", label="Median Histone CAI Percentile")
    ax1_r.set_ylabel("Histone Codon Adaptation Index (% rank)", color="#d95f02")
    ax1_r.tick_params(axis="y", colors="#d95f02")
    ax1_r.set_ylim(-5, 114)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"n{b}\n(N={n})" if b.startswith("≥") else f"n={b}\n(N={n})" for b, n in zip(bins_order, ns)], fontsize=8.3)
    ax1.set_xlabel("Official Pfam HMMER3 (--cut_ga) Histone Paralog Count")
    ax1.set_ylabel("10-bp WS Chromatin Excess (%)")
    ax1.set_ylim(-2, 60)
    ax1.set_title("(a) Pfam Histone Paralog Dosage Transition (n=59 Archaea)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2)

    # Panel (b): Direct experimental validation vs Hocher et al. 2022 mass-spec Histone %
    cl_col = {
        "Eury-H+": "#2166ac", "Eury-Dbl": "#08306b", "Halo-Min": "#ff7f00",
        "Thaum-TACK": "#8c510a", "Thermopl-H-": "#636363", "Cren-H-": "#e31a1c",
    }
    x_ms = hoch["log_Histone_MS"].values
    y_ws = hoch["ws_10"].values
    r_all, p_all = pearsonr(x_ms, y_ws)
    rho_all, _ = spearmanr(hoch["Histone_Total"].values, y_ws)
    pos = hoch[hoch["Histone_Total"] > 0]
    r_pos, p_pos = pearsonr(np.log10(pos["Histone_Total"].values), pos["ws_10"].values)
    rho_pos, pr_pos = spearmanr(pos["Histone_Total"].values, pos["ws_10"].values)
    pos9 = pos[pos["label"] != "N. maritimus"]
    r_p9, p_p9 = pearsonr(np.log10(pos9["Histone_Total"].values), pos9["ws_10"].values)
    r_alba, p_alba = pearsonr(hoch["Alba"].values, y_ws)

    coef = np.polyfit(x_ms, y_ws, 1)
    xx = np.linspace(-4.2, 0.7, 100)
    ax2.plot(xx, np.polyval(coef, xx), color="#333333", ls="--", lw=1.4, alpha=0.75, zorder=2)

    for cl, col in cl_col.items():
        s = hoch[hoch["clade"] == cl]
        if s.empty:
            continue
        ax2.scatter(s["log_Histone_MS"], s["ws_10"], color=col, s=65, edgecolor="white", lw=0.6,
                    label=f"{cl} ({len(s)})", zorder=4)

    ann_specs = [
        ("thaum_nmar",  0.15, -3.5),
        ("halo_hsal",   0.18, -2.5),
        ("eury_mbark", -1.45,  2.2),
        ("eury_mkand", -1.15, -3.8),
        ("eury_afulg", -1.25,  1.8),
        ("eury_aprof", -1.25,  2.8),
        ("cren_sacid",  0.15, -2.8),
        ("thpl_tacid",  0.15,  2.2),
    ]
    for gid, dx, dy in ann_specs:
        r = hoch[hoch["id"] == gid]
        if not r.empty:
            r0 = r.iloc[0]
            ax2.annotate(r0["label"], (r0["log_Histone_MS"], r0["ws_10"]),
                         xytext=(r0["log_Histone_MS"] + dx, r0["ws_10"] + dy),
                         fontsize=7.3, arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.5})

    ax2.text(0.03, 0.96,
             f"All $n=15$: $r={r_all:+.3f}$ ($p={p_all:.1e}$), $\\rho={rho_all:+.2f}$\n"
             f"Histone+ $n=10$: $r={r_pos:+.3f}$ ($p={p_pos:.3f}$), $\\rho={rho_pos:+.2f}$ ($p={pr_pos:.2f}$)\n"
             f"Excl. N. marit. ($n=9$): $r={r_p9:+.2f}$ ($p={p_p9:.2f}$)\n"
             f"Alba MS control: $r={r_alba:+.3f}$ ($p={p_alba:.2f}$, n.s.)",
             transform=ax2.transAxes, va="top", fontsize=7.1,
             bbox={"boxstyle": "round,pad=0.32", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"})

    ax2.set_xlabel("Experimental Mass-Spec Histone Abundance, $\\log_{10}(\\%\\text{ proteome} + 10^{-4})$")
    ax2.set_ylabel("Pure-Sequence 10-bp WS Excess (WS10%)")
    ax2.set_title("(b) Validation vs. Hocher et al. (2022) Proteomics (n=15)")
    ax2.set_xlim(-4.3, 0.95)
    ax2.set_ylim(-6, 33)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.0, ncol=2)

    fig.tight_layout()
    save_fig(fig, "fig5_paralog_phase_transition_proteomics")


def main():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "master_metrics.csv"))
    with open(os.path.join(RESULTS_DIR, "spectral_curves.json")) as f:
        curves = json.load(f)
    with open(os.path.join(RESULTS_DIR, "pgls_summary.json")) as f:
        pgls = json.load(f)

    make_fig1(df, curves)
    make_fig2(df, pgls)
    make_fig3(df)
    make_fig4(df, curves)
    make_fig5()


if __name__ == "__main__":
    main()
