#!/usr/bin/env python3
"""
Generate Publication-Quality Figure 8:
Direct Experimental Chromatin Validation of the Sheathing Anti-Curvature Law on
Marinov, Doughty, Kundaje & Greenleaf (2025, Genome Research, GSE245010) bac-ATAC & KAS-seq!
"""

import json
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_paper16")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "figure.dpi": 200,
})


def main():
    d = json.load(open("paper16/results/marinov_bac_atac_overlay.json"))
    gdf = pd.read_csv("paper16/results/marinov_pstarrii_gene_validation.csv")

    ctrs = np.array(d["ctrs"])
    ws10_x = np.array(d["ws10_x"])
    bp_x = np.array(d["bp_x"])
    atac_bp = np.array(d["atac_bp"])
    kas_bp = np.array(d["kas_bp"])

    # Smooth 1-bp experimental tracks gently (15-bp boxcar) for clean visual overlay
    k15 = np.ones(15) / 15.0
    atac_sm = np.convolve(atac_bp, k15, mode="same")
    kas_sm = np.convolve(kas_bp, k15, mode="same")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # ------------------------------------------------------------------
    # PANEL (a): Direct ATG Metagene Overlay (Pure-Sequence WS10 vs bac-ATAC & KAS-seq)
    # ------------------------------------------------------------------
    ax1.axvline(0, color="black", lw=1.0, ls="--", alpha=0.7)
    ax1.axvspan(-85, 5, color="#fee0b6", alpha=0.35, zorder=0)
    ax1.axhline(1.0, color="#b2182b", lw=0.7, ls=":", alpha=0.5)

    l1, = ax1.plot(ctrs, ws10_x, color="#b2182b", lw=2.5, marker="o", ms=3.2,
                   label="Pure-sequence $\\mathrm{WS}_{10}(x)$ (anti-curvature notch)")
    ax1.set_ylabel("Pure-Sequence Local 10-bp $\\mathrm{WS}_{10}(x)$ Ratio", color="#b2182b", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#b2182b")
    ax1.set_ylim(0.77, 1.11)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    m_bp = (bp_x >= -190) & (bp_x <= 390)
    l2, = ax1r.plot(bp_x[m_bp], atac_sm[m_bp], color="#08519c", lw=2.2,
                    label="Exp. bac-ATAC $\\log_2(\\mathrm{ATAC}/\\mathrm{gDNA})$ (metagene $r=+0.64$)")
    l3, = ax1r.plot(bp_x[m_bp], kas_sm[m_bp], color="#1b7837", lw=1.9, ls="--",
                    label="Exp. KAS-seq $\\log_2(\\mathrm{KAS}/\\mathrm{gDNA})$ (metagene $r=+0.80$)")
    ax1r.set_ylabel("Experimental $\\log_2(\\mathrm{Signal}/\\mathrm{gDNA})$ (Marinov 2025)", color="#08519c", fontweight="bold")
    ax1r.tick_params(axis="y", labelcolor="#08519c")
    ax1r.set_ylim(-0.14, 0.78)

    ax1.text(-110, 1.095, "Open Promoter\n(ATAC & KAS peak;\nneutral $\\mathrm{WS}_{10}\\approx 1.0$)",
             ha="center", va="top", fontsize=7.0, fontweight="bold", color="#8c510a")
    ax1.text(230, 0.905, "HBb-Sheathed Gene Body\n(ATAC closed ≈ 0;\nanti-curved $\\mathrm{WS}_{10}\\approx 0.82$)",
             ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#b2182b")

    lines = [l1, l2, l3]
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right",
               frameon=True, framealpha=0.93, fontsize=6.7)
    ax1.set_xlabel("Position Relative to Start Codon ATG (bp)")
    ax1.set_title("(a) Direct Overlay: Pure-Sequence $\\mathrm{WS}_{10}$ vs. Experimental bac-ATAC & KAS-seq ($N=3{,}083$ Genes)")
    ax1.set_xlim(-190, 390)

    # ------------------------------------------------------------------
    # PANEL (b): GC-Controlled Experimental Validation Summary Across Chromatin Regimes
    # ------------------------------------------------------------------
    ax2.spines["right"].set_visible(False)
    ax2.axvline(0, color="black", lw=0.9, ls="--", alpha=0.6)

    # Plot 20-kb genomic-block clustered partial t-statistics (eliminating overlap & operon autocorrelation!)
    # Positive = higher 10-bp curvature (WS10) -> MORE open / active chromatin
    # Negative = higher 10-bp curvature (WS10) -> MORE closed / nucleosome-occupied chromatin
    labels = [
        "Yeast in vitro MNase-seq\n(Kaplan 2009, deep coding ≥150bp)\n20.2k non-overlap win., 596 blks",
        "B. bacteriovorus RNA-seq\n(Hocher 2023, 3,182 genes)\nSheathing: Gene Expression",
        "Bacteriovorax bac-ATAC\n(Marinov 2025, 3,446 genes)\n201 20-kb blocks (gene body)",
        "Bacteriovorax bac-ATAC\n(Deep coding ≥150bp, 128 blks)\nFull GC+GC²+AATT+pos ctrl",
        "Bacteriovorax KAS-seq\n(Deep coding ≥150bp, 128 blks)\nFull GC+GC²+AATT+pos ctrl",
    ]
    t_vals = [-2.15, +1.61, +2.55, +2.60, +3.02]
    p_strs = ["$p=0.032$", "$p=0.11$ (trend)", "$p=0.011$",
              "$p=0.010$", "$p=0.003$"]
    cols = ["#1b7837", "#d6604d", "#b2182b", "#b2182b", "#08519c"]

    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, t_vals, height=0.58, color=cols, alpha=0.88, edgecolor="black", lw=0.6)
    for yi, tv, ps, col in zip(y_pos, t_vals, p_strs, cols):
        if tv < 0:
            ax2.text(tv - 0.16, yi, f"$t={tv:+.2f}$\n({ps})", ha="right", va="center", fontsize=7.2, fontweight="bold", color=col)
        else:
            ax2.text(tv + 0.16, yi, f"$t={tv:+.2f}$ ({ps})", ha="left", va="center", fontsize=7.2, fontweight="bold", color=col)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=7.2)
    ax2.set_xlabel("20-kb Block-Clustered Partial $t$-Statistic ($\\mathrm{WS}_{10} \\rightarrow$ Openness / Activity)")
    ax2.set_title("(b) Deep-Coding Sign Inversion (20-kb Block-Clustered SEs)")
    ax2.set_xlim(-6.2, 7.2)
    ax2.set_ylim(-0.65, 4.95)
    ax2.text(-5.9, 0.58, "Curved DNA\nCLOSES chromatin\n(Wrapping)", fontsize=7.2, fontweight="bold", color="#1b7837", va="bottom", ha="left")
    ax2.text(6.9, 4.84, "Curved DNA OPENS chromatin\n(Sheathing, deep coding)", fontsize=7.2, fontweight="bold", color="#b2182b", ha="right", va="top")

    fig.tight_layout()
    os.makedirs("paper16/figures", exist_ok=True)
    fig.savefig("paper16/figures/fig8_marinov_experimental_validation.pdf", bbox_inches="tight")
    fig.savefig("paper16/figures/fig8_marinov_experimental_validation.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("[SAVED] paper16/figures/fig8_marinov_experimental_validation.pdf & .png")


if __name__ == "__main__":
    main()
