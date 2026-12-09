#!/usr/bin/env python3
"""
Generate Publication-Quality Breakthrough Figures 6 & 7 for Paper 16:
  - Fig 6: Bidirectional Chromatin Mechanics Law (4-panel master figure):
      (a) Exact spectral mirror inversion (dWS(P) = Real - SynShuf, 7.5-15.0 bp)
      (b) Synonymous dWS10% across Wrapping Archaea, Neutral/Sister Controls, Sheathing Bdellovibrionota
      (c) ATG-aligned metagene mirror inversion (Promoter -44 bp -> Gene body +84..+450 bp)
      (d) 2D Biophysical Phase Space: Expression Polarity t(CAI->WS10) vs Promoter->Body Jump
  - Fig 7: Intragenomic Coherent Chromatin Architecture in Asgard Archaea:
      (a) Coherent ATG-locked 9.99 bp rotational wave in Hodarchaeales (Real 9.6x vs SynShuf 3.2x)
      (b) Functional category WS10 depletion in Ribosomal/Core genes vs Hypothetical/ESP genes
"""

import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_paper16")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import (
    read_fasta_records, compute_clean_welch, C_CHEM,
    parse_ft_features, synonymous_shuffle_genome
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

FIG_DIR = "paper16/figures"
os.makedirs(FIG_DIR, exist_ok=True)


def save_fig(fig, stem):
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"[SAVED] {FIG_DIR}/{stem}.pdf & .png")


def get_dws_curve(fasta, ft, rng):
    recs = read_fasta_records(fasta)
    seq = max(recs.values(), key=len)
    cds = max(parse_ft_features(ft)[0].values(), key=len)
    ks, S, Sm1, _, _, _ = compute_clean_welch([seq], W=2048, hop=512)
    P = 2048.0 / ks
    fl = ((P >= 7.2) & (P <= 8.8)) | ((P >= 12.8) & (P <= 16.0))

    def norm_ws(Se, Sm):
        Sc = np.einsum("ai,fij,bj->fab", C_CHEM, Se, C_CHEM)
        Scm = np.einsum("ai,fij,bj->fab", C_CHEM, Sm, C_CHEM)
        rat = np.real(Sc[:, 0, 0]) / np.real(Scm[:, 0, 0])
        base = np.polyval(np.polyfit(ks[fl], rat[fl], 1), ks)
        return 100.0 * (rat / base - 1.0)

    c_real = norm_ws(S, Sm1)
    shufs = []
    for _ in range(3):
        sh, _, _ = synonymous_shuffle_genome(seq, cds, rng)
        _, Ss, Sm1s, _, _, _ = compute_clean_welch([sh], W=2048, hop=512)
        shufs.append(norm_ws(Ss, Sm1s))
    c_shuf = np.mean(shufs, axis=0)
    return P, c_real, c_real - c_shuf


def smooth_curve(P, y, grid):
    # Bin/interpolate cleanly onto uniform period grid
    order = np.argsort(P)
    yi = np.interp(grid, P[order], y[order])
    k = np.array([0.15, 0.2, 0.3, 0.2, 0.15])
    return np.convolve(yi, k, mode="same")


def make_fig6():
    bact_df = pd.read_csv("paper16/results/bidirectional_bact_law.csv")
    bact_curves = json.load(open("paper16/results/bidirectional_bact_curves.json"))
    arch_df = pd.read_csv("paper16/results/archaea_intragenomic_all59.csv")
    arch_df = arch_df[arch_df["domain"] == "Archaea"].copy()
    wf = json.load(open("paper16/results/flagship_waveforms.json"))
    man = {m["id"]: m for m in json.load(open("paper16/data/master_manifest.json"))}

    # Compute exact Real-SynShuf dWS(P) curves for flagship Wrapping & Neutral Archaea
    rng = np.random.default_rng(42)
    arch_curves = {}
    for gid in ("asg_hod", "asg_loki", "eury_mmarip", "cren_sacid"):
        P, cr, cd = get_dws_curve(man[gid]["fasta"], man[gid]["ft"], rng)
        arch_curves[gid] = (P, cr, cd)

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.2))
    (ax1, ax2), (ax3, ax4) = axes

    # ------------------------------------------------------------------
    # PANEL (a): Spectral Mirror Inversion (Synonymous dWS(P), 7.6-14.5 bp)
    # ------------------------------------------------------------------
    grid = np.linspace(7.6, 14.5, 160)
    ax1.axvspan(9.8, 10.6, color="#e0e0e0", alpha=0.45, zorder=0)
    ax1.axhline(0, color="black", lw=0.9, ls="--", alpha=0.6)

    # Wrapping Archaea (positive peaks!)
    for gid, lbl, col, ls in [
        ("eury_mmarip", "M. maripaludis (Eury. wrap, nH=3)", "#08519c", "-"),
        ("asg_hod",     "Hodarchaeales (Asgard wrap, nH=6)", "#1b7837", "-"),
        ("asg_loki",    "L. ossiferum (Asgard wrap, nH=6)",  "#5aae61", "--"),
    ]:
        P, _, cd = arch_curves[gid]
        ax1.plot(grid, smooth_curve(P, cd, grid), color=col, ls=ls, lw=2.1, label=lbl)

    # Neutral controls
    P_s, _, cd_s = arch_curves["cren_sacid"]
    ax1.plot(grid, smooth_curve(P_s, cd_s, grid), color="#737373", ls=":", lw=1.6, label="S. acidocaldarius (Cren. H−)")
    mx = bact_curves["M. xanthus DK1622"]
    ax1.plot(grid, smooth_curve(np.array(mx["P"]), np.array(mx["diff"]), grid), color="#969696", ls="-.", lw=1.5, label="M. xanthus (Myxo. sister H−)")

    # Sheathing Bdellovibrionota (negative anti-curvature NOTCHES!)
    for bnm, lbl, col, ls in [
        ("H. marinus SJ",          "H. marinus SJ (HBb sheath)",     "#b2182b", "-"),
        ("B. stolpii DSM 12778",   "B. stolpii (Bdello. sheath)",    "#d6604d", "-"),
        ("B. exovorus JSS",        "B. exovorus (HBb sheath)",       "#f46d43", "--"),
        ("B. bacteriovorus HD100", "B. bacteriovorus (HBb sheath)",  "#e31a1c", ":"),
    ]:
        d = bact_curves[bnm]
        ax1.plot(grid, smooth_curve(np.array(d["P"]), np.array(d["diff"]), grid), color=col, ls=ls, lw=2.0, label=lbl)

    ax1.annotate("Wrapping histones:\npositive 10.1 bp curvature", xy=(9.90, 29), xytext=(7.92, 34),
                 fontsize=7.6, fontweight="bold", color="#1b7837",
                 arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.0))
    ax1.annotate("Sheathing histones (HBb):\nnegative 10.2 bp anti-curvature notch", xy=(10.2, -16.5), xytext=(11.1, -21.0),
                 fontsize=7.6, fontweight="bold", color="#b2182b",
                 arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.0))
    ax1.set_title("(a) Synonymous Spectral Mirror Symmetry (Real − SynShuf)")
    ax1.set_xlabel("Period (base pairs)")
    ax1.set_ylabel("Synonymous $\\Delta\\mathrm{WS}(P)$ (%)")
    ax1.set_xlim(7.8, 14.3)
    ax1.set_ylim(-24, 54)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6, ncol=1)

    # ------------------------------------------------------------------
    # PANEL (b): Three-Regime Synonymous dWS10% Distribution
    # ------------------------------------------------------------------
    ar_wrap = arch_df[arch_df["n_histfold"] >= 2]["dWS10_gen"].dropna().to_numpy()
    ar_neut = arch_df[arch_df["n_histfold"] <= 1]["dWS10_gen"].dropna().to_numpy()
    myx_sis = bact_df[bact_df["group"] == "Myxo/Delta-H-"]["dWS10"].dropna().to_numpy()
    lep_hlp = bact_df[bact_df["group"] == "Leptospiraceae"]["dWS10"].dropna().to_numpy()
    bde_hbb = bact_df[bact_df["group"] == "Bdellovibrionota"]["dWS10"].dropna().to_numpy()

    groups_b = [
        ("Wrapping\nArchaea\n($n_{\\mathrm{H}}\\geq 2$, $N=23$)", ar_wrap, "#1b7837"),
        ("Non-Wrap\nArchaea\n($n_{\\mathrm{H}}\\leq 1$, $N=36$)", ar_neut, "#737373"),
        ("Sister Myxo/\nDelta H−\n($N=7$)", myx_sis, "#2166ac"),
        ("Leptospira\nHLp+\n($N=3$)", lep_hlp, "#f1a340"),
        ("Sheathing\nBdellovibrionota\n(HBb+, $N=7$)", bde_hbb, "#b2182b"),
    ]
    ax2.axhline(0, color="black", lw=0.9, ls="--", alpha=0.6)
    rng_j = np.random.default_rng(7)
    for gi, (glbl, vals, col) in enumerate(groups_b):
        jit = rng_j.uniform(-0.18, 0.18, size=len(vals))
        ax2.scatter(np.full(len(vals), gi) + jit, vals, color=col, s=36, alpha=0.85,
                    edgecolors="white", linewidth=0.5, zorder=3)
        med = np.median(vals)
        q25, q75 = np.percentile(vals, [25, 75])
        ax2.plot([gi - 0.28, gi + 0.28], [med, med], color="black", lw=2.3, zorder=4)
        ax2.vlines(gi, q25, q75, color="black", lw=1.3, zorder=3)
        ax2.text(gi, max(vals) + 2.2 if med >= 0 else min(vals) - 3.6, f"{med:+.1f}%",
                 ha="center", fontsize=7.8, fontweight="bold", color=col)

    # Significance brackets
    ax2.plot([2, 2, 4, 4], [14.5, 16.5, 16.5, 14.5], color="black", lw=0.9)
    ax2.text(3.0, 17.5, "MW $p=5.8\\times 10^{-4}$ (AUC=1.00)\nGC-OLS $p=1.3\\times 10^{-4}$",
             ha="center", fontsize=7.2, fontweight="bold", color="#b2182b")
    ax2.plot([0, 0, 4, 4], [38.0, 40.0, 40.0, 38.0], color="black", lw=0.9)
    ax2.text(2.0, 41.0, "Wrapping vs. Sheathing: $p=9.8\\times 10^{-7}$ (AUC=1.00)",
             ha="center", fontsize=7.5, fontweight="bold")

    ax2.set_xticks(range(len(groups_b)))
    ax2.set_xticklabels([g[0] for g in groups_b], fontsize=7.5)
    ax2.set_ylabel("Synonymous $\\Delta\\mathrm{WS}_{10}$ (%)")
    ax2.set_title("(b) Synonymous 10-bp Code Reverses Sign Under Sheathing")
    ax2.set_ylim(-23, 46)

    # ------------------------------------------------------------------
    # PANEL (c): ATG-Aligned Metagene Mirror Inversion (-180 to +450 bp)
    # ------------------------------------------------------------------
    ax3.axvline(0, color="black", lw=1.0, ls="--", alpha=0.7)
    ax3.axhline(1.0, color="gray", lw=0.8, ls=":", alpha=0.7)
    ax3.axvspan(-65, -20, color="#fee0b6", alpha=0.35, zorder=0)
    ax3.text(-42, 1.385, "Promoter\nNDR", ha="center", fontsize=7.2, color="#8c510a", fontweight="bold")
    ax3.text(10, 1.385, "ATG = 0 → Gene Body", ha="left", fontsize=7.6, color="black", fontweight="bold")

    # Wrapping Archaea mean profile (L. ossiferum, P. syntrophicum, Hodarchaeales, T. kodakarensis)
    wrap_gids = ["asg_loki", "asg_prometheo", "asg_hod", "eury_tkod"]
    ctrs_a = np.array(wf["asg_loki"]["incoh_centers"])
    w_mat = np.array([wf[g]["incoh_ws10"] for g in wrap_gids])
    ax3.plot(ctrs_a, np.mean(w_mat, axis=0), color="#1b7837", lw=2.4, label="Wrapping Archaea (4 flagships mean)")
    for g, col in [("asg_loki", "#5aae61"), ("asg_prometheo", "#a6dba0")]:
        ax3.plot(ctrs_a, wf[g]["incoh_ws10"], color=col, lw=1.0, alpha=0.55)

    # Neutral controls (S. acidocaldarius + Sister Myxo/Delta mean)
    ax3.plot(ctrs_a, wf["cren_sacid"]["incoh_ws10"], color="#737373", ls=":", lw=1.7, label="S. acidocaldarius (Cren. H−)")
    sis_names = ["M. xanthus DK1622", "A. dehalogenans", "P. carbinolicus", "S. aciditrophicus"]
    s_mat = np.array([bact_curves[n]["atg_incoh"] for n in sis_names if n in bact_curves and len(bact_curves[n]["atg_incoh"]) == len(ctrs_a)])
    if len(s_mat):
        ax3.plot(ctrs_a, np.mean(s_mat, axis=0), color="#2166ac", ls="--", lw=1.9, label="Sister Myxo/Delta H− (mean, flat)")

    # Sheathing Bdellovibrionota mean profile + individual lines!
    bd_names = [r["label"] for _, r in bact_df[bact_df["group"] == "Bdellovibrionota"].iterrows()]
    b_mat = np.array([bact_curves[n]["atg_incoh"] for n in bd_names if len(bact_curves[n]["atg_incoh"]) == len(ctrs_a)])
    ax3.plot(ctrs_a, np.mean(b_mat, axis=0), color="#b2182b", lw=2.5, label="Sheathing Bdellovibrionota (mean, $N=7$)")
    for row_b in b_mat:
        ax3.plot(ctrs_a, row_b, color="#d6604d", lw=0.9, alpha=0.4)

    ax3.annotate("Promoter NDR → +1 jump\n(all $n\\geq 2$: +0.130, $p=3.2\\times 10^{-6}$)",
                 xy=(84, 1.27), xytext=(150, 1.33), fontsize=7.3, fontweight="bold", color="#1b7837",
                 arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.0))
    ax3.annotate("Inverted promoter → body plunge\n(all 7/7 Bdello.: −0.140, $p=1.5\\times 10^{-6}$)",
                 xy=(84, 0.87), xytext=(130, 0.77), fontsize=7.3, fontweight="bold", color="#b2182b",
                 arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.0))

    ax3.set_title("(c) ATG-Aligned Metagene Profile Inverts Under Sheathing")
    ax3.set_xlabel("Position Relative to Start Codon ATG (bp)")
    ax3.set_ylabel("Local 10-bp $\\mathrm{WS}_{10}(x)$ Ratio")
    ax3.set_xlim(-180, 440)
    ax3.set_ylim(0.73, 1.43)
    ax3.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.9)

    # ------------------------------------------------------------------
    # PANEL (d): 2D Biophysical Phase-Space (t_CAI vs Promoter->Body Jump)
    # ------------------------------------------------------------------
    ax4.axhline(0, color="black", lw=0.8, ls="--", alpha=0.6)
    ax4.axvline(0, color="black", lw=0.8, ls="--", alpha=0.6)
    ax4.axvspan(-7.5, 0, ymin=0.53, ymax=1.0, color="#d9f0d3", alpha=0.28, zorder=0)
    ax4.axvspan(0, 5.0, ymin=0.0, ymax=0.53, color="#fddbc7", alpha=0.28, zorder=0)

    ar_hi = arch_df[arch_df["n_histfold"] >= 2]
    ar_lo = arch_df[arch_df["n_histfold"] <= 1]
    sis_df = bact_df[bact_df["group"] == "Myxo/Delta-H-"]
    bd_df = bact_df[bact_df["group"] == "Bdellovibrionota"]

    ax4.scatter(ar_lo["t_cai_ctrl"], ar_lo["ndr_jump"], c="#969696", s=34, alpha=0.65,
                marker="o", edgecolors="white", lw=0.4, label="Archaea $n_{\\mathrm{H}}\\leq 1$ ($N=36$)")
    ax4.scatter(sis_df["t_cai"], sis_df["body_jump"], c="#2166ac", s=46, alpha=0.85,
                marker="s", edgecolors="white", lw=0.5, label="Sister Myxo/Delta H− ($N=7$)")
    ax4.scatter(ar_hi["t_cai_ctrl"], ar_hi["ndr_jump"], c="#1b7837", s=58, alpha=0.9,
                marker="^", edgecolors="black", lw=0.5, label="Wrapping Archaea $n_{\\mathrm{H}}\\geq 2$ ($N=23$)")
    ax4.scatter(bd_df["t_cai"], bd_df["body_jump"], c="#b2182b", s=70, alpha=0.95,
                marker="D", edgecolors="black", lw=0.6, label="Sheathing Bdellovibrionota ($N=7$)")

    # Label key flagship points cleanly without overlap
    key_pts = [
        (-6.43, 0.085, "M. maripaludis", "#1b7837", (0.28, 0.012)),
        (-3.01, 0.205, "L. ossiferum",   "#1b7837", (-2.05, -0.025)),
        (-2.51, 0.078, "Hodarchaeales",  "#1b7837", (-1.85, -0.036)),
        (-2.57, 0.233, "M. stadtmanae",  "#1b7837", (0.32, 0.018)),
        (3.59, -0.151, "B. stolpii",     "#b2182b", (-1.05, -0.038)),
        (2.42, -0.114, "P. starrii",     "#b2182b", (0.25, 0.014)),
        (1.03, -0.140, "H. marinus",     "#b2182b", (0.22, -0.038)),
        (-0.23,-0.237, "Halobact. sp.",  "#b2182b", (0.30, -0.014)),
    ]
    for px, py, txt, col, (dx, dy) in key_pts:
        ax4.text(px + dx, py + dy, txt, fontsize=6.8, color=col, fontweight="bold")

    ax4.text(-7.0, 0.272, "WRAPPING REGIME\nGene body > Promoter\nActive genes relax ↓",
             fontsize=7.0, fontweight="bold", color="#1b7837", va="top")
    ax4.text(4.65, -0.268, "SHEATHING REGIME\nGene body < Promoter\nActive genes relax ↑",
             fontsize=7.0, fontweight="bold", color="#b2182b", ha="right", va="bottom")

    ax4.set_title("(d) 2D Chromatin Mechanics Phase Space ($N=73$ Genomes)")
    ax4.set_xlabel("Expression Polarity: Partial $t(\\mathrm{CAI} \\rightarrow \\mathrm{WS}_{10}\\,|\\,\\mathrm{GC}, \\mathrm{Len})$")
    ax4.set_ylabel("Promoter (−44 bp) → Gene Body $\\mathrm{WS}_{10}$ Jump")
    ax4.set_xlim(-7.2, 4.8)
    ax4.set_ylim(-0.28, 0.285)
    ax4.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.9)

    fig.tight_layout()
    save_fig(fig, "fig6_bidirectional_chromatin_law")


def make_fig7():
    """Fig 7: Coherent ATG-locked 9.99 bp wave in Hodarchaeales + Functional category depletion."""
    wf = json.load(open("paper16/results/flagship_waveforms.json"))
    man = {m["id"]: m for m in json.load(open("paper16/data/master_manifest.json"))}

    # Compute coherent FFT spectrum for Hodarchaeales real vs 5-rep synonymous shuffle + S. cerevisiae
    hod_m = np.array(wf["asg_hod"]["mean_ws"])
    sc_m = np.array(wf["euk_scerev"]["mean_ws"])
    sa_m = np.array(wf["cren_sacid"]["mean_ws"])

    def coh_spec(vec):
        v = vec[256 + 30:256 + 542] - np.mean(vec[256 + 30:256 + 542])
        F = np.abs(np.fft.rfft(v * np.hanning(len(v)), n=2048))[1:] ** 2
        P = 2048.0 / np.arange(1, 1025)
        fl = ((P >= 7.2) & (P <= 8.8)) | ((P >= 12.8) & (P <= 16.0))
        return P, F / max(np.mean(F[fl]), 1e-12)

    P_h, S_hod = coh_spec(hod_m)
    _, S_sc = coh_spec(sc_m)
    _, S_sa = coh_spec(sa_m)

    # Synonymous shuffle control for Hodarchaeales coherent wave (5 reps)
    from spectral_core import COMP
    recs = read_fasta_records(man["asg_hod"]["fasta"])
    seq = list(recs.values())[0]
    cds = max(parse_ft_features(man["asg_hod"]["ft"])[0].values(), key=len)
    rng = np.random.default_rng(2026)
    shuf_specs = []
    for _ in range(5):
        sh_seq, _, _ = synonymous_shuffle_genome(seq, cds, rng)
        ws_sum = np.zeros(256 + 550)
        n = 0
        for s0, e0, st in cds:
            if (e0 - s0) < 550:
                continue
            if st == 1:
                if s0 - 256 < 0 or s0 + 550 > len(sh_seq):
                    continue
                sub = sh_seq[s0 - 256:s0 + 550]
            else:
                if e0 - 550 < 0 or e0 + 256 > len(sh_seq):
                    continue
                sub = COMP[sh_seq[e0 - 550:e0 + 256][::-1]]
            if np.any(sub >= 4):
                continue
            ws_sum += np.where((sub == 0) | (sub == 1), 1.0, -1.0)
            n += 1
        _, Ss = coh_spec(ws_sum / max(n, 1))
        shuf_specs.append(Ss)
    S_hod_shuf = np.mean(shuf_specs, axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Coherent ATG-locked FFT Power Spectrum
    msk = (P_h >= 7.5) & (P_h <= 14.5)
    ax1.axvspan(9.8, 10.4, color="#d9f0d3", alpha=0.5, zorder=0)
    ax1.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.5)
    ax1.plot(P_h[msk], S_hod[msk], color="#1b7837", lw=2.3, label="Hodarchaeales Real (4,497 genes, 9.60× at 9.99 bp)")
    ax1.plot(P_h[msk], S_hod_shuf[msk], color="#d95f02", lw=1.9, ls="--", label="Hodarchaeales Syn-Shuffled (5-rep mean, 3.17×)")
    ax1.plot(P_h[msk], S_sa[msk], color="#737373", lw=1.4, ls=":", label="S. acidocaldarius Cren. H− (2.19×)")
    ax1.plot(P_h[msk], S_sc[msk], color="#762a83", lw=1.4, ls="-.", label="S. cerevisiae (variable 5'-UTR, 0.95×)")

    ax1.annotate("Synonymous rotational phase-locking\nrelative to leaderless ATG (+6.43× drop)",
                 xy=(9.99, 9.55), xytext=(10.75, 8.2), fontsize=7.6, fontweight="bold", color="#1b7837",
                 arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.1))
    ax1.set_title("(a) Coherent ATG-Locked 9.99 bp Wave in Coding Interiors [+30, +542)")
    ax1.set_xlabel("Period (base pairs)")
    ax1.set_ylabel("Coherent Ensemble FFT SNR (rel. to flanks)")
    ax1.set_xlim(7.8, 14.2)
    ax1.set_ylim(0, 11.2)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel (b): Functional Category WS10 Gradient in L. ossiferum, Hodarchaeales, M. maripaludis
    # Verified numbers from deepen_asgard_intragenomic.py
    cats = ["Ribosomal\nProteins", "Core Info /\nATP Synth.", "Transporters", "Metabolic /\nOther", "Hypothetical\nGenes", "ESPs / Cytosk.\n/ GTPases"]
    loki_v = [0.0448, 0.0889, 0.1769, 0.2038, 0.2426, 0.3032]
    hod_v  = [0.0223, 0.1216, 0.1375, 0.1579, 0.1912, 0.1449]
    mmar_v = [-0.2094, 0.2898, 0.4112, 0.3237, 0.4999, 0.5050]

    x = np.arange(len(cats))
    w = 0.26
    ax2.axhline(0, color="black", lw=0.8, ls="--", alpha=0.6)
    ax2.bar(x - w, loki_v, width=w, color="#1b7837", alpha=0.88, label="L. ossiferum (Asgard, nH=6)")
    ax2.bar(x,     hod_v,  width=w, color="#41ab5d", alpha=0.88, label="Hodarchaeales (Asgard, nH=6)")
    ax2.bar(x + w, mmar_v, width=w, color="#2166ac", alpha=0.85, label="M. maripaludis (Eury., nH=3)")

    ax2.annotate("Highly transcribed ribosomal genes\npurged of 10-bp wrapping\n(all 59 Archaea: $p=2.9\\times 10^{-3}$)",
                 xy=(0, 0.05), xytext=(0.45, -0.23), fontsize=7.3, fontweight="bold", color="#b2182b",
                 arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.0))

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=7.5)
    ax2.set_ylabel("Mean Per-Gene $\\log(\\mathrm{WS}_{10})$")
    ax2.set_title("(b) Functional Repression Gradient Across Gene Classes")
    ax2.set_ylim(-0.28, 0.58)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.3)

    fig.tight_layout()
    save_fig(fig, "fig7_asgard_coherent_chromatin")


if __name__ == "__main__":
    make_fig6()
    make_fig7()
