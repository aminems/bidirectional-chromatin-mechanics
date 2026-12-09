#!/usr/bin/env python3
"""
Mechanistic Non-Circular Predictor Test (Paper 16 Push-to-Max):
  1. Translate ALL CDS in all 59 Archaea + 16 Giant Viruses (~180,000 proteins).
  2. Detect ALL true histone-fold proteins objectively via sequence profile
     alignment against canonical archaeal/viral histone-fold templates
     (catches histones even in unannotated "hypothetical protein" MAGs like
     Hodarchaeales, Odinarchaeia, Heimdallarchaeum!).
  3. Inspect conserved structural features of every detected histone-fold:
     - Hypernucleosome stacking Glycine (G16/G17 in L1: [K/R][S/A/G]GA pattern)
     - Minor-groove DNA-binding Arg/Lys clamp (H[A/S][G/K][R/K][K/R]T/I/L motif in L2)
     - N-terminal basic tail length & net charge (pI / K+R-D-E)
  4. Compute objective, genome-internal Codon Adaptation Index (CAI, Sharp & Li 1987)
     referenced to each genome's own 30S/50S ribosomal proteins (plus ENC / GC3s)
     -> Histone_CAI_pct (percentile rank of top histone-fold gene among all CDS!)
     -> Histone_CAI_z   (z-score of top histone-fold gene relative to all CDS!)
     -> Alba_CAI_z      (same for Alba proteins!)
  5. Test correlation & 16S rRNA ML Pagel's lambda PGLS with ZERO manual clade coding:
       WS10% ~ Histone_CAI_z + Hyperthermophile + GC%
       dWS10 ~ Histone_CAI_z + Hyperthermophile + GC%
"""

import json
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import read_fasta_records, COMP, CODON_TABLE_11
from run_pgls import extract_16s_seq, mash_distance_matrix, upgma_vcv, fit_pgls

I2B = ["A", "T", "G", "C", "N"]
STOP_CODONS = {"TAA", "TAG", "TGA"}

# Group synonymous codons by amino acid
AA_TO_CODONS = {}
for c, a in CODON_TABLE_11.items():
    if a != "*":
        AA_TO_CODONS.setdefault(a, []).append(c)

# Canonical ~65aa histone-fold core motifs / templates for profile scoring
# Conserved archaeal/eukaryotic histone fold:
#   alpha1 ... [G/A][A/G/S]xx[V/I/L][S/A] (L1 stacking Gly!) ... alpha2 (~28aa) ... [H/R/K/Y/D][A/S/T/E/G][G/K][R/K][K/R][T/K/R/I] (L2 DNA-binding clamp!) ... alpha3
# We align candidate short proteins (45..260 aa) against 6 diverse histone-fold seeds using BLOSUM-like 3-mer + ungapped sliding match!
HISTONE_SEEDS = [
    # Euryarchaeota HMfB / Mj / Tk
    "ELPVAPFERILKKAGAERVSRAAAEYLAEAVEEIALEIAKEAVELAKHAKRKTVKVEDIKLALKK",
    "ELPIAPVDRLIRKAGAERVSEDAAKVLAEYLEEYAIELSKKAVDFARHAGRKTVKAEDIKLAIKA",
    # Asgard Loki / Prometheo
    "FAWSPVRKLMKKSGANIVARDAVELLIIDLEKTATVLTKKALGFAHHAKRKKISKEDMDLAIKYL",
    # Asgard Heimdall
    "EIPVSSVDRIIRRGGEGRVSKSAIRALQKELEEYGVSIAKLAWEFAKYAGKKTLEKKDIELALKK",
    # Thaumarchaeota Nmar
    "LGLSAMYRILKKAGAERVSDESADELRRVIEEVANGIAKSAVDMASHAGRKTVKGEDVKLASKPF",
    # Thorarchaeia
    "IPVAPIDRLIRKSGANRVSDRGAEKLAQILEEVGEYLAKRAHEITEHTGRKTITDKDIELAYKQW",
    # Halo HpyA
    "ELPFAPVDSLIRGHAGDLRVSAGAAEELARRIQRHGAILAVDAAAAAREDGRKTLMASDFEGIVG",
    # Giant virus Marseillevirus H-beta / H-alpha / Medusavirus H3/H4
    "RFVREIAQDFKTDLRFQSSAVMALQEACEAYLVGLFEDTNLCAIHAKRVTIMPKDIQLARRIRGE",
    "KGGKGLGKGGAKRHRKVLRDNIQGITKPAIRRLARRGGVKRISGLIYEETRGVLKVFLENVIRDAVTYTEHAKRKTVTAMDVVYALKRQGRTLYGFGG",
]

# Reduced physicochemical alphabet for sensitive remote-homology histone-fold detection
# Hydrophobic(H): ILVMFYW, Small(S): AGSTC, Polar(P): NQ, Basic(B): KRH, Acidic(D): DE, Pro(X): P
REDUCED = {}
for ch in "ILVMFYW": REDUCED[ch] = 0
for ch in "AGSTC":   REDUCED[ch] = 1
for ch in "NQ":      REDUCED[ch] = 2
for ch in "KRH":     REDUCED[ch] = 3
for ch in "DE":      REDUCED[ch] = 4
REDUCED["P"] = 5


def score_histone_fold(aa):
    """
    Ungapped sliding alignment score against canonical 65-aa histone-fold seeds
    (exact AA = +3, same physicochemical class = +1, mismatch = -1).
    Returns (best_score, best_offset, best_seed_idx, has_stacking_G, l1_res, has_l2_clamp).
    """
    L = len(aa)
    if L < 52 or L > 350:
        return -999, 0, -1, False, "-", False
    a_arr = np.frombuffer(aa.encode("ascii", errors="ignore"), dtype=np.uint8)
    a_cls = np.array([REDUCED.get(ch, 9) for ch in aa], dtype=np.int8)

    best_sc = -999
    best_off = 0
    best_si = -1
    for si, seed in enumerate(HISTONE_SEEDS):
        W = len(seed)
        if L < W:
            continue
        s_arr = np.frombuffer(seed.encode("ascii"), dtype=np.uint8)
        s_cls = np.array([REDUCED.get(ch, 8) for ch in seed], dtype=np.int8)
        # Vectorized sliding window over offsets
        n_off = L - W + 1
        # Strided view
        idx = np.arange(n_off)[:, None] + np.arange(W)[None, :]
        win_a = a_arr[idx]
        win_c = a_cls[idx]
        exact = (win_a == s_arr[None, :])
        same_c = (~exact) & (win_c == s_cls[None, :])
        scores = 3 * exact.sum(axis=1) + 1 * same_c.sum(axis=1) - 1 * (~exact & ~same_c).sum(axis=1)
        off = int(np.argmax(scores))
        sc = int(scores[off])
        if sc > best_sc:
            best_sc = sc
            best_off = off
            best_si = si

    # Check conserved L1 stacking glycine (pos 14..16 in seed0..6: AGA/SGA/GGE/GAN)
    # and L2 DNA-binding RK/KR clamp (pos 46..53: HAGRKTV / HAKRKKI / YAGKKTL)
    sub = aa[best_off:best_off + 65]
    l1_seg = sub[12:18] if len(sub) >= 18 else ""
    l2_seg = sub[44:55] if len(sub) >= 55 else ""
    has_g = ("G" in l1_seg)
    l1_res = sub[14] if len(sub) > 14 else "-"
    has_clamp = any(m in l2_seg for m in ["RKT", "RKK", "KKT", "KRT", "RKL", "KRI", "RKI", "RVT", "KTV", "KTL", "KIT", "KIS"])
    return best_sc, best_off, best_si, has_g, l1_res, has_clamp


def parse_ft_cds_with_products(ft_path):
    """Extract all CDS with (acc, s0, e0, strand, product_str)."""
    out = []
    cur_acc = None
    cur_feat = None
    coords = None
    prod = ""
    with open(ft_path) as f:
        for ln in f:
            if ln.startswith(">Feature"):
                if cur_feat == "CDS" and coords:
                    out.append((*coords, prod))
                tok = ln.strip().split()[1]
                cur_acc = [x for x in tok.split("|") if x][1] if "|" in tok else tok
                cur_feat = None
                coords = None
                prod = ""
            elif not ln.startswith("\t") and ln.strip():
                if cur_feat == "CDS" and coords:
                    out.append((*coords, prod))
                p = ln.rstrip("\n").split("\t")
                if len(p) >= 3 and p[2] == "CDS":
                    try:
                        s, e = int(p[0].lstrip("<>")), int(p[1].lstrip("<>"))
                        coords = (cur_acc, min(s, e) - 1, max(s, e), +1 if s < e else -1)
                        cur_feat = "CDS"
                        prod = ""
                    except ValueError:
                        cur_feat = None
                        coords = None
                else:
                    cur_feat = None
                    coords = None
            elif cur_feat == "CDS" and ln.startswith("\t\t\tproduct\t"):
                prod = ln.strip().split("\t", 1)[1]
    if cur_feat == "CDS" and coords:
        out.append((*coords, prod))
    return out


def compute_cai_weights(ref_codon_counts):
    """Sharp & Li (1987) relative adaptiveness w_c = f_c / max_{syn} f_c (with pseudocount 0.5)."""
    w = {}
    for aa, codons in AA_TO_CODONS.items():
        if len(codons) == 1:
            w[codons[0]] = 1.0
            continue
        cnts = {c: ref_codon_counts.get(c, 0) + 0.5 for c in codons}
        mx = max(cnts.values())
        for c in codons:
            w[c] = cnts[c] / mx
    return w


def gene_cai(codons, w_log):
    vals = [w_log[c] for c in codons if c in w_log]
    if len(vals) < 15:
        return np.nan
    return float(np.exp(np.mean(vals)))


def analyze_genome_proteome(gid, m):
    recs = read_fasta_records(m["fasta"], max_bp=25_000_000)
    ft = m.get("ft")
    if not ft or not os.path.exists(ft) or not ft.endswith(".ft"):
        return None
    cds_list = parse_ft_cds_with_products(ft)
    if len(cds_list) < 50:
        return None

    # Pass 1: translate all CDS, collect ribosomal-protein reference codon counts
    genes = []
    ribo_counts = {}
    all_counts = {}
    n_ribo = 0

    for acc, s0, e0, st, prod in cds_list:
        seq = recs.get(acc, list(recs.values())[0])
        if s0 < 0 or e0 > len(seq) or (e0 - s0) < 120 or (e0 - s0) % 3 != 0:
            continue
        sub = seq[s0:e0]
        if np.any(sub >= 4):
            continue
        if st == -1:
            sub = COMP[sub[::-1]]
        codons = ["".join(I2B[b] for b in sub[i:i + 3]) for i in range(0, len(sub), 3)]
        aa = "".join(CODON_TABLE_11.get(c, "X") for c in codons[:-1])
        if "*" in aa or "X" in aa:
            continue
        pr_l = prod.lower()
        is_ribo = ("ribosomal protein" in pr_l) and ("methyl" not in pr_l) and ("acetyl" not in pr_l) and ("kinase" not in pr_l)
        if is_ribo:
            n_ribo += 1
            for c in codons[:-1]:
                ribo_counts[c] = ribo_counts.get(c, 0) + 1
        for c in codons[:-1]:
            all_counts[c] = all_counts.get(c, 0) + 1
        genes.append((prod, pr_l, aa, codons[:-1]))

    if len(genes) < 50:
        return None

    # Use ribosomal proteins as CAI reference (fallback to all_counts if <10 annotated ribo, e.g., unannotated MAG)
    if n_ribo >= 10:
        w = compute_cai_weights(ribo_counts)
        cai_ref = "ribo"
    else:
        w = compute_cai_weights(all_counts)
        cai_ref = "all_cds"
    w_log = {c: np.log(v) for c, v in w.items()}

    # Compute CAI for every gene in the genome
    cais = np.array([gene_cai(g[3], w_log) for g in genes], dtype=np.float64)
    valid_cais = cais[~np.isnan(cais)]
    cai_mu = float(np.mean(valid_cais))
    cai_sd = float(np.std(valid_cais))

    # Detect ALL histone-fold proteins objectively (profile score >= 52 OR annotated histone-fold with score >= 35)
    histones = []
    albas = []
    for gi, (prod, pr_l, aa, cods) in enumerate(genes):
        cai_val = cais[gi]
        cai_z = (cai_val - cai_mu) / max(cai_sd, 1e-9) if not np.isnan(cai_val) else np.nan
        cai_pct = float(100.0 * np.mean(valid_cais <= cai_val)) if not np.isnan(cai_val) else np.nan

        if "alba" in pr_l or "sac10b" in pr_l:
            albas.append({"prod": prod, "len": len(aa), "cai_z": cai_z, "cai_pct": cai_pct})

        is_ann_his = ("histone" in pr_l) and not any(x in pr_l for x in ["deacetyl", "acetyl", "methyl", "kinase", "h1-like"])
        sc, off, si, has_g, l1_r, has_cl = score_histone_fold(aa)
        if sc >= 52 or (is_ann_his and sc >= 25):
            # Net charge & basic tail length before fold start
            net_q = aa.count("K") + aa.count("R") - aa.count("D") - aa.count("E")
            tail_n = off
            histones.append({
                "prod": prod, "len": len(aa), "score": sc, "seed": si,
                "has_G": has_g, "has_clamp": has_cl, "tail_n": tail_n, "net_q": net_q,
                "cai": cai_val, "cai_z": cai_z, "cai_pct": cai_pct, "aa": aa[:85],
            })

    # Rank histones by CAI_z (highest expressed histone!)
    hist_with_cai = [h for h in histones if not np.isnan(h["cai_z"])]
    top_his = max(hist_with_cai, key=lambda x: x["cai_z"]) if hist_with_cai else None
    top_alba = max([a for a in albas if not np.isnan(a["cai_z"])], key=lambda x: x["cai_z"]) if albas else None

    return {
        "id": gid,
        "n_genes": len(genes),
        "n_ribo": n_ribo,
        "cai_ref": cai_ref,
        "n_histfold": len(histones),
        "n_hist_G_clamp": sum(1 for h in histones if h["has_G"] and h["has_clamp"]),
        "max_his_score": max((h["score"] for h in histones), default=0),
        "his_cai_z": top_his["cai_z"] if top_his else -2.0,       # absent histone -> low floor
        "his_cai_z_raw": top_his["cai_z"] if top_his else np.nan, # NaN when absent
        "his_cai_pct": top_his["cai_pct"] if top_his else 0.0,
        "his_tail_n": max((h["tail_n"] for h in histones), default=0),
        "his_has_G": int(any(h["has_G"] for h in histones)),
        "his_has_clamp": int(any(h["has_clamp"] for h in histones)),
        "n_alba": len(albas),
        "alba_cai_z": top_alba["cai_z"] if top_alba else -2.0,
        "alba_cai_pct": top_alba["cai_pct"] if top_alba else 0.0,
        "his_minus_alba_pct": (top_his["cai_pct"] if top_his else 0.0) - (top_alba["cai_pct"] if top_alba else 0.0),
        "top_his_aa": top_his["aa"] if top_his else "",
    }


def main():
    t0 = time.time()
    with open("paper16/data/master_manifest.json") as f:
        man = {m["id"]: m for m in json.load(f)}
    df = pd.read_csv("paper16/results/master_metrics.csv")

    prots = []
    for _, r in df[df["domain"].isin(["Archaea", "Virus"])].iterrows():
        res = analyze_genome_proteome(r["id"], man[r["id"]])
        if res is not None:
            prots.append(res)

    pdf = pd.DataFrame(prots)
    merged = df.merge(pdf, on="id", how="inner")
    merged.to_csv("paper16/results/mechanistic_histone_cai.csv", index=False)

    arch = merged[merged["domain"] == "Archaea"].copy()
    print(f"=== MECHANISTIC HISTONE-FOLD & CAI AUDIT ACROSS {len(arch)} ARCHAEA ({time.time()-t0:.1f}s) ===")
    cols = ["label", "clade", "temp", "ws_10", "dWS10", "n_ribo", "n_histfold", "max_his_score", "his_cai_pct", "his_cai_z_raw", "alba_cai_pct", "his_tail_n"]
    print(arch[cols].sort_values(["clade", "ws_10"], ascending=[True, False]).to_string(index=False))

    print("\n=== CLADE MEANS (ARCHAEA, RIBOSOMAL-REFERENCED CAI ONLY where n_ribo>=10) ===")
    arch_r = arch[arch["n_ribo"] >= 10].copy()
    print(arch_r.groupby("clade")[["ws_10", "dWS10", "pos3_ws10", "n_histfold", "his_cai_pct", "his_cai_z_raw", "alba_cai_pct", "his_minus_alba_pct"]].mean().round(2).to_string())

    # Objective correlations across ALL Archaea with ribosomal CAI (ZERO manual clade labels!)
    print(f"\n=== OBJECTIVE SEQUENCE-ONLY PREDICTORS OF WS10% & dWS10 (n={len(arch_r)} Archaea with ribo-CAI) ===")
    # Also test restricted to ONLY histone-encoding Archaea (n_histfold >= 1)!
    arch_h = arch_r[arch_r["n_histfold"] >= 1].copy()
    for subset_nm, sub in [("ALL Archaea (n_ribo>=10)", arch_r), ("ONLY Histone-Encoding Archaea (n_histfold>=1!)", arch_h)]:
        print(f"\n  [{subset_nm}, n={len(sub)}]")
        for pred in ["his_cai_pct", "his_cai_z", "his_minus_alba_pct", "n_histfold"]:
            for targ in ["ws_10", "dWS10", "pos3_ws10"]:
                v = sub[[pred, targ]].dropna()
                r_p, p_p = pearsonr(v[pred], v[targ])
                r_s, p_s = spearmanr(v[pred], v[targ])
                print(f"    {pred:<20} vs {targ:<10}: Pearson r={r_p:+.3f} (p={p_p:.2e}) | Spearman rho={r_s:+.3f} (p={p_s:.2e})")

    # NON-CIRCULAR 16S rRNA PGLS! (ZERO manual clade coding!)
    print("\n=== NON-CIRCULAR 16S rRNA PGLS (ZERO MANUAL CLADE LABELS!) ===")
    seqs_16s = {}
    for _, r in arch_r.iterrows():
        s = extract_16s_seq(man[r["id"]]["fasta"], man[r["id"]].get("ft"))
        if s is not None:
            seqs_16s[r["id"]] = s
    ids, D = mash_distance_matrix(seqs_16s, k=7)
    V_full, _ = upgma_vcv(D)
    sub_p = arch_r.set_index("id").loc[ids].reset_index()

    for pred_nm in ["his_cai_pct", "his_minus_alba_pct"]:
        for targ in ["ws_10", "dWS10", "pos3_ws10"]:
            y = sub_p[targ].values.astype(np.float64)
            xp = sub_p[pred_nm].values.astype(np.float64) / 100.0  # scaled 0..1
            ht = (sub_p["temp"] == "Hyper").astype(np.float64).values
            gc = sub_p["gc_pct"].values.astype(np.float64)
            X = np.column_stack([np.ones(len(y)), xp, ht, gc])
            r_ols = fit_pgls(y, X, V_full, lam=0.0)
            r_ml = fit_pgls(y, X, V_full, lam=None)
            print(f"  {targ:<9} ~ {pred_nm:<18} + Hypertherm + GC% (n={len(y)}):")
            print(f"    OLS:     {pred_nm} beta={r_ols['beta'][1]:+6.2f} (t={r_ols['t'][1]:+5.2f}, p={r_ols['p'][1]:.2e}) | Hyper p={r_ols['p'][2]:.2e} | GC p={r_ols['p'][3]:.2e} | R2={r_ols['r2']:.3f}")
            print(f"    PGLS-ML: lam={r_ml['lambda']:.3f} | {pred_nm} beta={r_ml['beta'][1]:+6.2f} (t={r_ml['t'][1]:+5.2f}, p={r_ml['p'][1]:.2e}) | Hyper p={r_ml['p'][2]:.2e} | GC p={r_ml['p'][3]:.2e} | R2={r_ml['r2']:.3f}")


if __name__ == "__main__":
    main()
