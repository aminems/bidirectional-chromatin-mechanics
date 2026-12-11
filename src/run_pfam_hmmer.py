#!/usr/bin/env python3
"""
Official Pfam HMMER3 (pyhmmer) Histone-Fold & Alba Proteome Scan:
Uses official EMBL-EBI Pfam HMM profiles:
  - PF00125.31 (Histone: Core histone H2A/H2B/H3/H4)
  - PF00808.29 (CBFD_NFYB_HMF: Archaeal histone / CBF/NF-Y)
  - PF09123.19 (DUF1931: Bacterial histone HBb / Bd0055 family)
  - PF01918.25 (Alba: negative control NAP)

Runs real HMMER3 (`pyhmmer.hmmer.hmmsearch`, E <= 1e-3, domain i-Evalue <= 1e-2)
across ALL 59 Archaea, 16 Giant Viruses, and 30 Expanded Bacteria, recording:
  - n_hist_pfam: exact count of unique proteins matching PF00125, PF00808, or PF09123
  - n_hist_domains_pfam: total histone-fold domains (captures fused doublets like M. kandleri HMk & P. starrii!)
  - his_cai_pct_pfam: ribosomal-protein-referenced Sharp-Li CAI percentile of top histone-fold gene
  - n_alba_pfam, alba_cai_pct_pfam
  - Detailed per-hit inventory (Table S2): genome, protein length, Pfam family, E-value, bitscore, CAI percentile, product, sequence
"""

import json
import os
import sys
import numpy as np
import pandas as pd
import pyhmmer
from scipy.stats import spearmanr, pearsonr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_core import read_fasta_records, COMP, CODON_TABLE_11
from mechanistic_histone_cai import parse_ft_cds_with_products, compute_cai_weights, gene_cai, I2B


def resolve_data(*parts):
    """Locate a data/metadata file inside ROOT/data, ROOT/metadata, or parent workspace data/."""
    for base in (
        os.path.join(ROOT, "data"),
        os.path.join(ROOT, "metadata"),
        os.path.join(os.path.dirname(ROOT), "data"),
    ):
        cand = os.path.join(base, *parts)
        if os.path.exists(cand):
            return cand
    return os.path.join(ROOT, "data", *parts)


def resolve_manifest_path(p):
    """Resolve paths recorded in master_manifest.json or bacterial tables across layouts."""
    if not p:
        return None
    if os.path.isabs(p) and os.path.exists(p):
        return p
    rel = p[len("paper16/"):] if p.startswith("paper16/") else p
    for base in (ROOT, os.path.dirname(ROOT)):
        for sub in (rel, p):
            cand = os.path.join(base, sub)
            if os.path.exists(cand):
                return cand
    bn = os.path.basename(p)
    for sub in ("data/fasta", "data/ft", "data/genomes"):
        cand = os.path.join(ROOT, sub, bn)
        if os.path.exists(cand):
            return cand
    return os.path.join(ROOT, rel)


def load_pfam_hmms():
    hmms = []
    for pf in ["PF00125", "PF00808", "PF09123", "PF01918"]:
        path = resolve_data("pfam", f"{pf}.hmm")
        with pyhmmer.plan7.HMMFile(path) as hf:
            hmm = hf.read()
            hmms.append((pf, hmm))
    return hmms


def scan_proteome_hmmer(gid, label, domain, clade, fasta, ft, hmms, alphabet):
    if not (fasta and ft and os.path.exists(fasta) and os.path.exists(ft) and ft.endswith(".ft")):
        return None, []
    recs = read_fasta_records(fasta, max_bp=25_000_000)
    cds_list = parse_ft_cds_with_products(ft)
    if len(cds_list) < 20:
        return None, []

    genes = []
    ribo_counts, all_counts = {}, {}
    n_ribo = 0
    for acc, s0, e0, st, prod in cds_list:
        seq = recs.get(acc, list(recs.values())[0])
        if s0 < 0 or e0 > len(seq) or (e0 - s0) < 90 or (e0 - s0) % 3 != 0:
            continue
        sub = seq[s0:e0]
        if np.any(sub >= 4):
            continue
        if st == -1:
            sub = COMP[sub[::-1]]
        cods = ["".join(I2B[b] for b in sub[i:i + 3]) for i in range(0, len(sub), 3)]
        aa = "".join(CODON_TABLE_11.get(c, "X") for c in cods[:-1])
        if "*" in aa or "X" in aa or len(aa) < 30:
            continue
        pr_l = prod.lower()
        if "ribosomal protein" in pr_l and not any(k in pr_l for k in ("methyl", "acetyl", "kinase")):
            n_ribo += 1
            for c in cods[:-1]:
                ribo_counts[c] = ribo_counts.get(c, 0) + 1
        for c in cods[:-1]:
            all_counts[c] = all_counts.get(c, 0) + 1
        genes.append((prod, aa, cods[:-1]))

    if len(genes) < 20:
        return None, []

    w = compute_cai_weights(ribo_counts if n_ribo >= 10 else all_counts)
    w_log = {c: np.log(v) for c, v in w.items()}
    cais = np.array([gene_cai(g[2], w_log) for g in genes], dtype=np.float64)
    vc = cais[~np.isnan(cais)]

    # Build pyhmmer DigitalSequenceBlock
    dseqs = []
    for gi, (prod, aa, _) in enumerate(genes):
        ts = pyhmmer.easel.TextSequence(name=str(gi).encode("ascii"), sequence=aa)
        dseqs.append(ts.digitize(alphabet))
    seq_block = pyhmmer.easel.DigitalSequenceBlock(alphabet, dseqs)

    # Run official HMMER3 hmmsearch using Pfam curated Gathering Thresholds (--cut_ga)!
    # For Pfam HMMs (PF00125, PF00808, PF09123, PF01918), bit_cutoffs="gathering" is the exact
    # InterProScan / PfamScan gold standard that eliminates spurious coiled-coil false positives.
    hist_hits = {}   # gi -> list of (pf, evalue, score, n_dom)
    alba_hits = {}
    for pf, hmm in hmms:
        top_hits = next(pyhmmer.hmmer.hmmsearch(hmm, seq_block, bit_cutoffs="gathering"))
        for hit in top_hits:
            if not hit.included:
                continue
            gi = int(hit.name)
            n_dom = max(1, sum(1 for d in hit.domains if d.included))
            entry = (pf, float(hit.evalue), float(hit.score), n_dom)
            if pf == "PF01918":
                alba_hits.setdefault(gi, []).append(entry)
            else:
                hist_hits.setdefault(gi, []).append(entry)

    # Summarize unique histone-fold proteins & detailed hit table
    hit_rows = []
    hist_cais = []
    pf_counts = {"PF00125": 0, "PF00808": 0, "PF09123": 0}
    total_domains = 0
    for gi, elist in hist_hits.items():
        # Best Pfam model for this protein
        best = min(elist, key=lambda x: x[1])
        pf_best, eval_best, bit_best, ndom_best = best
        # Max domain count across overlapping histone Pfam models (captures fused doublets!)
        ndom_max = max(x[3] for x in elist)
        total_domains += ndom_max
        for pf_m, _, _, _ in elist:
            pf_counts[pf_m] += 1
        prod, aa, _ = genes[gi]
        cv = cais[gi]
        pct = float(100.0 * np.mean(vc <= cv)) if not np.isnan(cv) else np.nan
        if not np.isnan(pct):
            hist_cais.append(pct)
        hit_rows.append({
            "genome_id": gid, "label": label, "domain": domain, "clade": clade,
            "pfam_best": pf_best, "pfam_all": "+".join(sorted({x[0] for x in elist})),
            "evalue": eval_best, "bitscore": round(bit_best, 1), "n_domains": ndom_max,
            "aa_len": len(aa), "cai_pct": round(pct, 2) if not np.isnan(pct) else np.nan,
            "product": prod, "aa_seq": aa,
        })

    alba_cais = []
    for gi in alba_hits:
        cv = cais[gi]
        if not np.isnan(cv):
            alba_cais.append(float(100.0 * np.mean(vc <= cv)))

    summary = {
        "id": gid, "label": label, "domain": domain, "clade": clade,
        "n_genes_hmmer": len(genes),
        "n_hist_pfam": len(hist_hits),
        "n_hist_domains_pfam": total_domains,
        "n_PF00125": pf_counts["PF00125"],
        "n_PF00808": pf_counts["PF00808"],
        "n_PF09123": pf_counts["PF09123"],
        "his_cai_pct_pfam": round(max(hist_cais), 2) if hist_cais else 0.0,
        "n_alba_pfam": len(alba_hits),
        "alba_cai_pct_pfam": round(max(alba_cais), 2) if alba_cais else 0.0,
    }
    return summary, hit_rows


def main():
    hmms = load_pfam_hmms()
    alphabet = pyhmmer.easel.Alphabet.amino()
    man = json.load(open(resolve_data("master_manifest.json")))

    # Collect all targets: 59 Archaea + 16 Giant Viruses + 30 Expanded Bacteria
    targets = []
    for m in man:
        if m["domain"] in ("Archaea", "Virus"):
            targets.append((m["id"], m["label"], m["domain"], m["clade"],
                            resolve_manifest_path(m["fasta"]), resolve_manifest_path(m.get("ft"))))

    # Add 24-bacterium bidirectional panel + 7 Step 5 bacteria
    bact_files = [
        ("bdello_hd100",     "B. bacteriovorus HD100", "Bacteria", "Bdellovibrionota", "data/bact_histone/bhist_bbacteriovorus.fasta", "data/bact_histone/bhist_bbacteriovorus.ft"),
        ("bdello_nc01",      "B. bacteriovorus NC01",  "Bacteria", "Bdellovibrionota", "data/bact_histone_ext/bdello_sp_nc01.fasta",   "data/bact_histone_ext/bdello_sp_nc01.ft"),
        ("bdello_bexov",     "B. exovorus JSS",        "Bacteria", "Bdellovibrionota", "data/bact_histone/bhist_bexovorus.fasta",      "data/bact_histone/bhist_bexovorus.ft"),
        ("bdello_hmar",      "H. marinus SJ",          "Bacteria", "Bdellovibrionota", "data/bact_histone_ctrl/sheath_hmarinus.fasta", "data/bact_histone_ctrl/sheath_hmarinus.ft"),
        ("bdello_halosp",    "Halobacteriovorax sp.",  "Bacteria", "Bdellovibrionota", "data/bact_histone_ext/bdello_halo_sp.fasta",   "data/bact_histone_ext/bdello_halo_sp.ft"),
        ("bdello_bstolpii",  "B. stolpii DSM 12778",   "Bacteria", "Bdellovibrionota", "data/bact_histone_ext/bdello_bstolpii.fasta",  "data/bact_histone_ext/bdello_bstolpii.ft"),
        ("bdello_pstarrii",  "P. starrii A3.12",       "Bacteria", "Bdellovibrionota", "data/bact_histone_ext/bdello_pstarrii.fasta",  "data/bact_histone_ext/bdello_pstarrii.ft"),
        ("lepto_interr",     "L. interrogans",         "Bacteria", "Leptospiraceae",   "data/bact_histone/bhist_linterrogans.fasta",   "data/bact_histone/bhist_linterrogans.ft"),
        ("lepto_biflexa",    "L. biflexa",             "Bacteria", "Leptospiraceae",   "data/bact_histone/bhist_lbiflexa.fasta",       "data/bact_histone/bhist_lbiflexa.ft"),
        ("lepto_borg",       "L. borgpetersenii",      "Bacteria", "Leptospiraceae",   "data/bact_histone/bhist_lborgpetersenii.fasta","data/bact_histone/bhist_lborgpetersenii.ft"),
        ("elusi_emin",       "E. minutum",             "Bacteria", "Elusimicrobia",    "data/bact_histone_ext/elusi_eminutum.fasta",   "data/bact_histone_ext/elusi_eminutum.ft"),
        ("elusi_epro",       "E. proavitum",           "Bacteria", "Elusimicrobia",    "data/bact_histone_ext/elusi_eproavitum.fasta", "data/bact_histone_ext/elusi_eproavitum.ft"),
        ("pred_micavibrio",  "M. aeruginosavorus",     "Bacteria", "Predator-H-",      "data/bact_histone_step5/pred_micavibrio.fasta","data/bact_histone_step5/pred_micavibrio.ft"),
        ("cyano_nostoc7120", "Nostoc PCC 7120",        "Bacteria", "Cyanobacteria",    "data/bact_histone_step5/cyano_nostoc7120.fasta","data/bact_histone_step5/cyano_nostoc7120.ft"),
        ("cyano_synech6803", "Synechocystis 6803",     "Bacteria", "Cyanobacteria",    "data/bact_histone_step5/cyano_synech6803.fasta","data/bact_histone_step5/cyano_synech6803.ft"),
        ("cyano_synech7942", "Synechococcus 7942",     "Bacteria", "Cyanobacteria",    "data/bact_histone_step5/cyano_synech7942.fasta","data/bact_histone_step5/cyano_synech7942.ft"),
        ("plancto_plimno",   "P. limnophila",          "Bacteria", "Planctomycetota",  "data/bact_histone_step5/plancto_plimno.fasta", "data/bact_histone_step5/plancto_plimno.ft"),
        ("plancto_rbaltica", "R. baltica SH 1",        "Bacteria", "Planctomycetota",  "data/bact_histone_step5/plancto_rbaltica.fasta","data/bact_histone_step5/plancto_rbaltica.ft"),
        ("spiro_sthermo",    "S. thermophila",         "Bacteria", "Spirochaete-H-",   "data/bact_histone_step5/spiro_sthermo.fasta",  "data/bact_histone_step5/spiro_sthermo.ft"),
        ("ctrl_mxanthus",    "M. xanthus",             "Bacteria", "Myxo/Delta-H-",    "data/bact_histone_ctrl/ctrl_mxanthus.fasta",   "data/bact_histone_ctrl/ctrl_mxanthus.ft"),
        ("ctrl_gsulf",       "G. sulfurreducens",      "Bacteria", "Myxo/Delta-H-",    "data/bact_histone_ctrl/ctrl_gsulfurreducens.fasta","data/bact_histone_ctrl/ctrl_gsulfurreducens.ft"),
        ("ctrl_dvulg",       "D. vulgaris",            "Bacteria", "Myxo/Delta-H-",    "data/bact_histone_ctrl/ctrl_dvulgaris.fasta",  "data/bact_histone_ctrl/ctrl_dvulgaris.ft"),
        ("ctrl_scell",       "S. cellulosum",          "Bacteria", "Myxo/Delta-H-",    "data/bact_histone_ctrl/ctrl_scellulosum.fasta","data/bact_histone_ctrl/ctrl_scellulosum.ft"),
        ("ctrl_anmyx",       "A. dehalogenans",        "Bacteria", "Myxo/Delta-H-",    "data/bact_histone_ext/ctrl_anmyxobacter.fasta","data/bact_histone_ext/ctrl_anmyxobacter.ft"),
        ("ctrl_pelo",        "P. carbinolicus",        "Bacteria", "Myxo/Delta-H-",    "data/bact_histone_ext/ctrl_pelobacter.fasta",  "data/bact_histone_ext/ctrl_pelobacter.ft"),
        ("ctrl_synth",       "S. aciditrophicus",      "Bacteria", "Myxo/Delta-H-",    "data/bact_histone_ext/ctrl_syntrophus.fasta",  "data/bact_histone_ext/ctrl_syntrophus.ft"),
        ("ctrl_bburg",       "B. burgdorferi",         "Bacteria", "Spirochaete-H-",   "data/bact_histone_ctrl/ctrl_bburgdorferi.fasta","data/bact_histone_ctrl/ctrl_bburgdorferi.ft"),
        ("ctrl_tpall",       "T. pallidum",            "Bacteria", "Spirochaete-H-",   "data/bact_histone_ctrl/ctrl_tpallidum.fasta",  "data/bact_histone_ctrl/ctrl_tpallidum.ft"),
        ("ctrl_tdent",       "T. denticola",           "Bacteria", "Spirochaete-H-",   "data/bact_histone_ctrl/ctrl_tdenticola.fasta", "data/bact_histone_ctrl/ctrl_tdenticola.ft"),
        ("ctrl_bhyo",        "B. hyodysenteriae",      "Bacteria", "Spirochaete-H-",   "data/bact_histone_ctrl/ctrl_bhyodysenteriae.fasta","data/bact_histone_ctrl/ctrl_bhyodysenteriae.ft"),
        ("ctrl_aaeol",       "A. aeolicus",            "Bacteria", "Hyper-H-",         "data/bact_histone/bhist_aaeolicus.fasta",      "data/bact_histone/bhist_aaeolicus.ft"),
    ]
    for gid, lbl, dom, cld, fa, ft in bact_files:
        targets.append((gid, lbl, dom, cld, resolve_manifest_path(fa), resolve_manifest_path(ft)))

    sums, all_hits = [], []
    for t in targets:
        s, h = scan_proteome_hmmer(*t, hmms, alphabet)
        if s is not None:
            sums.append(s)
            all_hits.extend(h)

    sdf = pd.DataFrame(sums)
    hdf = pd.DataFrame(all_hits)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    sdf.to_csv(os.path.join(RESULTS_DIR, "pfam_hmmer_summary.csv"), index=False)
    hdf.to_csv(os.path.join(RESULTS_DIR, "pfam_hmmer_hits_tableS2.csv"), index=False)
    print(f"[SAVED] pfam_hmmer_summary.csv ({len(sdf)} genomes) & pfam_hmmer_hits_tableS2.csv ({len(hdf)} total Pfam histone hits)")

    # Cross-check Archaea against master_metrics.csv & old heuristic!
    mm = pd.read_csv(os.path.join(RESULTS_DIR, "master_metrics.csv"))
    old = pd.read_csv(os.path.join(RESULTS_DIR, "mechanistic_histone_cai.csv"))
    arch = sdf[sdf["domain"] == "Archaea"].merge(mm[["id", "ws_10", "dWS10", "pos3_ws10"]], on="id").merge(
        old[["id", "n_histfold", "his_cai_pct"]], on="id"
    )
    print("\n=== OFFICIAL PFAM HMMER3 (PF00125 + PF00808 + PF09123) vs OLD HEURISTIC (n=59 Archaea) ===")
    r_cnt, _ = pearsonr(arch["n_hist_pfam"], arch["n_histfold"])
    rho_ws, p_ws = spearmanr(arch[arch["n_hist_pfam"] >= 1]["n_hist_pfam"], arch[arch["n_hist_pfam"] >= 1]["ws_10"])
    rho_dw, p_dw = spearmanr(arch[arch["n_hist_pfam"] >= 1]["n_hist_pfam"], arch[arch["n_hist_pfam"] >= 1]["dWS10"])
    print(f"  Agreement Pfam n_hist vs old heuristic: Pearson r = {r_cnt:.4f}")
    print(f"  Within Pfam-histone+ Archaea (n={(arch['n_hist_pfam']>=1).sum()}): "
          f"rho(n_hist_pfam, WS10)={rho_ws:+.4f} (p={p_ws:.2e}) | rho(dWS10)={rho_dw:+.4f} (p={p_dw:.2e})")
    for grp_lbl, cond in [
        ("n=0", arch["n_hist_pfam"] == 0),
        ("n=1", arch["n_hist_pfam"] == 1),
        ("n=2", arch["n_hist_pfam"] == 2),
        ("n=3", arch["n_hist_pfam"] == 3),
        ("n>=4", arch["n_hist_pfam"] >= 4),
    ]:
        g = arch[cond]
        print(f"  Pfam {grp_lbl:<4} (N={len(g):2d}): med WS10={g['ws_10'].median():+6.2f}% | med dWS10={g['dWS10'].median():+6.2f}% | med CAI={g['his_cai_pct_pfam'].median():5.1f}%")

    # Show any differences between Pfam and old heuristic
    diffs = arch[arch["n_hist_pfam"] != arch["n_histfold"]]
    print(f"\n  Genomes where Pfam n_hist != old heuristic ({len(diffs)}):")
    for _, r in diffs.iterrows():
        print(f"    {r['id']:<16} {r['label']:<22} ({r['clade']:<11}): Pfam={r['n_hist_pfam']} (dom={r['n_hist_domains_pfam']}) vs old={r['n_histfold']} | WS10={r['ws_10']:+.1f}%")

    # Show Bacterial Pfam hits!
    print("\n=== OFFICIAL PFAM HMMER3 HITS IN 31 BACTERIA ===")
    bact = sdf[sdf["domain"] == "Bacteria"]
    for _, r in bact[bact["n_hist_pfam"] > 0].iterrows():
        print(f"  {r['label']:<24} ({r['clade']:<16}): n={r['n_hist_pfam']} (dom={r['n_hist_domains_pfam']}) "
              f"[PF00125={r['n_PF00125']}, PF00808={r['n_PF00808']}, PF09123={r['n_PF09123']}] top CAI={r['his_cai_pct_pfam']:.1f}%")
    print(f"  Zero-hit sister/control bacteria: {len(bact[bact['n_hist_pfam']==0])}/{len(bact)}")


if __name__ == "__main__":
    main()
