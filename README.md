# A Histone Paralog Dosage Transition, Pre-Eukaryotic Intragenomic Chromatin Architecture, and Bidirectional 10-bp DNA Mechanics Across 127 Genomes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25001128.svg)](https://doi.org/10.5281/zenodo.25001128)

Reproducible analysis code, supplementary tables, and figure-generation scripts accompanying the manuscript by **Mohamed Amine Bergach** (2026).

## Overview

Single-channel DNA power spectra and dinucleotide autocorrelations conflate protein amphipathic $\alpha$-helices ($\sim 10.8$ bp) with DNA mechanical bending ($\sim 10.0\text{--}10.4$ bp for histones; $\sim 11.1\text{--}11.3$ bp for bacterial negative supercoiling). Projecting the four-channel nucleotide cross-spectral matrix into its exact full-rank chemical basis $\{\mathrm{WS}, \mathrm{RY}, \mathrm{KM}\}$—whitened against a GC-stratified analytical Markov-1 null with spectral repeat-window trimming—cleanly decouples protein structure ($\mathrm{RY}$) from DNA-level chromatin mechanics ($\mathrm{WS}$).

### Headline Findings Across 127 Genomes & 5 Public Experimental Datasets

1. **Archaeal Histone Paralog Dosage Transition ($n_{\mathrm{hist}} \ge 2$):** Verified via official EMBL-EBI Pfam HMMER3 (`PF00125`, `PF00808`, `PF09123`; `--cut_ga`, 142 hits across 106 proteomes; Archaea counts $n=0$: 18, $n=1$: 16, $n=2$: 8, $n=3$: 9, $n\ge 4$: 8) and pruned official GTDB Release 226 `ar53` ML PGLS ($n = 56$ unique species: $\mathrm{WS}_{10}$ $p = 4.26 \times 10^{-8}$, synonymous $\Delta\mathrm{WS}_{10}$ $p = 2.26 \times 10^{-8}$, wobble Pos3 $p = 7.19 \times 10^{-7}$), refuting hyperthermophily. Crucially, the dosage transition survives **Leave-One-Clade-Out (LOCO) GTDB r226 PGLS** across all 7 clade exclusions (Pagel $p \le 3.85 \times 10^{-3}$, OU $p \le 1.57 \times 10^{-3}$, including Drop Asgard $n=49$ $\Delta\mathrm{WS}_{10}$ $p = 1.99 \times 10^{-3}$ and Drop All Euryarchaeota $n=27$ $p = 1.52 \times 10^{-7}$), holds strictly within Euryarchaeota ($n=31$: $\rho=+0.724$; Eury-H+ $n=24$: $\Delta\mathrm{WS}_{10}$ $\rho=+0.644$), is driven by paralog dosage rather than eukaryotic-like histone tails or fused doublets (all 6 tail/domain GTDB PGLS tests null beyond dosage: $p = 0.330\text{--}0.994$), and is distributed genome-wide across all 18 degenerate amino-acid families (18/18 concordant in 7/8 genomes, $N_{\mathrm{eff}} = 9.2\text{--}12.7/18$, max single-AA share $15.6\text{--}29.6\%$).
2. **Pre-Eukaryotic Intragenomic Architecture in Asgard Archaea:** Wrapping Archaea ($n_{\mathrm{hist}}\ge 2$) encode promoter-to-body $\mathrm{WS}_{10}$ jumps (median $+0.130$), purge 10-bp wrapping from highly transcribed ribosomal genes, and in Hodarchaeales encode an ATG-locked coherent 9.99 bp & 9.31 bp twin peak ($10.70\times$ / $10.72\times$) that collapses $\sim 3\times$ upon dicodon-preserving synonymous shuffling ($2.65\times$ / $3.61\times$).
3. **In Vivo Proteomics Validation (Hocher et al. 2022):** Across all 15 matched Archaea, $\mathrm{WS}_{10}$ tracks mass-spec histone abundance ($r = +0.812, p = 2.33 \times 10^{-4}, \rho = +0.76$; GTDB `ar53` PGLS $p = 0.017$; Alba negative control $r = +0.118, p = 0.67$).
4. **Bidirectional Chromatin Mechanics & Joint Quadrant-IV Specificity in Bacterial Sheathing Histones:** All 7/7 Bdellovibrionota (across 4 genera encoding HBb/DUF1931) invert the synonymous 10-bp code (median $\mathrm{WS}_{10} = -14.1\%$, dicodon-immune $\Delta\mathrm{WS}_{10,\mathrm{dicod}} = -5.3\%$ to $-15.6\%$; vs. Myxo/Delta sisters AUC $= 1.00$; all-38-bacteria GC-controlled OLS $\beta = -12.56\%, p = 1.45 \times 10^{-4}$) and invert the ATG promoter-to-body jump ($-0.140$ vs. $+0.130$). Across all 32 annotated bacteria, a prespecified unweighted Quadrant-IV score (`joint_z3`: $-\mathrm{WS}_{10}, -\mathrm{Jump}, +t_{\mathrm{CAI}}$) achieves AUC $= 0.983$ (strict LOO $0.971$; scale-free `joint_rank3` AUC $= 0.997$), and the prespecified gate ($\mathrm{WS}_{10} < -5\%$ and $\mathrm{Jump} < -0.05$) separates **7/7 Bdellovibrionota vs. 0/25 other bacteria** (Fisher $p = 2.97 \times 10^{-7}$), excluding all 4 overlapping global-$\mathrm{WS}_{10}$ bacteria and the independent obligate predator *Micavibrio aeruginosavorus* ($\mathrm{WS}_{10} = +1.5\%$, CAI $t = +0.02$).
5. **Convergent Anti-Curvature Poles:** Eukaryotic *Plasmodium falciparum* independently converges on Quadrant-IV mechanics (spliced coding $\mathrm{WS}_{10} = -24.4\%$, non-poly-Asn $-19.5\%$, dicodon $\Delta\mathrm{WS}_{10} = -14.4\%$, ATG jump $-0.164$, CAI $t = +3.54, p = 4.11 \times 10^{-4}$), and Planctomycetota *Rhodopirellula baltica* carves a dicodon-immune notch ($-18.1\%$, $\Delta\mathrm{WS}_{10,\mathrm{dicod}} = -14.0\%$).

### Transparent Audit & Caveats (Reported Explicitly in `Table_S4` & `hardening_step2.json`)

Every adversarial control and negative/null sensitivity check is computed dynamically and shipped transparently:
- **Hocher et al. (2022) histone-positive subset ($n=10$):** While log-linear Pearson remains significant ($r = +0.806, p = 0.0048$), rank Spearman is non-significant ($\rho = +0.49, p = 0.150$) and excluding low-abundance *N. maritimus* ($n=9$) attenuates Pearson to $r = +0.623$ ($p = 0.073$).
- **All-bacteria $\mathrm{WS}_{10}$ specificity ($n=38$ bacteria):** Against all 31 non-Bdellovibrionota bacteria (not just 7 sisters), $\mathrm{WS}_{10}$ alone achieves AUC $= 0.926$ ($p = 5.77 \times 10^{-5}$), with 4 non-Bdellovibrionota bacteria overlapping in $\mathrm{WS}_{10}$ (*R. baltica*, *E. proavitum*, *T. denticola*, *B. hyodysenteriae*); however, all 4 lack the Bdellovibrionota ATG promoter-to-body plunge (ATG jump AUC $= 0.960$). Within Bdellovibrionota ($n=7$), $\mathrm{WS}_{10}$ correlates strongly with GC content ($r = +0.945, p = 0.0013$).
- **Marinov et al. (2025) `bac-ATAC` & `KAS-seq` (`GSE245010`, 20-kb block-clustered SEs):**
  - ATG metagene overlay ($N=3{,}083$ synteny-locked genes): strong concordance (`bac-ATAC` $r = +0.637, p = 2.89 \times 10^{-5}$; `KAS-seq` $r = +0.802, p = 3.99 \times 10^{-9}$).
  - Per-gene bodies ($N=3{,}446$ non-overlapping genes, 201 blocks): `bac-ATAC` is `WS10`-specific ($t = +2.55, p = 0.0114$ vs. `RY10` control $t = +0.68, p = 0.499$) but explains small partial variance ($R^2 = 0.23\%$); per-gene `KAS-seq` is null ($t = +0.94, p = 0.346$).
  - Deep-coding 256-bp windows ($\ge 150$ bp from gene ends, 128 blocks): COLA 50%-overlap windows show `WS10`-specific positive openness (`bac-ATAC` $t = +2.60, p = 0.0103$ vs. `RY10` $-1.47$; `KAS-seq` $t = +3.02, p = 0.0031$ vs. `RY10` $+1.56$), but single non-overlapping grids are phase-sensitive (`phase0` n.s.: ATAC $+1.16$, KAS $+1.42$; `phase128` sig.: ATAC $+2.70$, KAS $+3.43$).
  - *B. bacteriovorus* HD100 WT RNA-seq (Hocher et al. 2023, `GSE220534`, $N=3{,}182$ genes): weak non-significant positive trend ($t = +1.44, p = 0.152$).
- **Kaplan et al. (2009) Yeast MNase-seq (`GSE13622`):** On deep-coding 256-bp bulk occupancy windows, *in vitro* `RY10` ($t = -2.72, p = 0.0067$) is stronger than `WS10` ($t = -2.15, p = 0.0323$), and both *in vivo* YPD ($t = +0.17, p = 0.865$) and 512-bp *in vitro* ($t = -0.71, p = 0.481$) are null. Aligning top coding dyad peaks ($N=15{,}523$ *in vitro*, $N=16{,}271$ *in vivo* YPD) cleanly recovers the macro-scale GC dome ($+6.57\%$ / $+8.48\%$) but still yields an honest null for $\mathrm{WS}$-specific 10.2-bp rotational phasing because $42.5\%$ / $25.8\%$ of adjacent base pairs have zero occupancy gradient in 147-bp extended tracks; single-bp chemical-cleavage dyad maps are required for yeast.

---

## Reproducibility: Two Modes

### Setup

```bash
git clone https://github.com/aminems/bidirectional-chromatin-mechanics.git
cd bidirectional-chromatin-mechanics
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Mode A: Instant Verification & Regeneration from Shipped Results (Zero Downloads)

Runs completely offline in seconds using only the shipped `results/` directory (no `data/` folder or network access needed):

```bash
python src/reproduce_from_results.py
```

This single entrypoint:
1. Audits all headline statistics, Pfam counts, GTDB r226 PGLS + LOCO PGLS regressions, histone tail/doublet null checks, 18-AA synonymous codon dissection, all-38-bacteria Quadrant-IV specificity, Hocher proteomics subsets, Marinov `bac-ATAC`/`KAS-seq` controls, Kaplan yeast MNase controls, and convergent controls directly from `results/*.csv` and `results/*.json`.
2. Regenerates all 9 publication figures (`make_figures.py`, `make_breakthrough_figures.py`, `make_fig8_marinov.py`, and `push_further_archaea.py --plot-only`) directly into `paper/figures/` (using `results/breakthrough_fig_cache.json` and `results/push_further_archaea.json` when raw FASTA files are absent).
3. Rebuilds `supplement/Table_S1..S4` CSVs via `build_supplement.py` (and compiles `supplement/supplement.pdf` automatically if `pdflatex` is on `PATH`, skipping PDF compilation gracefully if TeX is absent).

### Mode B: Full Raw-Data Download + End-to-End Recomputation from Scratch

To download **all** external raw datasets (all 127 NCBI genomes & feature tables, EMBL-EBI Pfam HMMs, GTDB Release 226 `ar53` tree/taxonomy, Hocher 2022 `NAPsQuant`, Marinov 2025 `GSE245010` BigWigs, Hocher 2023 `GSE220534`, Sanders 2021 `GSE151920`, and Kaplan 2009 `GSE13622` + *S. cerevisiae* R64) into `data/`:

```bash
# Preview every exact URL and destination path (no network access, zero files written)
python src/download_all_data.py --dry-run

# Download a specific subset (choices: genomes,pfam,gtdb,hocher2022,marinov2025,hocher2023,sanders2021,kaplan2009)
python src/download_all_data.py --subset pfam,gtdb,hocher2022

# Or download all 256 raw files for full end-to-end recomputation
python src/download_all_data.py --subset all
```

Then run the full recomputation pipeline from raw `data/`:

```bash
# 1. Cross-spectral + synonymous shuffle analysis (97-genome main panel)
python src/run_full_analysis.py

# 2. Official Pfam HMMER3 (--cut_ga) histone-fold scan (106 annotated proteomes)
python src/run_pfam_hmmer.py

# 3. Official GTDB r226 ar53 ML phylogeny + aligned K2P 16S PGLS
python src/run_gtdb_pgls.py
python src/upgrade_pgls_k2p.py

# 4. Dicodon-preserving kill-test, 20-kb block-clustered validations, & deep mechanistic suite
python src/dicodon_kill_test.py
python src/hardening_pass.py
python src/push_further_archaea.py
python src/investigate_step4.py
python src/analyze_step5_expansion.py

# 5. Regenerate all figures & Supplementary Information
python src/reproduce_from_results.py
```

---

## Repository Contents

- `paper/main.pdf` / `paper/main.tex` — Complete v2 manuscript (28 pages)
- `paper/figures/` — Publication PDF/PNG Figures 1–9
- `supplement/supplement.pdf` — Formatted Supplementary Information PDF
- `supplement/Table_S1_all_127_genomes.csv` — Master 127-genome manifest, accessions, & metrics (0 missing accessions)
- `supplement/Table_S2_pfam_hmmer_histone_inventory.csv` — Complete 142-hit official Pfam HMMER3 (`--cut_ga`) inventory
- `supplement/Table_S3_pgls_sensitivity_matrix.csv` — 67-model PGLS sensitivity matrix (GTDB r226 `ar53` vs. aligned K2P 16S)
- `supplement/Table_S4_experimental_and_adversarial_controls.csv` — Block-clustered experimental validations & transparent adversarial controls
- `results/` — Verified intermediate CSV/JSON/TXT outputs powering Mode A zero-download reproduction
- `metadata/` — Study genome manifest and official Pfam HMM profiles (`PF00125`, `PF00808`, `PF09123`, `PF01918`)
- `src/` — Self-contained, path-agnostic Python pipeline including `reproduce_from_results.py` (Mode A) and `download_all_data.py` (Mode B)

## External Data Sources

- **Genomes & Annotations:** NCBI GenBank/RefSeq (all 127 accessions listed in `supplement/Table_S1_all_127_genomes.csv`)
- **Pfam HMMs:** EMBL-EBI InterPro (`PF00125`, `PF00808`, `PF09123`, `PF01918`)
- **Archaeal Reference Phylogeny:** GTDB Release 226 (`ar53_r226.tree`, `ar53_taxonomy_r226.tsv`)
- **Experimental Datasets:** Hocher et al. (2022) `hocherantoine/NAPsQuant`; Kaplan et al. (2009) `GSE13622` (`GSM351491`/`GSM351492`); Sanders et al. (2021) `GSE151920`; Hocher et al. (2023) `GSE220534`; Marinov et al. (2025) `GSE245010` (`GSM7834623`, `GSM7834624`, `GSM7834625`, `GSM7834633`).

## License

Code released under the MIT License; manuscript and figures under CC BY 4.0.
