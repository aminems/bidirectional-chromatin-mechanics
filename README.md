# Bidirectional Chromatin Mechanics, a Histone Paralog Dosage Transition, and Pre-Eukaryotic Intragenomic Architecture Across 127 Genomes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25001128.svg)](https://doi.org/10.5281/zenodo.25001128)

Reproducible analysis code, supplementary tables, and figure-generation scripts accompanying the manuscript by **Mohamed Amine Bergach** (2026).

## Overview

Single-channel DNA power spectra and dinucleotide autocorrelations conflate protein amphipathic $\alpha$-helices ($\sim 10.8$ bp) with DNA mechanical bending ($\sim 10.0\text{--}10.4$ bp for histones; $\sim 11.1\text{--}11.3$ bp for bacterial negative supercoiling). Projecting the four-channel nucleotide cross-spectral matrix into its exact full-rank chemical basis $\{\mathrm{WS}, \mathrm{RY}, \mathrm{KM}\}$—whitened against a GC-stratified analytical Markov-1 null with spectral repeat-window trimming—cleanly decouples protein structure ($\mathrm{RY}$) from DNA-level chromatin mechanics ($\mathrm{WS}$).

Key findings across **127 complete/chromosome-scale genomes** (59 Archaea, 38 Bacteria, 16 Giant DNA Viruses, 6 Eukarya, 8 Alveolata) and **5 public experimental datasets**:
1. **Archaeal Histone Paralog Dosage Transition ($n_{\mathrm{hist}} \ge 2$):** Verified via official Pfam HMMER3 (`PF00125`, `PF00808`, `PF09123`; `--cut_ga`) and pruned official GTDB Release 226 `ar53` ML PGLS ($n = 56$ unique species: $\mathrm{WS}_{10}$ $p = 4.26 \times 10^{-8}$, synonymous $\Delta\mathrm{WS}_{10}$ $p = 2.26 \times 10^{-8}$), refuting hyperthermophily.
2. **In Vivo Proteomics Validation:** Tracks Hocher et al. (2022) mass-spec histone abundance ($r = +0.812, p = 2.33 \times 10^{-4}$; strictly histone-positive $n=10$: $r = +0.806, p = 4.82 \times 10^{-3}$; GTDB `ar53` PGLS $p = 0.017$; Alba negative control $r = +0.118$).
3. **Bidirectional Chromatin Mechanics Law:** Straight-DNA bacterial sheathing histones (7/7 Bdellovibrionota across 4 genera) invert the synonymous 10 bp code (dicodon-immune anti-curvature notch, median $\mathrm{WS}_{10} = -14.1\%$, $\Delta\mathrm{WS}_{10,\mathrm{dicod}} = -5.3\%$ to $-15.6\%$), ATG promoter-to-body polarity ($-0.140$ vs. $+0.130$), and expression gradient ($t = +1.71$ vs. $-2.03$), while absent in the independent Alphaproteobacterial obligate predator *Micavibrio aeruginosavorus* ($\mathrm{WS}_{10} = +1.5\%$).
4. **Wet-Lab Deep-Coding Sign Inversion (20-kb Block-Clustered SEs):** On Marinov et al. (2025) `bac-ATAC` and `KAS-seq` (`GSE245010`), higher $\mathrm{WS}_{10}$ inside deep coding interiors ($\ge 150$ bp from gene ends) predicts *more open* chromatin (`bac-ATAC` $t = +2.60, p = 0.010$; 3,446 genes $t = +2.55, p = 0.011$; `KAS-seq` $t = +3.02, p = 0.003$)—the exact opposite sign of matched deep-coding yeast *in vitro* MNase-seq (Kaplan 2009; 20,215 non-overlapping 256-bp windows, 596 20-kb blocks: $t = -2.15, p = 0.032$).
5. **Convergent Anti-Curvature Poles:** Eukaryotic *Plasmodium falciparum* independently reproduces the full Quadrant-IV architecture (coding $\mathrm{WS}_{10} = -24.4\%$, non-poly-Asn $-19.5\%$, dicodon $\Delta\mathrm{WS}_{10} = -14.4\%$, ATG plunge $-0.164$, CAI $t = +3.54, p = 4.1 \times 10^{-4}$), and Planctomycetota *Rhodopirellula baltica* carves a dicodon-immune global notch ($-18.1\%$, $\Delta\mathrm{WS}_{10,\mathrm{dicod}} = -14.0\%$) alongside a 100.0th-CAI-percentile `KKATKKAA` H1-like protein.

## Repository Contents

- `paper/main.pdf` / `paper/main.tex` — Complete manuscript
- `paper/figures/` — Publication PDF/PNG Figures 1–8
- `supplement/supplement.pdf` — Formatted Supplementary Information PDF
- `supplement/Table_S1_all_127_genomes.csv` — Master 127-genome manifest & metrics
- `supplement/Table_S2_pfam_hmmer_histone_inventory.csv` — Complete 142-hit official Pfam HMMER3 (`--cut_ga`) inventory
- `supplement/Table_S3_pgls_sensitivity_matrix.csv` — 67-model PGLS sensitivity matrix (GTDB r226 `ar53` vs. aligned K2P 16S)
- `supplement/Table_S4_experimental_and_adversarial_controls.csv` — Block-clustered experimental validations & adversarial controls
- `results/` — Processed intermediate CSV/JSON/TXT outputs
- `metadata/` — Study genome manifest and official Pfam HMM profiles (`PF00125`, `PF00808`, `PF09123`, `PF01918`)
- `src/` — Self-contained Python pipeline (`spectral_core.py`, `run_full_analysis.py`, `run_pfam_hmmer.py`, `run_gtdb_pgls.py`, `upgrade_pgls_k2p.py`, `dicodon_kill_test.py`, `validate_marinov_bac_atac.py`, `hardening_pass.py`, `investigate_step4.py`, `analyze_step5_expansion.py`, `make_figures.py`, `make_breakthrough_figures.py`, `make_fig8_marinov.py`, `build_supplement.py`)

## Quick Reproduction

```bash
git clone https://github.com/aminems/bidirectional-chromatin-mechanics.git
cd bidirectional-chromatin-mechanics
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Cross-spectral + synonymous shuffle analysis (97-genome main panel)
python src/run_full_analysis.py

# 2. Official Pfam HMMER3 (--cut_ga) histone-fold scan (106 annotated proteomes)
python src/run_pfam_hmmer.py

# 3. Official GTDB r226 ar53 ML phylogeny + aligned K2P 16S PGLS
python src/run_gtdb_pgls.py
python src/upgrade_pgls_k2p.py

# 4. Dicodon-preserving kill-test & 20-kb block-clustered experimental validations
python src/dicodon_kill_test.py
python src/hardening_pass.py
python src/investigate_step4.py
python src/analyze_step5_expansion.py

# 5. Regenerate figures & Supplementary Information PDF
python src/make_figures.py
python src/make_breakthrough_figures.py
python src/make_fig8_marinov.py
python src/build_supplement.py
```

## External Data Sources

- **Genomes & Annotations:** NCBI GenBank/RefSeq (all 127 accessions listed in `supplement/Table_S1_all_127_genomes.csv`)
- **Pfam HMMs:** EMBL-EBI InterPro (`PF00125`, `PF00808`, `PF09123`, `PF01918`)
- **Archaeal Reference Phylogeny:** GTDB Release 226 (`ar53_r226.tree`, `ar53_taxonomy_r226.tsv`)
- **Experimental Datasets:** Hocher et al. (2022) `hocherantoine/NAPsQuant`; Kaplan et al. (2009) `GSM351491`/`GSM351492`; Sanders et al. (2021) `GSE151920`; Hocher et al. (2023) `GSE220534`; Marinov et al. (2025) `GSE245010`.

## License

Code released under the MIT License; manuscript and figures under CC BY 4.0.
