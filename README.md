# TOPOSHEAR

**Cross-Partition Counterfactual Topological Shear: Pre-Registered Stage-0 Falsification and Three-Tier Geometric Deconstruction of Encoder-Based AI Text Detection**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Pre-Registration](https://img.shields.io/badge/Preregistration-v3%20Frozen-informational.svg)](PREREGISTRATION.md)
[![Stage-0 Verdict](https://img.shields.io/badge/Stage--0%20Verdict-NO__GO%20Honest%20Negative-orange.svg)](results/stage0_kill_gate_report.json)

**TOPOSHEAR** determines whether matched-budget counterfactual interventions on disjoint content and function token sets produce a matched-null-normalized and scale-invariant topological shear within frozen bidirectional encoders (`ModernBERT-large` and `RoBERTa-large`). The pre-registered Stage-0 kill-gate ended large-scale analysis of `N = 897` non-overlapping pilot material (comprising `698` RAID from `437` component-linked clusters, plus `199` strictly held-out ESL essays from `ELLIPSE` and `W&I+LOCNESS`) following a **`NO_GO_HONEST_NEGATIVE_PIVOT`**. Around 140–170 nominal compute units (CU) was thus saved without post-hoc feature mining, after just `9.41 CU` (`2.83 GPU-hours`) nominal GPU usage.

Not a cul-de-sac, the pre-registered Stage-5 **Centroid-vs-Topology Deconstruction** dissects AI text detection encoding analyses into three strata:

1. **Counterfactual 0D/1D Topological Shear (Null):** Matched-null-normalized `TOPOSHEAR-LR` (`ModernBERT-large` AUROC = `0.5022`, 95% CI `0.455–0.547`; `RoBERTa-large` AUROC = `0.5803`, 95% CI `0.538–0.621`) and `Metric-Shear-Only` (`0.4939` / `0.5703`) do not demonstrate evidence post-Tier-A text and surprisal covariate residualization (`0.5032` / `0.5144`, `p_perm >= 0.645`). Likewise, replacing `[MASK]` deletion with fluent Gibbs `MLM-Infill` does not alter the null (`0.5341` / `0.4599`).
2. **Static Unnormalized Persistent Homology (Confound-Collapse):** `Study1-Static-PH` achieves a high raw AUROC value of `0.8051` (`0.1731` `sAUC@1%`). Yet `61.4%` (`R^2 = 0.6137`) of its out-of-fold variation can be accounted for by Tier-A variables (`word_count`, `subword_count`, `pos_ratio`, `fertility`, `masked_surprisal`, `doc_ppl`, and `quartile_imbalance`). After residualizing these variables, `Study1-Static-PH` residualized AUROC falls to `0.5176` (`p_perm = 0.0509`). Its raw ESL false-positive rate also escalates to `6.04%` (`9/149`).
3. **First-Order POS-Centroid Rigidity (`Study-4 CPI-E`, Genuine Surviving Signal):** `Study4-POS-Centroid-CPI-E-RoBERTa-large` exhibits high raw AUROC (`0.8270`) and sensitivity (`24.75%` `TPR@1%FPR`, `0.1644` `sAUC@1%`) and is the **sole geometric analysis to retain significance after Tier-A confound variables have been residualized** (residualized AUROC = `0.5724`, `p_wald = 2.55e-5`, `p_perm = 0.0020`, `p_iut = 0.0020`). It continues to show a low ESL false-positive rate (`1.34%`, `2/149`), no paired native-edit drift (`0.00`), and solid Iso-PPL discrimination (`0.704` for `N_iso = 65` pairs). However, on `ModernBERT-large` this measure drops to a lower raw AUROC (`0.6354`) and residualized AUROC (`0.5353`, `p_perm = 0.560`), pointing to strong encoder-architecture dependency.

**Key Project Documents:** Full manuscript in [`paper/toposhear.md`](paper/toposhear.md) · Frozen protocol in [`PREREGISTRATION.md`](PREREGISTRATION.md) · Machine-readable citation in [`CITATION.cff`](CITATION.cff).

## AI Involvement & Transparency Disclosure

Author: **Vj Formaran Mabansag** ([ORCID: `0009-0003-3716-3129`](https://orcid.org/0009-0003-3716-3129)), Department of Computer Science and Technology, Visayas State University.

This work, along with its frozen pre-registration ([`PREREGISTRATION.md`](PREREGISTRATION.md)), analytic pipeline, figure creation, and manuscript ([`paper/toposhear.md`](paper/toposhear.md)), has extensively benefited from AI-assisted programming, mathematical validation, statistical quality assurance, and linguistic editing, all overseen, validated, and solely scientifically accountable by the human author. All quantitative, SHA-256 manifest, tabular, graphical, and citation entries in [`CITATION.cff`](CITATION.cff) are verified against source files by a fail-closed validation process in [`scripts/verify_paper_numbers.py`](scripts/verify_paper_numbers.py).

## Protocol Overview

[`PREREGISTRATION.md`](PREREGISTRATION.md) implemented four design locks before any GPU burst ran:

- **Disjoint POS Partition & Observer Clouds:** Pilot data is normalized using Unicode NFC. Pre-registered courtesy preambles are then excised and documents are clipped at word boundaries (`<= 480` subwords for `RoBERTa-large`, `<= 508` for `DeBERTa-v3-large`). Using pinned `spacy==3.8.18` (`en_core_web_sm`), fixed content and function observer clouds (`16` content, `16` function, `32` combined) are generated alongside disjoint, low-fertility intervention pools (`f_rob <= 4`, `f_mod <= 4`, `|I_C|, |I_F| >= 12`). Cloud-locally centered `float64` hidden encoder states at `35%`, `70%`, and `90%` depth are transformed into Kahan geodesic distances.
- **Matched-Budget Dual Operators & Matched Nulls:** Both content (`M_C`) and function (`M_F`) intervention processes use the identical `10 ± 1` canonical subword budget for `[MASK]` deletion and iterative Gibbs `MLM-Infill`. Two matched nulls isolate inter-partition structure from intervention size and lexical surprisal: coupled 50/50 POS-balanced `Null-A` (`R = 6`) with an exact-10 budget compliance rate (`1.000`) and `98.98%` strict zero-overlap along the spine, and `Null-B` with adaptive surprisal division utilizing frozen BASE `Qwen/Qwen2.5-1.5B` surprisals:

```math
\rho_{\phi,\mathrm{Null\text{-}B}}^{(\ell)}(V) = \log\!\left(\frac{\tau_\phi^{(\ell)}(V \mid M_{C,\mathrm{hi}}) + \tau_{0,\phi}}{\tau_\phi^{(\ell)}(V \mid M_{C,\mathrm{lo}}) + \tau_{0,\phi}}\right)
```

- **Orthogonal Coupling Basis (`SCHEMA_45`):** TOPOSHEAR derives, for each encoder depth and observer cloud, Kruskal MST rank deformation (`NTS-M`), quantile-normalized sub-tree barcode displacement (`SRTD-lite`), content, function, and joint observer persistence landscapes ($\Lambda_0$) plus Gate-2-gated joint $\Lambda_1$, alongside Vietoris-Rips stability efficiency ($\eta_0$). These are then mapped onto an orthogonal 2x2 Walsh-Hadamard basis `(w1, w2, w3, w4)`.
- **Pre-Registered Dual Commitment:** Stage 0 analyzed four kill-gates for the `N = 897` non-overlapping pilot (with `698` RAID assessed by 5-fold component-GroupKFold and `199` strictly held-out ESL essays). Passing all kill-gates enabled progression to Stages 1–4 for the entire `6,397`-document spine (`data/spine_manifest.parquet`). Falling short on Gate 3 or Gate 4 immediately locked all Stage-0 SHA-256 artifacts and ran Stage 5 in `honest_negative` mode.

## Stage-0 4-Gate Kill-Gate Scorecard

All gate values come directly from [`results/stage0_kill_gate_report.json`](results/stage0_kill_gate_report.json) and the Stage-5 `B = 2000` component-cluster recomputation in [`results/stage5_summary.json`](results/stage5_summary.json).

| Gate | Criterion | Frozen Pass Threshold | Observed Outcome | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Gate 0 (Integrity & Attrition)** | Leakage, label determinism, shallow AUROC, no-op drift, CEFR A retention, `article_deletion` gap, TDA speed, `MLM-Infill` PPL parity | `0` leaks, `0` violations, shallow AUROC `< 0.99`, no-op `<= 1e-12`, CEFR A `>= 70%`, gap `<= 10 pp`, TDA `<= 10 ms/doc` | `0` component/split leaks, `0` violations, max shallow AUROC `0.9276` (`0.8384` pilot), no-op `0.0`, W&I CEFR A `82.31%` (`1,177/1,430`), RAID clean-vs-`article_deletion` gap `1.22 pp`, single-pair TDA `3.401 ms/doc` (full 3-layer multi-variant `1,173.7 ms/doc` `MB-L` / `1,277.6 ms/doc` `RoB-L`), Qwen2.5-1.5B infill PPL ratio `1.114x` (`M_C`) / `1.182x` (`M_F`) on `n = 103` | **PASS** |
| **Gate 2 (Joint `H_1` Sub-Gate)** | Non-empty `PD_1` rate and Random-POS null contrast | Drop `3` `delta_rho_lam1` features (`SCHEMA_45`) if empty `> 30%` or `p >= 0.01` | `H_1` empty rate `0.14%`, yet `H_1` AUROC `0.4970` (`p = 0.927` vs Random-POS) | **DROP `H_1` -> `SCHEMA_45`** |
| **Gate 3 (Separability & Confounds)** | Pilot OOF AUROC, Random-POS lift, Tier-A residualized survival, `Null-B` attribution ceiling | AUROC `>= 0.72`, `>= +0.12` vs Random-POS, Tier-A res `>= 0.58` (`p < 1e-3`), `Null-B` $R^2 < 0.85$ | Kill-gate `0.4762` / Stage-5 `0.5022` (95% CI `0.455–0.547`) vs Random-POS `0.5203` / `0.5322`; Tier-A res `0.4766` / `0.5032` (`p_perm = 0.698`); `Null-B` $R^2 = -0.0174$ / `-0.0198` | **FAIL** |
| **Gate 4 (Strict Mechanistic Lift, AND)** | Mandatory lift over static PH, POS centroid, and metric shear | `>= +0.03` AUROC vs Study-1 PH **AND** `>= +0.010` `sAUC@1%` vs BOTH `CPI-E` and `Metric-Shear-Only` | Study-1 Static PH `0.8013` / `0.8051` (`delta = -0.3251` / `-0.3029`); `CPI-E RoB-L` `0.8270` (`MB-L` `0.6354`); kill-gate `delta sAUC@1% = -0.0033` vs `CPI-E` and `-0.0017` vs `Metric-Shear-Only` | **FAIL** |
| **Overall Stage-0 Decision** | Joint Go/No-Go across Gates 0–4 | All four gates pass | Halted after `9.41 CU` (`2.83 GPU-hrs`) nominal GPU spend (~140–170 CU saved); frozen into Stage-5 deconstruction | **`NO_GO_HONEST_NEGATIVE_PIVOT`** |

## Mechanistic Deconstruction & Pilot Benchmark

### Stage-5 Pilot OOF Benchmark (`N = 698` RAID, `437` Component Clusters, `B = 2000`)

Metrics match [`results/detector_comparison_table.csv`](results/detector_comparison_table.csv), [`results/mechanistic_decomposition_table.csv`](results/mechanistic_decomposition_table.csv), [`results/esl_fairness_table.csv`](results/esl_fairness_table.csv), and [`results/stage5_summary.json`](results/stage5_summary.json). Native `1%` ESL FPR and Iso-PPL AUROC are computed on `n = 149` pooled raw ESL essays (`99` ELLIPSE and `50` W&I+LOCNESS) and `N_iso = 65` ESL-vs-AI perplexity-matched pairs, respectively.

| Detector | Backbone / Family | AUROC | 95% CI | sAUC@1% | TPR@1% | ESL FPR (`n=149`) | Iso-PPL (`N=65`) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `TOPOSHEAR-LR` | `ModernBERT-large` `[MASK]` (`SCHEMA_45`) | 0.5022 | `0.455–0.547` | 0.0083 | 0.0125 | 0.67% | 0.562 |
| `TOPOSHEAR-LR-RoBERTa-large` | `RoBERTa-large` `[MASK]` (`SCHEMA_45`) | 0.5803 | `0.538–0.621` | 0.0183 | 0.0200 | 0.67% | 0.486 |
| `TOPOSHEAR-LR-MLM-Infill` | `ModernBERT-large` Gibbs Infill | 0.5341 | `0.491–0.579` | 0.0066 | 0.0150 | 0.67% | 0.480 |
| `TOPOSHEAR-LR-RoBERTa-large-Infill` | `RoBERTa-large` Gibbs Infill | 0.4599 | `0.420–0.500` | 0.0174 | 0.0250 | 0.67% | 0.442 |
| `Metric-Shear-Only` | `ModernBERT-large` Metric Ablation | 0.4939 | `0.453–0.537` | 0.0033 | 0.0100 | 0.00% | 0.572 |
| `Metric-Shear-Only-RoBERTa-large` | `RoBERTa-large` Metric Ablation | 0.5703 | `0.529–0.613` | 0.0191 | 0.0325 | 0.67% | 0.479 |
| `Study4-POS-Centroid-CPI-E` | `ModernBERT-large` POS Centroid | 0.6354 | `0.589–0.679` | 0.0291 | 0.0425 | 0.00% | 0.217 |
| **`Study4-POS-Centroid-CPI-E-RoBERTa-large`** | **`RoBERTa-large` POS Centroid (Sole Tier-A Survivor)** | **0.8270** | **`0.796–0.857`** | **0.1644** | **0.2475** | **1.34%** | **0.704** |
| `Study1-Static-PH` | `roberta-base` Static PH (Confound-Collapsing) | 0.8051 | `0.767–0.839` | 0.1731 | 0.2125 | 6.04% | 0.546 |
| `PHD-roberta-base` | `roberta-base` PHD (Genre `\|d\| = 0.721`) | 0.7063 | `0.668–0.745` | 0.1374 | 0.1550 | 0.67% | 0.264 |
| `PHD-ModernBERT-large` | `ModernBERT-large` PHD (Genre `\|d\| = 0.159` finite; `60/897` `NaN` -> `1024.0` fallback) | <!-- claim:detectors.PHD-ModernBERT-large.splits.pilot_raid_oof.auroc -->0.5667<!-- /claim --> | `0.526–0.606` | <!-- claim:detectors.PHD-ModernBERT-large.splits.pilot_raid_oof.sauc_1pct -->0.0758<!-- /claim --> | <!-- claim:detectors.PHD-ModernBERT-large.splits.pilot_raid_oof.tpr_1pct -->0.0875<!-- /claim --> | 0.00% | 0.541 |
| `Random-POS-Null` | `ModernBERT-large` Random Bipartition | 0.5322 | `0.489–0.575` | 0.0033 | 0.0075 | 0.00% | 0.623 |
| `DivEye` | Causal LM Surprisal-Diversity L2 Logistic Regression | 0.9155 | `0.893–0.935` | 0.3547 | 0.3975 | 0.67% | 0.547 |
| `Fast-DetectGPT` | Causal LM Conditional Curvature | 0.9133 | `0.887–0.936` | 0.6454 | 0.7100 | 0.67% | 0.809 |
| `Binoculars` | Dual Causal LM Perplexity / X-PPL | 0.8783 | `0.849–0.904` | 0.6005 | 0.6475 | 0.00% | 0.658 |
| `LAPD` | Layer-Aligned Perplexity Deviation | 0.8502 | `0.817–0.879` | 0.1556 | 0.1850 | 1.34% | 0.839 |
| `CPD-k1` | Contrastive Prompting Deviation (`k=1`) | 0.7359 | `0.697–0.771` | 0.0058 | 0.0125 | 0.00% | 0.881 |
| `RelPPR` | Relative Perplexity Ratio | 0.7235 | `0.686–0.762` | 0.0307 | 0.0500 | 10.07% | 0.513 |

Additional diagnostic rows in [`results/detector_comparison_table.csv`](results/detector_comparison_table.csv): `TOPOSHEAR-LR-Core36` (`0.4854` AUROC, `0.0075` `sAUC@1%`) and `TOPOSHEAR-ZS-0` (`0.5173` AUROC, `0.0100` `sAUC@1%`). On `PHD-ModernBERT-large`, `60/897` (`6.69%`; `47/698` RAID, `13/199` ESL) documents hit degenerate log-log slope (`1 - slope <= 1e-6`) and use the `ambient_dim = 1024.0` fallback (`FPR@1% = 1.01%`); finite-only RAID metrics (`n = 651`) yield `AUROC = 0.5801`, `sAUC@1% = 0.0806`, and `TPR@1% = 9.41%`.

![Mechanistic Decomposition: Counterfactual Topology vs Controls](figures/fig1_mechanistic_decomposition.png)

### Tier-A Confound Residualization & Sensitivity Audits

Freedman-Lane resampling (`B = 1000` for mechanistic probes and `B = 2000` for pooled `TOPOSHEAR-LR`) and cluster-robust Wald testing (based on `437` component clusters) identify which geometric patterns stay resilient to label-free Tier-A predictors:

| Geometric Probe | Raw AUROC | Tier-A OOF $R^2$ | Residualized AUROC | `p_wald` | `p_perm` | Interpretation |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Study4-POS-Centroid-CPI-E-RoBERTa-large`** | **0.8270** | **0.4319** | **0.5724** | **`2.55e-5`** | **`0.0020`** | **Survives Tier-A (`p_iut = 0.0020`); genuine centroid rigidity** |
| `Study1-Static-PH` | 0.8051 | 0.6137 | 0.5176 | `0.0040` | `0.0509` | Collapses (`61.4%` Tier-A variance; fails IUT) |
| `Study4-POS-Centroid-CPI-E` (`MB-L`) | 0.6354 | 0.0560 | 0.5353 | `0.4889` | `0.5604` | Null on `ModernBERT-large` |
| `TOPOSHEAR-LR-RoBERTa-large` | 0.5803 | 0.0304 | 0.5144 | `0.7361` | `0.6454` | Collapses to chance |
| `Metric-Shear-Only-RoBERTa-large` | 0.5703 | 0.0263 | 0.5074 | `0.7912` | `0.7223` | Collapses to chance |
| `TOPOSHEAR-LR` (`MB-L`) | 0.5022 | -0.0041 | 0.5020 | `0.7545` | `0.7552` | Null (`0.5032` pooled `B = 2000`, `p_perm = 0.698`) |
| `Metric-Shear-Only` (`MB-L`) | 0.4939 | -0.0229 | 0.5126 | `0.4137` | `0.3706` | Null |

- **Disjoint `Null-A` Sensitivity (`Stage-5`):** By filtering to texts with `|C|, |F| >= 31` (`n = 688`, `390` AI, `298` human), an AUROC of `0.5034` is obtained (`sAUC@1% = 0.0085`). The identical `0.5034` score (`sAUC@1% = 0.0085`) is achieved by filtering to samples with strict zero overlap (`ov_C = ov_F = 0`, `n = 688`), and the kill-gate assessor likewise yields `0.4773` for both filters.
- **Single-Subword Fertility Safeguard (`n = 698`, `100.0%` text coverage):** AUROC = `0.5026` (`sAUC@1% = 0.0116`), verifying that topological shear is not concealed by BPE fertility.
- **Univariate Centroid Signal:** On `RoBERTa-large`, the most salient `CPI-E` property (`cpie_ratio_f_l70_UC`, function-mask shift ratio on content observers at 70% depth) attains an AUROC of `0.7468` (Cohen's `d = -0.870`, AI lower than human). No solitary `TOPOSHEAR` attribute outperforms a maximum AUROC of `0.5678` on `ModernBERT-large`.

### ESL Fairness, Paired Edit Stability, & Figures

![Non-Native ESL Fairness, Native-Edit Stability, and Iso-Perplexity Separation](figures/fig4_esl_fairness_and_isoppl.png)

Across `n = 149` held-out raw ESL essays (`99` ELLIPSE and `50` W&I+LOCNESS) and `50` paired native-edited essays, `Study1-Static-PH` (`6.04%` ESL FPR, `12.0%` W&I raw) and `RelPPR` (`10.07%` ESL FPR) both exhibit serious false positives for non-natives, whereas `Study4-POS-Centroid-CPI-E-RoBERTa-large` incurs a low ESL FPR of `1.34%` (`2/149`, 95% Clopper-Pearson `0.16%–4.76%`), shows no paired edit drift (`0.00`), and reaches an Iso-PPL AUROC of `0.704` (`N_iso = 65` ESL-vs-AI pairs).

All five Okabe-Ito publication graphics (300 DPI PNG and vector SVG) are stored inside `figures/`. Their integrity is confirmed via SHA-256 digests listed in [`manifests/stage5_figures.json`](manifests/stage5_figures.json):

1. **Mechanistic Decomposition:** [`fig1_mechanistic_decomposition.png`](figures/fig1_mechanistic_decomposition.png) ([SVG](figures/fig1_mechanistic_decomposition.svg))
2. **Confound Survival, Matched-Null Attribution & Invariance:** [`fig2_confound_and_nulls.png`](figures/fig2_confound_and_nulls.png) ([SVG](figures/fig2_confound_and_nulls.svg))
3. **Pilot Detector Benchmark & Attack-Regime Breakdown:** [`fig3_ood_and_ease_robustness.png`](figures/fig3_ood_and_ease_robustness.png) ([SVG](figures/fig3_ood_and_ease_robustness.svg))
4. **ESL Fairness, Paired Edit Drift & Iso-PPL Separation:** [`fig4_esl_fairness_and_isoppl.png`](figures/fig4_esl_fairness_and_isoppl.png) ([SVG](figures/fig4_esl_fairness_and_isoppl.svg))
5. **Cross-Partition Coupling Matrix & Depth Profile:** [`fig5_cross_partition_coupling.png`](figures/fig5_cross_partition_coupling.png) ([SVG](figures/fig5_cross_partition_coupling.svg))

## Repository Structure

```text
toposhear/
├── PREREGISTRATION.md               # Frozen v3 protocol, null geometry, and 4-gate kill criteria
├── CITATION.cff                     # Canonical software citation metadata (ORCID-verified)
├── pyproject.toml                   # Package metadata, dependencies, and pytest configuration
├── paper/
│   └── toposhear.md                 # Full scientific manuscript verified against Stage-5 JSON
├── src/toposhear/                   # Pure-Python core library (12 modules, zero raw text)
│   ├── config.py                    # Frozen POS sets, layer tuples, seeds, SCHEMA_45 / SCHEMA_48
│   ├── contracts.py                 # Canonical JSON/file SHA-256 digests and freeze manifests
│   ├── partitions.py                # Clipping, POS partitioning, fertility guard, observer clouds
│   ├── geometry.py                  # Cloud-local centering and Kahan geodesic distances
│   ├── influence.py                 # Subword-budget selection and counterfactual span alignment
│   ├── tda.py                       # Kruskal NTS-M, SRTD-lite, persistence landscapes, VR efficiency
│   ├── nulls.py                     # Coupled 50/50 Null-A and surprisal-split Null-B
│   ├── features.py                  # 2x2 Walsh-Hadamard shear basis and zero-shot sign fitting
│   ├── baselines.py                 # CPD-k1, LAPD, RelPPR, DivEye, PHD, and CPI-E helpers
│   ├── gates.py                     # Stage-0 4-gate kill-gate evaluator and attrition checks
│   ├── stats.py                     # Clustered DeLong, bootstraps, IUT, Holm M=12, Freedman-Lane
│   └── manifest_guard.py            # Privacy, forbidden-column, size-cap, and secret scanner
├── scripts/
│   ├── build_spine.py               # Canonical spine planner & private Zstd cache verifier
│   ├── run_stage5_analysis.py       # Offline Stage-5 statistical engine (auto|full|honest_negative)
│   ├── generate_figures.py          # Generates fig1..fig5 (300 DPI PNG + vector SVG)
│   ├── verify_paper_numbers.py      # Fail-closed SHA-256, numeric claim, math, and ORCID gate
│   ├── check_repo_hygiene.py        # Privacy boundary, schema, size-cap, and secret hygiene CLI
│   └── colab/                       # GPU burst scripts (b0_1_smoke .. b4_probes + common.py)
├── tests/                           # Pure-CPU unit & integration suite (11 test modules)
├── data/
│   └── spine_manifest.parquet       # Text-free 6,397-doc spine manifest (IDs, indices, SHA-256)
├── manifests/                       # 16 SHA-256 burst, analysis, and figure provenance manifests
├── results/                         # Text-free Stage-0 parquets, kill-gate report, Stage-5 outputs
└── figures/                         # 5 verified Stage-5 figures (PNG + SVG)
```

## Pure-CPU Reproduction & Privacy Boundary

Upstream corpora (`RAID`, `DetectRL-X`, `W&I+LOCNESS`, `ELLIPSE`, `PERSUADE 2.0`, `MAGE`) carry mixed licenses and learner-essay privacy rules. Raw text is not version-controlled: [`src/toposhear/manifest_guard.py`](src/toposhear/manifest_guard.py) blocks forbidden text columns (`full_text`, `generation`, `human_written_text`, `edited_text`), confines `data/` to the text-free `data/spine_manifest.parquet`, and restricts each file to `10 MiB`.

All statistical results, tables, figures, manifests, and hygiene checks reproduce end-to-end on pure CPU (Python 3.11+):

```bash
pip install -e ".[dev]"

# 1. Run pure-CPU unit and Stage-5 pipeline tests
pytest -q tests/

# 2. Recompute Stage-5 deconstruction tables & JSON (auto-detects honest_negative)
python scripts/run_stage5_analysis.py --mode auto

# 3. Regenerate all 5 Okabe-Ito publication figures (PNG + SVG)
python scripts/generate_figures.py

# 4. Run fail-closed SHA-256 manifest, numeric claim, math, disclosure, and ORCID checks
python scripts/verify_paper_numbers.py

# 5. Enforce privacy boundary, forbidden-column, size-cap, and secret hygiene
python scripts/check_repo_hygiene.py
```

## SHA-256 Provenance Table

All core objects in this repository are permanently bound to their full SHA-256 digest in `manifests/*.json` (16-hex prefixes verified on disk below):

| Artifact | Scope / Role | SHA-256 Prefix (16-hex) |
| :--- | :--- | :--- |
| [`data/spine_manifest.parquet`](data/spine_manifest.parquet) | Text-free canonical spine (`6,397` docs) | `828084f5ff74b20b` |
| [`results/stage0_pilot_manifest.parquet`](results/stage0_pilot_manifest.parquet) | Disjoint Stage-0 pilot manifest (`897` docs) | `4982ef0d0cf85538` |
| [`results/stage0_pilot_nullb.parquet`](results/stage0_pilot_nullb.parquet) | `Qwen2.5-1.5B` surprisal-split `Null-B` | `fdd30ba697f49f5a` |
| [`results/b0_3_pilot_lm.parquet`](results/b0_3_pilot_lm.parquet) | Pilot causal-LM baselines (`6` detectors) | `ba964fa47e622486` |
| [`results/b0_3_pilot_phd.parquet`](results/b0_3_pilot_phd.parquet) | Pilot `Study1-Static-PH` & dual `PHD` | `bfa39f0a0a5c19f9` |
| [`results/b0_4_modernbert_pilot.parquet`](results/b0_4_modernbert_pilot.parquet) | Merged `ModernBERT-large` pilot features | `b0b5b5c2c3b68a72` |
| [`results/b0_5_roberta_pilot.parquet`](results/b0_5_roberta_pilot.parquet) | `RoBERTa-large` continuity pilot features | `9bc347d3e5eb9bae` |
| [`results/stage0_kill_gate_report.json`](results/stage0_kill_gate_report.json) | Frozen 4-gate Stage-0 kill-gate verdict | `ccc5bef07df148a8` |
| [`results/stage5_summary.json`](results/stage5_summary.json) | Complete Stage-5 deconstruction statistics | `cb3c2d6fe175a380` |
| [`results/detector_comparison_table.csv`](results/detector_comparison_table.csv) | 20-detector pilot OOF comparison CSV | `5a8e33fedf9ce246` |
| [`results/mechanistic_decomposition_table.csv`](results/mechanistic_decomposition_table.csv) | 12-probe mechanistic deconstruction CSV | `2d5e28e46054680c` |
| [`results/esl_fairness_table.csv`](results/esl_fairness_table.csv) | ESL FPR, edit drift & Iso-PPL CSV | `28b47d76276fbd48` |
| [`manifests/b0_1_smoke.json`](manifests/b0_1_smoke.json) | Pre-execution TDA & parity smoke manifest | `beb087fcadd0dc68` |
| [`manifests/b0_2b_spine.json`](manifests/b0_2b_spine.json) | Spine attrition & Gate-0 integrity manifest | `bb3ad8d3fbca1a02` |
| [`manifests/b0_4_modernbert_pilot.json`](manifests/b0_4_modernbert_pilot.json) | `ModernBERT-large` pilot merge manifest | `4f058a363ae31f79` |
| [`manifests/b0_5_roberta_pilot.json`](manifests/b0_5_roberta_pilot.json) | `RoBERTa-large` pilot extraction manifest | `5109c9f14dfa7084` |
| [`manifests/stage5_analysis.json`](manifests/stage5_analysis.json) | Stage-5 offline analysis freeze manifest | `2288d3121958ba1a` |
| [`manifests/stage5_figures.json`](manifests/stage5_figures.json) | Stage-5 10-file figure freeze manifest | `679b71d6c66f0b74` |

## Citation

Author: **Vj Formaran Mabansag** ([ORCID: `0009-0003-3716-3129`](https://orcid.org/0009-0003-3716-3129)), Department of Computer Science and Technology, Visayas State University. Released under the [MIT License](LICENSE). Canonical citation metadata is maintained in [`CITATION.cff`](CITATION.cff).

```bibtex
@software{mabansag2026toposhear,
  author       = {Mabansag, Vj Formaran},
  title        = {{TOPOSHEAR}: Cross-Partition Counterfactual Topological Shear for AI Text Detection},
  year         = {2026},
  version      = {0.1.0},
  url          = {https://github.com/M1Vj/toposhear},
  orcid        = {0009-0003-3716-3129}
}
```
