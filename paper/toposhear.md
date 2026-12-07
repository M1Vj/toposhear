# Centroid Rigidity vs. Translation-Invariant Interventional Topology: A Pre-Registered Mechanistic Deconstruction of Counterfactual Persistent Homology for Machine-Generated Text Detection (TOPOSHEAR)

**Author:** Vj Formaran Mabansag ([ORCID: 0009-0003-3716-3129](https://orcid.org/0009-0003-3716-3129))  
**Affiliation:** Department of Computer Science and Technology, Visayas State University  
**Status:** Complete Pre-Registered Honest Negative & Mechanistic Deconstruction Manuscript (Stage-0 Kill-Gate Pivot; 100% SHA-256 Verified)

---

## Abstract

One-dimensional causal token probability and entropy-based detectors suffer from 2 co-occurring breakdowns in late 2026. On the one hand, decoding entropy shaping (EASE) spoofs likelihood statistics while maintaining fluent output. On the other, ESL/L2 authors have increased false positive rates when native-tuned detectors are applied. Though embedding-manifold topology appeared to provide a distinct solution, past static detectors conflated authorship with document length, lexical density and genre. We pre-registered (for Stage-0 onwards) a fixed-cardinality (`|U_C| = |U_F| = 16`, `|U| = 32`) cloud-centered, vertex-matched counterfactual persistent homology detector for frozen `ModernBERT-large` and `RoBERTa-large` bidirectional encoders. By `[MASK]` deletion or fluent token-ID Gibbs `MLM-Infill` under a matched `B_sub = 10` subword budget on content (`M_C`) and function (`M_F`) words, we isolate pure translation invariant internal topology shear. This includes `NTS-M`, exact corrected `SRTD-lite`, persistence landscapes, and exact Vietoris-Rips stability efficiency ($\eta_k \in [0, 1]$) relative to a coupled 50/50 POS-balanced `Null-A` (`R = 6`) and a within-POS surprisal `Null-B`.

Our pre-registered 4-gate Stage-0 successfully navigated all data-quality, leakage, loss, runtime (`3.401 ms/doc` median single-pair pure TDA micro-benchmark; `1,173.7 ms/doc` full 3-layer multi-variant extraction on `ModernBERT-large`), and infill-fluency checks for a component-disjoint pilot (897 total documents: 698 RAID spanning 437 connected components and 199 ESL controls). However, Stage 0 cleanly failed at Gates 2, 3 and 4 for translation invariant counterfactual topology. Consequently, we enacted our strict **`NO_GO_HONEST_NEGATIVE_PIVOT`** rule. Stage 0 had consumed `9.41` nominal compute units (`CU`, `2.83 GPU-hours`) and so we averted around `140–170` further `CU` of full spine computation. Both Stage-0 (outer 5-fold component-GroupKFold `seed = 20261206` with inner row-level 80/20 validation split `seed = 20261206 + val_idx[0]`: TOPOSHEAR-LR SCHEMA_45 AUROC `<!-- claim:stage0_kill_gate_report.gates.gate3_separability_confounds.auroc_toposhear -->0.4762<!-- /claim -->`, `Random-POS Null = 0.5203`) and full Stage-5 component-GroupKFold synthesis (inner 3-fold component-GroupKFold `seed = 20261206 + 37 + fold_idx`, `B = 2,000` cluster-bootstrap resamples: AUROC `<!-- claim:detectors.TOPOSHEAR-LR.splits.pilot_raid_oof.auroc -->0.5022<!-- /claim -->`, 95% CI `[0.4554, 0.5473]`, `sAUC@1% = <!-- claim:detectors.TOPOSHEAR-LR.splits.pilot_raid_oof.sauc_1pct -->0.0083<!-- /claim -->`, `TPR@1% = <!-- claim:detectors.TOPOSHEAR-LR.splits.pilot_raid_oof.tpr_1pct -->1.25%<!-- /claim -->`) were spot on chance.

While seemingly concluding negatively, common encoder forward-passes enable resolution of a distinct **Three-Tier Geometric Deconstruction** of artificial intelligence text-detection. **Tier 0 (Static Global Scale and Density)** comprises `Study-1 Static PH` (`<!-- claim:detectors.Study1-Static-PH.splits.pilot_raid_oof.auroc -->0.8051<!-- /claim -->` raw AUROC) and `PHD (roberta-base)` (`<!-- claim:detectors.PHD-roberta-base.splits.pilot_raid_oof.auroc -->0.7063<!-- /claim -->` raw AUROC). Its perceived detectability benefits from low level confounding: `<!-- claim:centroid_rigidity_diagnostics.mechanistic_tier_a_survival.Study1-Static-PH.r2_tier_a_oof -->61.4%<!-- /claim -->` of `Study-1` variance is explained by Tier-A covariates, dropping to a residualized AUROC of `<!-- claim:centroid_rigidity_diagnostics.mechanistic_tier_a_survival.Study1-Static-PH.auroc_res_tier_a -->0.5176<!-- /claim -->` (p_perm = 0.0509). ESL FPR@1% is 6.04% and there is a |d|=0.721 genre effect on PHD. **Tier 1 (First-Order Ambient Centroid Rigidity: `Study-4 POS-Centroid CPI-E`)** on RoBERTa-large achieves `<!-- claim:detectors.Study4-POS-Centroid-CPI-E-RoBERTa-large.splits.pilot_raid_oof.auroc -->0.8270<!-- /claim -->` raw AUROC (`sAUC@1% = <!-- claim:detectors.Study4-POS-Centroid-CPI-E-RoBERTa-large.splits.pilot_raid_oof.sauc_1pct -->0.1644<!-- /claim -->`, `TPR@1% = <!-- claim:detectors.Study4-POS-Centroid-CPI-E-RoBERTa-large.splits.pilot_raid_oof.tpr_1pct -->24.75%<!-- /claim -->`) significantly better than TOPOSHEAR (DeLong p = 1.40e-30). It is the only geometric variable to withstand Tier-A residualization (`<!-- claim:centroid_rigidity_diagnostics.mechanistic_tier_a_survival.Study4-POS-Centroid-CPI-E-RoBERTa-large.auroc_res_tier_a -->0.5724<!-- /claim -->`, `p_wald = 2.55e-5`, `p_perm = 0.0020`), and holds `<!-- claim:esl_fairness.detectors.Study4-POS-Centroid-CPI-E-RoBERTa-large.esl_raw_fpr_1pct -->1.34%<!-- /claim -->` ESL FPR@1% (`0.0 pp` native-edit drift and `<!-- claim:esl_fairness.detectors.Study4-POS-Centroid-CPI-E-RoBERTa-large.iso_ppl_auroc -->0.7044<!-- /claim -->` Iso-PPL AUROC). Finally, **Tier 2 (Translation-Invariant Internal Metric and Topological Shear)** collapses across both `ModernBERT-large` ([MASK] = 0.5022, Infill = 0.5341, Metric-Shear = 0.4939) and RoBERTa-large ([MASK] = 0.5803, Infill = 0.4599, Metric-Shear = 0.5703; Tier-A residualized 0.5032 and 0.5144, cross-backbone correlation `r = <!-- claim:cross_backbone_consistency.score_pearson_r -->0.0657<!-- /claim -->`). This demonstrates that, contrary to higher order internal manifold topology, authorship alters first-order ambient cloud translation under masking.

---

## AI Involvement & Transparency Disclosure

Throughout this research AI agents were heavily used under human supervision and final approval. They performed literature validation, mathematical development, pure Python Monte Carlo testing, study design, contract test production (181 deterministic tests), off-site GPU resource management, Stage-5 data synthesis, graphical production, adversarial validation and article composition. The human author determined the research focus building on previous thesis work, endorsed the pre-registered hypotheses and gates, and defined output release criteria. They also reviewed all intermediary outcomes and accept full academic accountability for the research design, code, data and article. All GPU, statistical and quantitative work conducted within this article was on unaltered SHA-256 verified artifacts. No post-hoc feature analysis, gate optimization or selection was undertaken. Tables and statements are automatically validated against `results/stage5_summary.json` and `manifests/*.json`.

---

## 1. Introduction & Motivation

AI generated text (AIGT) detection remains stymied. Published 2025/2026 zero-shot detectors (such as LAPD, CPD, RelPPR, Binoculars, Fast-DetectGPT and surprisal diversity classifiers such as DivEye) derive powerful discriminability from 1D autoregressive token probability and entropy pathways. This leads to a singular point of system fragility. EASE (Zhou et al., 2026) dynamically modifies a generator's sampling temperature according to its predicted entropy, and distorts top-20 logits. This reduces the TPR@1%FPR of likelihood detectors by 28.5 pp on Qwen3-8B with little fluency impact. Moreover, hybrid human-AI redaction alters surface lexical density in a manner that does not replicate pure-AI entropy patterns (Shan, Lee & Hao, 2026). And, ESL English writing produces heightened false positives when compared to native-tuned detectors (Park et al., 2026; Li & Wan, 2025; Al Ali et al., 2026).

Although embedding-manifold topology looked like a promising secondary approach, Pedashenko et al. (2025) found that, after controlling for document length, an author's context-specific encoding intrinsic dimension is statistically orthogonal to that model's next-token prediction entropy. However, static topological detectors were consistently undermined by controlled testing. Whereas the global intrinsic dimension varies widely (by c.2.5 units) between scientific and creative texts, the authorship difference is much smaller (c.1.5 units) (Pedashenko et al., 2025). Variable cardinality Vietoris-Rips persistence diagrams and Betti curves do not withstand matching covariance or shuffling nulls and additionally divulge document length and part-of-speech density, underperforming basic bag-of-words methods (Quigley, 2026).

Like our previous studies (Studies 1-5.1, detailed in Section 2.1), we encountered the same limit. Static PH and component-level intrinsic dimension were successfully outperformed by elementary baselines and so are no longer used. Nevertheless, two key insights emerged. Firstly, content and function tokens differ in their response to paraphrasing and domain change. Secondly, a matched-mask counterfactual residual method (CPI-E; developed in Study 4 but never run on GPUs) can disentangle representation change induced by an intervention from static document geometry.

We integrated these to produce a vertex-matched topological comparator. Quadratic time RTD-Lite (Tulchinskii et al., 2025) and SRTD-lite / NTS-M (Wang & Hu, 2026) compare 2 metric spaces defined on an identical vertex set. These yield topologies that are scale and monotonic re-scaling invariant. Typically, cross-document natural language processing prevents vertex-matching since documents have dissimilar tokens. Within a single document however, a fixed observation cloud $U = U_C \cup U_F$ (`|U_C| = |U_F| = 16`, `|U| = 32`) is strictly separated from an intervention set $I = I_C \cup I_F$ which has first been filtered for fertility. Thus, pre- and post-intervention vertices are always in a 1:1 correspondence. Cross-Partition Counterfactual Topological Shear is then quantified by `[MASK]` deletion or fluent token-ID Gibbs `MLM-Infill` for a matched `B_sub = 10` subword content (`M_C`) and function (`M_F`) word budget.

We pre-registered a single falsifiable question prior to running GPU extraction:

> When a frozen bidirectional encoder evaluates a fixed-cardinality observer cloud (`|U_C| = |U_F| = 16`, `|U| = 32`) strictly disjoint from a fertility-filtered intervention pool, does perturbing a shared `B_sub = 10` subword budget of content words (`M_C`) versus function words (`M_F`) induce a 50/50 null-normalized, cloud-locally centered topological shear that (1) survives length, POS-density, fertility, surprisal, and matched-null controls, (2) outperforms static persistence, first-order centroid displacement (`CPI-E`), and pairwise Frobenius metric shear (`Metric-Shear-Only`), and (3) retains low false-positive rates on non-native English prose?

No. And the mode of hypothesis failure provides a clear geometric insight. Stage 0 (897 document pilot, `9.41` nominal compute units [`CU`, `2.83 GPU-hours`] consumed) successfully passed all data quality, leakage, loss, runtime and infill-fluency checks. It then cleanly failed at Gates 2, 3 and 4. Consequently, we applied our **`NO_GO_HONEST_NEGATIVE_PIVOT`** rule and terminated the calculation for the entire spine, thus preventing further costs of approx. `140–170 CU`. Analysis of static topological, ambient centroid shift, metric shear and vertex-matched persistent homology, all based on common encoder forward-passes, revealed a distinct Three-Tier geometric demarcation. Static topological data is largely confounded (61.4% $R^2$ explained by Tier-A covariates). Translation invariant internal topology and metric shear are both at chance (0.4939-0.5803) and are not resilient to Tier-A residualization. RoBERTa-large's first order ambient centroid rigidity (Study-4 CPI-E: raw AUROC = 0.8270, Tier-A residualized = 0.5724, p_wald = 2.55e-5, ESL FPR@1% = 1.34%, 0.7044 Iso-PPL AUROC) encompasses all genuine geometric information.

**Contributions of this work:**
1. **Vertex-aligned falsifiable counterfactual TDA protocol:** We specify and deterministically test (181 tests) a fixed-cardinality cloud-centered Kahan geodesic shear that unifies NTS-M, a corrected SRTD-lite cross-barcode procedure (must include `copy(SubTree)` and a mandatory `break`), persistent landscapes and precise Vietoris-Rips stability efficiency ($\eta_k \in [0, 1]$). This is relative to a joint 50/50 Null-A (100.00% exact-10 in 10,000 trials) and adaptive 18-dim Null-B. Token-ID Gibbs MLM infilling is also employed.
2. **Pre-registered Stage-0 falsification across dual backbones and operators:** We show that translation-invariant counterfactual persistent homology produces chance-level separation on `ModernBERT-large` ([MASK] = 0.5022, Infill = 0.5341) and RoBERTa-large ([MASK] = 0.5803, Infill = 0.4599, Tier-A residualized 0.5144). These findings are equal to pairwise metric shearing; there is no `Null-B` surprisal confound; and almost no cross-backbone concordance (r = 0.0657).
3. **Three-Tier Geometric Deconstruction:** Under encoder, observation, and intervention constancy, we separate geometry into three tiers. Tier 0 is confounded global scale. Tier 1 is RoBERTa-large's enduring ambient centroid rigidity (led by `cpie_ratio_f_l70_UC`), with dir-AUROC = 0.7468 and Cohen's d = -0.870. Tier 2 is consolidated translation-invariant internal shearing. Further AIGT geometric work should examine ambient centroid rigidity rather than higher-order simplicial persistence.

---

## 2. Prior Lineage & Late-2026 Related Work

### 2.1 Archival Lineage: Studies 1–5.1 (What Failed and What Survived)

TOPOSHEAR is informed by five previous archival AI text detection analyses (Studies 1-5.1, May-November 2026). Rather than downplay previous impasses, Table 1 captures all stages, their validated output and the principles perpetuated.

| Study | Core Mechanism | Verified Archival Outcome | TOPOSHEAR Disposition |
|---|---|---|---|
| **Study 1** (May–Jul 2026) | POS partition (`CONTENT_POS`, `FUNCTION_POS`) on `roberta-base` word clouds; cosine VR `H_0`/`H_1` Betti curves + `400`-dim `H_1` persistence images (`1,008` dims) + Platt LR | Lost to whole-text LR on HC3 (`0.983` vs. `1.000`) and RAID clean/cross-domain/paraphrase (`0.909 / 0.840 / 0.865` vs. `0.999 / 0.928 / 0.981`); ranked 5th/7 clean and 6th/7 paraphrase against TF-IDF (`0.9836`) and char n-grams (`0.9785`). **Surviving clue:** function-only (`0.885`) beat combined (`0.865`) under paraphrase while content-only collapsed (`0.749`); content-only (`0.877`) beat combined cross-domain (`0.840`). | **Keep & upgrade** content/function partitioning and ESL fairness question. **Retire** static variable-cardinality Betti curves, `400`-dim `H_1` images, non-metric `1 - cos`, and IRB-blocked student collection. |
| **Study 2** (Jul 2026) | Partitioned TwoNN/MLE intrinsic dimension (`geometry-03`, `9` dims), later fused (`M2`) with `28` dims of `gpt2-medium` partitioned content/function log-prob and rank quantiles | `geometry-03` failed pilot across all four layers (`0.495–0.563`, inverting to `0.36–0.42` on long texts); full ID AUROC reached `0.541–0.691`. `M2` gained `+0.025` LODO AUROC (`0.915` vs. `0.890`, 95% CI `[+0.019, +0.031]`) and cut cross-domain ECE from `0.234` to `0.057`, but lost to whole-text LR on 4/5 conditions. Completion was withdrawn after auditing an algebraically inert pre-scaler reliability weight. | **Keep** mechanical Stage-0 kill-gates and post-scaler regularization hygiene. **Retire** intrinsic dimension (TwoNN/MLE/PHD) as a headline detector and pre-scaler weighting. |
| **Study 3** (Jul 2026) | Nine piloted hypotheses; eight killed, leaving repetition-control forensics (`short_lag_deficit` + `16` recurrence-gap/hazard features) | Achieved `0.9934` AUROC, only `+0.0071` above n-grams (`0.9863`, non-significant at penalty `1.1/1.3`); human-calibrated threshold triggered on `16/91` (`17.58%`) TOEFL-91 ESL essays versus `0/88` Hewlett-88 essays; narrowed outside general authorship detection. | **Keep** deterministic `feature_code_hash()` and `write_freeze_manifest()` provenance contracts. **Retire** repetition-control forensics. |
| **Study 4** (`CPI-E`, Aug 2026) | Counterfactual Partition Influence on `K = 4` contiguous positional quarters of `50`-word windows (`roberta-base` L9 mean-pool), `R = 4` hash-ranked same-cardinality random nulls, `sAUC@1%` endpoint | Never executed on GPUs (`0` empirical runs). Produced `124` verified pure-Python contract tests (`104` core tests plus `20` campaign-control tests). Code audit uncovered a centering mismatch at `influence.py:652` where uncentered `_dot(residual, normalized_axis)` diverged from centered `FirstPrincipalAxis.transform()`. | **Keep & upgrade** matched-mask residual counterfactual core and pure-Python contract harness (fixing `influence.py:652` with a `1e-12` regression test). **Retire** `50`-word truncation, positional quarters, and cardinality-only nulls. |
| **Study 5 & 5.1** (Sep–Nov 2026) | Paired all-AI audit of fixed `roberta-base-openai-detector` and `desklib/ai-text-detector-v1.01` on `3,000` SynthID/Gemma pairs (plus unexecuted MELD supplement) | Mean deltas sat within `±0.05` (`Desklib -0.00037`, `RoBERTa -0.00482`), `66.29%` of Desklib scores saturated above `0.999`, and `649` (`22.4%`) RoBERTa labels flipped; lacked human negatives and unwatermarked controls; ruled low novelty. | **Keep** score-ceiling saturation diagnostics and strict human-negative requirements. **Retire** all-AI watermark auditing. |

Five key archival assessment guidelines are applied: (1) avoid contaminated data (including HC3, the voided BAWE surrogate whose word-count AUROC reached `0.9965`, and non-purified DetectRL Claude prompts), and terminate Gate 0 if low-level features yield an AUROC ≥ 0.99; (2) exclusively group splits using the union find algorithm on (source_id, prompt_id, exact_sha256, near_dup_minhash_0.85); (3) only use freely available data sources that commit zero raw third-party text within Git repositories; (4) rigorously tune detection performance using reserved native human data (with 1% and 5% native False Positive Rates, but never Youden's J statistic) and report unbiased ECE, Brier and score ceiling metrics; and (5) separately train all normalizers, Principal Component Analysis axes, Platt scalars and thresholds on non-overlapping training and calibration sets.

### 2.2 Late-2025 & December 2026 Related Work

**Embedding Topology, Intrinsic Dimension, and Null Audits.** Initial text detection topological methods analyzed BERT attention based Betti numbers ($\beta_0, \beta_1$) (Kushnareva et al., 2021) or calculated whole-document 0D Persistent Homology Dimension (PHD) of RoBERTa embeddings (Tulchinskii et al., 2023). Short document PHD was subsequently refined using non-topic prefix-padding (Short-PHD) (Wei et al., 2025). More recently, text detection has used zig-zag persistence or attention graph Topological Data Analysis (TDA) to analyze model pruning (Gardinazzi et al., 2025), hallucination (HalluZig, 2026), code (CodeTD, 2026) and sentiment injection attacks (Tang et al., 2026a). Two seminal works re-oriented text detection. Firstly, Pedashenko et al. (2025) illustrated that controllably-length encoded text's intrinsic dimension is perpendicular to token entropy, but is confounded by text type (~8 scientific, ~9 encyclopedic, ~10.5 creative). Secondly, Quigley (2026) demonstrated that aligned covariances and shuffled Nulls can mimic apparent text embedding intrinsic dimension, curvature and hyperbolicity. Hu (2026) independently investigated POS-level word behavior in text generation. TOPOSHEAR sought to leverage document-level partition normalization relative to stringent 50/50 subword-matched Nulls so topological detection could overcome previously identified confounds. Our Stage-0 falsification further develops Quigley's Null analysis from static geometry to translation invariant interventional persistent homology.

**Vertex-Aligned Topological Comparison.** Performing topological analysis on two distance matrices sharing common vertices eliminates cross-observation cloud cross-matching issues. RTD-Lite (Tulchinskii et al., 2025) pioneered quadratic complexity 0D cross-barcode visualization. Wang & Hu (2026) defined symmetric SRTD-lite and restricted [-1, 1] merge sequence Spearman's rank order correlation (NTS-M) - different to Ma et al.'s Negative Temperature Sensitivity text detection method. This was performed on vision models and Large Language Model (LLM) lineages. TOPOSHEAR is the first to use vertex-synchronized NTS-M and rectified SRTD-lite for analyzing counterfactual text interventions on constant observation clouds.

**Content-vs-Function Asymmetry, Counterfactual Attribution, and OOD Masking.** Garces Arias et al. (2026) mathematically confirmed that post-decoding text truncation preferentially omits human content terms (8-18% of human vocabulary). Shan, Lee & Hao (2026) further showed that AI text editing can alter the ratio of content to functional vocabulary (d=-3.10), but does not produce purely AI entropy characteristics. Supervised 2D content-expression analysis (HART, Bao et al., 2025; D2C-Routing, Chen et al., 2026) and analysis detectors (MCRP, Hao et al., 2026; DetectorScope, Dugan et al., 2026; Blicharz & Grunwald, 2026) instead analyze prefix probabilities, sparsifying autoencoders or CLS neurons, not manifold topology segmented by POS. Lastly, Feng et al. (2018) and Hase, Xie & Bansal (2021) proved that raw [MASK] removal produces OOD text. This directly informed our [MASK] vs fluent token ID comparison using Gibbs `MLM-Infill`.

**Late-2026 Probability Baselines, `EASE` Evasion, and ESL Fairness:** Present 1D zero-shot detectors use alignment ratios (`LAPD`, Wu et al., 2026), length-1 conditional-probability drop (`CPD`, Tang et al., 2026b), 1D entropy prominence (`RelPPR`, Wang et al., 2026), and surprisal-diversity classification (`DivEye`, Basani et al., 2026). Multilingual and cross-domain assessment (MELD, Li et al., 2026) is also undertaken. All these operate on 1D subsequent token probability or entropy series and thus are susceptible to decoding time EASE entropy manipulation (Zhou et al., 2026). In terms of fairness and data quality, Park et al. (2026), Li & Wan (2025), Basu et al. (BAID, 2025) and Al Ali et al. (2026) have detailed how non-native and native-edited academic texts exhibit dissimilar false positive rates and perplexities. Furthermore, Dingfelder & Riess (2025) uncovered that 98.5% of conversational preambles were leaked in raw DetectRL Claude text.

### 2.3 Live Zero-Hit Novelty Audit (`export.arxiv.org`, 2026-12-06)

Prior to pre-registration, we ran four targeted queries to the live export.arxiv.org/api/query interface on 2026-12-06 to verify that neither POS-segmented content/function persistent homology, vertex-synchronized counterfactual topological shearing nor aligned masking Nulls had previously been analyzed in NLP or AIGT text detection research (Table 2). No relevant AIGT responses were returned.

| Exact `export.arxiv.org/api/query` String | Total Hits | Relevant AIGT Hits | Verification Outcome |
|---|---:|---:|---|
| `all:("persistent homology" OR "topological data analysis") AND all:("function words" OR "content words" OR "part-of-speech")` | `0` | **`0`** | Zero prior papers compute POS-partitioned content/function persistent homology. |
| `all:("persistent homology" OR "persistence diagram" OR "Betti") AND all:("counterfactual" OR "masking") AND all:("text" OR "LLM" OR "language model")` | `1` | **`0`** | Sole hit is vision VLM `arXiv:2603.13054v2` (*Topo-R1*); zero NLP/AIGT papers. |
| `all:("CPI-E" OR "matched-mask" OR "matched mask" OR "counterfactual masking") AND all:("text" OR "LLM" OR "detection" OR "detector")` | `9` | **`0`** | All 9 hits belong to unrelated domains (recsys, CLIP, RAG poisoning, video RL); zero AIGT hits. |
| `all:("persistent homology" OR "intrinsic dimension") AND all:("paraphrase" OR "paraphrasing") AND all:("AI-generated" OR "machine-generated" OR "LLM-generated")` | `0` | **`0`** | Zero prior papers measure counterfactual or paraphrase persistence shifts in AIGT detection. |

---

## 3. The TOPOSHEAR Mathematical Framework

TOPOSHEAR uses document-level vertex-synchronized counterfactual shearing in place of variable-sized static document embedding topology. All procedures are structured to eliminate length, POS-ratio, truncation, scaling and global translation confounds. Crucially, as shown by our results, it was the rigorous application of local document translation invariance that precisely distinguished Tier 1 ambient centroid rigidity from Tier 2 internal shearing.

### 3.1 Canonical Pre-Partition Clipping, POS Partition, & Encoder Depth Tuples

**Canonical `480`/`508`-Subword Clipping.** Prior to POS analysis and vertex extraction, each document x is deterministically normalized (Unicode NFC; smart-quotes and dash standardization) and then truncated precisely at the final full word delimiter containing no more than 480 subwords from the FacebookAI/roberta-large and at most `508` subwords from the microsoft/deberta-v3-large SentencePiece subword tokenizer. Consequently, all encoders see identical 32-vertex observation set U and intervention subword ranges M, without 4th quartile truncation.

**POS Partition & Fertility-Filtered Disjoint Pools.** Using `spacy==3.8.18` together with disabled parser, named entity recognition and lemmatizer tools in the `en_core_web_sm` package, each word is categorized into one of three mutually exclusive POS groups:
- **Content words (`C`):** `NOUN, PROPN, VERB, ADJ, ADV, NUM`.
- **Function words (`F`):** `DET, ADP, AUX, CCONJ, SCONJ, PRON, PART`.
- **Omit (`O`):** punctuation, whitespace, and symbols (not included in `U` and never masked).

Global values are set for: number of observations per POS class `n_0 = 16` (so |U_C| = |U_F| = 16 and |U|=32), common intervention subword allowance `B_sub = 10` (with ±1 flexibility for M_C and M_F, and precise 10 for Null-A's M), and minimum class size requirements |C| ≥ 28 and |F| ≥ 28. Very subword-fertile words (f > 4 subwords from either RoBERTa-large or ModernBERT-large) are omitted from intervention sets $I_C$ and $I_F$ to ensure 4-step maximum termination of the iterative Gibbs infiller, with no remaining masked tokens.

Deterministically ordered SHA-256 hashes are used to rank tokens in $C$ and $F$ keyed by `doc_id` into 4 document quartiles q ∈ {0, 1, 2, 3}. For each POS, `n_0 = 16` vertices are then selected using nearest neighbor inter-quartile borrowing (4 vertices per quartile). Where there is a shortfall, vertices are borrowed from neighboring quartiles q ± 1 and q ± 2. Quartile imbalance is recorded in [0, 1]. Observation sets and intervention sets remain mutually exclusive:

```math
I_C = \big\{w \in C \setminus U_C : f_{\mathrm{rob}}(w) \le 4 \land f_{\mathrm{mod}}(w) \le 4\big\}, \qquad I_F = \big\{w \in F \setminus U_F : f_{\mathrm{rob}}(w) \le 4 \land f_{\mathrm{mod}}(w) \le 4\big\}
```

Class size requirements dictate $|I_C| \ge 12$ and $|I_F| \ge 12$. Consequently, $M \cap U = \emptyset$ and there is 1-to-1 vertex correspondence between observations and across all counterfactual runs.

**Exact Matched Relative-Depth Layer Tuples.** Encoders are interrogated at 3 pre-fixed precisely aligned relative depths $`\mathcal{L} = \{\ell_{35}, \ell_{70}, \ell_{90}\}`$:
- `ModernBERT-large` (28 layers, primary Stage-0 backbone): `{10, 20, 26}`
- `ModernBERT-base` (22 layers, scale control): `{8, 15, 20}`
- `RoBERTa-large` (24 layers, continuity Stage-0 backbone) and `DeBERTa-v3-large` (24 layers): `{8, 17, 22}`
- `RoBERTa-base` (12 layers, static PH and `PHD` parity): `{4, 8, 11}`

### 3.2 Cloud-Local Centering & Numerically Exact Kahan Geodesic Metric

For each layer $\ell \in \mathcal{L}$, subword encoder activations are averaged per word to generate $h_i^{(\ell)}(x) \in \mathbb{R}^d$ and converted to `float64` format. Each observation set $`V \in \{U_C, U_F, U\}`$ is then centered around its own local mean $\mu_V^{(\ell)}(x)$ and projected onto the unit hypersphere using a floor $\epsilon = 10^{-12}$. Note that adding $+\epsilon$ is expressly avoided since this would undermine scale invariance and distort hyper-sphere diagonals:

```math
\mu_V^{(\ell)}(x) = \frac{1}{|V|}\sum_{i \in V}\tilde{h}_i^{(\ell)}(x), \qquad v_i^{(V,\ell)}(x) = \tilde{h}_i^{(\ell)}(x) - \mu_V^{(\ell)}(x), \qquad u_i^{(V,\ell)}(x) = \frac{v_i^{(V,\ell)}(x)}{\max\!\big(\|v_i^{(V,\ell)}(x)\|_2,\; \epsilon\big)}
```

Vectors with $`\|v_i\|_2 < \epsilon`$ are identified and nullified. Then we precisely define the Kahan geodesic angular distance matrix $D_V^{(\ell)}(x)$ for observer set $V$ of size $|V| \times |V|$ within `[0, 1]`. The matrix has a precise null main diagonal.

```math
D_V^{(\ell)}(x)[i, j] = \begin{cases} 0 & \text{if } i = j \\ \dfrac{2}{\pi}\mathrm{atan2}\!\Big(\big\|u_i^{(V,\ell)}(x) - u_j^{(V,\ell)}(x)\big\|_2,\;\; \big\|u_i^{(V,\ell)}(x) + u_j^{(V,\ell)}(x)\big\|_2\Big) & \text{if } i \neq j \end{cases}
```

While the non-metric 1 - cos does not, the Kahan geodesic metric respects the triangle inequality for all points in $\mathbb{S}^{d-1}$ and is free from severe cancellation for small angles.

### 3.3 Coupled 50/50 `Null-A`, Disjoint Sensitivity, Adaptive `Null-B`, & Dual Counterfactual Operators

**Shared-Budget Interventions & Coupled 50/50 `Null-A`.** Quartile round robin SHA-256 greedy selection with repair generates from $I_C$ (`10 ± 1` canonical RoBERTa-large subwords), and separately from $I_F$ (`10 ± 1` canonical RoBERTa-large subwords), intervention sets $M_C$ and $M_F$. Actual numbers of subwords used by each encoder `m_sub_encoder(M_C)`, `m_sub_encoder(M_F)` are recorded per document.

Monte Carlo investigations revealed that independent `Null-A(C)` and `Null-A(F)` selected from heterogeneous $I$ do not maintain independence for `98.6%` of floor-length documents and are also poorly content diversified (`65–72%`). TOPOSHEAR couples together a unified strictly 50/50 part-of-speech (POS) balanced `Null-A` set $`\{M_{\mathrm{null}}^{(r)}\}_{r=1}^{R}`$ (`R = 6` samples) via joined sequential selection. Firstly, content words are selected from $I_C$ for a target number of subwords $s_C$ of 4, 5 or 6. Then, function words are chosen from $I_F$ for an exact complementary target number of subwords $s_F = 10 - s_C$ (`tolerance = 0`). Preference is given to `Null-A` words that are not in $M_C \cup M_F$ (`Jaccard <= 0.35`). Conditional intersection proportions `ov_C = |M_{null,C} ∩ M_C| / |M_{null,C}|` and `ov_F = |M_{null,F} ∩ M_F| / |M_{null,F}|` and average Jaccard dissimilarity between samples are recorded per document.

**Disjoint Sensitivity Cohort & Single-Subword-Only Check.** For `|C|, |F|` in `[31..120]`, coupled `Null-A` produces `0.0%` mean values for `ov_C` and `ov_F` (`jacc_union = 0.0000`). At the borderline case `|F| = 31` (`|I_F| = 15`), an uncommon occurrence of `s_C = 4` and `s_F = 6` results in only 5 disjoint function words remaining after a 10-word `M_F`. This leads to a mean `ov_F` of `0.2%`. Absolute minimal `ov_C` and `ov_F = 0.0%` occur for `|F| >= 32` (or `|F| >= 33` for an 11-token `M_F`). Accordingly, we additionally report statistics for both the `|C|, |F| >= 31` and absolute `ov_C = ov_F = 0` cohorts, as well as for all suitable documents. An additional Single-Subword-Only cohort further constrains `M_C`, `M_F`, and `Null-A` to single-subword words (`f = 1` on `ModernBERT-large`; spine construction verified joint eligibility across both encoders, with `100.0%` pilot coverage under both checks), with `m = 10` words (`10` subwords), `5C + 5F` `Null-A`, and a backup `m = 8`. This precludes subword fertility seepage.

**Adaptive Within-POS Surprisal Split (`Null-B`).** Investigating whether content/function shearing corresponds to word scarcity or surprisal, I_C is equally partitioned into high and low surprisal subsets I_{C,hi}, I_{C,lo} according to frozen base `Qwen2.5-1.5B` token surprisal under adaptive subword budget:

```math
m_B = \min\!\left(10,\; \sum_{w \in I_{C,\mathrm{hi}}} \mathrm{sub}(w),\; \sum_{w \in I_{C,\mathrm{lo}}} \mathrm{sub}(w)\right)
```

Drawing $M_{C,\mathrm{hi}}$ and $M_{C,\mathrm{lo}}$ under adaptive subword budget $m_B \pm 1$ reaches full $m_B = 10$ on `99.78%` (`100.0%` nonzero) of pilot documents.

**Dual Counterfactual Operators in Token-ID Space.** Both operators operate directly on token IDs, preventing decode/re-tokenize span drift:
1. **`[MASK]` Deletion (`ModernBERT-large` and `RoBERTa-large`):** All subwords of words in M are replaced by the encoder's inherent mask subword (K_mask = 11 iterations/document: 1 baseline, 2 M_C/M_F, 6 Null-A, 2 Null-B).
2. **Iterative Left-to-Right Gibbs `MLM-Infill` (`ModernBERT-large` and `RoBERTa-large`):** This directly investigates the OOD [MASK] criticism (Feng et al., 2018; Hase, Xie & Bansal, 2021). In the initial iteration, AutoModelForMaskedLM(output_hidden_states=True) is applied to the 10 masked versions. [MASK] hidden states are extracted and the first position j = 1 of every masked word is imputed with `has_leading_space(orig_tok_1)` (restricted to valid `Ġ` word-initial IDs when leading-space and non-`Ġ` otherwise). Subsequent imputations (j = 2,...,f_max ≤ 4) exclusively use valid non-`Ġ` continuation IDs, excluding the exact original multi-subword span. Finally, the 10 imputed fluent sequences are encoded.

### 3.4 Vertex-Aligned Topological Shear Operators

Let $D = D_V^{(\ell)}(x)$ and $D' = D_V^{(\ell)}(x_{\setminus M})$ (or $x_{\mathrm{infill}(M)}$) be pre- and post-geodesic distance matrices for common observer set $`V \in \{U_C, U_F, U\}`$.

**1. Merge-Order Topological Shear (`NTS-M`).** As detailed in Wang & Hu (2026, Algorithm 1), Kruskal minimum spanning trees $\mathrm{MST}(D)$ and $\mathrm{MST}(D')$ are generated using deterministic methods for resolving `(weight, i, j)` ties. Candidate edges are combined as $\mathcal{C} = E_D \cup E_{D'}$. The 0D merge times $m_D(i, j)$ (highest weight edge on the exclusive $\mathrm{MST}(D)$ path between nodes $i$ and $j$) are assessed. Mid-rank Spearman's rank correlation coefficient $\rho_S$ is calculated, with a zero-variance rank anomaly prevention mechanism (outputting 1 if both arrays are constant, and 0 if only one is). This results in:

```math
\tau_{\mathrm{NTS}}^{(\ell)}(V \mid M) = 1 - \rho_S\!\Big(\big(m_D(e)\big)_{e \in \mathcal{C}},\; \big(m_{D'}(e)\big)_{e \in \mathcal{C}}\Big) \in [0, 2]
```

Normalization relative to `Null-A` using discretization-scale Laplace pseudo-counting ($\tau_{0,\mathrm{NTS}} = 0.02$) suppresses extreme `±22` log ratios for zero MST exchanges, and preserves precise 0 for $M = \emptyset$:

```math
\rho_{\mathrm{NTS}}^{(\ell)}(V \mid M_P) = \log\!\left(\frac{\tau_{\mathrm{NTS}}^{(\ell)}(V \mid M_P) + 0.02}{\frac{1}{R}\sum_{r=1}^R \tau_{\mathrm{NTS}}^{(\ell)}(V \mid M_{\mathrm{null}}^{(r)}) + 0.02}\right)
```

**2. Symmetric Vertex-Aligned 0D Cross-Barcode Shear (`SRTD-lite`, Exact Corrected Alg. 4).** Scale $D, D'$ by their respective 0.9-quantiles of strict non-diagonal (upper-triangle) elements $q_{0.9}(D), q_{0.9}(D')$ to give $D_{\min} = \min(D/q_{0.9}(D), D'/q_{0.9}(D'))$ and $D_{\max} = \max(D/q_{0.9}(D), D'/q_{0.9}(D'))$. We then determine the edge sets in the Minimum Spanning Trees ($`E_{\min} = \mathrm{MST}(D_{\min})`$ and $`E_{\max} = \mathrm{MST}(D_{\max})`$). Initialize `SubTree` and for each edge $e=(u,v)$ with birth weight $w_{\mathrm{birth}}$ in $E_{\min}$ do nothing if $u$ and $v$ are already links in `SubTree`. Otherwise, make `TemporaryGraph` a duplicate of `SubTree`. Then, for each edge $e'=(u',v')$ with death weight $w_{\mathrm{death}}$ in $E_{\max}$ add this to `TemporaryGraph`. Output $(w_{\mathrm{birth}}, w_{\mathrm{death}})$ at the first time $(u,v)$ becomes linked in `TemporaryGraph` followed by a mandatory `break`, and then merge `e` into `SubTree`. When the `break` in Wang & Hu's Alg. 4 Line 15 is removed, then instead of exact `n - 1 = 15` bars, `n(n - 1)/2 = 120` incorrect bars are generated. The aggregate cross-barcode lifespan $\sigma_{\mathrm{SRTD}}^{(\ell)}(V \mid M)$ is $\sum_{(b,d)} \max(0, d - b)$, and the Laplace pseudo-count $\tau_{0,\mathrm{SRTD}} = 0.05$:

```math
\rho_{\mathrm{SRTD}}^{(\ell)}(V \mid M_P) = \log\!\left(\frac{\sigma_{\mathrm{SRTD}}^{(\ell)}(V \mid M_P) + 0.05}{\frac{1}{R}\sum_{r=1}^R \sigma_{\mathrm{SRTD}}^{(\ell)}(V \mid M_{\mathrm{null}}^{(r)}) + 0.05}\right)
```

**3. Persistence Landscapes & Exact VR Stability Efficiency ($\eta_k \in [0, 1]$).** The finite Vietoris-Rips persistence diagrams $`\mathrm{PD}_k(D), \mathrm{PD}_k(D')`$ (calculated using `ripser`) for $k=0$ on $`U_C, U_F`$, and $U$ and for $k=1$ solely on the combined cloud $U$ (subject to Stage 0 gating) are converted to top-5 persistence landscapes on a uniformly spaced 64-point grid in `[0, 1]`. This produces $`\Delta\Lambda_k = \Lambda_k(D) - \Lambda_k(D')`$ and a Laplace log-ratio ($`\tau_{0,\Lambda} = 0.05`$):

```math
\rho_{\Lambda, k}^{(\ell)}(V \mid M_P) = \log\!\left(\frac{\|\Delta\Lambda_k^{(\ell)}(V \mid M_P)\|_{L^2} + 0.05}{\frac{1}{R}\sum_{r=1}^R \|\Delta\Lambda_k^{(\ell)}(V \mid M_{\mathrm{null}}^{(r)})\|_{L^2} + 0.05}\right)
```

Exact bottleneck distance (`gudhi.hera.bottleneck_distance(..., e=0.0)`) ensures that according to the Vietoris-Rips stability theorem $`W_\infty \le 2 d_{\mathrm{GH}}(D, D') \le \|D - D'\|_\infty`$. Consequently, stability efficiency is bounded strictly in `[0, 1]`:

```math
\eta_k^{(\ell)}(V \mid M) = \begin{cases} 0 & \text{if } \|D - D'\|_\infty = 0 \\ \dfrac{W_\infty\!\big(\mathrm{PD}_k(D),\; \mathrm{PD}_k(D')\big)}{\|D - D'\|_\infty} & \text{if } \|D - D'\|_\infty > 0 \end{cases} \;\in [0, 1]
```

### 3.5 2×2 Cross-Partition Coupling Matrix, Walsh-Hadamard Basis, & Mechanistic Controls

Across each layer $\ell \in \mathcal{L}$, for each 0D function $`\phi \in \{\rho_{\mathrm{NTS}}, \rho_{\mathrm{SRTD}}, \rho_{\Lambda,0}\}`$, the 2x2 cross-partition association matrix $A_\phi^{(\ell)}$ relates intervention partition (rows: $M_C, M_F$) to observer subclouds (columns: $U_C, U_F$):

```math
A_\phi^{(\ell)} = \begin{pmatrix} a_{CC} & a_{CF} \\ a_{FC} & a_{FF} \end{pmatrix} = \begin{pmatrix} \phi^{(\ell)}(U_C \mid M_C) & \phi^{(\ell)}(U_F \mid M_C) \\ \phi^{(\ell)}(U_C \mid M_F) & \phi^{(\ell)}(U_F \mid M_F) \end{pmatrix}
```

An orthogonal Walsh-Hadamard basis linearly transforms $A_\phi^{(\ell)}$ so as to decorrelate variables and disentangle overall shear ($w_1$), intervention skewness ($w_2$), observer skewness ($w_3$) and diagonal vs. off-diagonal interaction ($w_4$):

```math
w_1 = \tfrac{1}{4}(a_{CC} + a_{CF} + a_{FC} + a_{FF}), \qquad w_2 = \tfrac{1}{2}(a_{CC} + a_{CF} - a_{FC} - a_{FF}),
```

```math
w_3 = \tfrac{1}{2}(a_{CC} - a_{CF} + a_{FC} - a_{FF}), \qquad w_4 = \tfrac{1}{2}(a_{CC} - a_{CF} - a_{FC} + a_{FF})
```

External to the linear matrix, the asymmetric cross-association $\Sigma_{\mathrm{cross},\phi}^{(\ell)} = a_{FC} - a_{CF}$ and association $\Gamma_{\mathrm{couple},\phi}^{(\ell)} = -w_4$ are recorded.

**Zero-Extra-GPU Mechanistic Controls.** From identical encoder forward propagations, we derive two contrasting geometric frameworks which specify signal localization:

```math
\delta_{\mathrm{met}}^{(\ell)}(V \mid M) = \frac{\|D - D'\|_F}{\|D\|_F + \epsilon}, \qquad r_{\mathrm{cent}}^{(\ell)}(V \mid M_P) = \big\|d_{\mathrm{cent}}(V \mid M_P) - \bar{d}_{\mathrm{cent,null}}(V)\big\|_2
```

Metric-Shear-Only (15 dimensions: 3 layers × 4 Walsh-Hadamard $\delta_{\mathrm{met}}$ terms + $\delta_U$) quantifies translationally invariant mutual metric warping but does not involve persistent homology. Conversely, Study-4 POS-Centroid CPI-E (54 dimensions: 3 layers × 3 clouds ($U_C, U_F, U$) × 2 masks ($M_C, M_F$) × 3 sub-types: residual norm `cpie_res`, ambient centroid cosine adjustment `cpie_cos`, and null-normalized displacement ratio `cpie_ratio`, defined as $`\|d_P\|_2 / (\|\bar{d}_{\mathrm{null}}\|_2 + \epsilon)`$ in `src/toposhear/influence.py:753`, i.e., normalized by the norm of the mean null displacement vector rather than the mean of individual null norms, with the Study-4 `influence.py:652` centering bug fixed within `1e-12`) reflects first-order ambient cloud centroid shift before $\mu_V$ removal.

**Frozen Detector Modes.** `TOPOSHEAR-ZS-0` assesses the a priori zero-shot scalar $-\frac{1}{3}\sum_{\ell \in \mathcal{L}} \Sigma_{\mathrm{cross},\mathrm{NTS}}^{(\ell)}(x)$ strictly standardized on native human calibration scores. `TOPOSHEAR-LR` trains L2 `LogisticRegression` (`StandardScaler` + internal cross-validation) on 36 Core-0D Walsh-Hadamard features and 9 $\Delta\eta_0$ stability differences (`SCHEMA_45`). Stage-0 Gate 2 excludes 3 `SCHEMA_48` joint $H_1$ `delta_rho_lam1` terms so `36 + 9 = 45` features are used.

### 3.6 Proposition 1 & Pre-Registration Pure-Python Verification

**Proposition 1 (Structural Invariance, Cloud-Local Separation, & Non-Factorizability).** For every eligible document `x` (`|C|, |F| >= 28`):
1. *Zero Cardinality Leakage:* With fixed cardinalities $|U_C|, |U_F|$ and $|U|$ equal to 16, 16 and 32 respectively, and common subcloud budget $B_{\mathrm{sub}} = 10$, neither document length nor POS proportion can leak into Betti-0 or MST edge number.
2. *Exact Group & Monotone-Scale Invariance:* For all orthogonal matrix $Q \in O(d)$, positive scaling $\alpha > 0$ such that $`\alpha \|v_i\|_2 \ge 10^{-12}`$, and cloudwise translation $b_V \in \mathbb{R}^d$, the transformation $H_V \to \alpha H_V Q^\top + \mathbf{1} b_V^\top$ does not alter $D_V^{(\ell)}$, `SRTD-lite`, $\Lambda_k$ and the efficiency $\eta_k$ (which remains in `[0, 1]`). Further, $\tau_{\mathrm{NTS}}$ is invariant to any strictly increasing function $D' \to g(D')$.
3. *Strict Cloud-Local Separation from Mean-Pooled `CPI-E`:* Since the mean $\mu_V$ is subtracted per cloud $V$, a strict ambient translation can be induced $`H'_{U_C} = H_{U_C} + \mathbf{1} \Delta\mu_C^\top`$. This results in non-zero `CPI-E` translation and perfect zero topological and metric shears of $U_C$. Alternatively, any internally reconfigured zero-mean $`H''_{U_C} = H_{U_C} + E`$ ($\sum_i E_i = 0$) results in no change in ambient translation but ensures strictly positive values for $\tau_{\mathrm{NTS}}$ and $\sigma_{\mathrm{SRTD}}$.
4. *Non-Factorizability Through 1D Causal Token Probabilities:* Overall, TOPOSHEAR cannot be expressed in terms of autoregressive token transition probabilities $p_{\mathrm{AR}}(w_t \mid w_{<t})$.

Clause 3 was prescient. By design, mu_V subtraction eliminates strict ambient translation, but maintains internal reconfiguration. We demonstrate in Section 5.3 that AI composition predominantly occurs in ambient strict translation (CPI-E) and that the translation-robust internal channels (TOPOSHEAR and Metric-Shear-Only) are effectively equivalent to noise.

Prior to finalizing our methodology, all mathematical and null-packaging invariants successfully completed a 10,000 trial, 5-regime pure Python Monte-Carlo simulation (2,000 trials per regime, seed = 20261206) and 200 trial metric and TDA unit validation tests (Table 3).

| Pre-Registered Mathematical / Null Invariant | Verified Local Result (`seed = 20261206`) | Target | Status |
|---|---|---|---|
| **Coupled 50/50 `Null-A` (`s_C ~ 5±1`, `s_F = 10 - s_C` exact)** | `100.00%` exact-10 (`2,000/2,000`) across all 5 regimes (Std BPE `[28..120]`, Floor `28`, Disjoint `>= 31`, Sci Abs `[28..120]`, Sci Abs Floor `28`) | `>= 99%` | **PASS** |
| **Coupled `Null-A` Overlap & POS Balance** | Std BPE `[28..120]`: `C_sub = 50.05%`, `jacc_union = 0.0025`, `ov_C = 0.1%`, `ov_F = 1.1%`, `inter_J = 0.117`; Disjoint `>= 31`: `ov_C = 0.0%`, `ov_F = 0.0%`, `jacc_union = 0.0000`; Floor `28`: `jacc_union = 0.1313` (`ov_F = 54.7%`) | Logged & `0%` on `[31..120]` | **PASS** |
| **Adaptive `Null-B` Crash-Free Rate** | `100.00%` (`2,000/2,000`); full `m_B = 10` on `91.0%` (`100%` for `\|C\| >= 38`) | `100%` | **PASS** |
| **Adaptive Quartile Imbalance** | Mean `quartile_imbalance = 0.0013` | Near `0` | **PASS** |
| **Kahan Geodesic Zero Diagonal & Group Invariance** | `max\|D[i,i]\| = 0.000e+00`; $O(d) \times \mathbb{R}_{>0} \times \mathbb{R}^d$ max error `1.543e-12` over $\alpha \in [10^{-4}, 10^4]$ | `<= 1e-11` | **PASS** |
| **Cloud-Local $\mu_V$ Separation ($`\lVert \Delta\mu_C \rVert = 2.0`$)** | `max err = 2.220e-16`; `0` MST rank inversions | `<= 1e-14` | **PASS** |
| **Exact VR Stability Bound $\eta_0$ (200 trials)** | `max eta_0 = 1.000000` (strictly in `[0, 1]`) | `<= 1.0` | **PASS** |
| **`SRTD-lite` Alg. 4 `copy(SubTree)` + `break` (200 trials)** | Exact `15` bars (`n_0 - 1`), `max_diff = 0.000e+00` vs. union-find, `max_asym = 0.000e+00`, `self_zero = 0.000e+00` (`120` spurious bars confirmed without `break`) | Exact `n_0 - 1` | **PASS** |
| **Laplace $\tau_0 = 0.02$ on 0-vs-1 MST Swap (`q = 0.00357`)** | `+22.00` (raw `1e-12`) compressed to `+0.1643`; no-op exact `0.0` | Bounded | **PASS** |

---

## 4. Experimental Setup & Pre-Registered Statistical Protocol

### 4.1 Canonical Open-Access Spine & Component-Disjoint Stage-0 Pilot

All data sources are publicly available and confirmed using either Hugging Face or HTTP hash validation. No unstructured text is logged within Git. Only structure-preserving manifest files (data/spine_manifest.parquet and results/stage0_pilot_manifest.parquet) which catalogue text identifiers, SHA-256 hashes and metadata, along with deterministically assigned vertex and mask indices are stored in Git.

Pipeline B0.2a ingested all 5,615,820 lines of liamdugan/raid train.csv (865cac741884) (113 x 50,000 line batches), using `< 3.5 GB` RAM, `0` pairwise source overlap. Pipeline B0.2b then analyzed 18,153 non-RAID lines (DetectRL-X cab73b0b0178, W&I+LOCNESS v2.1, ELLIPSE, PERSUADE 2.0 e46574c188a8, MAGE 342663f0a2b7). Union-find was used to identify and remove duplicate connected-components (removing 6 bridging lines). Two fully non-overlapping outputs were produced:

1. **Canonical Pre-Generated Spine (`data/spine_manifest.parquet`, `6,397` rows):** 3,748 RAID (998 dev_fit, 1,400 calib, 798 human native components and 1,200 eval_raid; 150 slice3 original), 1,200 DetectRL-X (deepseek-v3, gemini-2.5-flash, gpt-4o, qwen-max, 150 pairs each), 450 W&I+LOCNESS (200 un-edited, 200 native edited and 50 native LOCNESS), 350 ELLIPSE, 249 PERSUADE 2.0 (100 human, 99 ELL, 50 slice3 original), and 400 MAGE. Full-spine Stage-1 generation (`1,200` fresh 5-family/EASE/2D-edited passages) and Stages 2–4 extraction were gated on Stage 0 and halted cleanly when `NO_GO_HONEST_NEGATIVE_PIVOT` triggered.
2. **Component-Disjoint Stage-0 Pilot (`results/stage0_pilot_manifest.parquet`, `897` eligible rows):** Enforces `comp(Stage0_pilot) ∩ (comp(calib) ∪ comp(final_eval)) = ∅` (`0` leaks).
   - **Pilot RAID Evaluation Pool (`<!-- claim:n_pilot_raid_docs -->698<!-- /claim -->` docs across `437` connected components):** 298 human native (298 components) + 200 pristine AI (`pilot_raid_none`) + 200 AI adversarial (63 paraphrased, 72 synonymized, 65 article deleted; `192` positive components total).
   - **Pilot ESL Pool (`<!-- claim:n_pilot_esl_docs -->199<!-- /claim -->` docs, strictly excluded from OOF fitting):** 99 ELLIPSE + 50 raw learner W&I+LOCNESS essays (total 149 raw ESL) + 50 W&I+LOCNESS paired native-edited counterparts (`50` raw/edited pairs).

### 4.2 Evaluated Encoders & Stage-0 Baseline Suite (`20` Detectors)

Stage 0 executed `20` detectors across identical documents on NVIDIA T4, L4, and A100-SXM4-40GB GPUs:
- **Counterfactual Topology & Mechanistic Models (Bidirectional Encoders):** We processed `answerdotai/ModernBERT-large` (`45bb4654a4d5`, `B0.4`) through `6` deterministically initialized shards aggregated into `897` rows (`4,631.7 s` total shard wall time) and `FacebookAI/roberta-large` (`722cf37b1afa`, `B0.5`) on T4 (`2,880.0 s`, `897` rows). Both models performed `[MASK]` deletion (`SCHEMA_45`, `Core-36`, `TOPOSHEAR-ZS-0`), smooth Gibbs MLM imputation and Study-4 POS-centroid CPI-E (54-dimensions). They also performed Metric-Shear-Only (15-dimensions) and Null-B (18-dimensions). ModernBERT-large additionally conducted Random-POS Bipartition Null and Single-Subword-Only (`m = 10`, enforcing `f = 1` on `ModernBERT-large`) baseline analysis.
- **Static Geometric & Intrinsic Dimension Baselines (`B0.3`):** Study-1 Static Persistence Homology (15 fixed content/function/joint `H_0`/`H_1` persistence summaries) on `FacebookAI/roberta-base` (`e2da8e2f811d`, extracted at `layer_idx = 9`). Global PHD (Tulchinskii et al., 2023; `min_points = 24`, `n_subsamples = 7` in `scripts/colab/common.py`, aligned to `src/toposhear/baselines.py`'s `ambient_dim` fallback when `1 - slope <= 1e-6`, vs. reference library `min_points = 16, point_jump = 4`) was calculated for both `roberta-base` (`layer_idx = 9`, mean `8.4769`) and `ModernBERT-large` (mean finite `2.4572`, `60/897` non-finite -> `1024.0` fallback) to ensure identical backbones (`970.19 s` on A100).
- **Late-2026 1D Causal-LM Baselines (`B0.3`, `257.27 s` on T4):** Conducted on frozen `Qwen/Qwen2.5-1.5B` (`8faed761d45a`) and `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4c`). Methods included `DivEye` (9 OOF L2-regularized logit-based diversity measures of raw surprisal: mean, std, skewness, kurtosis, mean abs/std first-diff, mean abs second-diff, IQR, and histogram entropy in `scripts/colab/common.py`, vs. variance/signed-diff moments in `src/toposhear/baselines.py`), `Fast-DetectGPT`, `Binoculars`, `LAPD` (parity-verified `diff = 0.0` against upstream code), length-1 `CPD (k = 1)` (strictly BASE `Qwen2.5-1.5B`, `add_special_tokens = False`, `position_id = 0`, `bos_token = None`) and `RelPPR` (exact interior-maxima prominence equation on `Qwen2.5-1.5B` pair, oriented as `inst / base` in `b0_3_pilot_lm.py` vs. reciprocal `base / inst` in `src/toposhear/baselines.py`).

### 4.3 Cluster-Valid Statistical Protocol & Confound-Control Locks

All p-values, confidence-intervals and decision thresholds were stratified by union-find component_id (437 groups in RAID pilot):
- **Empirical Native Operating Thresholds:** Final 1% and 5% decision thresholds (`tau_1%` and `tau_5%`) were determined as native human pilot document empirical quantiles (`n_calib = 298`). These resulted in an actual native false positive rate of 1.01% (95% CP CI `[0.21%, 2.91%]`) and 5.03% (95% CP CI `[2.84%, 8.17%]`) for `k_1% = 3` and `k_5% = 15` respectively. Main decision performance indicators are AUROC, AUPRC, standardized partial AUROC (`sAUC@1%`), `TPR@1%FPR`, `TPR@5%FPR`, 15-bin ECE (debiased), Brier and score ceiling attainment (`> 0.999` or `< 0.001`).
- **Clustered Inference:** All pairwise AUROC testing was completed using Obuchowski (1997) grouped DeLong testing. Pairwise confidence intervals and Delta `sAUC@1%` testing were undertaken using component-group bootstrap sampling (`B = 2,000`, `seed = 20261206`). No singleton class resamples were generated for any model (`0.0%`).
- **Tier-A Confound Residualization & Freedman-Lane Permutation:** Let `s(x)` be an out-of-fold model logit value with 1 degree of freedom. Let $Z_{\mathrm{Tier\text{-}A}}$ indicate the document-level 7-confound set (`word_count`, `subword_count`, `pos_ratio`, `fertility`, `masked_surprisal`, `doc_ppl`, and `quartile_imbalance`). Using 5-fold component GroupKFold ridge Generalized Additive Modeling cross-validation, we calculate a confound-removed AUROC and derive $s_\perp(x) = s(x) - \hat{E}^{(-k)}[s \mid Z_{\mathrm{Tier\text{-}A}}]$.

```math
\mathrm{AUROC}_{\mathrm{res,Tier-A}} = \mathrm{AUROC}\!\Big(s(x) - \hat{E}_{\mathrm{ridge-GAM}}^{(-k)}\!\big[s \mid Z_{\mathrm{Tier-A}}\big],\; Y\Big)
```

We fit the 3-parameter logistic model:

```math
\mathrm{logit}\,P(Y = 1 \mid Z_{\mathrm{Tier\text{-}A}}, x) = \alpha_0 + \alpha_1 \hat{\eta}_0^{(-k)}(Z_{\mathrm{Tier\text{-}A}}) + \beta s(x)
```

Cluster-robust sandwich Wald testing (`p_Wald`) and Freedman-Lane covariate-adjusted cluster permutation testing (`p_perm`; shuffling $s_\perp$ by component group; maintaining `Z`–`Y` correspondence) were used. 2,000 and 1,000 replicates were performed for primary `TOPOSHEAR-LR` and mechanistic baselines respectively. An Intersection-Union Test `p_IUT = max(p_Wald, p_perm)` was used as a conservative test of significance.
- **Budget-Canceling `18`-Dim `Null-B` Attribution:** For each of the 3 depths and the 3 0D operators (each with specific $\tau_{0,\phi}$ values: 0.02, 0.05 and 0.05) and both sub-clouds $V$ within $U_C$ and $U_F$ we generate:

```math
\mathbf{r}_{\mathrm{Null\text{-}B}}(x) = \left(\log\!\frac{\tau_\phi^{(\ell)}(V \mid M_{C,\mathrm{hi}}) + \tau_{0,\phi}}{\tau_\phi^{(\ell)}(V \mid M_{C,\mathrm{lo}}) + \tau_{0,\phi}}\right)_{\ell \in \mathcal{L},\; \phi,\; V \in \{U_C, U_F\}} \in \mathbb{R}^{18}
```

A 5-fold component-GroupKFold ridge regression estimates OOF variance explained ($R^2_{\mathrm{Null-B}}$) and `Null-B`-residualized AUROC.
- **Stage-0 Kill-Gate & Binding Pivot:** Four gates regulate progression to Stages 1-4 and the M=12 Holm-Bonferroni confirmatory set (C1-C12). Gate 0 (integrity, attrition and temporal), Gate 2 (sub-gate of H_1), Gate 3 (pilot AUROC ≥ 0.72, +0.12 or more compared to Random-POS Null, Tier-A confound-removed AUROC ≥ 0.58 and p_wald < 1e-3 and Null-B R^2 < 0.85) and Gate 4 (simultaneously, AUROC ≥ +0.03 greater than Study-1 Static PH and sAUC@1% ≥ +0.010 greater than both Study-4 CPI-E and Metric-Shear-Only). If Gate 3 or 4 is not passed, all outputs are permanently sequestered and Honest Negative & Mechanistic Deconstruction is automatically enacted.

---

## 5. Results

### 5.1 Stage-0 `B0.1` Smoke & Gate-0 Integrity, Attrition, and Fluency Audits

All foundational and data quality requirements were successfully fulfilled. Burst `B0.1` (`manifests/b0_1_smoke.json`, `122.69 s` on NVIDIA Tesla T4, PyTorch `2.14.1+cu130`, Transformers `5.24.0`) successfully executed all 8 infrastructure and contractual modules. Exact `480`/`508` subword clipping was achieved (349 words = 480 RoBERTa / 421 DeBERTa subwords). DeBERTa-v3-large used automatic `fp32` + `eager` fallback on T4 (all_finite = true). falcon-7b confirmed meta-device compatibility (6,921,720,704 parameters, 0.706s) (avoiding 2 outdated/CoreML templates). CPD (k=1) accepted length-1 input_ids in [12, 1] format (bos_token = null). LAPD was validated for upstream consistency (diff = 0.0). EASE top-20 filtering was applied. SRTD-lite demonstrated precise 0.0 union-find discrepancy. TDA smoke latency ran in `4.068 ms/doc`.

Second, Gate 0 across `B0.2a`, `B0.2b`, `B0.3`, `B0.4`, and `B0.5` passed **100%** of pre-registered integrity, leakage, attrition, timing, and fluency locks (Table 4).

| Gate-0 Verification Check | Pre-Registered Requirement | Verified On-Disk Measurement | Status |
|---|---|---|---|
| **Component & Split Leak Audit (`B0.2b`)** | `0` split leaks; `0` pilot-vs-calib/eval leaks; `0` source-label violations | `0` component leaks; `0` pilot/calib/eval leaks; `0` label determinism violations (`6` bridge rows removed) | **PASS** |
| **Shallow-Shortcut Guard (`B0.2b`)** | Shallow logistic AUROC `< 0.99` on every split | `dev_fit 0.8199`, `calib 0.8211`, `eval_raid 0.8151`, `detectrl_x 0.9276`, `mage 0.5891`, `stage0_pilot_raid 0.8384` | **PASS** |
| **RAID Clean vs. Article-Deletion Attrition** | Retention gap `<= 10 pp` | Clean `92.78%` vs. `article_deletion` `91.56%` -> gap **`1.22 pp`** (`0.0122`) | **PASS** |
| **`W&I+LOCNESS` CEFR Attrition Funnel** | CEFR A joint-pair retention `>= 70%` | CEFR A **`82.31%`** (`1,177/1,430`), B `99.36%` (`1,093/1,100`), C `99.74%` (`768/770`), Native N `100.0%` (`50/50`) | **PASS** |
| **`DetectRL-X` Preamble Strip Audit** | Identical regex across classes; `0` post-strip courtesy hits | Pre-strip hits: `4` AI (`0.067%`), `7` Human (`0.117%`); post-strip courtesy: **`0` AI / `0` Human** | **PASS** |
| **Coupled `Null-A` & Single-Subword Spine Stats** | `>= 99%` exact-10; logged overlaps & coverage | `100.0%` exact-10 on spine & pilot; `98.98%` strict `ov_C = ov_F = 0` (`ov_C = 0.052%`, `ov_F = 0.308%`); `100.0%` single-subword `m = 10` across all `16` strata | **PASS** |
| **No-Op & Per-Encoder Budget Audit (`B0.4`/`B0.5`)** | `noop_max_delta <= 1e-12`; budget logged | `noop_max_delta = 0.0`; `ModernBERT-large` `m_sub_mc = 10.200`, `m_sub_mf = 9.858`; `RoBERTa-large` `10.145` / `9.860` | **PASS** |
| **Pure TDA Runtime (`B0.4` `ModernBERT-large`)** | Single-pair median `<= 10 ms/doc` | Single-pair mid-layer TDA median **`<!-- claim:stage0_kill_gate_report.gates.gate0_integrity_attrition.tda_median_ms_per_doc -->3.401<!-- /claim --> ms/doc`** (mean `3.556 ms`, shard range `3.312–3.861 ms`; TDA+geodesic `16.715 ms`; full 3-layer × 10-variant + `Null-B` + controls median `1,173.7 ms/doc` `MB-L` / `1,277.6 ms/doc` `RoB-L`) | **PASS** |
| **Fluent Gibbs `MLM-Infill` PPL Parity (`Qwen2.5-1.5B`)** | Logged fluency audit across `M_C` and `M_F` | `n = 103` audited docs (`6` shards): mean PPL `13.935` (orig) -> `15.198` (`M_C`, weighted median ratio **`1.114x`**, `+0.930`) / `16.395` (`M_F`, ratio **`1.182x`**, `+2.041`) | **PASS** |

Gate 0 rules out pipeline bugs as a cause of the empirical null. Subword budgets hit `10.200` / `9.858` cleanly, no-op drift stayed at exact zero, the single-pair mid-layer TDA micro-benchmark ran in `3.401 ms/doc` (with full 3-layer multi-variant extraction taking `1,173.7 ms/doc` on `ModernBERT-large` and `1,277.6 ms/doc` on `RoBERTa-large`), and Gibbs `MLM-Infill` generated fluent in-distribution text with perplexity within `1.11x–1.18x` of base `Qwen2.5-1.5B`.

### 5.2 Pre-Registered Stage-0 Kill-Gate Verdict (`NO_GO_HONEST_NEGATIVE_PIVOT`)

Having validated Gate 0, we then assessed Gates 2-4 on the `698` RAID pilot documents (the `199` ESL pilot documents were strictly OOF-fit excluded). Fully transparently, Table 5 details the precise Stage-0 kill-gate assessor (`scripts/colab/b0_4_5_pilot_topo.py --eval-only`) which implemented an outer 5-fold component-GroupKFold (`seed = 20261206`) with an inner row-level 80/20 regularization split (`seed = 20261206 + val_idx[0]`, maximizing AUROC) and is stored in `results/stage0_kill_gate_report.json`. It also specifies the Stage-5 component-GroupKFold aggregator (`scripts/run_stage5_analysis.py`) which used outer 5-fold component-GroupKFold (`seed = 20261206`, `doc_id`-sorted) with inner 3-fold component-GroupKFold regularization optimization (`n_in = min(3, pos_c, neg_c)`, `seed = 20261206 + 37 + fold_idx`, minimizing log-loss) alongside `B = 2,000` paired cluster bootstraps and 2,000 Freedman-Lane permutations. Results are archived in `results/stage5_summary.json`.

| Stage-0 Gate | Pre-Registered Pass Threshold | Stage-0 Gate Evaluator (Outer 5-Fold GroupKFold + Inner Row-Level `80/20`, `seed = 20261206`) | Stage-5 Synthesis (Outer 5-Fold + Inner 3-Fold GroupKFold, `seed = 20261206`) | Verdict |
|---|---|---|---|---|
| **Gate 0: Integrity & Attrition** | `0` leaks, shallow `< 0.99`, CEFR A `>= 70%`, gap `<= 10 pp`, TDA `<= 10 ms/doc`, `noop = 0` | All passed (`3.401 ms/doc` single-pair, CEFR A `82.31%`, gap `1.22 pp`, `0` leaks, PPL parity `1.114x / 1.182x`) | Identical locked Gate-0 report | **PASS** |
| **Gate 2: Joint `H_1` Sub-Gate** | `PD_1` empty `<= 30%` **AND** beats Random-POS (`p < 0.01`) | `H_1` empty rate **`0.14%`** (`<= 30%`), yet `H_1` AUROC **`0.4970`** (`p = 0.9271` vs. Random-POS) -> `keep_h1 = False` | Locked **`SCHEMA_45`** (`3` `delta_rho_lam1` columns dropped) | **FAIL -> DROP (`SCHEMA_45`)** |
| **Gate 3: Separability & Tier-A Confounds** | `AUROC >= 0.72`, `>= +0.12` vs. Random-POS, Tier-A res `>= 0.58` (`p_wald < 1e-3`), `Null-B` $R^2 < 0.85$ | `TOPOSHEAR-LR` AUROC **`<!-- claim:stage0_kill_gate_report.gates.gate3_separability_confounds.auroc_toposhear -->0.4762<!-- /claim -->`** (`sAUC@1% = 0.0000`), Random-POS `0.5203` (`Delta = -0.0441`), Tier-A res **`0.4766`** (`p_wald = 0.4201`, `p_perm = 0.4416`), `Null-B` $R^2 = -0.0174$ (res `0.4745`) | `TOPOSHEAR-LR` AUROC **`<!-- claim:detectors.TOPOSHEAR-LR.splits.pilot_raid_oof.auroc -->0.5022<!-- /claim -->`** `[0.4554, 0.5473]` (`sAUC@1% = 0.0083`, `TPR@1% = 1.25%`), Random-POS `0.5322` (`Delta = -0.0299`), Tier-A res **`<!-- claim:confounds_and_nulls.tier_a_pooled.auroc_res_tier_a -->0.5032<!-- /claim -->`** (`p_wald = 0.7182`, `p_perm = 0.6982`), `Null-B` $R^2 =$ `<!-- claim:confounds_and_nulls.null_b_all.r2_null_b_oof -->-0.0198<!-- /claim -->` (res `0.5024`) | **FAIL** |
| **Gate 4: Mechanistic Lift (AND)** | `>= +0.03` AUROC vs. Static PH **AND** `>= +0.010` `sAUC@1%` vs. `CPI-E` & `Metric-Shear` | vs. `Study-1 Static PH` (`0.8013`): `Delta = -0.3251`; vs. `CPI-E` (`sAUC = 0.0033`): `-0.0033`; vs. `Metric-Shear` (`sAUC = 0.0017`): `-0.0017` | vs. `Study-1 Static PH` (`0.8051`): `Delta = -0.3029` (`p = 5.84e-27`); vs. `CPI-E` (`0.6354`, `sAUC = 0.0291`): `Delta sAUC = -0.0208`; vs. `Metric-Shear` (`0.4939`, `sAUC = 0.0033`): `Delta sAUC = +0.0050` (`p = 0.772`) | **FAIL** |
| **Secondary Diagnostics** | Sanity checks (`Core-36`, `Single-Subword`, `Infill`, `RoBERTa-large`) | `Core-36 = 0.4492`; `Single-Subword = 0.4965`; `MB-L Infill = 0.5678`; `RoB-L [MASK] = 0.5754`, `Infill = 0.4552` | `Core-36 = 0.4854`; `Single-Subword = 0.5026`; `MB-L Infill = 0.5341`; `RoB-L [MASK] = 0.5803`, `Infill = 0.4599` | **NO-GO CONFIRMED** |

Why is there a 0.026 AUROC difference (0.4762 and 0.5022) between these two assessors? Differences in selection of the inner L2 regularization hyperparameter $`C \in \{0.01, 0.1, 1.0, 10.0\}`$ (outer 5-fold component-GroupKFold `seed = 20261206` with inner row-level 80/20 split `seed = 20261206 + val_idx[0]` versus inner 3-fold component-GroupKFold `seed = 20261206 + 37 + fold_idx`), within a 45-feature linear probe which has no authentic author signal, perturb out-of-fold predictions around the mean by one standard error (`SE = 0.0225`) from `0.5000`. Both analysis workflows independently reach an identical conclusion: `TOPOSHEAR-LR` is at chance level, and breaches Gates 2, 3 and 4, thus initiating `NO_GO_HONEST_NEGATIVE_PIVOT`. Importantly, despite the vast majority (99.86%) of `|U| = 32` 1D persistence diagrams (`PD_1`) being non-empty (only 0.14% empty), they contain no author information (`0.4970`, `p = 0.927` vs. Random-POS).

### 5.3 Central Discovery: The Three-Tier Geometric Deconstruction

Extracting static topology, first-order ambient centroid movement, metric shearing, and vertex-aligned persistent homology, from a shared encoder forward pass, illuminates why prior research has yielded divergent findings on representation space analysis. All 12 geometries for ModernBERT-large, RoBERTa-large and roberta-base, together with each model's Tier-A confound resistance, are detailed in Figure 1 and Table 6, while Table 7 breaks down top univariate features.

![Mechanistic decomposition comparing global AUROC and low-FPR sAUC@1% across all 12 geometric models on the Stage-0 pilot](../figures/fig1_mechanistic_decomposition.png)
*Figure 1. Mechanistic decomposition of geometric and topological detectors on the Stage-0 RAID pilot (`n = 698`, 5-fold component-GroupKFold OOF, 95% paired component-cluster CIs from `B = 2,000` bootstraps). Panel A (global AUROC) and Panel B (low-FPR `sAUC@1%`) separate three distinct regimes: Tier-0 static global geometry (`Study-1 Static PH 0.805`, `PHD roberta-base 0.706`), Tier-1 first-order ambient centroid rigidity (`Study-4 CPI-E RoBERTa-large 0.827`, `ModernBERT-large 0.635`), and Tier-2 translation-invariant internal metric/topological shear (`TOPOSHEAR-LR` and `Metric-Shear-Only`, all clustering around chance `0.460–0.580`).*

| Detector Key | Geometric Tier & Backbone | AUROC | 95% Cluster CI | sAUC@1% | TPR@1% | Tier-A Res. AUROC | Tier-A $R^2$ | Tier-A $p_{\mathrm{Wald}}$ / $p_{\mathrm{perm}}$ |
|---|---|---:|---|---:|---:|---:|---:|---|
| `Study1-Static-PH` | Tier 0: Static PH (`roberta-base`) | `0.8051` | `[0.7670, 0.8394]` | `0.1731` | `21.25%` | `0.5176` | `0.6137` | `0.0040` / `0.0509` |
| `PHD-roberta-base` | Tier 0: Static ID (`roberta-base`) | `0.7063` | `[0.6679, 0.7445]` | `0.1374` | `15.50%` | N/A | N/A | Genre `\|d\| = 0.721` |
| `PHD-ModernBERT-large` | Tier 0: Static ID (`ModernBERT-L`, `60/897` `NaN` -> `1024.0`) | `<!-- claim:detectors.PHD-ModernBERT-large.splits.pilot_raid_oof.auroc -->0.5667<!-- /claim -->` | `[0.5265, 0.6061]` | `<!-- claim:detectors.PHD-ModernBERT-large.splits.pilot_raid_oof.sauc_1pct -->0.0758<!-- /claim -->` | `<!-- claim:detectors.PHD-ModernBERT-large.splits.pilot_raid_oof.tpr_1pct -->8.75%<!-- /claim -->` | N/A | N/A | Genre `\|d\| = 0.159` (finite) |
| `Study4-POS-Centroid-CPI-E-RoBERTa-large` | **Tier 1: Ambient Centroid (`RoB-L`)** | **`0.8270`** | **`[0.7959, 0.8566]`** | **`0.1644`** | **`24.75%`** | **`0.5724`** | `0.4319` | **`2.55e-5` / `0.0020`** |
| `Study4-POS-Centroid-CPI-E` | Tier 1: Ambient Centroid (`MB-L`) | `0.6354` | `[0.5894, 0.6788]` | `0.0291` | `4.25%` | `0.5353` | `0.0560` | `0.4889` / `0.5604` |
| `TOPOSHEAR-LR` | Tier 2: Internal TDA (`MB-L [MASK]`) | `0.5022` | `[0.4554, 0.5473]` | `0.0083` | `1.25%` | `0.5032` | `-0.0068` | `0.7182` / `0.6982` |
| `TOPOSHEAR-LR-MLM-Infill` | Tier 2: Internal TDA (`MB-L Infill`) | `0.5341` | `[0.4912, 0.5795]` | `0.0066` | `1.50%` | N/A | N/A | DeLong vs. MASK `p = 0.321` |
| `Metric-Shear-Only` | Tier 2: Internal Metric (`MB-L`) | `0.4939` | `[0.4529, 0.5374]` | `0.0033` | `1.00%` | `0.5126` | `-0.0229` | `0.4137` / `0.3706` |
| `TOPOSHEAR-LR-RoBERTa-large` | Tier 2: Internal TDA (`RoB-L [MASK]`) | `0.5803` | `[0.5385, 0.6209]` | `0.0183` | `2.00%` | `0.5144` | `0.0304` | `0.7361` / `0.6454` |
| `TOPOSHEAR-LR-RoBERTa-large-Infill` | Tier 2: Internal TDA (`RoB-L Infill`) | `0.4599` | `[0.4202, 0.4997]` | `0.0174` | `2.50%` | N/A | N/A | DeLong vs. MB-L `p = 0.168` |
| `Metric-Shear-Only-RoBERTa-large` | Tier 2: Internal Metric (`RoB-L`) | `0.5703` | `[0.5291, 0.6127]` | `0.0191` | `3.25%` | `0.5074` | `0.0263` | `0.7912` / `0.7223` |
| `Random-POS-Null` | Matched-Null Control (`MB-L`) | `0.5322` | `[0.4890, 0.5749]` | `0.0033` | `0.75%` | N/A | N/A | DeLong vs. TS `p = 0.334` |

*(Note: Table 6 displays TOPOSHEAR-LR's Tier-A residualization from the initial 2000-perm confounds_and_nulls.tier_a_pooled analysis [0.5032, p_wald = 0.7182, p_perm = 0.6982]. The 1000-perm mechanistic comparison table shares the same null value [0.5020, p_wald = 0.7545, p_perm = 0.7552]. TOPOSHEAR-LR-RoBERTa-large provides 0.5144, p_wald = 0.7361 in the mechanistic table, and 0.5170, p_wald = 0.7062 in cross-backbone diagnostics.)*

Three distinct physical regimes emerge from Table 6:

**Tier 0: Static Global Scale and Density (`Study-1 Static PH`, `PHD`).** While raw Study-1 Static PH (0.8051, sAUC@1% = 0.1731) and PHD-roberta-base (0.7063) both perform well, Tier-A residualization erodes this performance. Seven low level statistics explain 61.4% ($R^2 = 0.6137$) of Study-1 Static PH's out-of-fold variability. Consequently, its label-free residualized AUROC falls to 0.5176 from 0.8051 (p_perm = 0.0509, p_iut = 0.0509). Study-1 Static PH performs extremely poorly at both fairness and perplexity assessment – showing 6.04% ESL FPR@1% (9/149), with a one-sided 95% CP upper bound of 10.30% (rising to 12.0% on W&I raw). It also scores at chance (0.5458) on Iso-PPL AUROC. Global PHD (roberta-base) is strongly genre-confounded (|d| = 0.721). Transferring PHD to `ModernBERT-large` yields `<!-- claim:confounds_and_nulls.phd_modernbert_large_non_finite.n_nan_total -->60<!-- /claim -->/897` (`6.69%`: `47/698` RAID `6.73%`, `13/199` ESL `6.53%`) non-finite slope estimates (`1 - slope <= 1e-6`), handled via the `ambient_dim = 1024.0` fallback (`AUROC = 0.5667`, `sAUC@1% = 0.0758`, `TPR@1% = 8.75%`, `TPR@5% = 14.50%`, `FPR@1% = 1.01%`), while finite-only evaluation (`n = 651`) gives `AUROC = <!-- claim:confounds_and_nulls.phd_modernbert_large_non_finite.finite_only_raid.auroc -->0.5801<!-- /claim -->`, `sAUC@1% = <!-- claim:confounds_and_nulls.phd_modernbert_large_non_finite.finite_only_raid.sauc_1pct -->0.0806<!-- /claim -->`, and `TPR@1% = <!-- claim:confounds_and_nulls.phd_modernbert_large_non_finite.finite_only_raid.tpr_1pct -->9.41%<!-- /claim -->`.

**Tier 1: First-Order Ambient Centroid Rigidity (`Study-4 POS-Centroid CPI-E`).** Importantly, allowing clouds' ambient movement (carried out prior to mu_V deduction) reverses this. `Study-4 CPI-E` attains a good raw AUROC score of 0.8270 (95% CI `[0.7959, 0.8566]`) on `RoBERTa-large`. It also holds a solid sAUC@1% value of 0.1644 and TPR@1% of 24.75%. It also has a highly significant Obuchowski DeLong z-score of -11.50 (p = 1.40e-30 vs. TOPOSHEAR-LR). Study-4 CPI-E is the sole geometry in the benchmark to resist Tier-A confound residualization. Even after excluding 43.2% low level variation ($R^2_{\mathrm{Tier\text{-}A}} = 0.4319$), its label-free residualized AUROC remains robustly at 0.5724 (beta = 0.453, z_wald = 4.21, p_wald = 2.55e-5, Freedman-Lane p_perm = 0.0020). Further, it has a minimal `1.34%` pooled raw ESL FPR@1% (`2/149`, one-sided 95% CP upper bound `4.16% <= 5.0%`), a negligible (0.0 pp) native edit displacement and 0.7044 Iso-PPL AUROC. Although CPI-E continues to outperform TOPOSHEAR-LR significantly on raw AUROC (0.6354 vs. 0.5022, p = 1.92e-5) for ModernBERT-large, its reduced raw impact is not enough to resist Tier-A residualization (0.5353, p_wald = 0.4889).

Univariate feature decomposition (`centroid_rigidity_diagnostics`, Table 7) reveals the exact mechanism behind Tier-1 separation: **ambient centroid rigidity**.

| Backbone & Top Univariate Feature | Subfamily / Mask | Dir-AUROC | Cohen's `d` (AI − H) | AI Mean ± SD | Human Mean ± SD | Mechanistic Reading |
|---|---|---:|---:|---:|---:|---|
| **`RoBERTa-large`: `cpie_ratio_f_l70_UC`** | `ratio` / `M_F` -> `U_C` | **`0.7468`** | **`-0.870`** | `0.950 ± 0.256` | `1.179 ± 0.274` | AI content centroid shifts *less* than matched null when function words are masked. |
| **`RoBERTa-large`: `cpie_ratio_f_l70_U`** | `ratio` / `M_F` -> `U` | **`0.7370`** | **`-0.869`** | `0.982 ± 0.224` | `1.180 ± 0.233` | Same rigid function-masking ratio across full `U = 32` observer cloud at `l70`. |
| **`RoBERTa-large`: `cpie_ratio_f_l90_UC`** | `ratio` / `M_F` -> `U_C` | `0.7105` | `-0.704` | `0.978 ± 0.303` | `1.190 ± 0.297` | Function-masking rigidity persists through late layer `l90` (`L22`). |
| **`RoBERTa-large`: `cpie_cos_c_l70_U`** | `cos` / `M_C` -> `U` | `0.6919` | `+0.709` | `0.0029 ± 0.0018` | `0.0018 ± 0.0009` | Under content masking, AI shows slightly larger raw cosine drift (`ratio` vs. `cos` asymmetry). |
| **`ModernBERT-large`: `cpie_cos_c_l90_UC`** | `cos` / `M_C` -> `U_C` | **`0.6886`** | `-0.248` | `0.0130 ± 0.0236` | `0.0205 ± 0.0369` | Rigid AI centroid under content masking (AI lower cosine shift). |
| **`ModernBERT-large`: `cpie_cos_f_l90_UC`** | `cos` / `M_F` -> `U_C` | **`0.6848`** | `-0.271` | `0.0126 ± 0.0197` | `0.0199 ± 0.0345` | Nearly identical isotropic rigidity under function masking (`0.6886` vs. `0.6848`). |
| **`ModernBERT-large`: `cpie_cos_c_l70_UC`** | `cos` / `M_C` -> `U_C` | `0.6802` | `-0.300` | `0.0358 ± 0.0472` | `0.0535 ± 0.0718` | Consistent isotropic rigidity across `l70` (`L20`) and `l90` (`L26`). |
| **`ModernBERT-large`: Top `TOPOSHEAR` (`w4_l90_srtd`)** | Internal TDA (`SCHEMA_45`) | `0.5678` | `-0.165` | `-0.051 ± 0.848` | `+0.084 ± 0.785` | Weakest tail noise; mean univariate dir-AUROC across `45` dims = `0.5240`. |
| **`RoBERTa-large`: Top `TOPOSHEAR` (`w2_l90_srtd`)** | Internal TDA (`SCHEMA_45`) | `0.5856` | `+0.318` | `+0.279 ± 0.290` | `+0.188 ± 0.281` | Mean univariate dir-AUROC across `45` dims = `0.5258`; vanishes after Tier-A. |

Compare the encoders' behaviors. Relative to the 50/50 matched null, RoBERTa-large human texts have a markedly greater (1.179x) centroid displacement ratio for content cloud `U_C` when function words are masked (`cpie_ratio_f_l70_UC`). Conversely, AI text sits below parity at just `0.950x` (`d = -0.870`). Moreover, in RoBERTa-large, human content centroid movement is greatly affected by masking syntactic structure (M_F), to a much greater extent than that of AI content centroids. By contrast, ModernBERT-large AI embeddings display equal ambient centroid rigidity for both content and function masking (cpie_cos_c_l90_UC = 0.6886, AI 0.0130 vs. Human 0.0205; cpie_cos_f_l90_UC = 0.6848, AI 0.0126 vs. Human 0.0199). Consequently, scaling by a 50/50 null (cpie_ratio max 0.5505) effectively negates most of ModernBERT-large's ambient rigidity, but accentuates RoBERTa-large's POS asymmetry.

**Tier 2: Translation-Invariant Internal Metric and Topological Shear (`Metric-Shear-Only`, `TOPOSHEAR`).** Once we remove cloud-specific mu_V and scale by Null-A, author information is entirely eliminated from both backbones, both counterfactuals and both metric and topological analyses. `ModernBERT-large` therefore produces `[MASK] = 0.5022`, `Infill = 0.5341`, `Metric-Shear = 0.4939`, `ZS-0 = 0.5173`, `Core-36 = 0.4854`, and `Single-Subword = 0.5026`. RoBERTa-large obtains a moderate raw [MASK] score of 0.5803 (Metric-Shear 0.5703); however, like ModernBERT-large, it is wholly eliminated by Tier-A residualization (0.5144, p_wald = 0.7361 and 0.5074, p_wald = 0.7912). It also dips below chance on fluent MLM-Infill (0.4599), and shows virtually zero correlation with `ModernBERT-large` (`Pearson r = <!-- claim:cross_backbone_consistency.score_pearson_r -->0.0657<!-- /claim -->`). Beyond simple pairwise Frobenius metric shearing, higher-order persistent homology does not further improve results for either encoder (`ModernBERT-large`: `0.5022` versus `0.4939`, `p = 0.670`; `RoBERTa-large`: `0.5803` versus `0.5703`, both null after Tier-A).

### 5.4 Confound Survival, Matched-Null Attribution, & Sensitivity Audits

Figure 2 collates all pre-registered invariance, confound and sensitivity analyses to confirm that Tier-2's null is authentic and not an artifact of overlapping, subword fertility, [MASK] and/or surprisal cancellation.

![Confound survival, Null-B attribution, genre Cohen's d, operator/fertility checks, and disjoint Null-A sensitivity](../figures/fig2_confound_and_nulls.png)
*Figure 2. Confound survival, matched-null attribution, and sensitivity audits on the Stage-0 RAID pilot (`n = 698`). Panel A: `TOPOSHEAR-LR` stays flat at chance before (`0.502`) and after Tier-A (`0.503`) and `Null-B` (`0.502`) residualization. Panel B: `18`-dim within-POS surprisal `Null-B` explains zero variance (`OOF R^2 = -0.020`), while scientific-vs-creative genre `|d|` drops from `0.721` (`PHD roberta-base`) to `0.317` (`TOPOSHEAR`) and `0.159` (`PHD ModernBERT-large`, finite rows `n_sci = 39`, `n_creative = 157`). Panel C: Operator swap (`[MASK] 0.502` vs. fluent Gibbs `MLM-Infill 0.534`), `RoBERTa-large [MASK] 0.580` (null after Tier-A), and Single-Subword-Only (`0.503`). Panel D: Disjoint `Null-A` check confirming identical chance-level scores across all eligible (`n = 698`, `0.502`), `|C|, |F| >= 31` (`n = 688`, `0.503`), and strict `ov_C = ov_F = 0` (`n = 688`, `0.503`).*

Five control results lock the falsification tightly:
1. **Disjoint `Null-A` Sensitivity:** Limiting assessment to those 688 pre-registered documents from the overall pool of 698 (AUROC = 0.5022, sAUC@1% = 0.0083) with `|C|, |F| >= 31` (298 human, 390 AI) and those with strict `ov_C = ov_F = 0` (688 documents), results in exactly the same AUROC of 0.5034 (95% CI `[0.4572, 0.5461]`, `sAUC@1% = 0.0085`). Stage-0 Gate assessor shows a slightly lower value of 0.4773. Overlap was not influential.
2. **Single-Subword-Only Control:** Imposing `f = 1` (10 words = 10 subwords, `5C + 5F` `Null-A`, `ModernBERT-large` subword filter) for full 100.0% `n = 698` coverage, results in an AUROC of 0.5026 (`sAUC@1% = 0.0116`), and so subword fertility cannot be responsible for influencing scores.
3. **Fluent Gibbs `MLM-Infill` Control:** Substituting `[MASK]` removal with fluent Gibbs `MLM-Infill` based on token ID (`Qwen2.5-1.5B` PPL ratio `1.114x / 1.182x`) results in `ModernBERT-large` achieving 0.5341 (`p = 0.321` vs. `[MASK]`) and `RoBERTa-large` scoring 0.4599. Therefore, the null is not attributable to out-of-distribution `[MASK]`.
4. **`Null-B` Within-POS Surprisal Audit:** `ModernBERT-large` (all eligible and `|C| >= 38`, `n = 698`) and `RoBERTa-large` both demonstrate negative 18-dim ridge $R^2_{\mathrm{Null\text{-}B}}$ values of -0.0198 and -0.0069 respectively. Their `Null-B` residualized AUROC scores are 0.5024 and 0.5817. Neither surprisal enhances nor hides any underlying topological information.
5. **Genre Confounding (`scientific` `n = 43`, `creative` `n = 171`):** Although Static PHD (`roberta-base`) is strongly genre-confounded (`|d| = 0.721`), TOPOSHEAR (`|d| = 0.317`) and PHD (`ModernBERT-large`, finite rows `n_sci = 39`, `n_creative = 157`: `|d| = 0.159`) both exhibit comparatively little genre displacement. However, this is irrelevant since no authentic author information exists.

### 5.5 Complete `20`-Detector Pilot Benchmark & Attack-Regime Breakdown

To further contextualize our geometric analysis against late-2026 probability baselines on the exact same `698` RAID documents, Figure 3 and Table 8 present data for all 20 pilot detectors. Table 9 further illustrates the four types of pilot RAID attack (clean, paraphrase, synonym and article_deletion).

![Stage-0 20-detector pilot benchmark and 4-regime attack breakdown](../figures/fig3_ood_and_ease_robustness.png)
*Figure 3. Stage-0 pilot benchmark and attack-regime breakdown (`n = 698`, 5-fold component-GroupKFold OOF). Panel A compares global AUROC and `sAUC@1%` across 1D causal-LM baselines (`DivEye`, `Fast-DetectGPT`, `Binoculars`, `LAPD`, `CPD-k1`, `RelPPR`), static `PHD`, and `TOPOSHEAR` variants. Panel B tracks OOF AUROC across `clean` (`n = 498`), `paraphrase` (`n = 361`), `synonym` (`n = 370`), and `article_deletion` (`n = 363`), illustrating `synonym` vulnerability on `Binoculars`/`CPD-k1`, `LAPD`'s cross-attack stability, and `TOPOSHEAR-LR`'s uniform chance-level response.*

| Detector | AUROC | 95% Cluster CI | AUPRC | sAUC@1% | TPR@1% | TPR@5% | ECE | Brier | DeLong `p` vs. `TOPOSHEAR-LR` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `DivEye` | `0.9155` | `[0.8934, 0.9353]` | `0.9375` | `0.3547` | `39.75%` | `62.75%` | `0.0000` | `0.1163` | `5.37e-58` |
| `Fast-DetectGPT` | `0.9133` | `[0.8872, 0.9363]` | `0.9526` | `0.6454` | `71.00%` | `80.25%` | `0.2150` | `0.1458` | `1.44e-52` |
| `Binoculars` | `0.8783` | `[0.8486, 0.9040]` | `0.9335` | `0.6005` | `64.75%` | `75.00%` | `0.2273` | `0.1633` | `6.18e-41` |
| `LAPD` | `0.8502` | `[0.8170, 0.8791]` | `0.8861` | `0.1556` | `18.50%` | `46.50%` | `0.1084` | `0.1700` | `1.86e-36` |
| `Study4-POS-Centroid-CPI-E-RoBERTa-large` | `0.8270` | `[0.7959, 0.8566]` | `0.8714` | `0.1644` | `24.75%` | `43.25%` | `0.0316` | `0.1676` | `1.40e-30` |
| `Study1-Static-PH` | `0.8051` | `[0.7670, 0.8394]` | `0.8561` | `0.1731` | `21.25%` | `42.25%` | `0.0392` | `0.1784` | `5.84e-27` |
| `CPD-k1` | `0.7359` | `[0.6966, 0.7712]` | `0.7338` | `0.0058` | `1.25%` | `9.00%` | `0.1120` | `0.2114` | `3.93e-15` |
| `RelPPR` | `0.7235` | `[0.6861, 0.7618]` | `0.7680` | `0.0307` | `5.00%` | `22.75%` | `0.0962` | `0.2161` | `7.27e-14` |
| `PHD-roberta-base` | `0.7063` | `[0.6679, 0.7445]` | `0.7855` | `0.1374` | `15.50%` | `27.00%` | `0.0926` | `0.2185` | `8.24e-12` |
| `Study4-POS-Centroid-CPI-E` | `0.6354` | `[0.5894, 0.6788]` | `0.7110` | `0.0291` | `4.25%` | `16.50%` | `0.0845` | `0.2363` | `1.92e-05` |
| `TOPOSHEAR-LR-RoBERTa-large` | `0.5803` | `[0.5385, 0.6209]` | `0.6357` | `0.0183` | `2.00%` | `7.00%` | `0.0000` | `0.2413` | `1.11e-02` |
| `Metric-Shear-Only-RoBERTa-large` | `0.5703` | `[0.5291, 0.6127]` | `0.6424` | `0.0191` | `3.25%` | `10.75%` | `0.0244` | `0.2414` | `4.00e-02` |
| `PHD-ModernBERT-large` | `<!-- claim:detectors.PHD-ModernBERT-large.splits.pilot_raid_oof.auroc -->0.5667<!-- /claim -->` | `[0.5265, 0.6061]` | `0.6789` | `<!-- claim:detectors.PHD-ModernBERT-large.splits.pilot_raid_oof.sauc_1pct -->0.0758<!-- /claim -->` | `<!-- claim:detectors.PHD-ModernBERT-large.splits.pilot_raid_oof.tpr_1pct -->8.75%<!-- /claim -->` | `<!-- claim:detectors.PHD-ModernBERT-large.splits.pilot_raid_oof.tpr_5pct -->14.50%<!-- /claim -->` | `0.1461` | `0.2666` | `4.98e-02` |
| `TOPOSHEAR-LR-MLM-Infill` | `0.5341` | `[0.4912, 0.5795]` | `0.6082` | `0.0066` | `1.50%` | `6.25%` | `0.0332` | `0.2445` | `3.21e-01` |
| `Random-POS-Null` | `0.5322` | `[0.4890, 0.5749]` | `0.5938` | `0.0033` | `0.75%` | `7.25%` | `0.0394` | `0.2464` | `3.34e-01` |
| `TOPOSHEAR-ZS-0` | `0.5173` | `[0.4725, 0.5612]` | `0.5967` | `0.0100` | `1.25%` | `5.75%` | `0.1991` | `0.2856` | `6.37e-01` |
| `TOPOSHEAR-LR` | `0.5022` | `[0.4554, 0.5473]` | `0.5846` | `0.0083` | `1.25%` | `6.50%` | `0.0555` | `0.2491` | — |
| `Metric-Shear-Only` | `0.4939` | `[0.4529, 0.5374]` | `0.5796` | `0.0033` | `1.00%` | `7.00%` | `0.0000` | `0.2458` | `6.70e-01` |
| `TOPOSHEAR-LR-Core36` | `0.4854` | `[0.4425, 0.5305]` | `0.5729` | `0.0075` | `1.25%` | `6.25%` | `0.0416` | `0.2495` | `2.04e-01` |
| `TOPOSHEAR-LR-RoBERTa-large-Infill` | `0.4599` | `[0.4202, 0.4997]` | `0.5535` | `0.0174` | `2.50%` | `5.00%` | `0.1005` | `0.2546` | `1.68e-01` |

Nearly all detectors had negligible score ceiling attainment (TOPOSHEAR-LR, Fast-DetectGPT, Binoculars, LAPD, CPD-k1, RelPPR, PHD-roberta-base: 0.00%; CPI-E RoB-L: 0.14%; Study1-Static-PH: 4.01%; DivEye: 8.17%).

| Attack Regime (`n_neg = 298`) | `Fast-DetectGPT` AUROC / `TPR@1%` | `Binoculars` AUROC / `TPR@1%` | `LAPD` AUROC / `TPR@1%` | `CPD-k1` AUROC / `TPR@1%` | `TOPOSHEAR-LR` AUROC / `TPR@1%` |
|---|---|---|---|---|---|
| **`clean`** (`n_pos = 200`, `n = 498`) | `0.9861` / `89.00%` | `0.9774` / `89.50%` | `0.8738` / `22.00%` | `0.8139` / `2.50%` | `0.4989` / `0.50%` |
| **`paraphrase`** (`n_pos = 63`, `n = 361`) | `0.9644` / `82.54%` | `0.9304` / `69.84%` | `0.8364` / `9.52%` | `0.5745` / `0.00%` | `0.4766` / `1.59%` |
| **`synonym`** (`n_pos = 72`, `n = 370`) | `0.6794` / `18.06%` | `0.5749` / `8.33%` | `0.7588` / `8.33%` | `0.5312` / `0.00%` | `0.5272` / `4.17%` |
| **`article_deletion`** (`n_pos = 65`, `n = 363`) | `0.8988` / `63.08%` | `0.8591` / `46.15%` | `0.8920` / `27.69%` | `0.8789` / `0.00%` | `0.5097` / `0.00%` |

There are two key observations from Table 9. Firstly, 1D likelihood detectors are most impacted by synonym replacement: `Binoculars` drops 40.2 pp from `<!-- claim:attack_breakdown.clean.Binoculars.auroc -->0.9774<!-- /claim -->` to `<!-- claim:attack_breakdown.synonym.Binoculars.auroc -->0.5749<!-- /claim -->`, while `Fast-DetectGPT` drops 30.7 pp from `<!-- claim:attack_breakdown.clean.Fast-DetectGPT.auroc -->0.9861<!-- /claim -->` to `<!-- claim:attack_breakdown.synonym.Fast-DetectGPT.auroc -->0.6794<!-- /claim -->`. `LAPD`, however, is much more resilient to synonym and article deletion attacks (maintaining AUROC scores of `0.7588` and `0.8920` respectively). Secondly, `TOPOSHEAR-LR` consistently scores between `0.4766` and `0.5272` irrespective of attack type. Therefore, no exploitable detection information exists even within clean or structural deletion sub-sets.

### 5.6 Non-Native (ESL) Fairness, Native-Edit Drift, & Iso-Perplexity Discrimination

Figure 4 and Table 10 analyze non-native fairness at each detector's fixed native 1% decision point (tau_1% set using 298 native human pilot documents) for n = 149 aggregated raw ESL essays (99 ELLIPSE and 50 W&I+LOCNESS raw), n = 50 W&I+LOCNESS native edited essays and `N_iso = <!-- claim:esl_fairness.iso_ppl_matching.n_iso -->65<!-- /claim -->` 1-to-1 Hungarian perplexity-equivalent ESL-AI pairs (Qwen2.5-1.5B base mean Delta PPL = 0.128, maximum 0.489 ≤ 0.5).

![Non-native ESL false-positive rates with Clopper-Pearson upper bounds, Iso-PPL AUROC, and paired native-edit drift](../figures/fig4_esl_fairness_and_isoppl.png)
*Figure 4. Non-native (ESL) fairness, paired native-edit stability, and Iso-Perplexity separation on the Stage-0 pilot ESL cohort (`n = 149` pooled raw ESL, `n = 50` paired W&I native edits, `N_iso = 65` Hungarian Iso-PPL pairs). Panel A plots realized raw ESL FPR at frozen native `tau_1%` with 1-sided 95% Clopper-Pearson upper bounds against the `5.0%` ceiling. Panel B plots Iso-PPL ESL-vs-AI AUROC alongside paired native-edit drift (`Delta edit`).*

| Detector | Pooled Raw ESL FP (`n = 149`) | Pooled Raw ESL FPR@1% | 1-Sided 95% CP Upper | `ELLIPSE` (`99`) / `W&I` (`50`) FPR | Paired Edit Drift (`n = 50`) | Iso-PPL AUROC (`N_iso = 65`) | Fairness Interpretation |
|---|---:|---:|---:|---|---:|---:|---|
| `TOPOSHEAR-LR` | `1/149` | `0.67%` | `3.14%` | `1.01%` / `0.00%` | `0.0 pp` | `0.5619` | **Vacuous (chance-level detector)** |
| `TOPOSHEAR-LR-MLM-Infill` | `1/149` | `0.67%` | `3.14%` | `1.01%` / `0.00%` | `2.0 pp` | `0.4798` | **Vacuous (chance-level detector)** |
| `Study1-Static-PH` | `9/149` | **`6.04%`** | **`10.30%`** | `3.03%` / **`12.00%`** | `0.0 pp` | `0.5458` | **Fails ESL fairness & Iso-PPL** |
| `RelPPR` | `15/149` | **`10.07%`** | **`15.08%`** | `11.11%` / `8.00%` | `2.0 pp` | `0.5134` | **Severe ESL false-positive spike** |
| **`Study4-POS-Centroid-CPI-E-RoBERTa-large`** | **`2/149`** | **`1.34%`** | **`4.16%`** | `0.00%` / `4.00%` | **`0.0 pp`** | **`0.7044`** | **Genuine geometric fairness + separation** |
| `Study4-POS-Centroid-CPI-E` (`MB-L`) | `0/149` | `0.00%` | `1.99%` | `0.00%` / `0.00%` | `6.0 pp` | `0.2173` | Inverted polarity on Iso-PPL |
| `PHD-roberta-base` | `1/149` | `0.67%` | `3.14%` | `1.01%` / `0.00%` | `2.0 pp` | `0.2639` | Inverted polarity on Iso-PPL |
| **`CPD-k1`** | **`0/149`** | **`0.00%`** | **`1.99%`** | `0.00%` / `0.00%` | **`0.0 pp`** | **`0.8807`** | **Top Iso-PPL separation; 0% ESL FPR** |
| **`LAPD`** | **`2/149`** | **`1.34%`** | **`4.16%`** | `0.00%` / `4.00%` | **`0.0 pp`** | **`0.8386`** | **Strong genuine separation & ESL parity** |
| **`Fast-DetectGPT`** | **`1/149`** | **`0.67%`** | **`3.14%`** | `1.01%` / `0.00%` | `2.0 pp` | **`0.8092`** | **Strong genuine separation & ESL parity** |
| `Binoculars` | `0/149` | `0.00%` | `1.99%` | `0.00%` / `0.00%` | `2.0 pp` | `0.6580` | Low ESL FPR; moderate Iso-PPL |
| `DivEye` | `1/149` | `0.67%` | `3.14%` | `1.01%` / `0.00%` | `0.0 pp` | `0.5467` | High raw RAID AUROC; weak Iso-PPL |

Provided that a detector lacks genuine differentiating power, even a low ESL false-positive rate is irrelevant. TOPOSHEAR-LR achieves `0.67%` raw ESL FPR (`1/149`, CP upper `3.14%`), simply because a `1%` native-FPR noise classifier detects ~1% of any unknown distribution (Iso-PPL AUROC = 0.5619, pilot TPR@1% = 1.25%). True substantive fairness necessitates low ESL FPR as well as distinguishing ESL and AI texts of equivalent perplexity. CPD-k1 (0.00% FPR, 0.0 pp edit drift, 0.8807 Iso-PPL AUROC), LAPD (1.34% FPR, 0.0 pp drift, 0.8386 Iso-PPL), Fast-DetectGPT (0.67% FPR, 2.0 pp drift, 0.8092 Iso-PPL) and, unlike other geometric detectors, Tier-1 Study-4 CPI-E (RoBERTa-large) (1.34% FPR, 1-sided 95% CP upper 4.16% ≤ 5.0%, 0.0 pp paired native-edit drift, 0.7044 Iso-PPL AUROC) all successfully meet these two requirements. In stark contrast, both Study-1 Static PH (ESL FPR = 6.04% (raw), and 12.0% on W&I) and RelPPR (ESL FPR=10.07%, 15/149, CP upper = 15.08%) badly over-detect non-native material and perform near-randomly on Iso-PPL (AUROC = 0.5458 and 0.5134).

### 5.7 Cross-Partition Coupling Matrix $A_{\mathrm{NTS}}^{(\ell)}$ & Depth Profile

Figure 5 and Table 11 analyze the inter-partition merge-order coupling matrix A_NTS^(l) (ModernBERT-large) at early (l35), middle (l70) and late (l90) encoder layers to identify if there are hidden underlying structural features beyond those captured by the global null detector.

![Cross-partition counterfactual coupling matrix A_NTS^(l) and depth trajectory across Human, AI, Paraphrase, and Article Deletion](../figures/fig5_cross_partition_coupling.png)
**Figure 5.** Cross-partition counterfactual coupling matrix $`A_{\mathrm{NTS}}^{(\ell)}`$ (`ModernBERT-large`, Stage-0 pilot). Top row: mean AI minus Human deltas for each entry `(a_CC, a_CF, a_FC, a_FF)` across depths `l35` (`L10`), `l70` (`L20`), and `l90` (`L26`). Bottom panel: depth trajectory of directional cross-coupling asymmetry $`\Sigma_{\mathrm{cross}} = a_{FC} - a_{CF}`$ across Human (`n = 298`), AI (`n = 400`), Paraphrase (`n = 63`), and Article Deletion (`n = 65`).

| Depth | Group (`n`) | `a_CC` | `a_CF` | `a_FC` | `a_FF` | `Sigma_cross` (`a_FC - a_CF`) | `Gamma_couple` (`-w4`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`l35` (`L10`)** | Human (`298`) | `-0.0127` | `-0.1017` | `-0.0112` | `-0.0479` | `+0.0904` | `-0.0262` |
| **`l35` (`L10`)** | AI (`400`) | `-0.0080` | `-0.0836` | `-0.0172` | `-0.1115` | `+0.0664` | `+0.0094` |
| **`l35` (`L10`)** | Paraphrase (`63`) | `-0.0257` | `-0.0614` | `-0.0249` | `-0.1021` | `+0.0365` | `+0.0207` |
| **`l35` (`L10`)** | Synonym (`72`) | `-0.0007` | `-0.0735` | `-0.0515` | `-0.1501` | `+0.0220` | `+0.0129` |
| **`l35` (`L10`)** | Article Deletion (`65`) | `-0.0224` | `-0.0411` | `+0.0017` | `-0.1021` | `+0.0428` | `+0.0426` |
| **`l70` (`L20`)** | Human (`298`) | `+0.0051` | `-0.1026` | `-0.0349` | `-0.0445` | `+0.0678` | `-0.0490` |
| **`l70` (`L20`)** | AI (`400`) | `+0.0082` | `-0.0800` | `-0.0262` | `-0.1564` | `+0.0538` | `+0.0209` |
| **`l70` (`L20`)** | Paraphrase (`63`) | `+0.0016` | `-0.0066` | `-0.0176` | `-0.1589` | `-0.0110` | `+0.0666` |
| **`l70` (`L20`)** | Synonym (`72`) | `-0.0156` | `-0.1291` | `-0.0254` | `-0.2180` | `+0.1037` | `+0.0395` |
| **`l70` (`L20`)** | Article Deletion (`65`) | `-0.0007` | `-0.0876` | `+0.0278` | `-0.1457` | `+0.1155` | `+0.0433` |
| **`l90` (`L26`)** | Human (`298`) | `+0.0024` | `-0.1127` | `-0.0535` | `-0.0923` | `+0.0592` | `-0.0382` |
| **`l90` (`L26`)** | AI (`400`) | `+0.0006` | `-0.0919` | `-0.0300` | `-0.1614` | `+0.0620` | `+0.0194` |
| **`l90` (`L26`)** | Paraphrase (`63`) | `+0.0183` | `+0.0541` | `-0.0246` | `-0.1762` | `-0.0787` | `+0.0937` |
| **`l90` (`L26`)** | Synonym (`72`) | `-0.0427` | `-0.0637` | `-0.0475` | `-0.2802` | `+0.0162` | `+0.1058` |
| **`l90` (`L26`)** | Article Deletion (`65`) | `+0.0253` | `-0.1362` | `+0.0113` | `-0.1063` | `+0.1475` | `-0.0219` |

First, both Human and AI average cross-couplings Sigma_cross progress very similarly with depth (Human: +0.090→+0.068→+0.059; AI: +0.066→+0.054→+0.062). The only discernible average difference is in a_FF (-0.064, -0.112 and -0.069 respectively at l35, l70 and l90). While function word masking affects MST merge order of function words to a lesser extent in AI than Human text compared to Null-A, intra-class variability (SD ≈ 0.38–0.93 on Walsh-Hadamard components) thoroughly overshadows this minor average difference (d ≈ -0.15). Secondly, linguistic manipulation has a far greater effect on A_NTS than authorship. Article deletion causes Sigma_cross to increase greatly with depth (+0.043→+0.115→+0.148). Paraphrase induces a strong negative change in Sigma_cross (+0.037→-0.011→-0.079). Vertex-aligned merge-order shearing is especially responsive to intense syntactic tampering, yet remains indifferent to whether text was authored by a human or AI.

---

## 6. Discussion, Limitations, Ethics, & SHA-256 Reproducibility

### 6.1 Why Ambient Centroid Rigidity Survives While Translation-Invariant Topology Collapses

Why does deducting a unique mean vector mu_V for each observer cloud cut `0.30+` AUROC off `RoBERTa-large` (`0.8270` down to `0.5803` raw and `0.5144` Tier-A residualized)?

As anticipated by Proposition 1 Clause 3, our pilot data precisely identifies where in pre-trained bidirectional vectors authorship resides. Bidirectional MLM encoder contextualized sub-word vectors experience two distinct transformations when 10 sub-words are masked. Initially, there is a first order translational shift of the observer cloud's mean vector mu_V in R^d which depends on how well unmasked context can predict the meaning/syntax of the masked region. Then there is complex second order reshaping of inter-observer angular relationships and MST merge order for the 16 unmasked observers.

Our findings reveal that AI and human texts primarily differ in their first order translational behavior. Whereas removing function words causes the human content word cloud-centroid U_C to move 1.179× as much as an equivalent 50/50 null on human text, it only moves 0.950× as much for AI text (cpie_ratio_f_l70_UC, d=-0.870). Humans intricately associate content meaning with personalized syntax. Thus, function word removal adversely impacts the global encoder context for human content words to a much higher degree than for more fluent, highly-redundant AI writing. Locally center-correcting U_C (by subtracting mu_U_C) ensures translation invariance (Metric-Shear-Only and TOPOSHEAR), and perfectly removes the first order translational behavior. Only minor, erratic changes in inter-observer angles then remain, which contain no further authorship information having controlled for text-length and perplexity.

Model architecture further affects first order translational behavior. RoBERTa-large (absolute positional encoding, GELU self-attention) localizes authorship information predominantly within function word masking ratio asymmetry between POS categories (0.8270 raw, 0.5724 residualized, p_perm=0.0020). However, ModernBERT-large (Rotary Position Embeddings, GeGLU, and local/global attention alternation) uniformly distributes content and function mask disruptions (cpie_cos_c_l90_UC=0.6886 and cpie_cos_f_l90_UC=0.6848 respectively), resulting in null-equivalent masking ratio outcomes. Consequently, raw CPI-E is reduced (0.6354) although this is not significant (Tier-A). For text detectors, these results clearly indicate that higher order simplicial analysis methods such as PHD, static Betti curves and counterfactual VR/MST shearing should be abandoned. Instead, first order counterfactual translational behaviors should be analyzed (Study-4 CPI-E, RoBERTa-large and equivalent encoders) as part of a specifically pre-registered comprehensive full spine OOD and EASE investigation.

### 6.2 Compute Governance & The Value of Pre-Registered Kill-Gates

Immediate scientific and computer resources benefits arose from pre-registering a definitive Stage-0 kill-gate and having no post-hoc rescue rules. Completing Stages B0.1-B0.5 used `9.41` nominal compute units (`CU`, `2.83 GPU-hours`) across T4, L4 and A100 remote GPUs. This yielded a 100% SHA-256 verified falsification together with the 3-level geometric dissection. Halting cleanly at **`NO_GO_HONEST_NEGATIVE_PIVOT`** saved around `140–170 CU` which would otherwise have been used to run Stage-1 synthetic 5-family/EASE/2D-edited documents (1,200) and four-encoder Stage-2-4 extractions (7,600 documents) for a topological detector already demonstrated to operate at chance level.

### 6.3 Methodological & Scope Limitations

Five explicit scope boundaries govern these findings:
- **Stage-0 Pilot Scope (`N = 897`):** Since processing terminated at Stage 0, the presented results pertain to the independent Stage-0 pilot results (437 connected components comprising 698 RAID documents and 199 ESL documents), not the standard 7,600 document spine. Further, new 5-family synthetic generations, live EASE evasions and 2D AI edited controls were deliberately not undertaken, nor were DetectRL-X state-of-the-art models, MAGE, DeBERTa-v3-large, ModernBERT-base and falcon-7b baseline detectors.
- **No Post-Hoc Promotion of `Study-4 CPI-E`:** Although Study-4 POS-Centroid CPI-E (RoBERTa-large) was the sole remaining Tier-A geometric detector (0.8270 raw, 0.5724 residualized, 1.34% ESL FPR, 0.7044 Iso-PPL), it was a pre-registered secondary detector and not the main Stage-0 kill-gate candidate. A further specifically pre-registered investigation is required to verify CPI-E (RoBERTa-large)'s resistance to EASE evasion, cross-family state-of-the-art LLMs (DetectRL-X) and Tier-B synergy with respect to LAPD/Fast-DetectGPT/DivEye.
- **English-Only & `480`/`508`-Subword Floor:** POS labeling (en_core_web_sm), sub-word truncation (≤ 480 sub-words for RoBERTa and ≤ 508 for DeBERTa) and minimum word counts (|C| and |F| ≥ 28) ensure conclusions pertain solely to moderate-length English text. Very short and morphologically diverse non-English texts are thus excluded.
- **Matched-Stack `RelPPR` Adaptation:** As the original RelPPR code provided a 404 HTTP error on 2026-12-06, RelPPR was re-implemented using Wang et al.'s published prominence formulae on our matched Qwen2.5-1.5B base/instruct model pair rather than Qwen3.5-2B.
- **Single-Layer vs. Multi-Layer Interventional Choice:** Our counterfactual shearing investigated three equivalent relative depths (l35, l70 and l90) and a fixed 32-observer cloud size. Although it remains possible that whole sequence attention graph and/or high (>200) simplex numbers may exhibit differing behavior, any variable observer cloud size approach must satisfy the precise Tier-A and matched null requirements which discarded Study-1 Static PH ($R^2 = 0.6137$).

### 6.4 Ethical Considerations & Dual-Use Safeguards

Automated AI text detectors can cause unjustified penalties for academic misconduct, especially for non-native English authors, due to false positives. Our pilot investigation validates this concern. Both RelPPR (raw ESL FPR = 10.07%) and Study-1 Static PH (raw ESL FPR = `6.04%`, `12.0%` on `W&I+LOCNESS` raw) surpass the tolerable false positive thresholds when calibrated to 1% native false positives. As previously stated, no statistical AI text detector, regardless of being probabilistic or geometric, should act independently as a determinant of academic integrity or misconduct.

To respect source data licenses (RAID, DetectRL-X, W&I+LOCNESS, ELLIPSE, PERSUADE 2.0, MAGE) and maintain author anonymity, no raw external corpus text is stored or shared. Automated data sanitation prevents storage of raw text, out-of-manifest parquet files, large (`> 10 MiB`) blobs, secrets and local computer file-paths or private e-mail.

### 6.5 Reproducibility & SHA-256 Artifact Provenance

All random processes are deterministically seeded from `GLOBAL_SEED = 20261206` (`STUDY4_SEED = 20260703` is retained for legacy centering tests; Stage-0 outer 5-fold GroupKFold uses `20261206` with inner row-level 80/20 seed `20261206 + val_idx[0]`; Stage-5 inner 3-fold GroupKFold uses `20261206 + 37 + fold_idx`). An array of 181 purely Python deterministic validation scripts confirms correct functioning of the `influence.py:652` `1e-12` correction; Kahan geodesic group invariance; precise replication of `SRTD-lite` Alg. 4 `copy(SubTree)` + `break` functionality; coupled 50/50 `Null-A` packing; `CPD (k = 1)` no-BOS agreements; and manuscript number/GFM table sanitation. Table 12 specifies the precise byte-size and complete SHA-256 hash of all stored data, outcomes and figures referred to throughout this paper.

| Committed Artifact Path | Bytes | Exact SHA-256 Digest | Manifest Source |
|---|---:|---|---|
| `data/spine_manifest.parquet` | `6,779,995` | `828084f5ff74b20b7400046c08d8da98453131062a30f616c7079fc19798fe95` | `manifests/b0_2b_spine.json` |
| `results/stage0_pilot_manifest.parquet` | `1,006,670` | `4982ef0d0cf85538cac6d4b3de47f83621576998d37fe9b889800c102b7f32fb` | `manifests/b0_2b_spine.json` |
| `results/b0_3_pilot_lm.parquet` | `322,021` | `ba964fa47e62248611ea277809892e3393b50251a06cbd0d162001fb0ec0672a` | `manifests/b0_3_pilot_lm.json` |
| `results/stage0_pilot_nullb.parquet` | `74,879` | `fdd30ba697f49f5a7fe0fee8c6fd21baecae445db6126f40f12ce206371f8c0c` | `manifests/b0_3_pilot_lm.json` |
| `results/b0_3_pilot_phd.parquet` | `119,428` | `bfa39f0a0a5c19f90df68319caba3f711f33c0e86aef747c3f980dce61438d9f` | `manifests/b0_3_pilot_phd.json` |
| `results/b0_4_modernbert_pilot.parquet` | `3,202,081` | `b0b5b5c2c3b68a72b6305728f4091744ce3f78fec2af039cdbdcd62001832e77` | `manifests/b0_4_modernbert_pilot.json` |
| `results/b0_5_roberta_pilot.parquet` | `2,055,340` | `9bc347d3e5eb9baebaa7ab59e9fb93267d9daf9d470f87baa6be031024fb4a1e` | `manifests/b0_5_roberta_pilot.json` |
| `results/stage0_kill_gate_report.json` | `2,985` | `ccc5bef07df148a8f272a18e3e85a24973c5f6767f1649fc780c47f3a78829a9` | Stage-0 Gate Evaluator |
| `results/stage5_summary.json` | `131,715` | `cb3c2d6fe175a380721fe20e9ea9c0609b26d0529fe6b08b040ba3fdc43ed04e` | `manifests/stage5_analysis.json` |
| `results/detector_comparison_table.csv` | `3,134` | `5a8e33fedf9ce2461116d1e4938ae8885b067161718f5bf4b48cb8c44ae075e7` | `manifests/stage5_analysis.json` |
| `results/mechanistic_decomposition_table.csv` | `1,410` | `2d5e28e46054680ccf12ff1164f3a2ec0fee74785fdf0eade984baebec8ac11a` | `manifests/stage5_analysis.json` |
| `results/esl_fairness_table.csv` | `4,853` | `28b47d76276fbd481bbad11474ac5cdf7e034dff36677b9486c7384c9040b0f8` | `manifests/stage5_analysis.json` |
| `figures/fig1_mechanistic_decomposition.png` | `389,359` | `f884ad4a6fe2cca10d209a9be1914634f7e2ca117ddb5a1343373683a4814457` | `manifests/stage5_figures.json` |
| `figures/fig2_confound_and_nulls.png` | `392,646` | `1fdf0992d96741e7b296733a1433f9db0178e53d87ec09ca165b7557b921ed83` | `manifests/stage5_figures.json` |
| `figures/fig3_ood_and_ease_robustness.png` | `256,199` | `b5ad587553abc54bbe503dd99a03a1587517c785be557768324d6b0f9dc1e9a7` | `manifests/stage5_figures.json` |
| `figures/fig4_esl_fairness_and_isoppl.png` | `387,020` | `df93c369a7f25084ea549b3c4e90c4e218e8df1ee7f5cadcddfb21d8afd1e436` | `manifests/stage5_figures.json` |
| `figures/fig5_cross_partition_coupling.png` | `354,335` | `4a4318aa37b185baedccfa5a31017f218061e3247295c9b61ffce38db22c3f1e` | `manifests/stage5_figures.json` |

Citation metadata with canonical author ORCID (`https://orcid.org/0009-0003-3716-3129`) is recorded in `CITATION.cff`.

---

## References

- Al Ali, M., et al. (2026). Revisiting Perplexity and Non-Native Bias in AI-Generated Text Detection. *EACL 2026*, [arXiv:2602.05769v1](https://arxiv.org/abs/2602.05769).
- Bao, G., et al. (2025). HART: Hierarchical Content-Expression Attribution for Human-AI Co-Authored Text Detection. [arXiv:2503.00258v1](https://arxiv.org/abs/2503.00258).
- Basani, A., et al. (2026). DivEye: Surprisal-Diversity Signatures for Machine-Generated Text Detection. *TMLR 2026*, [arXiv:2509.18880v3](https://arxiv.org/abs/2509.18880).
- Basu, S., et al. (2025). BAID: Benchmarking Authorship and Bias in AI Text Detectors. [arXiv:2512.11505v1](https://arxiv.org/abs/2512.11505).
- Blicharz, M., & Grunwald, P. (2026). Probing Authorship Signals via Frozen Encoder Neuron Patching. [arXiv:2609.30287v1](https://arxiv.org/abs/2609.30287).
- Chen, Y., et al. (2026). D2C-Routing: Decoupled Content and Expression Routing for Hybrid AI Text Detection. [arXiv:2608.27380v2](https://arxiv.org/abs/2608.27380).
- CodeTD Authors (2026). CodeTD: Attention-Graph Topological Data Analysis for Code Representation Diagnostics. [arXiv:2609.07779v1](https://arxiv.org/abs/2609.07779).
- Dingfelder, L., & Riess, C. (2025). Conversational Prefix Artifacts in AI-Text Detection Benchmarks. [arXiv:2511.09200v1](https://arxiv.org/abs/2511.09200).
- Dugan, L., et al. (2026). DetectorScope: Auditable AI Text Detection via Sparse Autoencoders. [arXiv:2610.30006v1](https://arxiv.org/abs/2610.30006).
- Feng, S., Wallace, E., Grissom II, A., Iyyer, M., Rodriguez, P., & Boyd-Graber, J. (2018). Pathologies of Neural Models Make Interpretations Difficult. *EMNLP 2018*, [arXiv:1804.07781v3](https://arxiv.org/abs/1804.07781).
- Garces Arias, E., et al. (2026). Decoding Truncation Selectively Excludes Human Content Words. *INLG 2026*, [arXiv:2603.18482v4](https://arxiv.org/abs/2603.18482).
- Gardinazzi, Y., et al. (2025). Persistent Topological Features in Large Language Models. *ICML 2025*, [arXiv:2410.11042v3](https://arxiv.org/abs/2410.11042).
- HalluZig Authors (2026). HalluZig: Layer-Wise Zigzag Persistence for Hallucination Detection in Language Models. [arXiv:2601.01552v2](https://arxiv.org/abs/2601.01552).
- Hao, X., et al. (2026). MCRP: Multi-Context Prefix-Conditioned Probing for Machine-Generated Text Detection. [arXiv:2610.38312v1](https://arxiv.org/abs/2610.38312).
- Hase, P., Xie, H., & Bansal, M. (2021). The Out-of-Distribution Problem in Explainability and Search Methods for Feature Importance Explanations. *NeurIPS 2021*, [arXiv:2106.00786v2](https://arxiv.org/abs/2106.00786).
- Hu, Z. (2026). Vocabulary-Network Token Dynamics During Autoregressive Language Model Generation. [arXiv:2611.18248v1](https://arxiv.org/abs/2611.18248).
- Kushnareva, L., Cherniavskii, D., Mikhailov, V., Artemova, E., Barannikov, S., Bernstein, A., Piontkovskaya, I., Piontkovski, D., & Burnaev, E. (2021). Artificial Text Detection via Examining the Topology of Attention Maps. *EMNLP 2021*, [arXiv:2109.04825v2](https://arxiv.org/abs/2109.04825).
- Li, J., et al. (2026). MELD: Multilingual and Cross-Domain Evaluation of AI Text Detectors. [arXiv:2605.06903v2](https://arxiv.org/abs/2605.06903).
- Li, Y., & Wan, X. (2025). Evaluating False-Positive Disparities on Non-Native Academic Prose Under Native-Calibrated Detectors. *ACL 2025*, [arXiv:2502.12611v2](https://arxiv.org/abs/2502.12611).
- Obuchowski, N. A. (1997). Nonparametric Analysis of Clustered ROC Curve Data. *Biometrics*, 53(2), 567–578.
- Park, H., et al. (2026). Native Editing and Non-Native False-Positive Drift in Modern AI Text Detectors. [arXiv:2608.26710v1](https://arxiv.org/abs/2608.26710).
- Pedashenko, A., Kushnareva, L., Tulchinskii, E., et al. (2025). Intrinsic Dimension of Contextual Embeddings Is Orthogonal to Token Entropy and Confounded by Genre. [arXiv:2511.15210v1](https://arxiv.org/abs/2511.15210).
- Quigley, D. (2026). Matched-Null Testing of Geometric and Topological Properties in Language Model Embeddings. [arXiv:2611.40144v1](https://arxiv.org/abs/2611.40144).
- Shan, C., Lee, J., & Hao, Y. (2026). Detecting AI-Edited Text Through Content-to-Function Lexical Density Shifts. *EMNLP 2026*, [arXiv:2608.27855v2](https://arxiv.org/abs/2608.27855).
- Tang, L., et al. (2026a). Topological Diagnostics of Sentiment Substitution Attacks on Language Models. *ACL 2026*, [2026.customnlp4u-1.12](https://aclanthology.org/2026.customnlp4u-1.12/).
- Tang, R., et al. (2026b). CPD: Conditional Probability Drop for Zero-Shot Machine-Generated Text Detection. [arXiv:2611.32778v1](https://arxiv.org/abs/2611.32778).
- Tulchinskii, E., Kuznetsov, K., Kushnareva, L., Cherniavskii, D., Nikolenko, S., Burnaev, E., Barannikov, S., & Piontkovskaya, I. (2023). Intrinsic Dimension Estimation for Robust Detection of AI-Generated Texts. *NeurIPS 2023*, [arXiv:2306.04723v2](https://arxiv.org/abs/2306.04723).
- Tulchinskii, E., et al. (2025). RTD-Lite: Fast Vertex-Aligned Representation Topology Divergence. *AISTATS 2025*, [arXiv:2503.11910v1](https://arxiv.org/abs/2503.11910).
- Wang, K., & Hu, Y. (2026). SRTD and NTS-M: Symmetric Vertex-Aligned Cross-Barcodes and Merge-Order Rank Correlation for Representation Comparison. *TMLR 2026*, [arXiv:2606.06342v1](https://arxiv.org/abs/2606.06342).
- Wang, Z., et al. (2026). RelPPR: Relative Peak Prominence Ratio of Predictive Entropy for Zero-Shot AI Text Detection. [arXiv:2610.33767v3](https://arxiv.org/abs/2610.33767).
- Wei, X., et al. (2025). Short-PHD: Stabilizing Persistent Homology Dimension on Short Texts via Prefix Padding. *COLM 2025*, [arXiv:2504.02873v1](https://arxiv.org/abs/2504.02873).
- Wu, H., et al. (2026). LAPD: Log-Probability Alignment and Discrepancy Standardization for Zero-Shot AI Text Detection. *NeurIPS 2026*, [arXiv:2604.16923v2](https://arxiv.org/abs/2604.16923).
- Zhou, J., et al. (2026). EASE: Entropy-Adaptive Decoding-Time Logit Shaping Evades AI Text Detectors. [arXiv:2610.09976v2](https://arxiv.org/abs/2610.09976).
