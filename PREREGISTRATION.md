# TOPOSHEAR Pre-Registration Specification (v3 — Frozen Prior to GPU Execution)

> **AI Involvement & Transparency Disclosure:** This pre-registered experimental specification was drafted, mathematically audited, and refined with extensive assistance from AI research, coding, and adversarial-review agents under the human author's direction, verification, and responsibility.

## 1. Research Question & Scope

**TOPOSHEAR** (*Cross-Partition Counterfactual Topological Shear: Matched-Null Homological Attribution for EASE-Evaded, AI-Edited, and ESL-Fair AI Text Detection*) tests whether counterfactual interventions on disjoint content-word versus function-word partitions induce a matched-null-normalized, scale-invariant topological shear inside frozen bidirectional encoder representations that:

1. Survives length, POS-ratio, subword fertility, token surprisal, perplexity, and quartile-imbalance controls (Tier-A) as well as late-2026 1D causal-LM probability baselines (Tier-B);
2. Cancels cross-genre topological confounding via within-document cross-partition contrasts;
3. Remains informative under decoding-time logit/entropy shaping (`EASE`), paraphrasing, lexical substitution, and 2D AI-editing;
4. Maintains low false-positive rates on raw and native-edited ESL/L2 writing under frozen native calibration thresholds.

## 2. Mathematical & Null Design (Frozen Constants)

- **Shared Pre-Partition Window:** Deterministic Unicode NFC normalization and pre-registered preamble stripping, clipped at the last complete word boundary satisfying at most `480` `FacebookAI/roberta-large` subwords and at most `508` `microsoft/deberta-v3-large` SentencePiece subwords.
- **POS Partition & Eligibility (`spacy==3.8.18`, `en_core_web_sm`):**
  - Content words `C`: `NOUN, PROPN, VERB, ADJ, ADV, NUM`
  - Function words `F`: `DET, ADP, AUX, CCONJ, SCONJ, PRON, PART`
  - Observer cloud cardinality: `n_0 = 16` per partition (`|U_C| = 16`, `|U_F| = 16`, `|U| = 32`) sampled via deterministic SHA-256 hash ranking with adjacent-quartile borrowing (`quartile_imbalance` logged).
  - Core eligibility floor: `|C| >= 28` and `|F| >= 28`, with strictly disjoint intervention pools `I_C` and `I_F` filtered by `f_rob(w) <= 4` and `f_mod(w) <= 4` (`|I_C| >= 12`, `|I_F| >= 12`). Both the pre-registered `|C|, |F| >= 31` sensitivity subset and the strict `ov_C = ov_F = 0` subset are reported explicitly.
- **Cloud-Local Centering & Exact Kahan Geodesic Metric:** For each observer cloud $`V \in \{U_C, U_F, U\}`$ at relative depths $`\ell \in \{\ell_{35}, \ell_{70}, \ell_{90}\}`$ (`ModernBERT-large`: `{10, 20, 26}`; `ModernBERT-base`: `{8, 15, 20}`; `RoBERTa-large` and `DeBERTa-v3-large`: `{8, 17, 22}`; `roberta-base`: `{4, 8, 11}`), word-mean hidden states are cast to `float64`, centered by the cloud-local mean $\mu_V^{(\ell)}(x)$, normalized by $`\max(\|v_i\|_2, 10^{-12})`$, and mapped to exact geodesic distances:

```math
D_V^{(\ell)}(x)[i, j] = \begin{cases} 0 & \text{if } i = j \\ \dfrac{2}{\pi}\mathrm{atan2}\!\Big(\|u_i^{(V,\ell)}(x) - u_j^{(V,\ell)}(x)\|_2,\; \|u_i^{(V,\ell)}(x) + u_j^{(V,\ell)}(x)\|_2\Big) & \text{if } i \neq j \end{cases}
```

- **Shared-Budget Interventions & Matched Nulls:**
  - `M_C` (`10 ± 1` canonical subwords from `I_C`) and `M_F` (`10 ± 1` canonical subwords from `I_F`).
  - **Coupled 50/50 POS-Balanced `Null-A` (`R = 6`):** Select `s_C` in `{4, 5, 6}` subwords from `I_C`, then exact `s_F = 10 - s_C` (`tol = 0`) from `I_F`, prioritizing disjoint tokens (`jaccard <= 0.35`) and logging conditional overlaps `ov_C`, `ov_F`, and inter-draw Jaccard.
  - **Adaptive Surprisal-Split `Null-B`:** Split `I_C` into equal halves by frozen `Qwen/Qwen2.5-1.5B` BASE surprisal with adaptive budget `m_B = min(10, sum_hi, sum_lo)` and form the budget-canceling 18-dim vector across layers, operators $`\phi \in \{\mathrm{NTS\text{-}M}, \mathrm{SRTD\text{-}lite}, \Lambda_0\}`$ ($`\tau_{0,\phi} \in \{0.02, 0.05, 0.05\}`$), and clouds $`V \in \{U_C, U_F\}`$:

```math
\rho_{\phi,\mathrm{Null\text{-}B}}^{(\ell)}(V) = \log\!\left(\frac{\tau_\phi^{(\ell)}(V \mid M_{C,\mathrm{hi}}) + \tau_{0,\phi}}{\tau_\phi^{(\ell)}(V \mid M_{C,\mathrm{lo}}) + \tau_{0,\phi}}\right)
```

  - **Dual Counterfactual Operators:** Universal `[MASK]` deletion across all encoders plus token-ID iterative left-to-right Gibbs `MLM-Infill` (`j = 1` matching `has_leading_space(orig_tok_1)`, `j >= 2` non-leading-space continuations excluding only the exact original span) on `ModernBERT-large` and `RoBERTa-large`.
- **Vertex-Aligned Topological Shear & Orthogonal Basis:**
  - `NTS-M`: $\tau_{\mathrm{NTS}} = 1 - \rho_S(m_D, m_{D'})$ over Kruskal MST edge union with zero-variance rank guard and Laplace $\tau_0 = 0.02$.
  - `SRTD-lite`: off-diagonal `0.9`-quantile normalization with exact `copy(SubTree)` + mandatory `break` + `Add e to SubTree` (exact `n_0 - 1 = 15` bars) and Laplace $\tau_0 = 0.05$.
  - Persistence landscapes $\Lambda_0$ (`U_C`, `U_F`, `U`), Stage-0-gated joint $\Lambda_1$ (`U`), and exact Vietoris-Rips stability efficiency $`\eta_k = W_\infty / \|D - D'\|_\infty \in [0, 1]`$.
  - `2x2` cross-partition coupling matrix $A_\phi^{(\ell)}$ with orthogonal Walsh-Hadamard basis `(w1, w2, w3, w4)`, yielding exact `48` features (`36` core 0D + `9` `delta_eta0` + `3` Stage-0-gated `delta_rho_lam1`, or `45` if $H_1$ is dropped at Stage 0).

## 3. Canonical Spine, Baselines & Anti-Leakage Locks

- **Canonical Spine (`7,600` total docs):** `3,600` RAID (`1,000 dev_fit`, `1,400 calib` with `800` native human components, `1,200 eval_raid`), `1,200` `DetectRL-X` (`lang == "english"` and `split == "test"`, widened iterative preamble strip), `1,400` Slice 3 (`200` held-out originals + `1,200` Stage-1 open-weight generations including `200` real decoding-time `EASE`, `200` cross-family paraphrases, `100` lex-sub, and `200` paired 2D AI-edited controls), up to `450` `W&I+LOCNESS` (joint pair eligibility + `N.dev.json`), `350` `ELLIPSE`, `200` `PERSUADE 2.0`, and `400` `MAGE` (`utf-8-sig`, inverted label polarity).
- **Disjoint Stage-0 Pilot (`900` docs):** `700` RAID pilot docs (`300` native H, `200` clean AI, `200` attacked AI) plus `200` unused ESL docs, enforcing `comp(Stage0_pilot) ∩ (comp(calib) ∪ comp(final_eval)) = ∅`.
- **Late-2026 Baselines:** `CPD (k = 1)` strictly on BASE `Qwen2.5-1.5B` and BASE `falcon-7b` via length-1 `[w_{t-1}]` (`add_special_tokens=False`, `position_id = 0`, sparse `(w_{t-1}, w_t)` gather), `LAPD`, `RelPPR` ($\frac{1}{L}\sum$ over strict interior maxima), `Binoculars`, `Fast-DetectGPT`, `DivEye-XGB` (9 raw surprisal features), dual-backbone `PHD` (`roberta-base` and `ModernBERT-large`), `Short-PHD`, Study-1 static PH, Study-4 POS-Centroid `CPI-E` (fixing centering projection parity within `1e-12`), `Metric-Shear-Only`, 3-seed supervised `ModernBERT-large` and `DeBERTa-v3-large`, and frozen `desklib/ai-text-detector-v1.01` (barred from RAID OOD).

## 4. Stage-0 Go/No-Go Kill-Gate & Confirmatory Holm Family (`M = 12`)

Stage 0 evaluates all 4 pre-registered gates using 5-fold component-GroupKFold out-of-fold models trained strictly on the `700`-doc RAID pilot subset (excluding the `200` ESL docs):

1. **Gate 0 (Integrity & Attrition):** `0` component/calib/eval leaks, `0` source-label determinism violations, shallow AUROC `< 0.99`, no-op delta `<= 1e-12`, `W&I+LOCNESS` CEFR A retention `>= 70%`, clean-vs-`article_deletion` retention gap `<= 10 pp`, and TDA `<= 10 ms/doc`.
2. **Gate 2 (Joint `H_1` Sub-Gate):** Drop the `3` `delta_rho_lam1` columns (locking `45` dims) if joint `PD_1` is empty on `> 30%` of pilot docs or fails to beat Random-POS Bipartition Null (`p >= 0.01`).
3. **Gate 3 (Separability & Tier-A Survival):** Pilot OOF AUROC `>= 0.72`, `>= +0.12` above Random-POS Null, Tier-A residualized AUROC `>= 0.58` (cluster-robust sandwich Wald `p < 1e-3`), and OOF `Null-B` $R^2 < 0.85$.
4. **Gate 4 (Strict Mechanistic Lift — AND):** Beats Study-1 static PH by `>= +0.03` AUROC **AND** beats BOTH Study-4 POS-Centroid `CPI-E` and `Metric-Shear-Only` by `>= +0.010` `sAUC@1%`.

If Gate 4 triggers a stop, all SHA-256 artifacts freeze without post-hoc feature mining and the study executes the pre-registered **Honest Negative / Centroid-vs-Topology Deconstruction** publication path. If Stage 0 passes all 4 gates, Stages 1–4 execute and Stage 5 evaluates the `M = 12` Holm-Bonferroni confirmatory family (`C1`–`C12`, $\alpha_{\mathrm{FWER}} = 0.05$) using conservative Intersection-Union Tests (`p = max_m p_m`), within-slot Bonferroni-2 for `C8`, empirical 99th/95th percentile native thresholds (`8th`/`40th` largest on `800` native `calib` components), Obuchowski clustered DeLong, paired component-cluster bootstrap (`B = 2000`), and Freedman-Lane covariate-residualized $s_\perp$ cluster permutation (`B = 2000`).
