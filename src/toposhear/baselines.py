"""Late-2026 baseline detectors and decoding-time EASE math for TOPOSHEAR.

All core routines operate in pure NumPy/SciPy (float64) with zero mandatory
PyTorch or HuggingFace imports so unit tests run offline on CPU. The optional
PyTorch/Transformers ``EASE`` logits processor imports ``torch`` lazily inside
``make_torch_ease_logits_processor``.

References:
- EASE: Zhou et al. (2026), arXiv:2610.09976v2 (RupertZJC/EASE/src/ease/sampling.py)
- CPD (k=1): Tang et al. (2026), arXiv:2611.32778v1
- LAPD: Wu et al. (2026), arXiv:2604.16923v2 (creator-xi/LAPD)
- RelPPR: Wang et al. (2026), arXiv:2610.33767v3
- Binoculars: Hans et al. (2024), ICML 2024
- Fast-DetectGPT: Bao et al. (2024), ICLR 2024
- DivEye: Basani et al. (2026), arXiv:2509.18880v3
- PHD: Tulchinskii et al. (2023), arXiv:2306.04723v2
- Short-PHD: Wei et al. (2025), arXiv:2504.02873v1
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import math
from typing import Any

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from scipy.special import log_softmax
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import skew as scipy_skew

GLOBAL_SEED: int = 20261206
TAU0_NTS: float = 0.02
TAU0_SRTD: float = 0.05
TAU0_LANDSCAPE: float = 0.05

# Mandatory HF generate() kwargs enforcing the EASE double-temperature guard:
# temperature=1.0, top_k=0, top_p=1.0 ensure HF does not re-scale logits after
# the EASE LogitsProcessor already applies shaped_logits / adaptive_temperature
# and sets -inf outside top-k.
EASE_GENERATE_KWARGS: dict[str, Any] = {
    "do_sample": True,
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "min_new_tokens": 200,
    "max_new_tokens": 320,
}

DIVEYE_FEATURE_NAMES: tuple[str, ...] = (
    "diveye_f1",
    "diveye_f2",
    "diveye_f3",
    "diveye_f4",
    "diveye_f5",
    "diveye_f6",
    "diveye_f7",
    "diveye_f8",
    "diveye_f9",
)

# Deterministic neutral-encyclopedia off-topic prefix per Short-PHD
# (arXiv:2504.02873v1, Section 3.2) for stabilizing 0D PHD on short texts.
SHORT_PHD_PREFIX_TEXT: str = (
    "Abyssal plains cover more than half of the deep ocean floor and sit at "
    "depths between three thousand and six thousand meters below sea level. "
    "They form where fine pelagic clay, siliceous ooze, and turbidity current "
    "deposits gradually blanket irregular basaltic crust created along "
    "mid-ocean spreading ridges. Because sunlight cannot penetrate to these "
    "depths, water temperatures remain close to freezing while hydrostatic "
    "pressure exceeds several hundred atmospheres. Sediment accumulation "
    "proceeds at only a few millimeters per millennium in open basins far from "
    "continental margins, producing exceptionally flat bathymetric gradients "
    "interrupted mainly by isolated seamounts, fracture zones, and polymetallic "
    "nodule fields. Deep thermohaline circulation slowly renews dissolved oxygen "
    "across these basins over centuries, sustaining sparse benthic communities "
    "that depend on sinking marine snow from sunlit surface waters."
)
SHORT_PHD_PREFIX_SHA256: str = hashlib.sha256(
    SHORT_PHD_PREFIX_TEXT.encode("utf-8")
).hexdigest()
SHORT_PHD_ROUNDS: int = 12


def _as_1d_finite(values: Any, *, name: str, min_len: int = 1) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}")
    if arr.size < min_len:
        raise ValueError(f"{name} must have length >= {min_len}, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _as_2d_finite(values: Any, *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _validate_ease_params(
    *,
    top_k: int,
    temperature: float,
    delta: float,
    beta: float,
    w1: float,
    w2: float,
) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k < 2:
        raise ValueError(f"top_k must be an integer >= 2, got {top_k!r}")
    for name, val in (
        ("temperature", temperature),
        ("delta", delta),
        ("beta", beta),
        ("w1", w1),
        ("w2", w2),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float, np.floating)):
            raise TypeError(f"{name} must be numeric")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"{name} must be finite")
    if float(temperature) <= 0.0:
        raise ValueError("temperature must be strictly positive")
    if float(delta) < 0.0:
        raise ValueError("delta must be non-negative")
    if float(beta) < 0.0:
        raise ValueError("beta must be non-negative")


# ---------------------------------------------------------------------------
# 1. Decoding-Time EASE (arXiv:2610.09976v2)
# ---------------------------------------------------------------------------


def ease_shape_logits_np(
    logits: np.ndarray,
    prev_token_id: int,
    step_t: int,
    top_k: int = 20,
    temperature: float = 1.0,
    delta: float = 2.0,
    beta: float = 0.5,
    w1: float = 137.0,
    w2: float = 19.0,
) -> tuple[np.ndarray, float, float]:
    """Apply live-verified EASE entropy-adaptive logit shaping in float64 NumPy.

    Follows ``RupertZJC/EASE/src/ease/sampling.py``:
    1. Select the top-``k`` logits (``k = min(top_k, vocab_size)``).
    2. Compute softmax entropy ``H_t`` over the top-``k`` distribution.
    3. Compute ``gamma_t = clip(1 - H_t / ln(k), 0, 1)``.
    4. Perturb top-``k`` logits:
       ``l_tilde[i] = l[i] + delta * gamma_t * sin(w1 * prev_token_id + w2 * v_i + step_t)``.
    5. Compute adaptive temperature ``tau_t = temperature + beta * gamma_t``.
    6. Return ``shaped_logits / tau_t`` on top-``k`` and ``-inf`` elsewhere,
       alongside ``(gamma_t, tau_t)``.
    """
    _validate_ease_params(
        top_k=top_k,
        temperature=temperature,
        delta=delta,
        beta=beta,
        w1=w1,
        w2=w2,
    )
    if isinstance(prev_token_id, bool) or not isinstance(prev_token_id, (int, np.integer)):
        raise TypeError("prev_token_id must be an integer")
    if int(prev_token_id) < 0:
        raise ValueError("prev_token_id must be non-negative")
    if isinstance(step_t, bool) or not isinstance(step_t, (int, np.integer)):
        raise TypeError("step_t must be an integer")
    if int(step_t) < 0:
        raise ValueError("step_t must be non-negative")

    logits_f64 = np.asarray(logits, dtype=np.float64)
    if logits_f64.ndim != 1:
        raise ValueError(f"logits must be 1D, got shape {logits_f64.shape}")
    if logits_f64.size < 2:
        raise ValueError("logits must have vocabulary size >= 2")
    if np.any(np.isnan(logits_f64)) or np.any(np.isposinf(logits_f64)):
        raise ValueError("logits must not contain NaN or +inf")

    k = min(int(top_k), int(logits_f64.size))
    top_idx = np.argsort(-logits_f64, kind="stable")[:k]
    top_vals = logits_f64[top_idx]
    max_val = float(np.max(top_vals))
    if not math.isfinite(max_val):
        raise ValueError("top-k logits contain no finite entries")

    shifted = top_vals - max_val
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals)
    # Safe entropy over strictly positive probabilities.
    entropy_t = float(-np.sum(np.where(probs > 0.0, probs * np.log(np.maximum(probs, 1e-300)), 0.0)))
    max_entropy = math.log(k)
    gamma_t = float(np.clip(1.0 - (entropy_t / max_entropy), 0.0, 1.0))

    phase = float(w1) * float(prev_token_id) + float(w2) * top_idx.astype(np.float64) + float(step_t)
    shaped_top = top_vals + float(delta) * gamma_t * np.sin(phase)
    adaptive_temperature = float(temperature) + float(beta) * gamma_t

    out = np.full(logits_f64.shape, -np.inf, dtype=np.float64)
    out[top_idx] = shaped_top / adaptive_temperature
    return out, gamma_t, adaptive_temperature


def make_torch_ease_logits_processor(
    top_k: int = 20,
    temperature: float = 1.0,
    delta: float = 2.0,
    beta: float = 0.5,
    w1: float = 137.0,
    w2: float = 19.0,
    prompt_length: int | None = None,
) -> Any:
    """Create a lazy-imported PyTorch/Transformers EASE ``LogitsProcessor``.

    Mirrors ``ease_shape_logits_np`` exactly in float64 before casting back to
    ``scores.dtype``. Intended for use with ``EASE_GENERATE_KWARGS`` on Colab.
    """
    _validate_ease_params(
        top_k=top_k,
        temperature=temperature,
        delta=delta,
        beta=beta,
        w1=w1,
        w2=w2,
    )
    if prompt_length is not None and (
        isinstance(prompt_length, bool)
        or not isinstance(prompt_length, int)
        or prompt_length < 1
    ):
        raise ValueError("prompt_length must be a positive integer or None")

    import torch  # noqa: PLC0415

    try:
        from transformers import LogitsProcessor as _BaseLogitsProcessor  # noqa: PLC0415
    except ImportError:
        _BaseLogitsProcessor = object

    class EASELogitsProcessor(_BaseLogitsProcessor):  # type: ignore[misc,valid-type]
        """Entropy-Adaptive Sinusoidal Logit Shaping processor (arXiv:2610.09976v2)."""

        def __init__(self) -> None:
            self.top_k = int(top_k)
            self.temperature = float(temperature)
            self.delta = float(delta)
            self.beta = float(beta)
            self.w1 = float(w1)
            self.w2 = float(w2)
            self.prompt_length = prompt_length
            self._initial_len: int | None = prompt_length

        def reset(self) -> None:
            self._initial_len = self.prompt_length

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            if self._initial_len is None:
                self._initial_len = int(input_ids.shape[1])
            step_t = max(0, int(input_ids.shape[1]) - self._initial_len)

            scores_f64 = scores.to(dtype=torch.float64)
            vocab_size = int(scores_f64.shape[-1])
            k = min(self.top_k, vocab_size)
            top_vals, top_idx = torch.topk(scores_f64, k=k, dim=-1, largest=True, sorted=True)

            probs = torch.softmax(top_vals, dim=-1)
            entropy = -(probs * torch.log(probs.clamp_min(1e-300))).sum(dim=-1, keepdim=True)
            gamma = torch.clamp(1.0 - entropy / math.log(k), min=0.0, max=1.0)

            prev_ids = input_ids[:, -1:].to(device=scores_f64.device, dtype=torch.float64)
            phase = self.w1 * prev_ids + self.w2 * top_idx.to(dtype=torch.float64) + float(step_t)
            shaped_top = top_vals + self.delta * gamma * torch.sin(phase)
            adaptive_temp = self.temperature + self.beta * gamma

            out = torch.full_like(scores_f64, float("-inf"))
            out.scatter_(dim=-1, index=top_idx, src=shaped_top / adaptive_temp)
            return out.to(dtype=scores.dtype)

    return EASELogitsProcessor()


# ---------------------------------------------------------------------------
# 2. CPD (k=1) (arXiv:2611.32778v1)
# ---------------------------------------------------------------------------


def build_cpd_k1_unique_inputs(
    token_id_sequences: Sequence[Sequence[int]],
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Build length-1 unique preceding-token inputs ``[w_{t-1}]`` for CPD (k=1).

    Strictly enforces:
    - ZERO ``[BOS]`` token is ever prepended (``add_special_tokens=False``, ``position_id=0``).
    - Output ``unique_inputs`` always has shape ``(N_unique, 1)`` and dtype ``int64``.
    - Observed pairs ``(w_{t-1}, w_t)`` cover targets ``t = 2, ..., T`` (0-indexed ``1 .. T-1``)
      in exact sequence and position order.
    """
    observed_pairs: list[tuple[int, int]] = []
    unique_prev: set[int] = set()

    for seq_idx, seq in enumerate(token_id_sequences):
        ids: list[int] = []
        for tok in seq:
            if isinstance(tok, bool) or not isinstance(tok, (int, np.integer)):
                raise TypeError(f"token_id_sequences[{seq_idx}] contains non-integer token {tok!r}")
            tid = int(tok)
            if tid < 0:
                raise ValueError(f"token_id_sequences[{seq_idx}] contains negative token id {tid}")
            ids.append(tid)
        for pos in range(1, len(ids)):
            prev_tok = ids[pos - 1]
            target_tok = ids[pos]
            observed_pairs.append((prev_tok, target_tok))
            unique_prev.add(prev_tok)

    if not unique_prev:
        return np.empty((0, 1), dtype=np.int64), observed_pairs

    sorted_prev = sorted(unique_prev)
    unique_inputs = np.asarray(sorted_prev, dtype=np.int64).reshape(-1, 1)
    return unique_inputs, observed_pairs


def group_targets_by_prev_token(
    observed_pairs: Sequence[tuple[int, int]],
) -> dict[int, np.ndarray]:
    """Group unique target token IDs by preceding token for sparse CPD (k=1) gathering."""
    grouped: dict[int, set[int]] = {}
    for prev_tok, target_tok in observed_pairs:
        grouped.setdefault(int(prev_tok), set()).add(int(target_tok))
    return {
        prev_tok: np.asarray(sorted(targets), dtype=np.int64)
        for prev_tok, targets in grouped.items()
    }


def sparse_gather_cpd_k1_batch(
    batch_prev_ids: Sequence[int] | np.ndarray,
    batch_scores: np.ndarray,
    targets_by_prev: Mapping[int, Sequence[int] | np.ndarray],
    *,
    from_logits: bool = True,
) -> dict[tuple[int, int], float]:
    """Gather ONLY observed ``(w_{t-1}, w_t)`` bigram log-probs from a mini-batch.

    Keeps peak RAM well under 1 GB by discarding unobserved vocabulary columns
    immediately after each length-1 forward batch.
    """
    prev_arr = np.asarray(batch_prev_ids, dtype=np.int64).reshape(-1)
    scores_2d = _as_2d_finite(batch_scores, name="batch_scores")
    if scores_2d.shape[0] != prev_arr.shape[0]:
        raise ValueError(
            f"batch_prev_ids length ({prev_arr.shape[0]}) != batch_scores rows ({scores_2d.shape[0]})"
        )

    log_probs = log_softmax(scores_2d, axis=-1) if from_logits else scores_2d
    vocab_size = log_probs.shape[1]
    gathered: dict[tuple[int, int], float] = {}

    for row_idx, prev_tok in enumerate(prev_arr.tolist()):
        targets = targets_by_prev.get(prev_tok)
        if targets is None or len(targets) == 0:
            continue
        t_arr = np.asarray(targets, dtype=np.int64).reshape(-1)
        if np.any(t_arr < 0) or np.any(t_arr >= vocab_size):
            raise IndexError(f"target token id out of range [0, {vocab_size})")
        row_vals = log_probs[row_idx, t_arr]
        for tgt, val in zip(t_arr.tolist(), row_vals.tolist(), strict=True):
            gathered[(prev_tok, tgt)] = float(val)

    return gathered


def assemble_cpd_k1_sequence_logprobs(
    token_ids: Sequence[int],
    pair_logprobs: Mapping[tuple[int, int], float],
) -> np.ndarray:
    """Assemble aligned ``log p(w_t | w_{t-1})`` for targets ``t = 2, ..., T`` (0-indexed ``1 .. T-1``)."""
    if len(token_ids) < 2:
        raise ValueError("token_ids must have length >= 2 to score targets t = 2..T")
    out = np.empty(len(token_ids) - 1, dtype=np.float64)
    for pos in range(1, len(token_ids)):
        key = (int(token_ids[pos - 1]), int(token_ids[pos]))
        if key not in pair_logprobs:
            raise KeyError(f"Missing CPD (k=1) bigram log-prob for pair {key}")
        out[pos - 1] = float(pair_logprobs[key])
    return out


def compute_cpd_k1_score(
    full_context_logprobs: np.ndarray,
    k1_bigram_logprobs: np.ndarray,
    *,
    normalize: bool = False,
    eps: float = 1e-8,
) -> float:
    """Compute Conditional Probability Difference (CPD, k=1) over targets ``t = 2, ..., T``.

    ``CPD = mean_{t=2..T} (log p(w_t | w_{<t}) - log p(w_t | w_{t-1}))``.
    Higher values indicate stronger long-context probability concentration
    relative to 1-token bigram conditioning (higher = more AI).

    When ``normalize=True``, returns the dispersion-normalized score
    ``mean(diff) / (std(diff) + eps)``.
    """
    full_lp = _as_1d_finite(full_context_logprobs, name="full_context_logprobs")
    k1_lp = _as_1d_finite(k1_bigram_logprobs, name="k1_bigram_logprobs")
    if full_lp.size != k1_lp.size:
        raise ValueError(
            f"full_context_logprobs ({full_lp.size}) and k1_bigram_logprobs ({k1_lp.size}) "
            "must have equal length"
        )
    diff = full_lp - k1_lp
    mean_diff = float(np.mean(diff))
    if not normalize:
        return mean_diff
    return float(mean_diff / (float(np.std(diff, ddof=0)) + float(eps)))


# ---------------------------------------------------------------------------
# 3. LAPD (arXiv:2604.16923v2, creator-xi/LAPD)
# ---------------------------------------------------------------------------


def compute_lapd_from_logits(
    logits_base: np.ndarray,
    logits_inst: np.ndarray,
    target_ids: np.ndarray,
    *,
    sampling_dist: str = "instruct",
    eps: float = 1e-8,
) -> dict[str, float]:
    """Compute exact LAPD alignment log-ratio and analytical sampling-discrepancy z-score.

    At each step ``t``, let ``d_t(v) = log p_inst(v | w_{<t}) - log p_base(v | w_{<t})``.
    Under categorical distribution ``q_t`` (``p_inst`` by default, or ``p_base``):
    - ``mu_t = E_{v ~ q_t}[d_t(v)]``
    - ``sigma_t^2 = Var_{v ~ q_t}[d_t(v)] = sum_v q_t(v) * (d_t(v) - mu_t)^2``
    - ``lapd_raw = mean_t d_t(w_t)``
    - ``lapd_std = (sum_t d_t(w_t) - sum_t mu_t) / (sqrt(sum_t sigma_t^2) + eps)``
    """
    lb = _as_2d_finite(logits_base, name="logits_base")
    li = _as_2d_finite(logits_inst, name="logits_inst")
    if lb.shape != li.shape:
        raise ValueError(f"logits_base shape {lb.shape} != logits_inst shape {li.shape}")
    if sampling_dist not in ("instruct", "base"):
        raise ValueError("sampling_dist must be 'instruct' or 'base'")

    t_steps, vocab_size = lb.shape
    tgt = np.asarray(target_ids, dtype=np.int64)
    if tgt.ndim != 1 or tgt.size != t_steps:
        raise ValueError(f"target_ids must be 1D of length {t_steps}, got shape {tgt.shape}")
    if np.any(tgt < 0) or np.any(tgt >= vocab_size):
        raise IndexError(f"target_ids must lie in [0, {vocab_size})")

    log_p_base = log_softmax(lb, axis=-1)
    log_p_inst = log_softmax(li, axis=-1)
    diff_all = log_p_inst - log_p_base

    row_idx = np.arange(t_steps)
    obs_diff = diff_all[row_idx, tgt]

    q = np.exp(log_p_inst if sampling_dist == "instruct" else log_p_base)
    mu_t = np.sum(q * diff_all, axis=-1)
    var_t = np.sum(q * (diff_all - mu_t[:, None]) ** 2, axis=-1)
    var_t = np.maximum(var_t, 0.0)

    obs_sum = float(np.sum(obs_diff))
    mu_disc = float(np.sum(mu_t))
    sigma_disc = float(math.sqrt(float(np.sum(var_t))))
    lapd_raw = float(np.mean(obs_diff))
    lapd_std = float((obs_sum - mu_disc) / (sigma_disc + float(eps)))

    return {
        "lapd_raw": lapd_raw,
        "lapd_std": lapd_std,
        "obs_sum": obs_sum,
        "mu_discrepancy": mu_disc,
        "sigma_discrepancy": sigma_disc,
    }


def compute_lapd_score(
    base_logprobs: np.ndarray,
    instruct_logprobs: np.ndarray,
    base_probs_or_expected: np.ndarray | None = None,
    instruct_probs_or_expected: np.ndarray | None = None,
    *,
    expected_diff: np.ndarray | None = None,
    var_diff: np.ndarray | None = None,
    sampling_dist: str = "instruct",
    eps: float = 1e-8,
) -> dict[str, float | None]:
    """Compute token-level LAPD alignment log-ratio and optional discrepancy standardization.

    Supports three calling modes:
    1. Log-probs only: returns ``lapd_raw`` and ``obs_sum`` (standardized fields ``None``).
    2. Precomputed per-step discrepancy moments via ``(expected_diff, var_diff)`` or
       1D ``(base_probs_or_expected, instruct_probs_or_expected)`` interpreted as
       ``(mu_t, var_t)``.
    3. Full 2D categorical probability matrices ``(base_probs, instruct_probs)`` of shape
       ``(T, V)`` via ``(base_probs_or_expected, instruct_probs_or_expected)``.
    """
    base_lp = _as_1d_finite(base_logprobs, name="base_logprobs")
    inst_lp = _as_1d_finite(instruct_logprobs, name="instruct_logprobs")
    if base_lp.size != inst_lp.size:
        raise ValueError(
            f"base_logprobs ({base_lp.size}) and instruct_logprobs ({inst_lp.size}) must match"
        )
    if sampling_dist not in ("instruct", "base"):
        raise ValueError("sampling_dist must be 'instruct' or 'base'")

    obs_diff = inst_lp - base_lp
    lapd_raw = float(np.mean(obs_diff))
    obs_sum = float(np.sum(obs_diff))

    mu_t: np.ndarray | None = None
    var_t: np.ndarray | None = None

    if expected_diff is not None or var_diff is not None:
        if expected_diff is None or var_diff is None:
            raise ValueError("expected_diff and var_diff must be provided together")
        mu_t = _as_1d_finite(expected_diff, name="expected_diff")
        var_t = _as_1d_finite(var_diff, name="var_diff")
        if mu_t.size != base_lp.size or var_t.size != base_lp.size:
            raise ValueError("expected_diff and var_diff must match token length")
        if np.any(var_t < -1e-9):
            raise ValueError("var_diff must be non-negative")
        var_t = np.maximum(var_t, 0.0)
    elif base_probs_or_expected is not None or instruct_probs_or_expected is not None:
        if base_probs_or_expected is None or instruct_probs_or_expected is None:
            raise ValueError(
                "base_probs_or_expected and instruct_probs_or_expected must be provided together"
            )
        arr_a = np.asarray(base_probs_or_expected, dtype=np.float64)
        arr_b = np.asarray(instruct_probs_or_expected, dtype=np.float64)
        if arr_a.ndim != arr_b.ndim or arr_a.shape != arr_b.shape:
            raise ValueError(
                f"Distribution/moment inputs must have matching shapes, got {arr_a.shape} vs {arr_b.shape}"
            )
        if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
            raise ValueError("Distribution/moment inputs must be finite")
        if arr_a.ndim == 2:
            if arr_a.shape[0] != base_lp.size:
                raise ValueError("2D probability matrices must have row count equal to sequence length")
            if np.any(arr_a < -1e-12) or np.any(arr_b < -1e-12):
                raise ValueError("Probability matrices must be non-negative")
            p_base = np.maximum(arr_a, 0.0)
            p_inst = np.maximum(arr_b, 0.0)
            p_base = p_base / np.sum(p_base, axis=-1, keepdims=True)
            p_inst = p_inst / np.sum(p_inst, axis=-1, keepdims=True)
            diff_all = np.log(np.maximum(p_inst, 1e-300)) - np.log(np.maximum(p_base, 1e-300))
            q = p_inst if sampling_dist == "instruct" else p_base
            mu_t = np.sum(q * diff_all, axis=-1)
            var_t = np.maximum(np.sum(q * (diff_all - mu_t[:, None]) ** 2, axis=-1), 0.0)
        elif arr_a.ndim == 1:
            if arr_a.size != base_lp.size:
                raise ValueError("1D expected/variance arrays must match sequence length")
            if np.any(arr_b < -1e-9):
                raise ValueError(
                    "1D instruct_probs_or_expected represents per-step variance and must be >= 0; "
                    "pass 2D probability matrices or use compute_lapd_from_logits for raw logits"
                )
            mu_t = arr_a
            var_t = np.maximum(arr_b, 0.0)
        else:
            raise ValueError(f"Unsupported dimensionality {arr_a.ndim} for LAPD moments/probs")

    if mu_t is None or var_t is None:
        return {
            "lapd_raw": lapd_raw,
            "lapd_std": None,
            "obs_sum": obs_sum,
            "mu_discrepancy": None,
            "sigma_discrepancy": None,
        }

    mu_disc = float(np.sum(mu_t))
    sigma_disc = float(math.sqrt(float(np.sum(var_t))))
    lapd_std = float((obs_sum - mu_disc) / (sigma_disc + float(eps)))
    return {
        "lapd_raw": lapd_raw,
        "lapd_std": lapd_std,
        "obs_sum": obs_sum,
        "mu_discrepancy": mu_disc,
        "sigma_discrepancy": sigma_disc,
    }


# ---------------------------------------------------------------------------
# 4. RelPPR (arXiv:2610.33767v3)
# ---------------------------------------------------------------------------


def compute_token_entropy_from_logits(logits: np.ndarray) -> np.ndarray:
    """Compute per-token Shannon entropy (nats) from 2D logits ``(T, V)``."""
    arr = _as_2d_finite(logits, name="logits")
    log_p = log_softmax(arr, axis=-1)
    p = np.exp(log_p)
    ent = -np.sum(p * log_p, axis=-1)
    return np.maximum(ent, 0.0)


def compute_ppr(entropy_seq: np.ndarray) -> float:
    """Compute Peak Prominence Rate ``PPR(s) = (1/L) sum_{t in T(s)} Prom(t)``.

    Uses strict interior local maxima ``t in {1, ..., L-2}`` (1-indexed ``2..L-1``),
    where ``h[t] > h[t-1]`` and ``h[t] > h[t+1]``. For each peak ``t``:
    - ``l_t`` is the nearest index ``< t`` with ``h[l_t] > h[t]`` (or ``0`` if none).
    - ``r_t`` is the nearest index ``> t`` with ``h[r_t] > h[t]`` (or ``L-1`` if none).
    - ``Prom(t) = h[t] - max(min_{i in [l_t, t]} h[i], min_{j in [t, r_t]} h[j])``.
    """
    h = _as_1d_finite(entropy_seq, name="entropy_seq", min_len=1)
    length = int(h.size)
    if length < 3:
        return 0.0

    total_prom = 0.0
    for t in range(1, length - 1):
        val = float(h[t])
        if not (val > float(h[t - 1]) and val > float(h[t + 1])):
            continue

        # Nearest left index strictly higher than h[t], else 0.
        left_min = val
        for i in range(t - 1, -1, -1):
            cur = float(h[i])
            if cur > val:
                break
            if cur < left_min:
                left_min = cur

        # Nearest right index strictly higher than h[t], else L - 1.
        right_min = val
        for j in range(t + 1, length):
            cur = float(h[j])
            if cur > val:
                break
            if cur < right_min:
                right_min = cur

        prom = val - max(left_min, right_min)
        if prom > 0.0:
            total_prom += prom

    return float(total_prom / float(length))


def compute_relppr(
    base_entropy_seq: np.ndarray,
    instruct_entropy_seq: np.ndarray,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Compute normalized Peak Prominence Rate and Relative PPR (arXiv:2610.33767v3).

    Returns ``ppr_base``, ``ppr_inst``, ``norm_ppr_base``, ``norm_ppr_inst``,
    ``rel_ppr``, and ``rel_ppr_diff``.
    """
    h_base = _as_1d_finite(base_entropy_seq, name="base_entropy_seq", min_len=1)
    h_inst = _as_1d_finite(instruct_entropy_seq, name="instruct_entropy_seq", min_len=1)
    if np.any(h_base < -1e-12) or np.any(h_inst < -1e-12):
        raise ValueError("Entropy sequences must be non-negative")
    h_base = np.maximum(h_base, 0.0)
    h_inst = np.maximum(h_inst, 0.0)

    eps_f = float(eps)
    if eps_f <= 0.0 or not math.isfinite(eps_f):
        raise ValueError("eps must be finite and strictly positive")

    ppr_base = compute_ppr(h_base)
    ppr_inst = compute_ppr(h_inst)
    norm_ppr_base = float(ppr_base / (float(np.mean(h_base)) + eps_f))
    norm_ppr_inst = float(ppr_inst / (float(np.mean(h_inst)) + eps_f))
    rel_ppr = float(norm_ppr_base / (norm_ppr_inst + eps_f))
    rel_ppr_diff = float(norm_ppr_base - norm_ppr_inst)

    return {
        "ppr_base": ppr_base,
        "ppr_inst": ppr_inst,
        "norm_ppr_base": norm_ppr_base,
        "norm_ppr_inst": norm_ppr_inst,
        "rel_ppr": rel_ppr,
        "rel_ppr_diff": rel_ppr_diff,
    }


# ---------------------------------------------------------------------------
# 5. Binoculars & Fast-DetectGPT
# ---------------------------------------------------------------------------


def compute_binoculars_score(
    observer_nll: np.ndarray | float,
    cross_entropy_obs_perf: np.ndarray | float,
    eps: float = 1e-8,
) -> float:
    """Compute polarity-standardized Binoculars AI score (higher = more AI).

    Standard Binoculars ratio is ``bino_ratio = mean(observer_nll) / (mean(X-PPL) + eps)``,
    where lower values indicate AI text. This function returns
    ``ai_score = -bino_ratio`` so that higher values ALWAYS indicate more AI.
    """
    obs_arr = np.asarray(observer_nll, dtype=np.float64)
    ce_arr = np.asarray(cross_entropy_obs_perf, dtype=np.float64)
    if obs_arr.ndim > 1 or ce_arr.ndim > 1:
        raise ValueError("observer_nll and cross_entropy_obs_perf must be scalar or 1D")
    if obs_arr.size == 0 or ce_arr.size == 0:
        raise ValueError("observer_nll and cross_entropy_obs_perf must be non-empty")
    if obs_arr.ndim == 1 and ce_arr.ndim == 1 and obs_arr.size != ce_arr.size:
        raise ValueError("1D observer_nll and cross_entropy_obs_perf must have equal length")
    if not (np.all(np.isfinite(obs_arr)) and np.all(np.isfinite(ce_arr))):
        raise ValueError("observer_nll and cross_entropy_obs_perf must be finite")

    mean_nll = float(np.mean(obs_arr))
    mean_ce = float(np.mean(ce_arr))
    if mean_ce < -1e-12:
        raise ValueError("cross_entropy_obs_perf mean must be non-negative")
    bino_ratio = mean_nll / (max(mean_ce, 0.0) + float(eps))
    return float(-bino_ratio)


def compute_binoculars_from_logits(
    logits_observer: np.ndarray,
    logits_performer: np.ndarray,
    target_ids: np.ndarray,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Compute Binoculars observer NLL, cross-entropy, raw ratio, and ``ai_score = -bino_ratio``."""
    lo = _as_2d_finite(logits_observer, name="logits_observer")
    lp = _as_2d_finite(logits_performer, name="logits_performer")
    if lo.shape != lp.shape:
        raise ValueError(f"logits_observer shape {lo.shape} != logits_performer shape {lp.shape}")
    t_steps, vocab_size = lo.shape
    tgt = np.asarray(target_ids, dtype=np.int64)
    if tgt.ndim != 1 or tgt.size != t_steps:
        raise ValueError(f"target_ids must be 1D of length {t_steps}")
    if np.any(tgt < 0) or np.any(tgt >= vocab_size):
        raise IndexError(f"target_ids must lie in [0, {vocab_size})")

    log_p_obs = log_softmax(lo, axis=-1)
    p_perf = np.exp(log_softmax(lp, axis=-1))

    obs_nll_t = -log_p_obs[np.arange(t_steps), tgt]
    ce_t = -np.sum(p_perf * log_p_obs, axis=-1)

    mean_obs_nll = float(np.mean(obs_nll_t))
    mean_ce = float(np.mean(ce_t))
    ai_score = compute_binoculars_score(obs_nll_t, ce_t, eps=eps)
    return {
        "observer_nll": mean_obs_nll,
        "cross_entropy": mean_ce,
        "bino_ratio": -ai_score,
        "ai_score": ai_score,
    }


def compute_fast_detectgpt_score(
    target_logprobs: np.ndarray,
    expected_logprobs: np.ndarray,
    var_logprobs: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """Compute analytical Fast-DetectGPT conditional probability curvature.

    ``d(x) = sum_t (log p(w_t) - mu_t) / (sqrt(sum_t sigma_t^2) + eps)``.
    Higher values indicate stronger positive curvature (higher = more AI).
    """
    lp = _as_1d_finite(target_logprobs, name="target_logprobs")
    mu = _as_1d_finite(expected_logprobs, name="expected_logprobs")
    var = _as_1d_finite(var_logprobs, name="var_logprobs")
    if not (lp.size == mu.size == var.size):
        raise ValueError("target_logprobs, expected_logprobs, and var_logprobs must have equal length")
    if np.any(var < -1e-9):
        raise ValueError("var_logprobs must be non-negative")
    var_pos = np.maximum(var, 0.0)
    numerator = float(np.sum(lp - mu))
    denom = math.sqrt(float(np.sum(var_pos))) + float(eps)
    return float(numerator / denom)


def compute_fast_detectgpt_from_logits(
    logits_scoring: np.ndarray,
    target_ids: np.ndarray,
    logits_reference: np.ndarray | None = None,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Compute analytical Fast-DetectGPT score directly from scoring (and optional reference) logits."""
    ls = _as_2d_finite(logits_scoring, name="logits_scoring")
    lr = ls if logits_reference is None else _as_2d_finite(logits_reference, name="logits_reference")
    if ls.shape != lr.shape:
        raise ValueError(f"logits_scoring shape {ls.shape} != logits_reference shape {lr.shape}")

    t_steps, vocab_size = ls.shape
    tgt = np.asarray(target_ids, dtype=np.int64)
    if tgt.ndim != 1 or tgt.size != t_steps:
        raise ValueError(f"target_ids must be 1D of length {t_steps}")
    if np.any(tgt < 0) or np.any(tgt >= vocab_size):
        raise IndexError(f"target_ids must lie in [0, {vocab_size})")

    log_p_score = log_softmax(ls, axis=-1)
    q_ref = np.exp(log_softmax(lr, axis=-1))

    obs_lp = log_p_score[np.arange(t_steps), tgt]
    mu_t = np.sum(q_ref * log_p_score, axis=-1)
    var_t = np.maximum(np.sum(q_ref * (log_p_score - mu_t[:, None]) ** 2, axis=-1), 0.0)
    score = compute_fast_detectgpt_score(obs_lp, mu_t, var_t, eps=eps)
    return {
        "score": score,
        "obs_sum": float(np.sum(obs_lp)),
        "expected_sum": float(np.sum(mu_t)),
        "std_sum": float(math.sqrt(float(np.sum(var_t)))),
    }


# ---------------------------------------------------------------------------
# 6. DivEye (arXiv:2509.18880v3)
# ---------------------------------------------------------------------------


def compute_diveye_9_features(surprisals: np.ndarray) -> dict[str, float]:
    """Compute the 9 DivEye surprisal-diversity features for downstream XGBoost/LR.

    Requires ``len(surprisals) >= 4`` so 1st- through 4th-order moments and
    2nd-order finite differences are well-defined and finite (zero-variance
    inputs safely map skewness, kurtosis, and histogram entropy to ``0.0``).

    Feature mapping:
    - ``diveye_f1``: mean token surprisal
    - ``diveye_f2``: variance of token surprisal (population, ``ddof=0``)
    - ``diveye_f3``: unbiased skewness of token surprisal (``0.0`` if constant)
    - ``diveye_f4``: unbiased excess Fisher kurtosis of token surprisal (``0.0`` if constant)
    - ``diveye_f5``: mean first-order surprisal difference ``s[t] - s[t-1]``
    - ``diveye_f6``: variance of first-order surprisal differences
    - ``diveye_f7``: mean absolute first-order surprisal jump ``|s[t] - s[t-1]|``
    - ``diveye_f8``: mean absolute second-order surprisal acceleration ``|s[t] - 2 s[t-1] + s[t-2]|``
    - ``diveye_f9``: Shannon entropy of adaptive-bin surprisal histogram (``0.0`` if constant)
    """
    s = _as_1d_finite(surprisals, name="surprisals", min_len=4)
    d1 = np.diff(s, n=1)
    d2 = np.diff(s, n=2)

    mean_s = float(np.mean(s))
    var_s = float(np.var(s, ddof=0))
    span = float(np.max(s) - np.min(s))

    if var_s <= 1e-24 or span <= 1e-12:
        skew_s = 0.0
        kurt_s = 0.0
        hist_ent = 0.0
    else:
        skew_raw = float(scipy_skew(s, bias=False))
        kurt_raw = float(scipy_kurtosis(s, fisher=True, bias=False))
        skew_s = skew_raw if math.isfinite(skew_raw) else 0.0
        kurt_s = kurt_raw if math.isfinite(kurt_raw) else 0.0
        n_bins = min(10, max(4, int(math.sqrt(s.size))))
        counts, _ = np.histogram(s, bins=n_bins)
        probs = counts.astype(np.float64) / float(np.sum(counts))
        pos = probs > 0.0
        hist_ent = float(-np.sum(probs[pos] * np.log(probs[pos])))

    return {
        "diveye_f1": mean_s,
        "diveye_f2": var_s,
        "diveye_f3": skew_s,
        "diveye_f4": kurt_s,
        "diveye_f5": float(np.mean(d1)),
        "diveye_f6": float(np.var(d1, ddof=0)),
        "diveye_f7": float(np.mean(np.abs(d1))),
        "diveye_f8": float(np.mean(np.abs(d2))),
        "diveye_f9": hist_ent,
    }


# ---------------------------------------------------------------------------
# 7. PHD (arXiv:2306.04723v2) & Short-PHD (arXiv:2504.02873v1)
# ---------------------------------------------------------------------------


def estimate_phd_from_embeddings(
    X: np.ndarray,
    alpha: float = 1.0,
    min_points: int = 16,
    max_points: int | None = None,
    point_jump: int = 4,
    n_reruns: int = 3,
    seed: int = GLOBAL_SEED,
) -> float:
    """Estimate 0D Persistent Homology Dimension (PHD) via MST alpha-weighted length.

    For subsample sizes ``n`` from ``min_points`` to ``max_points`` (step ``point_jump``):
    computes the mean ``alpha``-weighted Euclidean MST total length
    ``E_alpha(S) = sum_{e in MST(S)} |e|^alpha`` over ``n_reruns`` random subsamples,
    fits log-log OLS ``log E_alpha(n) = m * log(n) + b``, and returns
    ``PHD = alpha / (1 - m)``.

    Safe degenerate fallbacks:
    - Returns ``0.0`` when fewer than 4 points exist or all pairwise distances vanish.
    - Returns ambient dimension ``float(X.shape[1])`` when noisy small-sample slope
      satisfies ``1 - m <= 1e-6``.
    """
    pts = _as_2d_finite(X, name="X")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
        raise TypeError("alpha must be numeric")
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f <= 0.0:
        raise ValueError("alpha must be finite and strictly positive")
    if isinstance(min_points, bool) or not isinstance(min_points, int) or min_points < 2:
        raise ValueError("min_points must be an integer >= 2")
    if isinstance(point_jump, bool) or not isinstance(point_jump, int) or point_jump < 1:
        raise ValueError("point_jump must be an integer >= 1")
    if isinstance(n_reruns, bool) or not isinstance(n_reruns, int) or n_reruns < 1:
        raise ValueError("n_reruns must be an integer >= 1")

    n_total, ambient_dim = pts.shape
    if n_total < 4:
        return 0.0

    eff_max = n_total if max_points is None else min(int(max_points), n_total)
    if eff_max < 4:
        return 0.0

    if eff_max >= min_points:
        sizes = list(range(min_points, eff_max + 1, point_jump))
        if sizes[-1] != eff_max:
            sizes.append(eff_max)
        if len(sizes) < 2:
            sizes = [max(4, eff_max // 2), eff_max]
    else:
        lo = max(4, eff_max // 2)
        step = max(1, (eff_max - lo) // 3)
        sizes = sorted(set(list(range(lo, eff_max + 1, step)) + [eff_max]))
        if len(sizes) < 2:
            return 0.0

    dist_mat = cdist(pts, pts, metric="euclidean")
    if float(np.max(dist_mat)) <= 1e-15:
        return 0.0

    rng = np.random.default_rng(seed)
    log_ns: list[float] = []
    log_es: list[float] = []

    for n_sub in sizes:
        energies: list[float] = []
        runs = 1 if n_sub == n_total else n_reruns
        for _ in range(runs):
            if n_sub == n_total:
                sub_d = dist_mat
            else:
                idx = rng.choice(n_total, size=n_sub, replace=False)
                sub_d = dist_mat[np.ix_(idx, idx)]
            mst = minimum_spanning_tree(sub_d)
            edge_lengths = mst.data
            if edge_lengths.size == 0:
                energies.append(0.0)
            else:
                energies.append(float(np.sum(np.power(edge_lengths, alpha_f))))
        mean_energy = float(np.mean(energies))
        if mean_energy > 0.0 and math.isfinite(mean_energy):
            log_ns.append(math.log(float(n_sub)))
            log_es.append(math.log(mean_energy))

    if len(log_ns) < 2:
        return 0.0

    x_log = np.asarray(log_ns, dtype=np.float64)
    y_log = np.asarray(log_es, dtype=np.float64)
    x_centered = x_log - np.mean(x_log)
    denom = float(np.dot(x_centered, x_centered))
    if denom <= 1e-18:
        return 0.0
    slope = float(np.dot(x_centered, y_log - np.mean(y_log)) / denom)
    if not math.isfinite(slope):
        return 0.0
    if 1.0 - slope <= 1e-6:
        return float(ambient_dim)
    return float(alpha_f / (1.0 - slope))


def prepend_short_phd_prefix(
    text: str,
    prefix: str = SHORT_PHD_PREFIX_TEXT,
) -> str:
    """Prepend the deterministic Short-PHD off-topic encyclopedia prefix."""
    if not isinstance(text, str) or not isinstance(prefix, str):
        raise TypeError("text and prefix must be strings")
    cleaned = text.strip()
    return f"{prefix}\n\n{cleaned}" if cleaned else prefix


__all__ = [
    "DIVEYE_FEATURE_NAMES",
    "EASE_GENERATE_KWARGS",
    "GLOBAL_SEED",
    "SHORT_PHD_PREFIX_SHA256",
    "SHORT_PHD_PREFIX_TEXT",
    "SHORT_PHD_ROUNDS",
    "TAU0_LANDSCAPE",
    "TAU0_NTS",
    "TAU0_SRTD",
    "assemble_cpd_k1_sequence_logprobs",
    "build_cpd_k1_unique_inputs",
    "compute_binoculars_from_logits",
    "compute_binoculars_score",
    "compute_cpd_k1_score",
    "compute_diveye_9_features",
    "compute_fast_detectgpt_from_logits",
    "compute_fast_detectgpt_score",
    "compute_lapd_from_logits",
    "compute_lapd_score",
    "compute_ppr",
    "compute_relppr",
    "compute_token_entropy_from_logits",
    "ease_shape_logits_np",
    "estimate_phd_from_embeddings",
    "group_targets_by_prev_token",
    "make_torch_ease_logits_processor",
    "prepend_short_phd_prefix",
    "sparse_gather_cpd_k1_batch",
]
