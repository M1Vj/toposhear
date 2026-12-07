"""Matched-null intervention selectors: coupled Null-A, adaptive Null-B, single-subword, random-POS."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import hashlib
import math
from typing import Any

from .config import GLOBAL_SEED, NULL_A_REPEATS, SUBWORD_BUDGET
from .contracts import derive_seed


def _fertility_of(fertilities: Mapping[int, int] | Sequence[int], idx: int) -> int:
    val = fertilities[idx]
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"fertility for word {idx} must be a positive integer; got {val!r}")
    return val


def _surprisal_of(surprisals: Mapping[int, float] | Sequence[float], idx: int) -> float:
    val = float(surprisals[idx])
    if not math.isfinite(val):
        raise ValueError(f"surprisal for word {idx} must be finite; got {val!r}")
    return val


def _round_robin_order(
    indices: Sequence[int],
    *,
    doc_id: str,
    salt: str,
    seed: int,
    n_words: int | None = None,
) -> list[int]:
    """Order indices by deterministic quartile round-robin SHA-256 hash rank."""

    if not indices:
        return []
    sorted_all = sorted(indices)
    total = len(sorted_all)
    rank_pos = {idx: pos for pos, idx in enumerate(sorted_all)}

    def hash_key(word_idx: int) -> tuple[bytes, int]:
        digest = hashlib.sha256(
            f"{seed}:{doc_id}:{salt}:{word_idx}".encode("utf-8")
        ).digest()
        return (digest, word_idx)

    buckets: list[list[int]] = [[], [], [], []]
    for idx in sorted_all:
        if n_words is not None and n_words > 0:
            q = min(3, (4 * idx) // n_words)
        else:
            q = min(3, (4 * rank_pos[idx]) // total)
        buckets[q].append(idx)

    for q in range(4):
        buckets[q].sort(key=hash_key)

    start_q = derive_seed(f"{doc_id}:{salt}:qstart", seed=seed) % 4
    order: list[int] = []
    cursors = [0, 0, 0, 0]
    while len(order) < total:
        for offset in range(4):
            q = (start_q + offset) % 4
            if cursors[q] < len(buckets[q]):
                order.append(buckets[q][cursors[q]])
                cursors[q] += 1
    return order


def _priority_targets(target_sub: int, tol: int) -> list[int]:
    cands = [target_sub]
    for delta in range(1, tol + 1):
        if target_sub - delta >= 0:
            cands.append(target_sub - delta)
        cands.append(target_sub + delta)
    return cands


def _greedy_and_dp_tier0(
    tier0: Sequence[int],
    fert_map: Mapping[int, int],
    target_sub: int,
    tol: int,
) -> list[int] | None:
    """Fast greedy pass with swap/exact-DP repair strictly inside ``tier0``."""

    if target_sub == 0:
        return []
    if not tier0:
        return None

    max_s = target_sub + tol
    # 1. Fast greedy pass aiming for exact target_sub.
    chosen: list[int] = []
    chosen_set: set[int] = set()
    cur = 0
    for idx in tier0:
        f = fert_map[idx]
        if cur + f <= target_sub:
            chosen.append(idx)
            chosen_set.add(idx)
            cur += f
            if cur == target_sub:
                return sorted(chosen)

    # Try 1-for-1 swap to hit exact target_sub while keeping greedy order.
    if cur < target_sub:
        need = target_sub - cur
        unused = [idx for idx in tier0 if idx not in chosen_set]
        for u in unused:
            fu = fert_map[u]
            if fu == need:
                return sorted(chosen + [u])
        for i, c in enumerate(chosen):
            fc = fert_map[c]
            for u in unused:
                if fert_map[u] - fc == need:
                    repaired = list(chosen)
                    repaired[i] = u
                    return sorted(repaired)

    # 2. Exact subset-sum DP over tier0 preserving earliest round-robin preference.
    dp: list[tuple[int, ...] | None] = [None] * (max_s + 1)
    dp[0] = ()
    for idx in tier0:
        f = fert_map[idx]
        if f > max_s:
            continue
        for s in range(max_s - f, -1, -1):
            prev = dp[s]
            if prev is not None and dp[s + f] is None:
                dp[s + f] = prev + (idx,)
        if dp[target_sub] is not None:
            return sorted(dp[target_sub])

    for cand_s in _priority_targets(target_sub, tol):
        if 0 <= cand_s <= max_s and dp[cand_s] is not None:
            return sorted(dp[cand_s])
    return None


def _dp_min_overlap(
    tier0: Sequence[int],
    tier1: Sequence[int],
    fert_map: Mapping[int, int],
    target_sub: int,
    tol: int,
) -> list[int] | None:
    """Exact subset-sum DP minimizing tier1 overlap, then distance to ``target_sub``."""

    max_s = target_sub + tol
    # dp[s] = (n_tier1_used, chosen_tuple)
    dp: list[tuple[int, tuple[int, ...]] | None] = [None] * (max_s + 1)
    dp[0] = (0, ())

    for is_overlap, group in ((0, tier0), (1, tier1)):
        for idx in group:
            f = fert_map[idx]
            if f > max_s:
                continue
            for s in range(max_s - f, -1, -1):
                entry = dp[s]
                if entry is None:
                    continue
                new_ov = entry[0] + is_overlap
                cur_best = dp[s + f]
                if cur_best is None or new_ov < cur_best[0]:
                    dp[s + f] = (new_ov, entry[1] + (idx,))

    best_choice: tuple[int, int, int, tuple[int, ...]] | None = None
    for rank_idx, cand_s in enumerate(_priority_targets(target_sub, tol)):
        if 0 <= cand_s <= max_s and dp[cand_s] is not None:
            ov_count, subset = dp[cand_s]
            key = (ov_count, abs(cand_s - target_sub), rank_idx)
            if best_choice is None or key < best_choice[:3]:
                best_choice = (*key, subset)
    if best_choice is None:
        return None
    return sorted(best_choice[3])


def pick_subword_budget_exact(
    pool_indices: Sequence[int],
    fertilities: Mapping[int, int] | Sequence[int],
    target_sub: int,
    doc_id: str,
    salt: str,
    tol: int = 1,
    preferred_avoid: Iterable[int] | None = None,
    *,
    n_words: int | None = None,
    seed: int = GLOBAL_SEED,
) -> list[int]:
    """Select word indices from ``pool_indices`` hitting ``target_sub ± tol`` subwords.

    Uses quartile round-robin SHA-256 ordering with swap and exact subset-sum DP
    repair, prioritizing tokens disjoint from ``preferred_avoid`` before falling
    back to minimal-overlap solutions.
    """

    if not isinstance(doc_id, str) or not doc_id:
        raise ValueError("doc_id must be a non-empty string")
    if not isinstance(salt, str) or not salt:
        raise ValueError("salt must be a non-empty string")
    if isinstance(target_sub, bool) or not isinstance(target_sub, int) or target_sub < 0:
        raise ValueError("target_sub must be a non-negative integer")
    if isinstance(tol, bool) or not isinstance(tol, int) or tol < 0:
        raise ValueError("tol must be a non-negative integer")
    if target_sub == 0:
        return []

    unique_pool = sorted(set(int(i) for i in pool_indices))
    if not unique_pool:
        raise ValueError("pool_indices must not be empty")
    fert_map = {idx: _fertility_of(fertilities, idx) for idx in unique_pool}

    avoid_set = set(int(i) for i in preferred_avoid) if preferred_avoid is not None else set()
    tier0_raw = [idx for idx in unique_pool if idx not in avoid_set]
    tier1_raw = [idx for idx in unique_pool if idx in avoid_set]

    tier0 = _round_robin_order(
        tier0_raw, doc_id=doc_id, salt=f"{salt}:t0", seed=seed, n_words=n_words
    )
    tier1 = _round_robin_order(
        tier1_raw, doc_id=doc_id, salt=f"{salt}:t1", seed=seed, n_words=n_words
    )

    result = _greedy_and_dp_tier0(tier0, fert_map, target_sub, tol)
    if result is not None:
        return result

    if tier1:
        result = _dp_min_overlap(tier0, tier1, fert_map, target_sub, tol)
        if result is not None:
            return result

    total_avail = sum(fert_map.values())
    raise ValueError(
        f"cannot satisfy subword budget {target_sub}±{tol} from pool "
        f"(size={len(unique_pool)}, total_subwords={total_avail})"
    )


def _jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union > 0 else 0.0


def draw_interventions_and_null_a(
    doc_id: str,
    i_c: Sequence[int],
    i_f: Sequence[int],
    fertilities: Mapping[int, int] | Sequence[int],
    budget: int = SUBWORD_BUDGET,
    repeats: int = NULL_A_REPEATS,
    *,
    n_words: int | None = None,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Draw ``M_C``, ``M_F`` (``budget±1``) and coupled 50/50 ``Null-A`` (exact ``budget``).

    Coupled sequential packing draws ``s_C ~ (budget // 2) ± 1`` from ``I_C`` and
    then **exact** ``s_F = budget - s_C`` (``tol=0``) from ``I_F``, prioritizing
    tokens disjoint from ``M_C ∪ M_F``. Logs conditional overlaps ``ov_C``,
    ``ov_F``, ``jacc_union``, ``inter_draw_jacc``, and ``strict_disjoint_ov0``
    """

    if budget <= 1:
        raise ValueError("budget must be >= 2")
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    c_set = set(int(i) for i in i_c)
    f_set = set(int(i) for i in i_f)
    if c_set & f_set:
        raise ValueError("i_c and i_f must be strictly disjoint")

    m_c = pick_subword_budget_exact(
        i_c, fertilities, budget, doc_id, "M_C", tol=1, n_words=n_words, seed=seed
    )
    m_f = pick_subword_budget_exact(
        i_f, fertilities, budget, doc_id, "M_F", tol=1, n_words=n_words, seed=seed
    )
    m_c_set = set(m_c)
    m_f_set = set(m_f)
    m_union = m_c_set | m_f_set

    half = budget // 2
    null_a_draws: list[list[int]] = []
    null_a_c_draws: list[list[int]] = []
    null_a_f_draws: list[list[int]] = []
    null_a_subs: list[int] = []
    null_a_c_subs: list[int] = []
    null_a_f_subs: list[int] = []
    ov_c_list: list[float] = []
    ov_f_list: list[float] = []
    jacc_union_list: list[float] = []

    for r in range(repeats):
        chosen_pair: tuple[list[int], list[int]] | None = None
        # Primary coupled sequential path: draw s_C ~ half ± 1, then exact s_F = budget - s_C (tol=0).
        c_draw = pick_subword_budget_exact(
            i_c,
            fertilities,
            half,
            doc_id,
            f"nullA_C_{r}",
            tol=1,
            preferred_avoid=m_c_set,
            n_words=n_words,
            seed=seed,
        )
        s_c = sum(_fertility_of(fertilities, w) for w in c_draw)
        s_f = budget - s_c
        try:
            f_draw = pick_subword_budget_exact(
                i_f,
                fertilities,
                s_f,
                doc_id,
                f"nullA_F_{r}",
                tol=0,
                preferred_avoid=m_f_set,
                n_words=n_words,
                seed=seed,
            )
            chosen_pair = (c_draw, f_draw)
        except ValueError:
            # Rare fallback if s_F has no exact subset in I_F: try alternate s_C in {half, half-1, half+1}.
            for alt_sc in (half, half - 1, half + 1):
                if alt_sc == s_c or alt_sc <= 0 or alt_sc >= budget:
                    continue
                try:
                    alt_c = pick_subword_budget_exact(
                        i_c,
                        fertilities,
                        alt_sc,
                        doc_id,
                        f"nullA_C_{r}_alt{alt_sc}",
                        tol=0,
                        preferred_avoid=m_c_set,
                        n_words=n_words,
                        seed=seed,
                    )
                    alt_f = pick_subword_budget_exact(
                        i_f,
                        fertilities,
                        budget - alt_sc,
                        doc_id,
                        f"nullA_F_{r}_alt{alt_sc}",
                        tol=0,
                        preferred_avoid=m_f_set,
                        n_words=n_words,
                        seed=seed,
                    )
                    chosen_pair = (alt_c, alt_f)
                    break
                except ValueError:
                    continue

        if chosen_pair is None:
            raise ValueError(
                f"coupled Null-A draw {r} failed to pack exact budget {budget}"
            )

        c_sel, f_sel = chosen_pair
        c_sel_set = set(c_sel)
        f_sel_set = set(f_sel)
        combined = sorted(c_sel_set | f_sel_set)
        c_sub = sum(_fertility_of(fertilities, w) for w in c_sel)
        f_sub = sum(_fertility_of(fertilities, w) for w in f_sel)

        null_a_c_draws.append(c_sel)
        null_a_f_draws.append(f_sel)
        null_a_draws.append(combined)
        null_a_c_subs.append(c_sub)
        null_a_f_subs.append(f_sub)
        null_a_subs.append(c_sub + f_sub)

        ov_c_list.append(len(c_sel_set & m_c_set) / len(c_sel_set) if c_sel_set else 0.0)
        ov_f_list.append(len(f_sel_set & m_f_set) / len(f_sel_set) if f_sel_set else 0.0)
        jacc_union_list.append(_jaccard(set(combined), m_union))

    inter_jaccs: list[float] = []
    for a_idx in range(len(null_a_draws)):
        sa = set(null_a_draws[a_idx])
        for b_idx in range(a_idx + 1, len(null_a_draws)):
            inter_jaccs.append(_jaccard(sa, set(null_a_draws[b_idx])))

    ov_c = float(sum(ov_c_list) / len(ov_c_list))
    ov_f = float(sum(ov_f_list) / len(ov_f_list))
    jacc_union = float(sum(jacc_union_list) / len(jacc_union_list))
    inter_draw_jacc = (
        float(sum(inter_jaccs) / len(inter_jaccs)) if inter_jaccs else 0.0
    )
    c_sub_share = float(sum(null_a_c_subs) / (len(null_a_c_subs) * budget))

    return {
        "M_C": m_c,
        "M_F": m_f,
        "null_a": null_a_draws,
        "null_a_c": null_a_c_draws,
        "null_a_f": null_a_f_draws,
        "m_sub_C": sum(_fertility_of(fertilities, w) for w in m_c),
        "m_sub_F": sum(_fertility_of(fertilities, w) for w in m_f),
        "null_a_subs": null_a_subs,
        "null_a_c_subs": null_a_c_subs,
        "null_a_f_subs": null_a_f_subs,
        "ov_C": ov_c,
        "ov_F": ov_f,
        "jacc_union": jacc_union,
        "inter_draw_jacc": inter_draw_jacc,
        "strict_disjoint_ov0": bool(ov_c == 0.0 and ov_f == 0.0),
        "c_sub_share": c_sub_share,
    }


def _pick_closest_crash_free(
    pool: Sequence[int],
    fertilities: Mapping[int, int] | Sequence[int],
    target: int,
    doc_id: str,
    salt: str,
    *,
    n_words: int | None,
    seed: int,
) -> list[int]:
    if target <= 0 or not pool:
        return []
    total_sub = sum(_fertility_of(fertilities, w) for w in pool)
    if total_sub <= target:
        return sorted(int(w) for w in pool)
    for tol in range(1, max(2, target + 4)):
        try:
            return pick_subword_budget_exact(
                pool,
                fertilities,
                target,
                doc_id,
                salt,
                tol=tol,
                n_words=n_words,
                seed=seed,
            )
        except ValueError:
            continue
    return sorted(int(w) for w in pool)


def draw_adaptive_null_b(
    doc_id: str,
    i_c: Sequence[int],
    fertilities: Mapping[int, int] | Sequence[int],
    surprisals: Mapping[int, float] | Sequence[float],
    budget: int = SUBWORD_BUDGET,
    *,
    n_words: int | None = None,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Draw crash-free within-POS surprisal split ``M_C_hi`` vs ``M_C_lo``.

    Ranks ``I_C`` by base-LM surprisal into disjoint equal halves ``I_{C,hi}``
    and ``I_{C,lo}``, sets ``m_B = min(budget, sum_hi, sum_lo)``, and packs both
    halves within ``m_B ± 1`` (with minimal tolerance fallback if needed for
    100% crash-free execution).
    """

    if not isinstance(doc_id, str) or not doc_id:
        raise ValueError("doc_id must be a non-empty string")
    if budget <= 0:
        raise ValueError("budget must be positive")
    unique_c = sorted(set(int(w) for w in i_c))
    if len(unique_c) < 2:
        raise ValueError("i_c must contain at least 2 words for Null-B split")

    def tie_digest(word_idx: int) -> bytes:
        return hashlib.sha256(
            f"{seed}:{doc_id}:nullB_rank:{word_idx}".encode("utf-8")
        ).digest()

    ranked = sorted(
        unique_c,
        key=lambda w: (-_surprisal_of(surprisals, w), tie_digest(w), w),
    )
    half_len = len(ranked) // 2
    i_c_hi = sorted(ranked[:half_len])
    i_c_lo = sorted(ranked[len(ranked) - half_len :])

    sum_hi = sum(_fertility_of(fertilities, w) for w in i_c_hi)
    sum_lo = sum(_fertility_of(fertilities, w) for w in i_c_lo)
    m_b = min(budget, sum_hi, sum_lo)

    m_c_hi = _pick_closest_crash_free(
        i_c_hi, fertilities, m_b, doc_id, "nullB_hi", n_words=n_words, seed=seed
    )
    m_c_lo = _pick_closest_crash_free(
        i_c_lo, fertilities, m_b, doc_id, "nullB_lo", n_words=n_words, seed=seed
    )
    m_sub_hi = sum(_fertility_of(fertilities, w) for w in m_c_hi)
    m_sub_lo = sum(_fertility_of(fertilities, w) for w in m_c_lo)

    return {
        "M_C_hi": m_c_hi,
        "M_C_lo": m_c_lo,
        "null_b_m": m_b,
        "m_sub_hi": m_sub_hi,
        "m_sub_lo": m_sub_lo,
        "full_budget": bool(m_b == budget),
        "i_c_hi_size": len(i_c_hi),
        "i_c_lo_size": len(i_c_lo),
    }


def draw_single_subword_only(
    doc_id: str,
    i_c: Sequence[int],
    i_f: Sequence[int],
    fertilities: Mapping[int, int] | Sequence[int],
    repeats: int = NULL_A_REPEATS,
    *,
    n_words: int | None = None,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any] | None:
    """Single-Subword-Only sensitivity cohort selector (``m=10`` or ``m=8`` fallback).

    Requires ``|I_{C,1}| >= 10 and |I_{F,1}| >= 10`` for ``m = 10`` (``5C + 5F``),
    falling back to ``m = 8`` (``4C + 4F``) when both are ``>= 8``, else ``None``.
    """

    i_c_1 = sorted(int(w) for w in set(i_c) if _fertility_of(fertilities, int(w)) == 1)
    i_f_1 = sorted(int(w) for w in set(i_f) if _fertility_of(fertilities, int(w)) == 1)
    if len(i_c_1) >= 10 and len(i_f_1) >= 10:
        m = 10
    elif len(i_c_1) >= 8 and len(i_f_1) >= 8:
        m = 8
    else:
        return None

    m_c = pick_subword_budget_exact(
        i_c_1, fertilities, m, doc_id, "SSO_M_C", tol=0, n_words=n_words, seed=seed
    )
    m_f = pick_subword_budget_exact(
        i_f_1, fertilities, m, doc_id, "SSO_M_F", tol=0, n_words=n_words, seed=seed
    )
    m_c_set = set(m_c)
    m_f_set = set(m_f)
    m_union = m_c_set | m_f_set
    half = m // 2

    null_a: list[list[int]] = []
    null_a_c: list[list[int]] = []
    null_a_f: list[list[int]] = []
    ov_c_vals: list[float] = []
    ov_f_vals: list[float] = []
    jacc_vals: list[float] = []
    for r in range(repeats):
        c_sel = pick_subword_budget_exact(
            i_c_1,
            fertilities,
            half,
            doc_id,
            f"SSO_nullA_C_{r}",
            tol=0,
            preferred_avoid=m_c_set,
            n_words=n_words,
            seed=seed,
        )
        f_sel = pick_subword_budget_exact(
            i_f_1,
            fertilities,
            half,
            doc_id,
            f"SSO_nullA_F_{r}",
            tol=0,
            preferred_avoid=m_f_set,
            n_words=n_words,
            seed=seed,
        )
        combined = sorted(set(c_sel) | set(f_sel))
        null_a_c.append(c_sel)
        null_a_f.append(f_sel)
        null_a.append(combined)
        ov_c_vals.append(len(set(c_sel) & m_c_set) / half)
        ov_f_vals.append(len(set(f_sel) & m_f_set) / half)
        jacc_vals.append(_jaccard(set(combined), m_union))

    ov_c = float(sum(ov_c_vals) / len(ov_c_vals))
    ov_f = float(sum(ov_f_vals) / len(ov_f_vals))
    return {
        "budget": m,
        "M_C": m_c,
        "M_F": m_f,
        "null_a": null_a,
        "null_a_c": null_a_c,
        "null_a_f": null_a_f,
        "m_sub_C": len(m_c),
        "m_sub_F": len(m_f),
        "null_a_subs": [len(draw) for draw in null_a],
        "ov_C": ov_c,
        "ov_F": ov_f,
        "jacc_union": float(sum(jacc_vals) / len(jacc_vals)),
        "strict_disjoint_ov0": bool(ov_c == 0.0 and ov_f == 0.0),
        "eligible_c1": len(i_c_1),
        "eligible_f1": len(i_f_1),
    }


def draw_random_pos_bipartition(
    doc_id: str,
    c_indices: Sequence[int],
    f_indices: Sequence[int],
    seed_salt: str = "randpos",
    *,
    seed: int = GLOBAL_SEED,
) -> tuple[list[int], list[int]]:
    """Permute C/F word labels deterministically preserving exact ``(|C|, |F|)`` counts."""

    if not isinstance(doc_id, str) or not doc_id:
        raise ValueError("doc_id must be a non-empty string")
    if not isinstance(seed_salt, str) or not seed_salt:
        raise ValueError("seed_salt must be a non-empty string")
    c_set = set(int(i) for i in c_indices)
    f_set = set(int(i) for i in f_indices)
    if c_set & f_set:
        raise ValueError("c_indices and f_indices must be disjoint")

    combined = sorted(c_set | f_set)
    ranked = sorted(
        combined,
        key=lambda idx: (
            hashlib.sha256(
                f"{seed}:{doc_id}:{seed_salt}:{idx}".encode("utf-8")
            ).digest(),
            idx,
        ),
    )
    n_c = len(c_set)
    return sorted(ranked[:n_c]), sorted(ranked[n_c:])


__all__ = [
    "draw_adaptive_null_b",
    "draw_interventions_and_null_a",
    "draw_random_pos_bipartition",
    "draw_single_subword_only",
    "pick_subword_budget_exact",
]
