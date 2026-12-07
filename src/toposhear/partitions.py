"""Text normalization, preamble stripping, union-find components, and observer clouds.

Combines Study 4's deterministic partition primitives with Lab 10's Unicode
normalizer, widened DetectRL-X preamble stripper + residual-courtesy check
(courtesy-head audit), connected-component near-duplicate clustering, and adaptive-quartile
observer cloud sampler.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import hashlib
import re
from typing import Any
import unicodedata

from .config import GLOBAL_SEED as TOPOSHEAR_GLOBAL_SEED, OBSERVER_PER_POS
from .contracts import GLOBAL_SEED as STUDY4_GLOBAL_SEED, canonical_json_bytes

_QUOTE_DASH_TABLE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u02bc": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2033": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u2007": " ",
        "\u202f": " ",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
        "\ufeff": "",
    }
)

_ELLIPSIS_RE = re.compile("\u2026")
_HORIZ_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_COLLAPSE_WS_RE = re.compile(r"\s+")
_SHINGLE_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")

# Exact pre-registered widened case-insensitive DetectRL-X preamble regexes (§6.1 L295).
DETECTRL_PREAMBLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:(?:Sure|Certainly|Of course)[!,.:]?\s*)+(?:Here(?:['\u2019]s| is| are)[^:\n]*:\s*)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:Here(?:['\u2019]s| is| are)[^:\n]*:\s*)",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:Title|Abstract|Response):\s*",
        re.IGNORECASE,
    ),
)

# Multi-sentence assistant courtesy detector for post-strip head audits.
_RESIDUAL_COURTESY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:"
        r"i(?:['\u2019]d| would) be (?:happy|glad|delighted) to\b|"
        r"i can (?:certainly |definitely |gladly )?help\b|"
        r"(?:i['\u2019]?m )?(?:happy|glad) to help\b|"
        r"let me (?:help|provide|write|draft|assist)\b|"
        r"(?:no problem|absolutely|of course|certainly)[!,.]\s|"
        r"as an ai\b"
        r")",
        re.IGNORECASE,
    ),
    re.compile(
        r"^[^\n.!?]{1,120}[.!?]\s+(?:Here(?:['\u2019]s| is| are)[^:\n]*:\s*)",
        re.IGNORECASE,
    ),
)

# 61-bit Mersenne prime for fast deterministic universal MinHash hashing.
_MINHASH_PRIME: int = (1 << 61) - 1


def normalize_text(text: str) -> str:
    """Apply canonical Unicode NFC, quote/dash canonicalization, and whitespace cleanup."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.translate(_QUOTE_DASH_TABLE)
    normalized = _ELLIPSIS_RE.sub("...", normalized)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = "\n".join(
        _HORIZ_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")
    )
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def strip_detectrl_preamble(text: str, *, max_iters: int = 16) -> tuple[str, bool, int]:
    """Iteratively strip pre-registered conversational preambles identically across classes.

    Returns ``(cleaned_text, was_stripped, strip_count)``.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    current = text.lstrip()
    n_strips = 0
    for _ in range(max_iters):
        matched_this_pass = False
        for pattern in DETECTRL_PREAMBLE_PATTERNS:
            match = pattern.match(current)
            if match is not None and match.end() > 0:
                current = current[match.end() :].lstrip()
                n_strips += 1
                matched_this_pass = True
                break
        if not matched_this_pass:
            break
    return current, n_strips > 0, n_strips


def inspect_post_strip_head(text: str, n_chars: int = 120) -> str:
    """Return a single-line leading snippet of length ``<= n_chars`` for head audits."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if isinstance(n_chars, bool) or not isinstance(n_chars, int) or n_chars < 0:
        raise ValueError("n_chars must be a non-negative integer")
    collapsed = _COLLAPSE_WS_RE.sub(" ", text.lstrip()).strip()
    return collapsed[:n_chars]


def detect_residual_courtesy(text: str, *, window_chars: int = 240) -> bool:
    """Flag residual multi-sentence assistant courtesy preambles."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    head = text.lstrip()[:window_chars]
    if not head:
        return False
    return any(pattern.search(head) is not None for pattern in _RESIDUAL_COURTESY_PATTERNS)


def _positions(
    values: Iterable[int], *, name: str, sorted_required: bool
) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of integer positions")
    try:
        materialized = tuple(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable of integer positions") from exc

    previous: int | None = None
    seen: set[int] = set()
    for position in materialized:
        if isinstance(position, bool) or not isinstance(position, int):
            raise TypeError(f"{name} positions must be integers")
        if position < 0:
            raise ValueError(f"{name} positions must be non-negative")
        if position in seen:
            raise ValueError(f"{name} positions must be unique")
        if sorted_required and previous is not None and position <= previous:
            raise ValueError(f"{name} positions must be strictly increasing")
        seen.add(position)
        previous = position
    return materialized


class UnionFind:
    """Deterministic path-compressed disjoint-set structure."""

    def __init__(self, items: Iterable[str] = ()) -> None:
        self._parent: dict[str, str] = {}
        self._rank: dict[str, int] = {}
        for item in items:
            self.add(item)

    def add(self, item: str) -> None:
        if item not in self._parent:
            self._parent[item] = item
            self._rank[item] = 0

    def find(self, item: str) -> str:
        if item not in self._parent:
            self.add(item)
            return item
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        curr = item
        while self._parent[curr] != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def union(self, a: str, b: str) -> str:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra
        rank_a = self._rank[ra]
        rank_b = self._rank[rb]
        if rank_a < rank_b or (rank_a == rank_b and rb < ra):
            ra, rb = rb, ra
        self._parent[rb] = ra
        if rank_a == rank_b:
            self._rank[ra] += 1
        return ra

    def groups(self) -> dict[str, list[str]]:
        buckets: dict[str, list[str]] = defaultdict(list)
        for item in sorted(self._parent):
            buckets[self.find(item)].append(item)
        return dict(buckets)


def canonical_component_id(member_identifiers: Iterable[str]) -> str:
    """Hash a component's member identifiers independent of row order."""

    if isinstance(member_identifiers, (str, bytes)):
        raise TypeError("component members must be an iterable of strings")
    try:
        members = tuple(member_identifiers)
    except TypeError as exc:
        raise TypeError("component members must be an iterable of strings") from exc
    if not members:
        raise ValueError("component must contain at least one member")

    normalized: list[str] = []
    seen: set[str] = set()
    for member in members:
        if not isinstance(member, str):
            raise TypeError("component member identifiers must be strings")
        if not member:
            raise ValueError("component member identifiers must be non-empty")
        if member in seen:
            raise ValueError("component member identifiers must be unique")
        seen.add(member)
        normalized.append(member)

    payload = canonical_json_bytes(sorted(normalized))
    return "cmp_" + hashlib.sha256(payload).hexdigest()


def _word_shingles(text: str, shingle_size: int) -> frozenset[str]:
    tokens = _SHINGLE_TOKEN_RE.findall(normalize_text(text).lower())
    if len(tokens) < shingle_size:
        return frozenset()
    return frozenset(
        " ".join(tokens[i : i + shingle_size])
        for i in range(len(tokens) - shingle_size + 1)
    )


def _minhash_coeffs(num_perm: int, seed: int) -> tuple[tuple[int, int], ...]:
    coeffs: list[tuple[int, int]] = []
    for idx in range(num_perm):
        digest = hashlib.sha256(f"{seed}:minhash:{idx}".encode("utf-8")).digest()
        a = (int.from_bytes(digest[:8], "big") % (_MINHASH_PRIME - 1)) + 1
        b = int.from_bytes(digest[8:16], "big") % _MINHASH_PRIME
        coeffs.append((a, b))
    return tuple(coeffs)


def _minhash_signature(
    shingles: frozenset[str], coeffs: tuple[tuple[int, int], ...]
) -> tuple[int, ...]:
    hashed = [
        int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")
        % _MINHASH_PRIME
        for s in shingles
    ]
    return tuple(min((a * h + b) % _MINHASH_PRIME for h in hashed) for a, b in coeffs)


def build_connected_components(
    records: Iterable[Mapping[str, Any]],
    *,
    minhash_threshold: float | None = 0.85,
    shingle_size: int = 5,
    num_perm: int = 128,
    band_rows: int = 4,
    seed: int = TOPOSHEAR_GLOBAL_SEED,
) -> dict[str, str]:
    """Cluster records into connected components over exact SHA-256, IDs, and MinHash.

    Each record must provide ``record_id`` (or ``doc_id``). Records sharing any
    non-empty ``content_digest``/``text_sha256``, ``source_id``, ``prompt_id``,
    ``pair_id``, or ``group_id`` are linked. When ``minhash_threshold`` is not
    ``None``, records carrying ``text`` with at least ``shingle_size`` tokens are
    additionally clustered whenever exact 5-gram shingle Jaccard meets or exceeds
    ``minhash_threshold`` (candidates found via LSH with ``32`` bands of ``4``
    rows, giving ``> 0.9999999999`` recall at ``J >= 0.85``).
    """

    materialized = list(records)
    if not materialized:
        return {}
    if minhash_threshold is not None and not (0.0 < minhash_threshold <= 1.0):
        raise ValueError("minhash_threshold must be in (0, 1] or None")
    if num_perm <= 0 or band_rows <= 0 or num_perm % band_rows != 0:
        raise ValueError("num_perm must be a positive multiple of band_rows")

    uf = UnionFind()
    key_owners: dict[tuple[str, str], str] = {}
    shingle_map: dict[str, frozenset[str]] = {}
    seen_ids: set[str] = set()

    for idx, rec in enumerate(materialized):
        rid = rec.get("record_id") if "record_id" in rec else rec.get("doc_id")
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"record at index {idx} is missing a non-empty record_id/doc_id")
        if rid in seen_ids:
            raise ValueError(f"duplicate record identifier: {rid}")
        seen_ids.add(rid)
        uf.add(rid)

        digest = rec.get("content_digest") or rec.get("text_sha256")
        raw_text = rec.get("text")
        if not digest and isinstance(raw_text, str) and raw_text.strip():
            digest = hashlib.sha256(normalize_text(raw_text).encode("utf-8")).hexdigest()
        if isinstance(digest, str) and digest:
            key = ("digest", digest)
            if key in key_owners:
                uf.union(rid, key_owners[key])
            else:
                key_owners[key] = rid

        for field in ("source_id", "prompt_id", "pair_id", "group_id"):
            val = rec.get(field)
            if isinstance(val, str) and val:
                key = (field, val)
                if key in key_owners:
                    uf.union(rid, key_owners[key])
                else:
                    key_owners[key] = rid

        if minhash_threshold is not None and isinstance(raw_text, str):
            shingles = _word_shingles(raw_text, shingle_size=shingle_size)
            if shingles:
                shingle_map[rid] = shingles

    if minhash_threshold is not None and len(shingle_map) >= 2:
        coeffs = _minhash_coeffs(num_perm, seed)
        num_bands = num_perm // band_rows
        buckets: dict[tuple[int, tuple[int, ...]], list[str]] = defaultdict(list)
        for rid in sorted(shingle_map):
            sig = _minhash_signature(shingle_map[rid], coeffs)
            for band in range(num_bands):
                start = band * band_rows
                buckets[(band, sig[start : start + band_rows])].append(rid)

        checked: set[tuple[str, str]] = set()
        for members in buckets.values():
            if len(members) < 2:
                continue
            for i in range(len(members)):
                u = members[i]
                su = shingle_map[u]
                for j in range(i + 1, len(members)):
                    v = members[j]
                    pair = (u, v) if u < v else (v, u)
                    if pair in checked:
                        continue
                    checked.add(pair)
                    if uf.find(u) == uf.find(v):
                        continue
                    sv = shingle_map[v]
                    inter = len(su & sv)
                    union = len(su) + len(sv) - inter
                    if union > 0 and (inter / union) >= minhash_threshold:
                        uf.union(u, v)

    assignments: dict[str, str] = {}
    for members in uf.groups().values():
        cid = canonical_component_id(members)
        for member in members:
            assignments[member] = cid
    return assignments


def sample_observer_cloud(
    pos_indices: Sequence[int],
    n_words: int,
    doc_id: str,
    pos_tag: str,
    n_obs: int = OBSERVER_PER_POS,
    *,
    seed: int = TOPOSHEAR_GLOBAL_SEED,
) -> tuple[list[int], float]:
    """Deterministically sample ``n_obs`` stratified observer words per POS.

    Assigns words to 4 document-position quartiles ``q in {0, 1, 2, 3}`` and
    targets ``n_obs / 4`` (``4`` when ``n_obs == 16``) per quartile. Deficits
    borrow deterministically from nearest adjacent quartiles using largest
    remaining surplus and SHA-256 hash rank tie-breaking. Returns
    ``(sorted_word_indices, quartile_imbalance)`` where
    ``quartile_imbalance = sum(|t_q - n_obs/4|) / (2 * n_obs)``.
    """

    if not isinstance(doc_id, str) or not doc_id:
        raise ValueError("doc_id must be a non-empty string")
    if not isinstance(pos_tag, str) or not pos_tag:
        raise ValueError("pos_tag must be a non-empty string")
    if isinstance(n_words, bool) or not isinstance(n_words, int) or n_words <= 0:
        raise ValueError("n_words must be a positive integer")
    if isinstance(n_obs, bool) or not isinstance(n_obs, int) or n_obs <= 0:
        raise ValueError("n_obs must be a positive integer")

    indices = _positions(pos_indices, name="pos_indices", sorted_required=False)
    if any(idx >= n_words for idx in indices):
        raise ValueError("pos_indices contains an index >= n_words")
    if len(indices) < n_obs:
        raise ValueError(f"need at least {n_obs} eligible positions; got {len(indices)}")

    def rank_key(word_idx: int) -> tuple[bytes, int]:
        digest = hashlib.sha256(
            f"{seed}:{doc_id}:obs:{pos_tag}:{word_idx}".encode("utf-8")
        ).digest()
        return (digest, word_idx)

    buckets: list[list[int]] = [[], [], [], []]
    for idx in indices:
        q = min(3, (4 * idx) // n_words)
        buckets[q].append(idx)
    for q in range(4):
        buckets[q].sort(key=rank_key)

    base_q, rem_q = divmod(n_obs, 4)
    targets = [base_q + (1 if q < rem_q else 0) for q in range(4)]
    taken = [min(targets[q], len(buckets[q])) for q in range(4)]

    for q in range(4):
        deficit = targets[q] - taken[q]
        while deficit > 0:
            chosen_donor: int | None = None
            for dist in (1, 2, 3):
                candidates = [
                    donor
                    for donor in (q - dist, q + dist)
                    if 0 <= donor <= 3 and len(buckets[donor]) > taken[donor]
                ]
                if candidates:
                    # Largest remaining surplus first, then deterministic SHA-256 rank of next candidate.
                    chosen_donor = min(
                        candidates,
                        key=lambda d: (
                            -(len(buckets[d]) - taken[d]),
                            rank_key(buckets[d][taken[d]]),
                            d,
                        ),
                    )
                    break
            if chosen_donor is None:  # pragma: no cover - guarded by len(indices) >= n_obs
                raise RuntimeError("unable to borrow observer tokens despite sufficient pool")
            taken[chosen_donor] += 1
            deficit -= 1

    selected: list[int] = []
    for q in range(4):
        selected.extend(buckets[q][: taken[q]])
    selected.sort()

    ideal = n_obs / 4.0
    imbalance = sum(abs(taken[q] - ideal) for q in range(4)) / (2.0 * n_obs)
    return selected, float(imbalance)


def contiguous_partitions(
    eligible_positions: Iterable[int], n_partitions: int = 4
) -> tuple[tuple[int, ...], ...]:
    """Ported Study-4 contiguous quotient/remainder partitioner."""

    if isinstance(n_partitions, bool) or not isinstance(n_partitions, int):
        raise TypeError("n_partitions must be a positive integer")
    if n_partitions <= 0:
        raise ValueError("n_partitions must be a positive integer")
    positions = _positions(
        eligible_positions, name="eligible_positions", sorted_required=True
    )
    quotient, remainder = divmod(len(positions), n_partitions)
    result: list[tuple[int, ...]] = []
    start = 0
    for index in range(n_partitions):
        length = quotient + (1 if index < remainder else 0)
        result.append(positions[start : start + length])
        start += length
    return tuple(result)


def matched_random_masks(
    eligible_positions: Iterable[int],
    cardinality: int,
    *,
    document_key: str,
    partition_index: int,
    repeats: int = 4,
    special_positions: Iterable[int] | None = None,
    padding_positions: Iterable[int] | None = None,
    seed: int = STUDY4_GLOBAL_SEED,
) -> tuple[tuple[int, ...], ...]:
    """Ported Study-4 deterministic SHA-256 hash-ranked random masks."""

    if not isinstance(document_key, str):
        raise TypeError("document_key must be a string")
    if not document_key:
        raise ValueError("document_key must be non-empty")
    if isinstance(partition_index, bool) or not isinstance(partition_index, int):
        raise TypeError("partition_index must be a non-negative integer")
    if partition_index < 0:
        raise ValueError("partition_index must be a non-negative integer")
    if isinstance(repeats, bool) or not isinstance(repeats, int):
        raise TypeError("repeats must be a positive integer")
    if repeats <= 0:
        raise ValueError("repeats must be a positive integer")
    if isinstance(cardinality, bool) or not isinstance(cardinality, int):
        raise TypeError("cardinality must be a non-negative integer")
    if cardinality < 0:
        raise ValueError("cardinality must be a non-negative integer")

    eligible = _positions(
        eligible_positions, name="eligible_positions", sorted_required=False
    )
    special = (
        _positions(special_positions, name="special_positions", sorted_required=False)
        if special_positions is not None
        else ()
    )
    padding = (
        _positions(padding_positions, name="padding_positions", sorted_required=False)
        if padding_positions is not None
        else ()
    )
    excluded = set(special) | set(padding)
    available = tuple(sorted(pos for pos in eligible if pos not in excluded))
    if cardinality > len(available):
        raise ValueError(
            f"cardinality {cardinality} exceeds {len(available)} eligible positions"
        )

    masks: list[tuple[int, ...]] = []
    for repeat in range(repeats):
        repeat_key = f"{seed}:{document_key}:{partition_index}:{repeat}"
        ranked = sorted(
            available,
            key=lambda position: (
                hashlib.sha256(f"{repeat_key}:{position}".encode("utf-8")).digest(),
                position,
            ),
        )
        masks.append(tuple(sorted(ranked[:cardinality])))
    return tuple(masks)


__all__ = [
    "DETECTRL_PREAMBLE_PATTERNS",
    "UnionFind",
    "build_connected_components",
    "canonical_component_id",
    "contiguous_partitions",
    "detect_residual_courtesy",
    "inspect_post_strip_head",
    "matched_random_masks",
    "normalize_text",
    "sample_observer_cloud",
    "strip_detectrl_preamble",
]
