"""Vertex-aligned topological shear invariants, exact 0D/1D VR diagrams, landscapes, and bottleneck."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.stats import rankdata

try:  # Optional acceleration when installed on remote GPU/CPU workers.
    from ripser import ripser as _ripser_fn  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - pure-Python exact fallback exercised locally
    _ripser_fn = None

try:  # Optional acceleration when installed on remote GPU/CPU workers.
    import gudhi as _gudhi_mod  # type: ignore[import-not-found]
    _gudhi_bottleneck = getattr(_gudhi_mod, "bottleneck_distance", None)
    if _gudhi_bottleneck is None:
        from gudhi.hera import bottleneck_distance as _gudhi_bottleneck  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - pure-Python/SciPy exact fallback exercised locally
    _gudhi_bottleneck = None


class _IntUnionFind:
    """Lightweight integer Union-Find with O(n) copy for SRTD-lite Alg. 4."""

    __slots__ = ("parent", "rank")

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def copy(self) -> "_IntUnionFind":
        clone = _IntUnionFind.__new__(_IntUnionFind)
        clone.parent = self.parent.copy()
        clone.rank = self.rank.copy()
        return clone

    def find(self, x: int) -> int:
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        curr = x
        while parent[curr] != root:
            nxt = parent[curr]
            parent[curr] = root
            curr = nxt
        return root

    def union(self, a: int, b: int) -> bool:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def _validate_distance_matrix(D: np.ndarray, *, name: str = "D") -> np.ndarray:
    arr = np.asarray(D, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be a square 2D matrix; got shape {arr.shape}")
    if arr.shape[0] < 1:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(arr < -1e-12):
        raise ValueError(f"{name} contains negative distances")
    return arr


def _validate_distance_pair(
    D: np.ndarray, D_prime: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    d1 = _validate_distance_matrix(D, name="D")
    d2 = _validate_distance_matrix(D_prime, name="D_prime")
    if d1.shape != d2.shape:
        raise ValueError(
            f"distance matrices must share shape; got {d1.shape} vs {d2.shape}"
        )
    return d1, d2


def kruskal_mst(D: np.ndarray) -> list[tuple[float, int, int]]:
    """Compute Kruskal MST with deterministic ``(weight, i, j)`` tie-breaking."""

    arr = _validate_distance_matrix(D, name="D")
    n = arr.shape[0]
    if n <= 1:
        return []

    edges: list[tuple[float, int, int]] = [
        (float(arr[i, j]), i, j) for i in range(n) for j in range(i + 1, n)
    ]
    edges.sort(key=lambda e: (e[0], e[1], e[2]))

    uf = _IntUnionFind(n)
    mst: list[tuple[float, int, int]] = []
    target = n - 1
    for weight, i, j in edges:
        if uf.union(i, j):
            mst.append((weight, i, j))
            if len(mst) == target:
                break
    return mst


def mst_minimax_distances(
    D: np.ndarray,
    edges_query: Sequence[tuple[int, int]],
    *,
    mst_edges: Sequence[tuple[float, int, int]] | None = None,
) -> np.ndarray:
    """Compute minimax edge weights along the unique MST path for each ``(u, v)``."""

    arr = _validate_distance_matrix(D, name="D")
    n = arr.shape[0]
    queries = list(edges_query)
    if not queries:
        return np.empty(0, dtype=np.float64)

    mst = list(mst_edges) if mst_edges is not None else kruskal_mst(arr)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for weight, u, v in mst:
        adj[u].append((v, weight))
        adj[v].append((u, weight))

    # BFS from each unique source vertex appearing in queries (O(n) per unique source).
    by_source: dict[int, list[tuple[int, int]]] = {}
    out = np.empty(len(queries), dtype=np.float64)
    for q_idx, (u, v) in enumerate(queries):
        if not (0 <= u < n and 0 <= v < n):
            raise IndexError(f"query edge ({u}, {v}) out of bounds for n={n}")
        if u == v:
            out[q_idx] = 0.0
            continue
        src, dst = (u, v) if u < v else (v, u)
        by_source.setdefault(src, []).append((q_idx, dst))

    for src, targets in by_source.items():
        dist = [-1.0] * n
        dist[src] = 0.0
        queue: deque[int] = deque([src])
        while queue:
            node = queue.popleft()
            cur_max = dist[node]
            for nbr, w in adj[node]:
                if dist[nbr] < 0.0:
                    dist[nbr] = w if w > cur_max else cur_max
                    queue.append(nbr)
        for q_idx, dst in targets:
            out[q_idx] = dist[dst]

    return out


def compute_nts_m(D: np.ndarray, D_prime: np.ndarray) -> float:
    """Compute Merge-Order Topological Shear ``tau_NTS = 1 - rho_S`` (Wang & Hu 2026)."""

    d1, d2 = _validate_distance_pair(D, D_prime)
    if d1.shape[0] <= 1:
        return 0.0

    mst1 = kruskal_mst(d1)
    mst2 = kruskal_mst(d2)
    edge_union = sorted(
        {(i, j) for _, i, j in mst1} | {(i, j) for _, i, j in mst2}
    )
    if not edge_union:
        return 0.0

    m1 = mst_minimax_distances(d1, edge_union, mst_edges=mst1)
    m2 = mst_minimax_distances(d2, edge_union, mst_edges=mst2)

    r1 = rankdata(m1, method="average")
    r2 = rankdata(m2, method="average")

    # Wang & Hu Theorem 4.1 zero-variance rank guard.
    const1 = float(np.ptp(r1)) == 0.0
    const2 = float(np.ptp(r2)) == 0.0
    if const1 and const2:
        rho_s = 1.0
    elif const1 or const2:
        rho_s = 0.0
    else:
        c1 = r1 - np.mean(r1)
        c2 = r2 - np.mean(r2)
        denom = float(np.linalg.norm(c1) * np.linalg.norm(c2))
        if denom == 0.0:
            rho_s = 1.0 if np.allclose(r1, r2) else 0.0
        else:
            rho_s = float(np.clip(np.dot(c1, c2) / denom, -1.0, 1.0))

    tau = 1.0 - rho_s
    if abs(tau) < 1e-15:
        return 0.0
    return float(np.clip(tau, 0.0, 2.0))


def compute_srtd_lite(
    D: np.ndarray, D_prime: np.ndarray
) -> tuple[float, list[tuple[float, float]]]:
    """Compute Symmetric Vertex-Aligned 0D Cross-Barcode Shear (Alg. 4 with ``break``).

    Normalizes ``D`` and ``D_prime`` by their strict off-diagonal (``i < j``)
    ``0.9``-quantiles, forms ``D_min``/``D_max``, and executes the corrected
    ``TemporaryGraph = copy(SubTree)`` + mandatory ``break`` + ``Add e to SubTree``
    loop, yielding exactly ``n - 1`` non-negative bars.
    """

    d1, d2 = _validate_distance_pair(D, D_prime)
    n = d1.shape[0]
    if n <= 1:
        return 0.0, []

    triu = np.triu_indices(n, k=1)
    q1 = float(np.quantile(d1[triu], 0.9))
    q2 = float(np.quantile(d2[triu], 0.9))
    if q1 <= 0.0 or q2 <= 0.0:
        return 0.0, []

    dn1 = d1 / q1
    dn2 = d2 / q2
    d_min = np.minimum(dn1, dn2)
    d_max = np.maximum(dn1, dn2)
    np.fill_diagonal(d_min, 0.0)
    np.fill_diagonal(d_max, 0.0)

    e_min = kruskal_mst(d_min)
    e_max = kruskal_mst(d_max)

    subtree = _IntUnionFind(n)
    bars: list[tuple[float, float]] = []
    for w_birth, u, v in e_min:
        if subtree.find(u) == subtree.find(v):
            continue
        temp_graph = subtree.copy()
        for w_death, u2, v2 in e_max:
            temp_graph.union(u2, v2)
            if temp_graph.find(u) == temp_graph.find(v):
                bars.append((float(w_birth), float(w_death)))
                break
        subtree.union(u, v)

    sigma = float(sum(max(0.0, death - birth) for birth, death in bars))
    return sigma, bars


def compute_persistence_diagram_0d(D: np.ndarray) -> np.ndarray:
    """Return exact finite 0D Vietoris-Rips persistence bars ``[0.0, w]`` from MST."""

    arr = _validate_distance_matrix(D, name="D")
    n = arr.shape[0]
    if n <= 1:
        return np.empty((0, 2), dtype=np.float64)
    mst = kruskal_mst(arr)
    return np.asarray([(0.0, weight) for weight, _, _ in mst], dtype=np.float64)


def _vr_1d_persistence_pure_python(D: np.ndarray) -> np.ndarray:
    """Exact Z_2 Vietoris-Rips 1D persistence via bitmask boundary-matrix reduction."""

    n = D.shape[0]
    if n < 4:
        return np.empty((0, 2), dtype=np.float64)

    edges: list[tuple[float, int, int]] = [
        (float(D[i, j]), i, j) for i in range(n) for j in range(i + 1, n)
    ]
    edges.sort(key=lambda e: (e[0], e[1], e[2]))

    edge_weights: list[float] = [e[0] for e in edges]
    edge_index: list[list[int]] = [[-1] * n for _ in range(n)]
    for idx, (_, i, j) in enumerate(edges):
        edge_index[i][j] = idx
        edge_index[j][i] = idx

    triangles: list[tuple[float, int, int, int]] = []
    for i in range(n - 2):
        row_i = edge_index[i]
        for j in range(i + 1, n - 1):
            e_ij = row_i[j]
            w_ij = edge_weights[e_ij]
            row_j = edge_index[j]
            for k in range(j + 1, n):
                e_ik = row_i[k]
                e_jk = row_j[k]
                w = w_ij
                w_ik = edge_weights[e_ik]
                if w_ik > w:
                    w = w_ik
                w_jk = edge_weights[e_jk]
                if w_jk > w:
                    w = w_jk
                triangles.append((w, e_ij, e_ik, e_jk))

    triangles.sort(key=lambda t: (t[0], t[1], t[2], t[3]))

    low_to_col: dict[int, int] = {}
    bars: list[tuple[float, float]] = []
    for death, e1, e2, e3 in triangles:
        col = (1 << e1) | (1 << e2) | (1 << e3)
        while col:
            pivot = col.bit_length() - 1
            other = low_to_col.get(pivot)
            if other is None:
                low_to_col[pivot] = col
                birth = edge_weights[pivot]
                if death > birth:
                    bars.append((birth, death))
                break
            col ^= other

    if not bars:
        return np.empty((0, 2), dtype=np.float64)
    bars.sort()
    return np.asarray(bars, dtype=np.float64)


def compute_persistence_diagram_1d(
    D: np.ndarray, *, force_pure_python: bool = False
) -> np.ndarray:
    """Return exact finite 1D Vietoris-Rips persistence bars ``(birth, death)``."""

    arr = _validate_distance_matrix(D, name="D")
    if arr.shape[0] < 4:
        return np.empty((0, 2), dtype=np.float64)
    if not force_pure_python and _ripser_fn is not None:  # pragma: no cover
        dgm = _ripser_fn(arr, distance_matrix=True, maxdim=1)["dgms"][1]
        if len(dgm) == 0:
            return np.empty((0, 2), dtype=np.float64)
        mask = np.isfinite(dgm[:, 0]) & np.isfinite(dgm[:, 1]) & (dgm[:, 1] > dgm[:, 0])
        cleaned = np.asarray(dgm[mask], dtype=np.float64)
        if cleaned.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        order = np.lexsort((cleaned[:, 1], cleaned[:, 0]))
        return cleaned[order]
    return _vr_1d_persistence_pure_python(arr)


def _clean_diagram(pd: np.ndarray) -> np.ndarray:
    arr = np.asarray(pd, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"persistence diagram must have shape (k, 2); got {arr.shape}")
    mask = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1]) & (arr[:, 1] > arr[:, 0])
    return arr[mask]


def persistence_landscape(
    pd: np.ndarray,
    num_layers: int = 5,
    grid_points: int = 64,
    t_min: float = 0.0,
    t_max: float = 1.0,
) -> np.ndarray:
    """Evaluate top-``num_layers`` Bubenik persistence landscapes on a uniform grid."""

    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    if grid_points < 2:
        raise ValueError("grid_points must be >= 2")
    if not (np.isfinite(t_min) and np.isfinite(t_max) and t_max > t_min):
        raise ValueError("t_max must be strictly greater than t_min and both finite")

    bars = _clean_diagram(pd)
    if bars.shape[0] == 0:
        return np.zeros((num_layers, grid_points), dtype=np.float64)

    grid = np.linspace(t_min, t_max, grid_points, dtype=np.float64)
    births = bars[:, 0:1]
    deaths = bars[:, 1:2]
    tents = np.maximum(0.0, np.minimum(grid[None, :] - births, deaths - grid[None, :]))
    sorted_tents = np.sort(tents, axis=0)[::-1]

    out = np.zeros((num_layers, grid_points), dtype=np.float64)
    take = min(num_layers, sorted_tents.shape[0])
    out[:take, :] = sorted_tents[:take, :]
    return out


def landscape_l2_diff(
    L1: np.ndarray,
    L2: np.ndarray,
    t_min: float = 0.0,
    t_max: float = 1.0,
) -> float:
    """Compute exact trapezoidal Hilbert-space ``L^2`` distance between two landscapes."""

    a1 = np.asarray(L1, dtype=np.float64)
    a2 = np.asarray(L2, dtype=np.float64)
    if a1.ndim != 2 or a1.shape != a2.shape:
        raise ValueError(
            f"landscapes must be matching 2D arrays; got {a1.shape} vs {a2.shape}"
        )
    if a1.shape[1] < 2:
        raise ValueError("landscapes must have at least 2 grid points")
    if not (np.isfinite(t_min) and np.isfinite(t_max) and t_max > t_min):
        raise ValueError("t_max must be strictly greater than t_min and both finite")
    if not (np.all(np.isfinite(a1)) and np.all(np.isfinite(a2))):
        raise ValueError("landscapes contain non-finite values")

    dt = (t_max - t_min) / float(a1.shape[1] - 1)
    diff_sq = (a1 - a2) ** 2
    layer_integrals = dt * (
        0.5 * diff_sq[:, 0] + np.sum(diff_sq[:, 1:-1], axis=1) + 0.5 * diff_sq[:, -1]
    )
    return float(math.sqrt(max(0.0, float(np.sum(layer_integrals)))))


def _bottleneck_exact_scipy(x: np.ndarray, y: np.ndarray) -> float:
    """Exact bottleneck distance via bipartite threshold binary search + Hopcroft-Karp."""

    m = x.shape[0]
    k = y.shape[0]
    if m == 0 and k == 0:
        return 0.0
    d_diag_x = 0.5 * (x[:, 1] - x[:, 0]) if m > 0 else np.empty(0, dtype=np.float64)
    d_diag_y = 0.5 * (y[:, 1] - y[:, 0]) if k > 0 else np.empty(0, dtype=np.float64)
    if m == 0:
        return float(np.max(d_diag_y))
    if k == 0:
        return float(np.max(d_diag_x))

    # Pairwise L_infinity distance matrix (m, k).
    d_xy = np.maximum(
        np.abs(x[:, None, 0] - y[None, :, 0]),
        np.abs(x[:, None, 1] - y[None, :, 1]),
    )
    upper_bound = float(max(np.max(d_diag_x), np.max(d_diag_y)))
    cand_raw = np.concatenate([d_xy.ravel(), d_diag_x, d_diag_y])
    candidates = np.unique(cand_raw[cand_raw <= upper_bound])
    if candidates.size == 0:
        return upper_bound

    n_total = m + k
    # Precompute constant dummy-to-dummy block indices (m..m+k-1) x (k..k+m-1).
    dummy_rows = np.repeat(np.arange(m, n_total, dtype=np.int32), m)
    dummy_cols = np.tile(np.arange(k, n_total, dtype=np.int32), k)
    idx_m = np.arange(m, dtype=np.int32)
    idx_k = np.arange(k, dtype=np.int32)

    def feasible(delta: float) -> bool:
        xy_r, xy_c = np.nonzero(d_xy <= delta)
        dx_ok = idx_m[d_diag_x <= delta]
        dy_ok = idx_k[d_diag_y <= delta]

        rows = np.concatenate([xy_r.astype(np.int32), dx_ok, m + dy_ok, dummy_rows])
        cols = np.concatenate([xy_c.astype(np.int32), k + dx_ok, dy_ok, dummy_cols])
        data = np.ones(rows.shape[0], dtype=np.int8)
        graph = csr_matrix((data, (rows, cols)), shape=(n_total, n_total))
        matching = maximum_bipartite_matching(graph, perm_type="column")
        return bool(np.all(matching >= 0))

    lo = 0
    hi = int(candidates.size) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if feasible(float(candidates[mid])):
            hi = mid
        else:
            lo = mid + 1
    return float(candidates[lo])


def bottleneck_distance_exact(
    pd1: np.ndarray, pd2: np.ndarray, *, force_scipy: bool = False
) -> float:
    """Compute exact ``W_infinity`` bottleneck distance between two persistence diagrams."""

    x = _clean_diagram(pd1)
    y = _clean_diagram(pd2)
    if x.shape[0] == 0 and y.shape[0] == 0:
        return 0.0
    if not force_scipy and _gudhi_bottleneck is not None:  # pragma: no cover
        return float(_gudhi_bottleneck(x, y, 0.0))
    return _bottleneck_exact_scipy(x, y)


def compute_vr_efficiency(
    D: np.ndarray,
    D_prime: np.ndarray,
    pd_d: np.ndarray,
    pd_d_prime: np.ndarray,
) -> float:
    """Compute exact Vietoris-Rips stability efficiency ``eta_k in [0, 1]``.

    Returns ``0.0`` when ``max|D - D'| == 0`` and ``W_inf(PD(D), PD(D')) / max|D - D'|``
    otherwise.
    """

    d1, d2 = _validate_distance_pair(D, D_prime)
    linf = float(np.max(np.abs(d1 - d2)))
    if linf == 0.0:
        return 0.0
    w_inf = bottleneck_distance_exact(pd_d, pd_d_prime)
    ratio = w_inf / linf
    if ratio < 0.0 and ratio >= -1e-12:
        return 0.0
    if ratio > 1.0 and ratio <= 1.0 + 1e-12:
        return 1.0
    return float(ratio)


def laplace_log_ratio(val: float, null_vals: Iterable[float], tau0: float) -> float:
    """Compute Laplace-smoothed log shear ratio ``log((val + tau0) / (mean(null) + tau0))``."""

    if not math.isfinite(tau0) or tau0 <= 0.0:
        raise ValueError("tau0 must be finite and positive")
    val_f = float(val)
    if not math.isfinite(val_f) or val_f < 0.0:
        raise ValueError("val must be finite and non-negative")
    null_list = [float(x) for x in null_vals]
    if not null_list:
        raise ValueError("null_vals must be non-empty")
    if any(not math.isfinite(x) or x < 0.0 for x in null_list):
        raise ValueError("null_vals must contain finite non-negative numbers")
    null_mean = math.fsum(null_list) / len(null_list)
    return float(math.log((val_f + tau0) / (null_mean + tau0)))


__all__ = [
    "bottleneck_distance_exact",
    "compute_nts_m",
    "compute_persistence_diagram_0d",
    "compute_persistence_diagram_1d",
    "compute_srtd_lite",
    "compute_vr_efficiency",
    "kruskal_mst",
    "landscape_l2_diff",
    "laplace_log_ratio",
    "mst_minimax_distances",
    "persistence_landscape",
]
