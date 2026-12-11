"""Leaf count versus total edge weight in spanning trees of a weighted baseline.

Notebook: result = build_tree(W, exclude_star=True)
CLI: python pareto_learning_tree.py baseline_matrix.txt --exclude-star --out results
Requires Python >= 3.9, NumPy and SciPy >= 1.9 (scipy.optimize.milp).
Zero means no edge. Positive entries specify undirected learning weights.
The full frontier contains one tree for each nondominated objective pair,
not all topologically distinct trees with that pair. No random sampling.
"""
import argparse
import csv
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components


def _integer_units(weights):
    # Fixed edge count: subtracting a constant from every edge is harmless.
    # Compute the common unit of the decimal differences without rounding.
    vals, inverse = np.unique(weights, return_inverse=True)
    f = [Fraction(str(v)) for v in vals]
    d = [v - f[0] for v in f]
    den = math.lcm(*(v.denominator for v in d))
    units = [int(v * den) for v in d]
    g = math.gcd(*units) or 1
    units = [v // g for v in units]
    return units, inverse


def _choose(points):
    # Points are ordered by increasing leaves, decreasing total weight.
    if len(points) == 1:
        return 0
    l0, l1 = points[0]["leaf_count"], points[-1]["leaf_count"]
    w0, w1 = points[-1]["weight_units"], points[0]["weight_units"]
    xy = [((p["leaf_count"] - l0)/(l1-l0), (p["weight_units"]-w0)/(w1-w0))
          for p in points]
    gain = [x+y-1 for x, y in xy]  # signed perpendicular distance times sqrt(2)
    best = max(gain)
    # No knee above the chord: use the normalized ideal point instead.
    pool = [i for i, v in enumerate(gain) if best-v <= 1e-12] if best > 1e-12 else range(len(xy))
    return min(pool, key=lambda i: (round((1-xy[i][0])**2+(1-xy[i][1])**2, 12), -points[i]["leaf_count"]))


def build_tree(matrix, *, exclude_star=False, min_leaves=None, time_limit=None):
    """Return tree_matrix, total_weight, leaf_count, frontier and selected_index (zero-based).

    Default: enumerate the Pareto objective pairs, then choose the normalized knee.
    min_leaves=int: solve just one leaf lower bound; break weight ties by more
    leaves. In that mode the returned frontier contains only this one point.
    exclude_star=True: require >=2 actual nonleaf vertices, as in the manuscript.
    time_limit is seconds per MILP. A time limit raises TimeoutError: an unproven
    incumbent or a partial frontier is never returned as an optimal solution.
    """
    W = np.asarray(matrix)
    if W.ndim != 2 or W.shape[0] != W.shape[1] or len(W) < 2:
        raise ValueError("Expected a square baseline matrix with N >= 2.")
    if not (np.issubdtype(W.dtype, np.integer) or np.issubdtype(W.dtype, np.floating)):
        raise ValueError("Use a numeric adjacency matrix (integer or real).")
    if not np.isfinite(W).all() or np.any(W < 0) or np.any(np.diag(W) != 0) or not np.array_equal(W, W.T):
        raise ValueError("The baseline must be finite, nonnegative, symmetric and have zero diagonal.")
    n = len(W)
    if connected_components(csr_matrix(W > 0), directed=False, return_labels=False) != 1:
        raise ValueError("The baseline is disconnected.")
    max_l = n-2 if exclude_star else (2 if n == 2 else n-1)
    if max_l < 2:
        raise ValueError("No spanning tree with at least two nonleaf vertices exists.")
    if min_leaves is not None and (not isinstance(min_leaves, (int, np.integer)) or not 2 <= min_leaves <= max_l):
        raise ValueError(f"min_leaves must be an integer in [2, {max_l}].")
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("time_limit must be positive and finite.")
    ell = int(min_leaves) if min_leaves is not None else 2
    u, v = np.where(np.triu(W > 0, 1)); m = len(u); w = W[u, v]
    D = np.bincount(np.r_[u,v], minlength=n)

    def record(sel, score):
        degree = np.bincount(np.r_[u[sel],v[sel]], minlength=n)
        weights = w[sel]
        total = (sum(map(int,weights)) if np.issubdtype(w.dtype,np.integer)
                 else math.fsum(map(float,weights)))
        return dict(leaf_count=int(np.sum(degree == 1)), total_weight=total,
                    weight_units=score, edges=np.column_stack((u[sel],v[sel])))

    def output(points):
        idx = _choose(points); selected = points[idx]; e = selected["edges"]
        T = np.zeros_like(W)
        T[e[:,0],e[:,1]] = T[e[:,1],e[:,0]] = W[e[:,0],e[:,1]]
        front = [{k:p[k] for k in ("leaf_count","total_weight","edges")} for p in points]
        return dict(tree_matrix=T, total_weight=selected["total_weight"], leaf_count=selected["leaf_count"],
                    frontier=front, selected_index=idx, complete_frontier=min_leaves is None)

    if m == n-1:  # The connected baseline is its only spanning tree.
        p = record(np.arange(m), 0)
        if not ell <= p["leaf_count"] <= max_l:
            raise ValueError("No spanning tree meets these leaf constraints.")
        return output([p])

    # Lexicographic objective: one unit of weight outranks any change in leaf count.
    units, inv = _integer_units(w)
    # HiGHS uses double precision. Reject impractically fine decimal precision
    # rather than silently rounding distinct weights into ties.
    if max(units)*(n+1)*(n-1) + n > 2**43:
        raise ValueError("Edge weights have excessive numerical precision; supply weights at their measured resolution.")
    iw = np.asarray(units, dtype=np.int64)[inv]
    # Variables: x[edge] binary selected edges, y[node] binary leaves, f[edge]
    # signed continuous flow oriented from u to v. Negative flow reverses direction.
    size = 2*m+n
    c = np.r_[-(n+1)*iw, -np.ones(n), np.zeros(m)].astype(float)
    binary = np.r_[np.ones(m+n, dtype=np.uint8), np.zeros(m,dtype=np.uint8)]
    caps = n-1
    bounds = Bounds(np.r_[np.zeros(m+n), np.full(m,-caps)],
                    np.r_[np.ones(m+n), np.full(m,caps)])
    ri, ci, data, lo, hi = [], [], [], [], []

    def add(cols, vals, lb, ub):
        t = len(lo); ri.extend([t]*len(cols)); ci.extend(cols); data.extend(vals)
        lo.append(lb); hi.append(ub)

    add(range(m), [1]*m, n-1, n-1)
    leaf_row = len(lo)
    add(range(m,m+n), [1]*n, ell, max_l)
    incident = [[] for _ in range(n)]; sign = [[] for _ in range(n)]
    for e,(a,b) in enumerate(zip(u,v)):
        incident[a].append(e); sign[a].append(1)
        incident[b].append(e); sign[b].append(-1)
        add([m+n+e,e],[1,-caps],-np.inf,0)
        add([m+n+e,e],[-1,-caps],-np.inf,0)
    root = int(D.argmax())
    for i, edges in enumerate(incident):
        deg = len(edges)
        # d_i >= 2 - y_i and d_i <= D_i - (D_i-1)y_i.
        add(edges+[m+i],[1]*deg+[1],2,np.inf)
        add(edges+[m+i],[1]*deg+[deg-1],-np.inf,deg)
        if i != root:   # Root balance follows by summing the other balances.
            add([m+n+e for e in edges],sign[i],-1,-1)
    A = coo_matrix((data,(ri,ci)),shape=(len(lo),size)).tocsc()
    opts = {"mip_rel_gap":0.0}
    if time_limit is not None:
        opts["time_limit"] = float(time_limit)
    points = []
    while ell <= max_l:
        lo[leaf_row] = ell
        sol = milp(c, integrality=binary, bounds=bounds,
                   constraints=LinearConstraint(A, lo, hi), options=opts)
        if sol.status == 2:
            break
        if sol.status == 1:
            raise TimeoutError(f"Leaf lower bound {ell}: optimality not certified ({sol.message}). "
                               f"{len(points)} earlier bound(s) solved. Try a larger time_limit.")
        if sol.status != 0:
            raise RuntimeError(f"Leaf lower bound {ell}: {sol.message}")
        sel = np.flatnonzero(sol.x[:m] > 0.5)
        p = record(sel, sum(map(int,iw[sel])))
        adj = csr_matrix((np.ones(len(sel)),(u[sel],v[sel])),shape=(n,n))
        if (len(sel) != n-1 or connected_components(adj,directed=False,return_labels=False) != 1
                or not ell <= p["leaf_count"] <= max_l
                or p["leaf_count"] != int(np.count_nonzero(sol.x[m:m+n] > 0.5))):
            raise RuntimeError("The optimizer returned an invalid tree.")
        if points and p["weight_units"] >= points[-1]["weight_units"]:
            raise RuntimeError("Lexicographic optima are inconsistent; check numerical scaling.")
        points.append(p)
        if min_leaves is not None:
            break
        ell = p["leaf_count"]+1
    if not points:
        raise ValueError("No spanning tree meets these leaf constraints.")
    return output(points)

W = np.loadtxt(r"", dtype=float)
result = build_tree(W, exclude_star=True)

# 最终选中的树的邻接矩阵
T = result["tree_matrix"]

# 叶子节点数量
L = result["leaf_count"]

# 总边权
weight = result["total_weight"]

# 完整的 Pareto 前沿（每组目标值对应一棵代表树）
frontier = result["frontier"]
