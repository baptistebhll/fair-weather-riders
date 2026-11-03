"""Estimation tools shared by the research questions.

Fixed effects (FE) are absorbed by alternating projections (Frisch-Waugh-Lovell): every column of [y, X] is demeaned
within each FE group in turn until all group means are ~0; least squares on the demeaned data then gives the same slope
as with all the dummies. Standard errors are cluster-robust (CR1). Independent estimates (one per year) are pooled by
inverse-variance weighting.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def demean(X, codes, w=None, maxit: int = 200, tol: float = 1e-9):
    """Remove every FE set in `codes` (integer arrays, one per FE) from the columns of X, with weights w if given."""
    X = np.array(X, dtype=float, copy=True)
    X = X[:, None] if X.ndim == 1 else X
    n = len(X)
    w = np.ones(n) if w is None else np.asarray(w, float)
    ops = []
    for g in codes:
        S = sp.csr_matrix((w, (g, np.arange(n))), shape=(g.max() + 1, n))       # weighted group sums
        sw = np.asarray(S.sum(axis=1))
        ops.append((g, S, np.where(sw > 0, sw, 1.0)))
    for _ in range(maxit):
        delta = 0.0
        for g, S, sw in ops:
            m = (S @ X) / sw
            X -= m[g]
            delta = max(delta, float(np.abs(m).max()))
        if delta < tol:
            break
    return X


def drop_singletons(codes):
    """Boolean mask keeping rows whose FE groups all have >= 2 rows (singletons carry no information)."""
    keep = np.ones(len(codes[0]), bool)
    for _ in range(5):
        changed = False
        for g in codes:
            k2 = keep & (np.bincount(g[keep], minlength=g.max() + 1)[g] > 1)
            changed |= bool((k2 != keep).any())
            keep = k2
        if not changed:
            break
    return keep


def ols_cluster(y, X, cl, w=None):
    """Least squares of demeaned y on demeaned X (weighted if w is given) with the CR1 cluster-robust covariance.
    cl: integer cluster codes 0..G-1. Returns (b, V)."""
    Xw = X if w is None else X * np.asarray(w, float)[:, None]
    A = np.linalg.pinv(X.T @ Xw)
    b = A @ (Xw.T @ y)
    e = y - X @ b
    G = cl.max() + 1
    s = np.column_stack([np.bincount(cl, weights=Xw[:, j] * e, minlength=G) for j in range(X.shape[1])])
    n, k = X.shape
    return b, A @ (s.T @ s) @ A * (G / (G - 1)) * ((n - 1) / max(n - k, 1))


def ivw(bs, Vs):
    """Inverse-variance pooling of independent coefficient vectors b_k with covariances V_k:
    b = (sum V_k^-1)^-1 sum V_k^-1 b_k. Returns (b, V, Cochran's Q, degrees of freedom)."""
    Ws = [np.linalg.pinv(V) for V in Vs]
    Vp = np.linalg.pinv(sum(Ws))
    bp = Vp @ sum(W @ b for W, b in zip(Ws, bs))
    Q = sum(float((b - bp) @ W @ (b - bp)) for W, b in zip(Ws, bs))
    return bp, Vp, Q, (len(bs) - 1) * len(bp)
