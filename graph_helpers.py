"""Data parsing and graph helpers for SCFI."""

from fractions import Fraction
import numpy as np
from scipy.stats import rankdata, wilcoxon

_SR_COUNTS = {}


def _signed_rank_counts(n):
    # Number of sign patterns giving each value of W+ for n untied nonzero differences.
    if n not in _SR_COUNTS:
        c = [1] + [0] * (n * (n + 1) // 2)
        for r in range(1, n + 1):
            for w in range(r * (r + 1) // 2, r - 1, -1):
                c[w] += c[w - r]
        _SR_COUNTS[n] = c
    return _SR_COUNTS[n]


def signed_rank_p(d):
    """Two-sided Wilcoxon signed-rank p-value.

    Exact null distribution in integer arithmetic when the nonzero absolute differences are
    untied; tie-corrected normal approximation otherwise. Zero differences are dropped.
    """
    d = np.asarray(d, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    a = np.abs(d)
    if len(np.unique(a)) < n:
        return float(wilcoxon(d, method="approx").pvalue)
    r = rankdata(a).astype(int)
    wp = int(r[d > 0].sum())
    w = min(wp, n * (n + 1) // 2 - wp)
    c = _signed_rank_counts(n)
    return float(min(Fraction(1), Fraction(2 * sum(c[: w + 1]), 2**n)))


def graph(a):
    n = len(a)
    i, j = np.where(np.triu(a > 0, 1))
    m = len(i)
    ind = np.full((n, n), -1)
    ind[i, j] = ind[j, i] = np.arange(m)
    ts = []
    for u, v in zip(i, j):
        w = np.flatnonzero((ind[u] >= 0) & (ind[v] >= 0) & (np.arange(n) > v))
        ts.extend(zip(np.full(len(w), ind[u, v]), ind[u, w], ind[v, w]))
    t = np.array(ts, dtype=int).reshape(-1, 3)
    return i, j, t
