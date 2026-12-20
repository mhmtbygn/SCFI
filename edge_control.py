"""Simpler edge-level controls for the gain-weighted triangle share (GWTS).

Two statistics that use no write gain are computed on the observed graph and on the same null
states as GWTS:
  WTS   weight-weighted triangle share: GWTS with the gain gamma_e replaced by the conductance g_e,
        sum g_e^2 kappa_e / sum g_e^2, which isolates the role of the gain weighting;
  TPC   Spearman correlation between g_e and the best two-path conductance of e (the conductance
        of the cheapest triangle detour around e), over edges that close at least one triangle.
Null states: two strength- and length-preserving N2 chains with the default schedule of
structural.py (10 recorded states each) and five distance-matched EDR graphs as in
extended_checks.py.

Output: edge_control.csv, one row per participant graph and null family with the observed value
and the null mean of each statistic.
"""
import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np, pandas as pd
from scipy.io import loadmat
from scipy.stats import spearmanr

from graph_helpers import graph
from structural import bins, moves4, vals
from extended_checks import edr_sample, group_distance


def stats(n, i, j, t, g):
    gwts, ell, ga, ka, R, tc, P = vals(n, i, j, t, g)
    wts = float(np.dot(g**2, ka) / np.dot(g, g))
    best = np.full(len(g), np.inf)
    if len(t):
        rr = (1 / g[t]).sum(1)
        for k in range(3):
            np.minimum.at(best, t[:, k], rr)
    ok = np.isfinite(best)
    detour = best[ok] - 1 / g[ok]
    tpc = float(spearmanr(g[ok], 1 / detour).statistic) if ok.sum() > 2 else np.nan
    return gwts, wts, tpc


def task(job):
    n, idx, a, D, length = job
    i, j, t = graph(a)
    g = a[i, j].astype(float)
    g /= np.median(g)
    m = len(g)
    real = stats(n, i, j, t, g)
    out = []
    rng = np.random.default_rng(712903 + 1000 * n + idx)
    mv = moves4(n, i, j, bins(length[i, j], 10))
    null = []
    for chain in range(2):
        gg = g.copy()
        for _ in range(10):
            for ee in mv[rng.integers(len(mv), size=max(1200, m // 2))]:
                lo = -min(gg[ee[0]], gg[ee[2]]) * 0.999999
                hi = min(gg[ee[1]], gg[ee[3]]) * 0.999999
                gg[ee] += rng.uniform(lo, hi) * np.array([1, -1, 1, -1])
            null.append(stats(n, i, j, t, gg))
    out.append(("N2", np.mean(null, axis=0)))
    de = D[i, j]
    gsorted = g[np.argsort(de)]
    null = []
    for _ in range(5):
        s = edr_sample(rng, D, m, np.nanmean(de))
        if s is None:
            continue
        ii, jj, dd, lam = s
        A = np.zeros((n, n))
        w = np.empty(len(dd))
        w[np.argsort(dd)] = gsorted
        A[ii, jj] = A[jj, ii] = w
        i2, j2, t2 = graph(A)
        g2 = A[i2, j2]
        null.append(stats(n, i2, j2, t2, g2 / np.median(g2)))
    if null:
        out.append(("EDR", np.mean(null, axis=0)))
    return [
        dict(
            n=n,
            subject=idx + 1,
            null_family=fam,
            gwts_real=real[0],
            gwts_null=v[0],
            wts_real=real[1],
            wts_null=v[1],
            tpc_real=real[2],
            tpc_null=v[2],
        )
        for fam, v in out
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(a.data.glob("*.mat")):
        d = loadmat(f)
        n = len(d["SIFT2"][0, 0])
        D = group_distance(d)
        jobs = [(n, s, d["SIFT2"][0, s], D, d["standard_length"][0, s]) for s in range(100)]
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for r in ex.map(task, jobs):
                rows.extend(r)
        print("edge control", n, flush=True)
    pd.DataFrame(rows).to_csv(a.out / "edge_control.csv", index=False)


if __name__ == "__main__":
    main()
