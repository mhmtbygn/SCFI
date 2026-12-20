"""Weight-distribution sensitivity of the N2 null.

N2 moves keep node strengths and length-decile totals exactly but let the shape of the
edge-weight distribution change. For each participant graph, two N2 chains with the
default schedule of structural.py (10 recorded states of max(1200, m/2) moves each) are
run, and every recorded state is also mapped by rank onto the observed weight values,
which restores the weight distribution exactly at the cost of exact strengths.

Output: weight_remap.csv with one row per state (GWTS of the observed graph, of the N2
state and of its rank-remapped version; share of null weights below the observed 10th
percentile; relative strength error after remapping).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np, pandas as pd
from scipy.io import loadmat

from graph_helpers import graph
from structural import bins, constraints, gw, moves4


def task(job):
    n, idx, a, length = job
    rng = np.random.default_rng(870331 + 1000 * n + idx)
    i, j, t = graph(a)
    g = a[i, j].astype(float)
    g /= np.median(g)
    m = len(g)
    b = bins(length[i, j], 10)
    real = gw(n, i, j, t, g)
    gs = np.sort(g)
    q10 = np.quantile(g, 0.1)
    strength = constraints(n, i, j, g, b)
    mv = moves4(n, i, j, b)
    rows = []
    if not len(mv):
        return rows
    for chain in range(2):
        gg = g.copy()
        for k in range(10):
            for ee in mv[rng.integers(len(mv), size=max(1200, m // 2))]:
                lo = -min(gg[ee[0]], gg[ee[2]]) * 0.999999
                hi = min(gg[ee[1]], gg[ee[3]]) * 0.999999
                gg[ee] += rng.uniform(lo, hi) * np.array([1, -1, 1, -1])
            gr = np.empty(m)
            gr[np.argsort(gg, kind="stable")] = gs
            err = np.max(np.abs(constraints(n, i, j, gr, b) - strength)) / np.max(strength)
            rows.append(
                dict(
                    n=n,
                    subject=idx + 1,
                    chain=chain + 1,
                    step=k + 1,
                    real=real,
                    null=gw(n, i, j, t, gg),
                    null_remapped=gw(n, i, j, t, gr / np.median(gr)),
                    low_share_null=float(np.mean(gg < q10)),
                    strength_error_remapped=err,
                )
            )
    return rows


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
        jobs = [(n, s, d["SIFT2"][0, s], d["standard_length"][0, s]) for s in range(100)]
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for r in ex.map(task, jobs):
                rows.extend(r)
        print("weight remap", n, flush=True)
    pd.DataFrame(rows).to_csv(a.out / "weight_remap.csv", index=False)


if __name__ == "__main__":
    main()
