"""Long N2 chains with dispersed starts and convergence diagnostics in every participant.

For each participant and atlas, four chains of the strength- and length-preserving N2 move set are
run. Each chain first takes 20,000 extreme moves, which set every update to an end of its admissible
interval with a random sign and carry the weights far from the observed state along its own random
stream (dispersed starts). It then takes 2,400,000 ordinary moves, and GWTS is recorded every 40,000
moves. The split potential scale reduction factor (R-hat) and the effective sample size of GWTS are
computed from the second half of the four chains, and the null reference is the mean of the recorded
second-half values.

Outputs: long_null.csv (one row per record), long_null_summary.csv (one row per participant).
"""

import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
from pathlib import Path
import argparse
import numpy as np, pandas as pd
from scipy.io import loadmat
from concurrent.futures import ProcessPoolExecutor
from graph_helpers import graph
from structural import gw, bins, moves4, constraints

CHAINS, BURN, STEPS, EVERY = 4, 20000, 2400000, 40000


def split_rhat_ess(x):
    """Split R-hat and a simple effective sample size for an array of shape (chains, draws)."""
    m, n = x.shape
    h = n // 2
    s = np.concatenate([x[:, :h], x[:, h : 2 * h]])
    mm, nn = s.shape
    W = s.var(axis=1, ddof=1).mean()
    B = nn * s.mean(axis=1).var(ddof=1)
    var = (nn - 1) / nn * W + B / nn
    rhat = float(np.sqrt(var / W)) if W > 0 else 1.0
    rho = []
    for lag in range(1, nn):
        ac = np.mean([np.corrcoef(c[:-lag], c[lag:])[0, 1] for c in s if c[:-lag].std() > 0 and c[lag:].std() > 0])
        if not np.isfinite(ac) or ac <= 0:
            break
        rho.append(ac)
    ess = float(mm * nn / (1 + 2 * np.sum(rho)))
    return rhat, ess


def worker(job):
    n, id, a, l = job
    rng = np.random.default_rng(7523 + n * 1000 + id)
    i, j, t = graph(a)
    g = a[i, j].copy()
    g /= np.median(g)
    b = bins(l[i, j], 10)
    mv = moves4(n, i, j, b)
    real = gw(n, i, j, t, g)
    ref = constraints(n, i, j, g, b)
    sgn = np.array([1, -1, 1, -1])
    out, trace = [], []
    for chain in range(1, CHAINS + 1):
        x = g.copy()
        for ee, side in zip(mv[rng.integers(len(mv), size=BURN)], rng.integers(2, size=BURN)):
            lo = -min(x[ee[0]], x[ee[2]]) * 0.999999
            hi = min(x[ee[1]], x[ee[3]]) * 0.999999
            x[ee] += (hi if side else lo) * sgn
        tr = []
        for k in range(1, STEPS // EVERY + 1):
            for ee in mv[rng.integers(len(mv), size=EVERY)]:
                lo = -min(x[ee[0]], x[ee[2]]) * 0.999999
                hi = min(x[ee[1]], x[ee[3]]) * 0.999999
                x[ee] += rng.uniform(lo, hi) * sgn
            v = gw(n, i, j, t, x)
            tr.append(v)
            out.append(
                dict(
                    n=n,
                    subject=id + 1,
                    chain=chain,
                    steps=BURN + k * EVERY,
                    real=real,
                    null=v,
                    L1=np.abs(x - g).sum() / g.sum(),
                    constraint_error=np.max(abs(constraints(n, i, j, x, b) - ref)) / ref.max(),
                )
            )
        trace.append(tr)
    T = np.array(trace)[:, (STEPS // EVERY) // 2 :]
    rhat, ess = split_rhat_ess(T)
    summ = dict(
        n=n,
        subject=id + 1,
        real=real,
        null=float(T.mean()),
        diff=100 * (real - T.mean()),
        rhat=rhat,
        ess=ess,
        chain_sd=float(T.mean(axis=1).std(ddof=1)),
        max_constraint_error=max(r["constraint_error"] for r in out),
        moves=len(mv),
    )
    return out, summ


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    rows, summ = [], []
    for f in sorted(a.data.glob("*.mat")):
        d = loadmat(f)
        n = len(d["SIFT2"][0, 0])
        with ProcessPoolExecutor(max_workers=a.workers) as e:
            for r, s in e.map(
                worker,
                [(n, k, d["SIFT2"][0, k], d["standard_length"][0, k]) for k in range(100)],
            ):
                rows.extend(r)
                summ.append(s)
        print("long chain", n, flush=True)
    pd.DataFrame(rows).to_csv(a.out / "long_null.csv", index=False)
    pd.DataFrame(summ).to_csv(a.out / "long_null_summary.csv", index=False)


if __name__ == "__main__":
    main()
