"""Numerical check of the dipole locality bound and the probe-count bound (dipole locality and probe-count bounds).

For each participant graph, the write set S is the motif edge set of extended_checks.py (top 5% of
gain x closure). Unit node dipoles are placed across edges of S; for each, the spectral
participation rank r of the source-conditioned write Gram matrix is compared with the leverage
bound (1 + 1/l)^2 of the dipole locality bound, its refined form (1 + (1 - l_min)/l)^2 with l_min the
smallest leverage among the other written edges, and the trace-share form (tr / d_e0)^2. Sums of K = 2..5 single-dipole Gram matrices are compared with
the sum of the single-probe ranks (probe subadditivity) and with K (1 + 1/l_min)^2.

Outputs: dipole_bound.csv (one row per single dipole), probe_bound.csv (one row per stack) and
edge_leverage.csv (per graph: leverage and leverage cap over all non-bridge edges and over S).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np, pandas as pd
from scipy.io import loadmat

from graph_helpers import graph
from structural import vals

N_EDGES = 20
K_MAX = 5
N_STACK = 3


def gram(P, g, i, j, S, q):
    T = P[np.ix_(i[S], i[S])] - P[np.ix_(i[S], j[S])] - P[np.ix_(j[S], i[S])] + P[np.ix_(j[S], j[S])]
    return (np.diag(1 / g[S]) - T) * np.outer(q[S], q[S])


def prank(H):
    ev = np.clip(np.linalg.eigvalsh(H), 0, None)
    return float(ev.sum() ** 2 / (ev @ ev)) if ev @ ev > 0 else 0.0


def task(job):
    n, idx, a = job
    rng = np.random.default_rng(530117 + 1000 * n + idx)
    i, j, t = graph(a)
    g = a[i, j].astype(float)
    g /= np.median(g)
    _, ell, ga, ka, R, tc, P = vals(n, i, j, t, g)
    m = len(g)
    S = np.argsort(ga * ka)[-int(np.ceil(0.05 * m)):]
    S = S[ell[S] < 1 - 1e-9]
    picks = rng.choice(S, size=min(N_EDGES, len(S)), replace=False)
    single, stacks = [], []
    cache = {}
    for e in picks:
        s = np.zeros(n)
        s[i[e]], s[j[e]] = 1.0, -1.0
        p = P @ s
        q = g * (p[i] - p[j])
        H = gram(P, g, i, j, S, q)
        d = np.clip(np.diag(H), 0, None)
        r = prank(H)
        cache[e] = (H, r)
        loc = int(np.flatnonzero(S == e)[0])
        single.append(
            dict(
                n=n,
                subject=idx + 1,
                edge=int(e),
                leverage=float(ell[e]),
                current_share=float(q[e]),
                eff_rank=r,
                lemma3_bound=float(d.sum() ** 2 / (d @ d)),
                leverage_bound_single=float((1 + 1 / ell[e]) ** 2),
                refined_bound=float((1 + (1 - np.min(ell[S[S != e]])) / ell[e]) ** 2),
                share_bound=float((d.sum() / d[loc]) ** 2),
                trace_share_e0=float(d[loc] / d.sum()),
                size_S=len(S),
            )
        )
    keys = list(cache)
    for K in range(2, K_MAX + 1):
        for rep in range(N_STACK):
            sel = rng.choice(len(keys), size=K, replace=False)
            es = [keys[k] for k in sel]
            Hs = sum(cache[e][0] for e in es)
            stacks.append(
                dict(
                    n=n,
                    subject=idx + 1,
                    K=K,
                    rep=rep + 1,
                    eff_rank=prank(Hs),
                    sum_single=float(sum(cache[e][1] for e in es)),
                    leverage_bound=float(K * (1 + 1 / min(ell[e] for e in es)) ** 2),
                )
            )
    nb = ell < 1 - 1e-9
    cap = (1 + 1 / ell[nb]) ** 2
    allrow = dict(
        n=n,
        subject=idx + 1,
        median_leverage_all=float(np.median(ell[nb])),
        median_cap_all=float(np.median(cap)),
        share_cap_at_most_10=float(np.mean(cap <= 10)),
        share_cap_above_size_S=float(np.mean(cap > len(S))),
        median_leverage_S=float(np.median(ell[S])),
    )
    return single, stacks, allrow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    single, stacks, alls = [], [], []
    for f in sorted(a.data.glob("*.mat")):
        d = loadmat(f)
        n = len(d["SIFT2"][0, 0])
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for s1, s2, s3 in ex.map(task, [(n, s, d["SIFT2"][0, s]) for s in range(100)]):
                single.extend(s1)
                stacks.extend(s2)
                alls.append(s3)
        print("dipole bound", n, flush=True)
    pd.DataFrame(single).to_csv(a.out / "dipole_bound.csv", index=False)
    pd.DataFrame(stacks).to_csv(a.out / "probe_bound.csv", index=False)
    pd.DataFrame(alls).to_csv(a.out / "edge_leverage.csv", index=False)


if __name__ == "__main__":
    main()
