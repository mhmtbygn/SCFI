"""Source-conditioned motif write geometry: real topologies, synthetic sources.
Full-state white observation noise in energy coordinates; local Gaussian probe index, not biological capacity.
"""

import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import numpy as np, pandas as pd
from pathlib import Path
from scipy.io import loadmat
from scipy.sparse.csgraph import connected_components
from concurrent.futures import ProcessPoolExecutor
from graph_helpers import graph
from structural import vals, bins
import argparse


def trial(job):
    n, id, a, length = job
    rng = np.random.default_rng(49024 + 1000 * n + id)
    i, j, t = graph(a)
    m = len(i)
    g = a[i, j].copy()
    g /= np.median(g)
    _, ell, ga, ka, R, tc, P = vals(n, i, j, t, g)
    k = int(np.ceil(0.05 * m))
    # 5 non-overlapping observation episodes, each same log-conductance parameter; unit 2-norm balanced forcing.
    # first source: dipole on max-gain edge, then four random balanced source vectors.
    ix = int(np.argmax(ga))
    source = np.zeros((n, 5))
    source[i[ix], 0] = 1 / np.sqrt(2)
    source[j[ix], 0] = -1 / np.sqrt(2)
    source[:, 1:] = rng.normal(size=(n, 4))
    source -= source.mean(0)
    source /= np.linalg.norm(source, axis=0)
    p = P @ source
    Q = g[:, None] * (p[i] - p[j])
    primary = np.argsort(ga * ka)[-k:]
    st = 4 * bins(g, 4) + bins(length[i, j], 4)
    selections = [
        ("motif", primary),
        ("gain", np.argsort(ga)[-k:]),
        ("leverage", np.argsort(ell)[-k:]),
        ("weight", np.argsort(g)[-k:]),
        ("resistance", np.argsort(R)[-k:]),
        ("triangle_count", np.argsort(tc)[-k:]),
    ]
    for rep in range(5):
        cc = []
        for z in np.unique(st[primary]):
            cc.extend(
                rng.choice(np.flatnonzero(st == z), size=(st[primary] == z).sum(), replace=False)
            )
        selections.append(("matched", np.array(cc)))
    rows = []
    for rep, (nm, S) in enumerate(selections):
        T = (
            P[np.ix_(i[S], i[S])]
            - P[np.ix_(i[S], j[S])]
            - P[np.ix_(j[S], i[S])]
            + P[np.ix_(j[S], j[S])]
        )
        H = np.diag(1 / g[S]) - T
        aa = a.copy()
        aa[i[S], j[S]] = aa[j[S], i[S]] = 0
        potential = k + 1 - connected_components(aa > 0, directed=False)[0]
        for probes in [1, 2, 5]:
            U = Q[S, :probes]
            ev = np.clip(np.linalg.eigvalsh(H * (U @ U.T) / probes), 0, None)
            nr = (ev > max(ev.max() * 1e-10, 1e-18)).sum()
            tr = ev.sum()
            er = tr**2 / (ev @ ev) if ev @ ev > 0 else 0
            # input covariance (0.01)^2 I; whitened observation noise (0.01)^2 I; averaged probe normalization
            # index for local linearized readout; equal noise scale is illustrative, not calibrated.
            MI = 0.5 * np.log2(1 + ev).sum()
            rows.append(
                dict(
                    n=n,
                    subject=id + 1,
                    selection=nm,
                    rep=rep + 1,
                    probes=probes,
                    actuated=k,
                    potential_rank=potential,
                    numerical_rank=nr,
                    eff_rank=er,
                    trace=tr,
                    local_gaussian_index_bits=MI,
                )
            )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    allrows = []
    for f in sorted(a.data.glob("*.mat")):
        d = loadmat(f)
        n = len(d["SIFT2"][0, 0])
        with ProcessPoolExecutor(max_workers=5) as e:
            for r in e.map(
                trial, [(n, i, d["SIFT2"][0, i], d["standard_length"][0, i]) for i in range(100)]
            ):
                allrows.extend(r)
        print("probe geometry", n, flush=True)
    pd.DataFrame(allrows).to_csv(a.out / "probe_geometry.csv", index=False)


if __name__ == "__main__":
    main()
