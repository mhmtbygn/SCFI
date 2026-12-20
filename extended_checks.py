"""Extended structural and design checks.

1. Geometric null for GWTS: an exponential-distance-rule (EDR) generative graph per participant with the
   observed edge count, observed weights assigned by distance rank and a decay chosen by bisection so that
   the realised mean edge distance of the sampled graph equals the observed one (sampling without
   replacement by Gumbel top-k keys held fixed during the bisection). Distances are shortest paths over the
   group-median tract-length graph of each atlas.
2. Weighted-clustering comparator: the Onnela weighted clustering coefficient of the observed graph, of
   each EDR graph and of the final state of one strength- and length-preserving (N2) chain per participant,
   so that the GWTS excess can be regressed on the clustering excess across participants.
3. Single-probe participation rank of the motif edge set for dipoles away from the maximum-gain edge and
   for single random balanced sources.
4. Monte Carlo spread of the source-design benchmark medians at 360 regions over five further seed
   offsets of both benchmarks.

Outputs: geometric_null.csv, clustering_comparator.csv, dipole_placement.csv, benchmark_mc.csv.
"""

import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import argparse, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np, pandas as pd
from scipy.io import loadmat
from scipy.sparse.csgraph import connected_components, shortest_path

from graph_helpers import graph
from structural import bins, constraints, gw, matrix, moves4, vals
import design_robustness, ensemble_design


def group_distance(d):
    ls = np.stack(d["standard_length"].ravel()).astype(float)
    ls[ls <= 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gl = np.nanmedian(ls, axis=0)
    w = np.where(np.isfinite(gl), gl, 0.0)
    w = np.triu(w, 1)
    w = w + w.T
    return shortest_path(w, directed=False)


def edr_sample(rng, D, m, target):
    n = len(D)
    iu, ju = np.triu_indices(n, 1)
    dd = D[iu, ju]
    ok = np.isfinite(dd)
    iu, ju, dd = iu[ok], ju[ok], dd[ok]
    x = dd - dd.min()
    for _ in range(50):
        G = rng.gumbel(size=len(dd))
        pick = lambda lam: np.argpartition(-(G - lam * x), m)[:m]
        lo, hi = 0.0, 1.0
        while dd[pick(hi)].mean() > target and hi < 1e4:
            hi *= 2
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if dd[pick(mid)].mean() > target else (lo, mid)
        sel = pick(hi)
        A = np.zeros((n, n))
        A[iu[sel], ju[sel]] = A[ju[sel], iu[sel]] = 1
        if connected_components(A > 0, directed=False)[0] == 1:
            return iu[sel], ju[sel], dd[sel], hi
    return None


def onnela(A):
    """Mean Onnela weighted clustering coefficient (weights scaled by their maximum)."""
    W = np.cbrt(A / A.max())
    k = (A > 0).sum(1)
    num = np.einsum("ij,jk,ki->i", W, W, W)
    den = k * (k - 1)
    return float(np.mean(np.where(den > 0, num / np.maximum(den, 1), 0.0)))


def n2_final(rng, n, i, j, g, b):
    """Final state of one N2 chain with the move schedule of structural.py (10 sweeps)."""
    mv = moves4(n, i, j, b)
    if not len(mv):
        return None
    gg = g.copy()
    for _ in range(10):
        for ee in mv[rng.integers(len(mv), size=max(1200, len(g) // 2))]:
            lo = -min(gg[ee[0]], gg[ee[2]]) * 0.999999
            hi = min(gg[ee[1]], gg[ee[3]]) * 0.999999
            gg[ee] += rng.uniform(lo, hi) * np.array([1, -1, 1, -1])
    return gg


def geom_task(job):
    n, idx, a, D, length = job
    rng = np.random.default_rng(310771 + 1000 * n + idx)
    i, j, t = graph(a)
    g = a[i, j].astype(float)
    g /= np.median(g)
    real = gw(n, i, j, t, g)
    de = D[i, j]
    gsorted = g[np.argsort(de)]
    deg = np.bincount(np.r_[i, j], minlength=n)
    c_real = onnela(matrix(n, i, j, g))
    rows, comp = [], []
    gg = n2_final(np.random.default_rng(520117 + 1000 * n + idx), n, i, j, g, bins(length[i, j], 10))
    if gg is not None:
        comp.append(
            dict(
                n=n,
                subject=idx + 1,
                null_family="N2",
                rep=1,
                gwts_real=real,
                gwts_null=gw(n, i, j, t, gg),
                onnela_real=c_real,
                onnela_null=onnela(matrix(n, i, j, gg)),
            )
        )
    for rep in range(5):
        s = edr_sample(rng, D, len(g), np.nanmean(de))
        if s is None:
            continue
        ii, jj, dd, lam = s
        A = np.zeros((n, n))
        w = np.empty(len(dd))
        w[np.argsort(dd)] = gsorted
        A[ii, jj] = A[jj, ii] = w
        i2, j2, t2 = graph(A)
        g2 = A[i2, j2]
        c_null = onnela(A)
        deg2 = np.bincount(np.r_[i2, j2], minlength=n)
        rows.append(
            dict(
                n=n,
                subject=idx + 1,
                rep=rep + 1,
                real=real,
                null=gw(n, i2, j2, t2, g2 / np.median(g2)),
                decay=lam,
                mean_distance_real=np.nanmean(de),
                mean_distance_null=dd.mean(),
                degree_corr=np.corrcoef(deg, deg2)[0, 1],
                triangles_real=len(t),
                triangles_null=len(t2),
                onnela_real=c_real,
                onnela_null=c_null,
            )
        )
        comp.append(
            dict(
                n=n,
                subject=idx + 1,
                null_family="EDR",
                rep=rep + 1,
                gwts_real=real,
                gwts_null=rows[-1]["null"],
                onnela_real=c_real,
                onnela_null=c_null,
            )
        )
    return rows, comp


def gram_rank(P, g, i, j, S, q):
    """Spectral participation rank of the write Gram matrix and its dissipation bound."""
    T = (
        P[np.ix_(i[S], i[S])]
        - P[np.ix_(i[S], j[S])]
        - P[np.ix_(j[S], i[S])]
        + P[np.ix_(j[S], j[S])]
    )
    H = (np.diag(1 / g[S]) - T) * np.outer(q[S], q[S])
    ev = np.clip(np.linalg.eigvalsh(H), 0, None)
    d = np.clip(np.diag(H), 0, None)  # leverage-discounted dissipation (1 - l_e) q_e^2 / g_e
    r = float(ev.sum() ** 2 / (ev @ ev)) if ev @ ev > 0 else 0.0
    bound = float(d.sum() ** 2 / (d @ d)) if d @ d > 0 else 0.0
    return r, bound


def dipole_task(job):
    n, idx, a = job
    rng = np.random.default_rng(640213 + 1000 * n + idx)
    i, j, t = graph(a)
    g = a[i, j].astype(float)
    g /= np.median(g)
    _, ell, ga, ka, R, tc, P = vals(n, i, j, t, g)
    m = len(g)
    k = int(np.ceil(0.05 * m))
    S = np.argsort(ga * ka)[-k:]
    out = np.setdiff1d(np.arange(m), S)

    def dipole(e):
        s = np.zeros(n)
        s[i[e]], s[j[e]] = 1 / np.sqrt(2), -1 / np.sqrt(2)
        return s

    sources = [("max_gain_edge", 0, dipole(int(np.argmax(ga))))]
    sources.append(("median_gain_motif_edge", 0, dipole(int(S[np.argsort(ga[S])[len(S) // 2]]))))
    for r in range(3):
        sources.append(("random_motif_edge", r + 1, dipole(int(rng.choice(S)))))
        sources.append(("random_nonmotif_edge", r + 1, dipole(int(rng.choice(out)))))
        z = rng.normal(size=n)
        z -= z.mean()
        sources.append(("random_balanced", r + 1, z / np.linalg.norm(z)))
    rows = []
    for name, rep, s in sources:
        p = P @ s
        q = g * (p[i] - p[j])
        r, bound = gram_rank(P, g, i, j, S, q)
        rows.append(dict(n=n, subject=idx + 1, source=name, rep=rep, eff_rank=r, dissipation_bound=bound))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    geo, comp, dip, mc = [], [], [], []
    for f in sorted(a.data.glob("*.mat")):
        d = loadmat(f)
        n = len(d["SIFT2"][0, 0])
        D = group_distance(d)
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            jobs = [(n, s, d["SIFT2"][0, s], D, d["standard_length"][0, s]) for s in range(100)]
            for r, c in ex.map(geom_task, jobs):
                geo.extend(r)
                comp.extend(c)
            for r in ex.map(dipole_task, [(n, s, d["SIFT2"][0, s]) for s in range(100)]):
                dip.extend(r)
            if n == 360:
                for off in range(1, 6):
                    jobs = [(n, s + 1, d["SIFT2"][0, s], off) for s in range(100)]
                    for bench, mod in [
                        ("robustness", design_robustness),
                        ("ensemble", ensemble_design),
                    ]:
                        rows = []
                        for r in ex.map(mod.task, jobs):
                            rows.extend(r)
                        df = pd.DataFrame(rows)
                        df = df[(df.bg_log_sd == 0.3) & (df.noise_rho == 0)]
                        sub = df.groupby(["subject", "method"]).relative_error.mean().reset_index()
                        for meth, v in sub.groupby("method").relative_error:
                            mc.append(
                                dict(
                                    n=n, offset=off, benchmark=bench, method=meth, median=v.median()
                                )
                            )
        print("extended checks", n, flush=True)
    pd.DataFrame(geo).to_csv(a.out / "geometric_null.csv", index=False)
    pd.DataFrame(comp).to_csv(a.out / "clustering_comparator.csv", index=False)
    pd.DataFrame(dip).to_csv(a.out / "dipole_placement.csv", index=False)
    pd.DataFrame(mc).to_csv(a.out / "benchmark_mc.csv", index=False)


if __name__ == "__main__":
    main()
