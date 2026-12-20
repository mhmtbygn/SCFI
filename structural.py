"""Participant-level structural-network analysis; no neural edge is a fluid vessel."""

import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import numpy as np, pandas as pd
from pathlib import Path
from scipy.io import loadmat
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr, wilcoxon
from concurrent.futures import ProcessPoolExecutor
import itertools, argparse
from graph_helpers import graph


def bins(x, k):
    b = np.empty(len(x), int)
    for q, ix in enumerate(np.array_split(np.argsort(x, kind="stable"), k)):
        b[ix] = q
    return b


def matrix(n, i, j, g):
    a = np.zeros((n, n))
    a[i, j] = a[j, i] = g
    return a


def invlap(a):
    n = len(a)
    L = np.diag(a.sum(1)) - a
    F = cho_factor(L[:-1, :-1])
    P = np.zeros_like(L)
    P[:-1, :-1] = cho_solve(F, np.eye(n - 1))
    return P


def vals(n, i, j, t, g):
    a = matrix(n, i, j, g)
    P = invlap(a)
    R = np.maximum(P[i, i] + P[j, j] - 2 * P[i, j], 0)
    ell = np.clip(g * R, 0, 1)
    rho = 1 - ell
    gain = ell * np.sqrt(rho)
    best = np.full(len(g), np.inf)
    tc = np.bincount(t.ravel(), minlength=len(g))
    if len(t):
        rr = (1 / g[t]).sum(1)
        for k in range(3):
            np.minimum.at(best, t[:, k], rr)
    # best_e = 1/g_e + r_tri: the minimum over triangles of the summed resistances of all three
    # edges, so 1 / (g_e * best_e) = 1 / (1 + g_e r_tri) is the triangle-closure ratio rho_tri.
    # Rayleigh monotonicity gives rho_tri <= rho_e, hence 0 <= kappa_e <= 1.
    tri = np.divide(1, g * best, out=np.zeros_like(g), where=np.isfinite(best))
    kap = np.divide(tri, rho, out=np.zeros_like(g), where=rho > 1e-10)
    kap = np.clip(kap, 0, 1)
    gw = np.dot(gain**2, kap) / max(np.dot(gain, gain), 1e-30)
    return gw, ell, gain, kap, R, tc, P


def gw(n, i, j, t, g):
    return vals(n, i, j, t, g)[0]


def constraints(n, i, j, g, b):
    return np.r_[
        np.bincount(i, weights=g, minlength=n) + np.bincount(j, weights=g, minlength=n),
        np.bincount(b, weights=g, minlength=10),
    ]


def moves4(n, i, j, b):
    ix = np.full((n, n), -1)
    ix[i, j] = ix[j, i] = np.arange(len(i))
    moves = []
    for u in range(n):
        for v in range(u + 1, n):
            common = np.flatnonzero((ix[u] >= 0) & (ix[v] >= 0))
            if len(common) < 2:
                continue
            w, z = np.triu_indices(len(common), 1)
            w = common[w]
            z = common[z]
            ee = np.stack([ix[u, w], ix[v, w], ix[v, z], ix[u, z]], 1)
            mask = ((b[ee[:, 0]] == b[ee[:, 1]]) & (b[ee[:, 2]] == b[ee[:, 3]])) | (
                (b[ee[:, 0]] == b[ee[:, 3]]) & (b[ee[:, 2]] == b[ee[:, 1]])
            )
            if mask.any():
                moves.append(ee[mask])
    return np.concatenate(moves) if moves else np.zeros((0, 4), int)


def shuffle_null(rng, n, i, j, g, length_bins, group_bins, geom):
    a = matrix(n, i, j, g)
    e = np.stack([i, j], 1).copy()
    initial = set(map(tuple, e))
    m = len(e)
    accepted = 0
    # Fixed proposal budget, report acceptance; symmetric pair choices. No claim of stationary random draws.
    for k, l, flip in zip(
        rng.integers(m, size=8 * m), rng.integers(m, size=8 * m), rng.integers(2, size=8 * m)
    ):
        if k == l:
            continue
        u, v = e[k]
        w, z = e[l]
        if flip:
            w, z = z, w
        if len({u, v, w, z}) < 4 or a[u, z] > 0 or a[w, v] > 0:
            continue
        if geom and (
            group_bins[u, z] < 0
            or group_bins[w, v] < 0
            or sorted([group_bins[u, z], group_bins[w, v]])
            != sorted([group_bins[u, v], group_bins[w, z]])
        ):
            continue
        x, y = a[u, v], a[w, z]
        a[u, v] = a[v, u] = a[w, z] = a[z, w] = 0
        a[u, z] = a[z, u] = x
        a[w, v] = a[v, w] = y
        e[k] = sorted((u, z))
        e[l] = sorted((w, v))
        accepted += 1
        if accepted >= 2 * m:
            break
    if connected_components(a > 0, directed=False)[0] != 1:
        return None
    ii, jj, tt = graph(a)
    gg = a[ii, jj]
    if geom:
        bb = group_bins[ii, jj]
        for q in np.unique(bb):
            ix = np.flatnonzero(bb == q)
            gg[ix] = rng.permutation(gg[ix])
    return gw(n, ii, jj, tt, gg), 1 - len(initial & set(zip(ii, jj))) / m, accepted / (8 * m)


def efficiency(a):
    n = len(a)
    cc, lab = connected_components(a > 0, directed=False)
    total = 0
    K = 0
    for q in range(cc):
        ix = np.flatnonzero(lab == q)
        s = len(ix)
        if s < 2:
            continue
        P = invlap(a[np.ix_(ix, ix)])
        R = P.diagonal()[:, None] + P.diagonal()[None, :] - 2 * P
        R = R[np.triu_indices(s, 1)]
        total += (1 / np.maximum(R, 1e-30)).sum()
        K += R.sum()
    return 2 * total / (n * (n - 1)), K if cc == 1 else float("inf"), cc


def task(job):
    n, idx, a, length, standard, density, gb = job
    rng = np.random.default_rng(87321 + 1000 * n + idx)
    i, j, t = graph(a)
    g = a[i, j].astype(float)
    g /= np.median(g)
    m = len(g)
    L = length[i, j]
    x, ell, ga, ka, R, tc, P = vals(n, i, j, t, g)
    b = bins(L, 10)
    strength = constraints(n, i, j, g, b)
    group = matrix(n, i, j, g)
    eff0, K0, _ = efficiency(group)
    # Explicit norm and rank for source-conditioned edge write Jacobian under fixed dipole forcing:
    # q for dipole between endpoints of maximum-gain edge, nonzero support; evaluate top 5% only.
    e0 = int(np.argmax(ga))
    p = P[:, i[e0]] - P[:, j[e0]]
    q = g * (p[i] - p[j])
    kt = max(1, int(np.ceil(0.05 * m)))
    sel = np.argsort(ga * ka)[-kt:]
    # whitened projected columns: Gram = diag(q) [diag(1/g)-B^T L^+B] diag(q)
    T = (
        P[np.ix_(i[sel], i[sel])]
        - P[np.ix_(i[sel], j[sel])]
        - P[np.ix_(j[sel], i[sel])]
        + P[np.ix_(j[sel], j[sel])]
    )
    gram = (np.diag(1 / g[sel]) - T) * np.outer(q[sel], q[sel])
    ev = np.clip(np.linalg.eigvalsh(gram), 0, None)
    rank = int((ev > max(ev.max() * 1e-10, 1e-18)).sum())
    total = ev.sum()
    er = float(total**2 / (ev @ ev)) if ev @ ev > 0 else 0
    base = dict(
        n=n,
        subject=idx + 1,
        m=m,
        beta=m - n + 1,
        gwts=x,
        leverage_median=np.median(ell),
        rho_gain_closure=spearmanr(ga, ka).statistic,
        rho_weight_leverage=spearmanr(g, ell).statistic,
        rho_length_leverage=spearmanr(L, ell).statistic,
        foster_error=abs(ell.sum() - n + 1),
        mean_triangle_count=tc.mean(),
        triangle_coverage=(tc > 0).mean(),
        rank_source=rank,
        effective_rank=er,
        actuated=kt,
        source_energy_trace=total,
        source_capacity_bits=0.5 * np.log2(1 + ev).sum(),
        source_zero_rank=0,
    )
    # Uniform scaling leaves GWTS invariant; nonlinear reweightings test robustness, not independent cohorts.
    for nm, gg in [
        ("scaled", 10 * g),
        ("sqrt", np.sqrt(g)),
        ("log", np.log1p(g)),
        ("standard", standard[i, j]),
        ("density", density[i, j]),
    ]:
        if (gg > 0).all():
            base[nm + "_gwts"] = gw(n, i, j, t, gg / np.median(gg))
        else:
            base[nm + "_gwts"] = np.nan
    nr = []
    ab = []

    def record(name, k, value, **extra):
        nr.append(dict(n=n, subject=idx + 1, family=name, rep=k, real=x, null=value, **extra))

    for k in range(20):
        gg = g.copy()
        for u in range(10):
            ix = np.flatnonzero(b == u)
            gg[ix] = rng.permutation(g[ix])
        record("N1", k + 1, gw(n, i, j, t, gg))
    mv = moves4(n, i, j, b)
    cov = len(np.unique(mv)) / m
    if len(mv):
        for chain in range(2):
            gg = g.copy()
            for k in range(10):
                for ee in mv[rng.integers(len(mv), size=max(1200, m // 2))]:
                    lo = -min(gg[ee[0]], gg[ee[2]]) * 0.999999
                    hi = min(gg[ee[1]], gg[ee[3]]) * 0.999999
                    dd = rng.uniform(lo, hi)
                    gg[ee] += dd * np.array([1, -1, 1, -1])
                err = np.max(np.abs(constraints(n, i, j, gg, b) - strength)) / max(strength)
                record(
                    "N2",
                    chain * 10 + k + 1,
                    gw(n, i, j, t, gg),
                    chain=chain + 1,
                    step=k + 1,
                    L1=np.abs(gg - g).sum() / g.sum(),
                    constraint_error=err,
                    coverage=cov,
                    move_count=len(mv),
                )
    for fam in ["N3", "N4"]:
        for k in range(5):
            v = shuffle_null(rng, n, i, j, g, b, gb, fam == "N4")
            if v is not None:
                record(fam, k + 1, v[0], rewired=v[1], acceptance_per_budget=v[2])
    # Alternative targeted baselines plus matched random, component-aware efficiency and K.
    for nm, score in [
        ("GWTS_product", ga * ka),
        ("gain", ga),
        ("closure", ka),
        ("weight", g),
        ("leverage", ell),
        ("resistance", R),
        ("triangle_count", tc),
    ]:
        jj0 = np.argsort(score, kind="stable")[-kt:]
        gg = g.copy()
        gg[jj0] = 0
        ef, K, cc = efficiency(matrix(n, i, j, gg))
        ab.append(
            dict(
                n=n,
                subject=idx + 1,
                method=nm,
                rep=1,
                eff_loss=1 - ef / eff0,
                K_change=(K / K0 - 1) if cc == 1 else np.nan,
                components=cc,
            )
        )
    # Match joint weight/length quartiles, sample without replacement. target allowed in null.
    stratum = 4 * bins(g, 4) + bins(L, 4)
    for k in range(10):
        chosen = []
        for z in np.unique(stratum[sel]):
            candidates = np.flatnonzero(stratum == z)
            chosen.extend(rng.choice(candidates, size=np.sum(stratum[sel] == z), replace=False))
        gg = g.copy()
        gg[chosen] = 0
        ef, K, cc = efficiency(matrix(n, i, j, gg))
        ab.append(
            dict(
                n=n,
                subject=idx + 1,
                method="matched",
                rep=k + 1,
                eff_loss=1 - ef / eff0,
                K_change=(K / K0 - 1) if cc == 1 else np.nan,
                components=cc,
            )
        )
    return base, nr, ab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    bases = []
    null = []
    abl = []
    for path in sorted(a.data.glob("*.mat")):
        d = loadmat(path)
        n = len(d["SIFT2"][0, 0])
        ls = np.stack(d["standard_length"].ravel())
        ls[ls <= 0] = np.nan
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gl = np.nanmedian(ls, axis=0)
        gb = np.full((n, n), -1, int)
        ii, jj = np.where(np.triu(np.isfinite(gl), 1))
        gb[ii, jj] = gb[jj, ii] = bins(gl[ii, jj], 5)
        jobs = [
            (
                n,
                k,
                d["SIFT2"][0, k],
                d["standard_length"][0, k],
                d["standard"][0, k],
                d["SIFT2_den"][0, k],
                gb,
            )
            for k in range(100)
        ]
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for k, (b, r, ab) in enumerate(ex.map(task, jobs)):
                bases.append(b)
                null.extend(r)
                abl.extend(ab)
                if (k + 1) % 10 == 0:
                    print(n, k + 1, flush=True)
        pd.DataFrame(bases).to_csv(a.out / "structural_subjects.csv", index=False)
        pd.DataFrame(null).to_csv(a.out / "structural_nulls.csv", index=False)
        pd.DataFrame(abl).to_csv(a.out / "structural_ablation.csv", index=False)


if __name__ == "__main__":
    main()
