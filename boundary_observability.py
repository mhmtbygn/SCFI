"""Terminal-only identifiability and dynamic compliance; real graph topologies, modeled dynamics.
No biological fluid measurement. Equal real response coefficients, not equal energy or elapsed time.
"""

import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.io import loadmat
from scipy.linalg import helmert, solve
from graph_helpers import graph, signed_rank_p
from structural import vals, matrix
from scipy.stats import wilcoxon


def svec(X):
    q = len(X)
    r, c = np.triu_indices(q)
    v = X[r, c].copy()
    v[r != c] *= np.sqrt(2)
    return v


def lap(n, i, j, g):
    A = matrix(n, i, j, g)
    return np.diag(A.sum(1)) - A


def dtn(L, T, I, C, U, w):
    N = L[np.ix_(I, I)]
    N = N if w == 0 else N.astype(complex) + 1j * w * np.diag(C)
    P = solve(N, -L[np.ix_(I, T)] @ U, assume_a="pos" if w == 0 else "sym", check_finite=False)
    resp = U.T @ (L[np.ix_(T, T)] @ U + L[np.ix_(T, I)] @ P)
    H = np.zeros((len(L), U.shape[1]), dtype=resp.dtype)
    H[T] = U
    H[I] = P
    return svec(resp), H


def pack(d, pol):
    if pol == "static":
        return np.tile(d[0].real, 5)
    return np.concatenate([d[0].real, d[1].real, d[1].imag, d[2].real, d[2].imag])


def pack_j(d, pol):
    if pol == "static":
        return np.tile(d[0].real, (5, 1))
    return np.concatenate([d[0].real, d[1].real, d[1].imag, d[2].real, d[2].imag], axis=0)


def task(job):
    n, idx, A = job
    rng = np.random.default_rng(624001 + n * 1000 + idx)
    i, j, t = graph(A)
    g = A[i, j].astype(float)
    g /= np.median(g)
    _, el, ga, ka, R, tc, P = vals(n, i, j, t, g)
    L = lap(n, i, j, g)
    allrows = []
    checks = []
    for b in (4, 8, 16):
        T = np.sort(rng.choice(n, b, replace=False))
        I = np.setdiff1d(np.arange(n), T)
        U = helmert(b, full=False).T
        valid = np.flatnonzero(np.isin(i, I) & np.isin(j, I))
        S = valid[np.argsort((ga * ka)[valid])[-12:]]
        C = np.diag(L)[
            I
        ].copy()  # arbitrary normalized interior compliance; held fixed under conductance writes
        freqs = [0, 0.2, 2.0]
        base = []
        J = []
        for w in freqs:
            z, H = dtn(L, T, I, C, U, w)
            base.append(z)
            d = H[i[S]] - H[j[S]]
            J.append(np.stack([svec(g[e] * np.outer(v, v)) for e, v in zip(S, d)], axis=1))
        Js = {p: pack_j(J, p) for p in ["static", "dynamic"]}
        sigma = max(0.1 * 0.05 * np.sqrt(np.mean(Js["dynamic"] ** 2)), 1e-14)
        tau = 0.05
        estimators = {}
        for pol, H in Js.items():
            X = tau * H / sigma
            ev = np.linalg.svd(H, compute_uv=False) ** 2
            rank = int((ev > max(ev[0] * 1e-16, 1e-30)).sum())
            er = ev.sum() ** 2 / (ev @ ev) if ev @ ev > 0 else 0
            est = tau / sigma * np.linalg.solve(np.eye(len(S)) + X.T @ X, X.T)
            estimators[pol] = est
            checks.append(
                dict(
                    n=n,
                    subject=idx,
                    terminals=b,
                    policy=pol,
                    rank=rank,
                    eff_rank=er,
                    information_bits=0.5
                    * np.linalg.slogdet(np.eye(len(S)) + X.T @ X)[1]
                    / np.log(2),
                    static_rank_upper=min(len(S), b * (b - 1) // 2),
                    noise_sigma=sigma,
                )
            )
        # independently recompute exact centered derivative under fixed compliance for one direction
        v = rng.normal(size=len(S))
        v /= np.linalg.norm(v)
        h = 1e-5

        def states(u, cc):
            gg = g.copy()
            gg[S] *= np.exp(u)
            LL = lap(n, i, j, gg)
            return [dtn(LL, T, I, cc, U, w)[0] for w in freqs]

        zp = states(h * v, C)
        zm = states(-h * v, C)
        for row in checks[-2:]:
            pol = row["policy"]
            fd = (pack(zp, pol) - pack(zm, pol)) / (2 * h)
            pr = Js[pol] @ v
            row["fd_relative_error"] = np.linalg.norm(fd - pr) / max(np.linalg.norm(pr), 1e-30)
        # prior scenario ensemble: independently sampled, no true test compliance access.
        erng = np.random.default_rng(920001 + n * 1000 + idx * 20 + b)
        ensemble = []
        for _ in range(12):
            cc = C * np.exp(erng.normal(0, 0.3, len(C)))
            JJ = [J[0]]
            for w in freqs[1:]:
                _, Hc = dtn(L, T, I, cc, U, w)
                dv = Hc[i[S]] - Hc[j[S]]
                JJ.append(np.stack([svec(g[e] * np.outer(vv, vv)) for e, vv in zip(S, dv)], axis=1))
            ensemble.append(pack_j(JJ, "dynamic") * tau / sigma)
        ensemble = np.stack([Js["dynamic"] * tau / sigma] * 12 + ensemble)
        covariance = np.einsum("sik,sjk->ij", ensemble, ensemble) / len(ensemble) + np.eye(
            ensemble.shape[1]
        )
        estimators["dynamic_ensemble"] = (
            tau / sigma * np.linalg.solve(covariance, ensemble.mean(0)).T
        )
        for mismatch in (0, 0.3):
            for trial in range(10):
                u = rng.normal(0, 0.05, len(S))
                cc = C * np.exp(rng.normal(0, mismatch, len(C)))
                q0 = base if mismatch == 0 else states(np.zeros(len(S)), cc)
                q1 = states(u, cc)
                signal = [a - b0 for a, b0 in zip(q1, q0)]
                noise = rng.normal(0, sigma, len(pack(signal, "static")))
                for pol in ["static", "dynamic", "dynamic_ensemble"]:
                    y = pack(signal, pol) + noise
                    pred = estimators[pol] @ y
                    allrows.append(
                        dict(
                            n=n,
                            subject=idx,
                            terminals=b,
                            mismatch=mismatch,
                            trial=trial + 1,
                            policy=pol,
                            relative_error=np.linalg.norm(pred - u) / max(np.linalg.norm(u), 1e-30),
                        )
                    )
    return allrows, checks


def exact_example(out):
    # Equal boundary response for a star and its delta transform, at any DC pressure.
    rows = []
    for name, g in [("asymmetric", np.array([1.0, 2.0, 4.0])), ("symmetric", np.ones(3))]:
        L = lap(4, np.array([0, 1, 2]), np.array([3, 3, 3]), g)
        i, j = np.triu_indices(3, 1)
        gd = g[i] * g[j] / g.sum()
        Ld = lap(3, i, j, gd)
        U = helmert(3, full=False).T
        for w in [0, 0.1, 1, 10]:
            z, H = dtn(L, np.arange(3), np.array([3]), np.array([g.sum()]), U, w)
            ref = svec(U.T @ Ld @ U)
            rows.append(
                dict(
                    case=name,
                    omega=w,
                    relative_boundary_difference=np.linalg.norm(z - ref) / np.linalg.norm(ref),
                    star_cycle_rank=0,
                    delta_cycle_rank=1,
                )
            )
    pd.DataFrame(rows).to_csv(out / "boundary_counterexample.csv", index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    checks = []
    for f in sorted(a.data.glob("*.mat")):
        d = loadmat(f)
        n = len(d["SIFT2"][0, 0])
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for k, (r, c) in enumerate(
                ex.map(task, [(n, s + 1, d["SIFT2"][0, s]) for s in range(100)])
            ):
                rows.extend(r)
                checks.extend(c)
                if (k + 1) % 20 == 0:
                    print(n, k + 1, flush=True)
    d = pd.DataFrame(rows)
    c = pd.DataFrame(checks)
    d.to_csv(a.out / "boundary_trials.csv", index=False)
    c.to_csv(a.out / "boundary_checks.csv", index=False)
    s = (
        d.groupby(["n", "subject", "terminals", "mismatch", "policy"])
        .relative_error.mean()
        .reset_index()
    )
    s.to_csv(a.out / "boundary_subject.csv", index=False)
    summary = (
        s.groupby(["n", "terminals", "mismatch", "policy"]).relative_error.median().reset_index()
    )
    summary.to_csv(a.out / "boundary_recovery_summary.csv", index=False)
    c.groupby(["n", "terminals", "policy"])[
        ["rank", "eff_rank", "information_bits", "fd_relative_error"]
    ].median().reset_index().to_csv(a.out / "boundary_rank_summary.csv", index=False)
    rng = np.random.default_rng(4409)
    rows = []
    for key, dd in s.groupby(["n", "terminals", "mismatch"]):
        pvt = dd.pivot(index="subject", columns="policy", values="relative_error")
        for base, target in [
            ("static", "dynamic"),
            ("static", "dynamic_ensemble"),
            ("dynamic", "dynamic_ensemble"),
        ]:
            delta = (pvt[base] - pvt[target]).to_numpy()
            bs = np.median(delta[rng.integers(len(delta), size=(4000, len(delta)))], axis=1)
            rows.append(
                dict(
                    n=key[0],
                    terminals=key[1],
                    mismatch=key[2],
                    baseline=base,
                    target=target,
                    median_advantage=np.median(delta),
                    ci_low=np.quantile(bs, 0.025),
                    ci_high=np.quantile(bs, 0.975),
                    n_better=int((delta > 0).sum()),
                    p=signed_rank_p(delta),
                )
            )
    k = pd.DataFrame(rows)
    ix = np.argsort(k.p.to_numpy())
    k["p_holm"] = 1.0
    k.loc[k.index[ix], "p_holm"] = np.minimum(
        1, np.maximum.accumulate(k.p.to_numpy()[ix] * (len(ix) - np.arange(len(ix))))
    )
    k.to_csv(a.out / "boundary_contrasts.csv", index=False)
    exact_example(a.out)


if __name__ == "__main__":
    main()
