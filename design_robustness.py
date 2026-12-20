"""Model-mismatch and correlated-noise tests using fixed reference design on real graph topology."""

import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.io import loadmat
from graph_helpers import graph
from structural import vals
from active_design import direct, greedy, objective


def task(job):
    n, subject, A = job[:3]
    off = job[3] if len(job) > 3 else 0  # seed offset for Monte Carlo replicates; 0 = archived run
    rng = np.random.default_rng(515102 + n * 1000 + subject + 7919 * off)
    i, j, t = graph(A)
    g = A[i, j].astype(float)
    g /= np.median(g)
    _, ell, ga, ka, R, tc, P = vals(n, i, j, t, g)
    S = np.argsort(ga * ka)[-12:]
    remain = np.setdiff1d(np.arange(len(g)), S)
    M = remain[np.argsort(ga[remain])[-12:]]
    M = np.r_[M, rng.choice(np.setdiff1d(remain, M), 12, replace=False)]
    pairs = [tuple(sorted((int(i[k]), int(j[k])))) for k in S]
    while len(pairs) < 28:
        uv = tuple(sorted(rng.choice(n, 2, replace=False)))
        if uv not in pairs:
            pairs.append(uv)
    pairs = np.array(pairs)
    B = np.zeros((n, len(pairs)))
    B[pairs[:, 0], np.arange(len(pairs))] = 1
    B[pairs[:, 1], np.arange(len(pairs))] = -1
    # Same baseline reference energy; unknown modified graph has potentially different actual energy.
    B /= np.sqrt(np.sum(B * (P @ B), axis=0))
    Q = direct(n, i, j, g, B)
    T = (
        P[np.ix_(i[M], i[S])]
        - P[np.ix_(i[M], j[S])]
        - P[np.ix_(j[M], i[S])]
        + P[np.ix_(j[M], j[S])]
    )
    H = (-np.sqrt(g[M, None]) * T)[None, :, :] * Q[S].T[:, None, :]
    sigma = max(0.1 * 0.05 * np.median(np.linalg.norm(H, axis=(1, 2))) / np.sqrt(len(M)), 1e-12)
    tau = 0.05
    X = tau * H / sigma
    design = [
        ("greedy", 0, greedy(X, 5)),
        ("singleton", 0, np.argsort([objective(p) for p in X])[-5:]),
        ("trace", 0, np.argsort(np.sum(X**2, axis=(1, 2)))[-5:]),
    ]
    design.extend(
        ("random", r, np.sort(rng.choice(len(pairs), 5, replace=False))) for r in range(5)
    )
    est = []
    for name, rep, idx in design:
        Z = X[idx].reshape(-1, len(S))
        Ridge = tau / sigma * np.linalg.solve(np.eye(len(S)) + Z.T @ Z, Z.T)
        est.append((name, rep, idx, Ridge))
    rows = []
    for bg, rho in [(0, 0), (0.1, 0), (0.3, 0), (0, 0.5), (0.1, 0.5), (0.3, 0.5)]:
        for trial in range(12):
            # Baseline is independently measured in the true, shifted graph before each unknown write.
            # Model design and inversion are NEVER recalibrated using that graph.
            baseg = g * np.exp(rng.normal(0, bg, len(g)))
            u = rng.normal(0, 0.05, len(S))
            g1 = baseg.copy()
            g1[S] *= np.exp(u)
            qb = direct(n, i, j, baseg, B)[M] / np.sqrt(g[M, None])
            qa = direct(n, i, j, g1, B)[M] / np.sqrt(g[M, None])

            # Difference of two independent noisy observations, each with variance sigma^2/2;
            # within each probe, common noise gives equicorrelation rho.
            def noise():
                return (
                    sigma
                    / np.sqrt(2)
                    * (
                        np.sqrt(1 - rho) * rng.normal(size=(len(pairs), len(M)))
                        + np.sqrt(rho) * rng.normal(size=(len(pairs), 1))
                    )
                )

            obs = (qa - qb).T + noise() - noise()
            for name, rep, idx, Ridge in est:
                uh = Ridge @ obs[idx].ravel()
                rows.append(
                    dict(
                        n=n,
                        subject=subject,
                        bg_log_sd=bg,
                        noise_rho=rho,
                        trial=trial + 1,
                        method=name,
                        rep=rep,
                        relative_error=np.linalg.norm(uh - u) / max(np.linalg.norm(u), 1e-30),
                    )
                )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(a.data.glob("*.mat")):
        d = loadmat(f)
        n = len(d["SIFT2"][0, 0])
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for k, r in enumerate(ex.map(task, [(n, s + 1, d["SIFT2"][0, s]) for s in range(100)])):
                rows.extend(r)
                if (k + 1) % 20 == 0:
                    print(n, k + 1, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "design_robustness_trials.csv", index=False)
    sub = (
        df.groupby(["n", "subject", "bg_log_sd", "noise_rho", "method"])
        .relative_error.mean()
        .reset_index()
    )
    sub.to_csv(a.out / "design_robustness_subject.csv", index=False)
    s = sub.groupby(["n", "bg_log_sd", "noise_rho", "method"]).relative_error.median().reset_index()
    s.to_csv(a.out / "design_robustness_summary.csv", index=False)
    p = sub.pivot(
        index=["n", "subject", "bg_log_sd", "noise_rho"], columns="method", values="relative_error"
    ).reset_index()
    p["advantage_random"] = p.random - p.greedy
    p.groupby(["n", "bg_log_sd", "noise_rho"]).advantage_random.agg(
        ["median", lambda x: (x > 0).sum()]
    ).rename(columns={"<lambda_0>": "n_better"}).to_csv(a.out / "design_robustness_contrasts.csv")


if __name__ == "__main__":
    main()
