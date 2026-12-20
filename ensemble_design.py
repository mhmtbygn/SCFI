"""Uncertainty-aware source design, with no access to held-out true conductance perturbations.
Expected conditional Gaussian information is submodular; mixture MI is not claimed.
"""

import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.io import loadmat
from graph_helpers import graph
from structural import vals, invlap, matrix
from active_design import direct, greedy


def ensemble_greedy(X, k):
    # scenarios x candidates x observed edges x actuated edges, standardized by prior and noise
    G = np.einsum("scmi,scmj->scij", X, X)
    base = np.broadcast_to(np.eye(G.shape[-1]), (G.shape[0], G.shape[-1], G.shape[-1])).copy()
    sel = []
    for step in range(k):
        val = np.linalg.slogdet(base[:, None] + G)[1].mean(axis=0)
        val[sel] = -np.inf
        p = int(np.argmax(val))
        sel.append(p)
        base += G[:, p]
    return np.array(sel)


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
    B /= np.sqrt(np.sum(B * (P @ B), axis=0))

    # Readout whitening fixed at reference g, even under scenario conductances.
    def jac(gg):
        p = invlap(matrix(n, i, j, gg))
        Q = gg[:, None] * ((p @ B)[i] - (p @ B)[j])
        T = (
            p[np.ix_(i[M], i[S])]
            - p[np.ix_(i[M], j[S])]
            - p[np.ix_(j[M], i[S])]
            + p[np.ix_(j[M], j[S])]
        )
        return (-gg[M, None] / np.sqrt(g[M, None]) * T)[None, :, :] * Q[S].T[:, None, :]

    H = jac(g)
    sigma = max(0.1 * 0.05 * np.median(np.linalg.norm(H, axis=(1, 2))) / np.sqrt(len(M)), 1e-12)
    tau = 0.05
    X = H * tau / sigma
    # Disjoint RNG streams for the uncertainty ensemble and the test perturbations.
    erng = np.random.default_rng(8924000 + n * 1000 + subject + 7919 * off)
    scenarios = np.stack(
        [jac(g * np.exp(erng.normal(0, sd, len(g)))) for sd in [0, 0.1, 0.3] for _ in range(8)]
    )
    Xe = scenarios * tau / sigma
    nom = greedy(X, 5)
    rob = ensemble_greedy(Xe, 5)
    random = [np.sort(erng.choice(len(pairs), 5, replace=False)) for _ in range(5)]

    # Gaussian linear minimum-MSE under a design ensemble; uncertainty-induced covariance retains cross-probe correlations.
    def nominal(idx):
        Z = X[idx].reshape(-1, len(S))
        return tau / sigma * np.linalg.solve(np.eye(len(S)) + Z.T @ Z, Z.T)

    def robust(idx):
        J = Xe[:, idx].reshape(len(Xe), -1, len(S))
        C = np.einsum("sik,sjk->ij", J, J) / len(J) + np.eye(J.shape[1])
        return tau / sigma * np.linalg.solve(C, J.mean(axis=0)).T

    estimates = [
        ("nominal", 0, nom, nominal(nom)),
        ("nominal_robust_decoder", 0, nom, robust(nom)),
        ("ensemble", 0, rob, robust(rob)),
    ]
    estimates += [("random_robust_decoder", r, idx, robust(idx)) for r, idx in enumerate(random)]
    # Test RNG independent of all design and ensemble RNGs; matched test across strategies.
    trng = np.random.default_rng(8929000 + n * 1000 + subject + 7919 * off)
    rows = []
    checks = []
    for bg, rho in [(0, 0), (0.1, 0), (0.3, 0), (0, 0.5), (0.1, 0.5), (0.3, 0.5)]:
        for trial in range(12):
            baseg = g * np.exp(trng.normal(0, bg, len(g)))
            u = trng.normal(0, 0.05, len(S))
            g1 = baseg.copy()
            g1[S] *= np.exp(u)
            qb = direct(n, i, j, baseg, B)[M] / np.sqrt(g[M, None])
            qa = direct(n, i, j, g1, B)[M] / np.sqrt(g[M, None])

            def noise():
                return (
                    sigma
                    / np.sqrt(2)
                    * (
                        np.sqrt(1 - rho) * trng.normal(size=(len(pairs), len(M)))
                        + np.sqrt(rho) * trng.normal(size=(len(pairs), 1))
                    )
                )

            obs = (qa - qb).T + noise() - noise()
            for name, rep, idx, D in estimates:
                uh = D @ obs[idx].ravel()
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
    df.to_csv(a.out / "ensemble_design_trials.csv", index=False)
    sub = (
        df.groupby(["n", "subject", "bg_log_sd", "noise_rho", "method"])
        .relative_error.mean()
        .reset_index()
    )
    sub.to_csv(a.out / "ensemble_design_subject.csv", index=False)
    sub.groupby(
        ["n", "bg_log_sd", "noise_rho", "method"]
    ).relative_error.median().reset_index().to_csv(
        a.out / "ensemble_design_summary.csv", index=False
    )
    p = sub.pivot(
        index=["n", "subject", "bg_log_sd", "noise_rho"], columns="method", values="relative_error"
    ).reset_index()
    p["advantage_nominal"] = p.nominal - p.ensemble
    p["advantage_random"] = p.random_robust_decoder - p.ensemble
    p["advantage_decoder"] = p.nominal - p.nominal_robust_decoder
    p.groupby(["n", "bg_log_sd", "noise_rho"]).agg(
        nominal_advantage=("advantage_nominal", "median"),
        nominal_n_better=("advantage_nominal", lambda x: (x > 0).sum()),
        random_advantage=("advantage_random", "median"),
        random_n_better=("advantage_random", lambda x: (x > 0).sum()),
        decoder_advantage=("advantage_decoder", "median"),
        decoder_n_better=("advantage_decoder", lambda x: (x > 0).sum()),
    ).reset_index().to_csv(a.out / "ensemble_design_contrasts.csv", index=False)


if __name__ == "__main__":
    main()
