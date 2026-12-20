"""Finite candidate source design, partial-readout inverse benchmark on HCP graphs.
All sources, actuations and observations are synthetic. No fluid or neural experiments.
"""

import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import itertools, argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.io import loadmat
from scipy.linalg import cho_factor, cho_solve
from concurrent.futures import ProcessPoolExecutor
from graph_helpers import graph, signed_rank_p
from structural import vals, matrix
from scipy.stats import wilcoxon


def direct(n, i, j, g, B):
    A = matrix(n, i, j, g)
    L = np.diag(A.sum(1)) - A
    P = np.zeros((n, B.shape[1]))
    P[:-1] = cho_solve(cho_factor(L[:-1, :-1]), B[:-1])
    return g[:, None] * (P[i] - P[j])


def objective(X):
    return 0.5 * np.linalg.slogdet(np.eye(X.shape[1]) + X.T @ X)[1] / np.log(2)


def greedy(H, k):
    C = np.eye(H.shape[-1])
    chosen = []
    for _ in range(k):
        score = np.array(
            [
                (
                    -np.inf
                    if p in chosen
                    else np.linalg.slogdet(np.eye(len(H[p])) + H[p] @ C @ H[p].T)[1]
                )
                for p in range(len(H))
            ]
        )
        p = int(np.argmax(score))
        chosen.append(p)
        X = H[p]
        CX = C @ X.T
        C -= CX @ np.linalg.solve(np.eye(len(X)) + X @ CX, CX.T)
        C = (C + C.T) / 2
    return np.array(chosen)


def task(job):
    n, subject, A = job
    rng = np.random.default_rng(904351 + n * 1000 + subject)
    i, j, t = graph(A)
    g = A[i, j].astype(float)
    g /= np.median(g)
    _, ell, ga, ka, R, tc, P = vals(n, i, j, t, g)
    S = np.argsort(ga * ka, kind="stable")[-12:]
    remain = np.setdiff1d(np.arange(len(g)), S)
    # 12 high-gain disjoint sensors + 12 randomly selected disjoint sensors
    M = remain[np.argsort(ga[remain], kind="stable")[-12:]]
    M = np.r_[M, rng.choice(np.setdiff1d(remain, M), 12, replace=False)]
    # 12 actuator-endpoint pairs plus 16 random pairs, all distinct.
    pairs = [tuple(sorted((int(i[k]), int(j[k])))) for k in S]
    while len(pairs) < 28:
        uv = tuple(sorted(rng.choice(n, 2, replace=False)))
        if uv not in pairs:
            pairs.append(uv)
    pairs = np.array(pairs)
    B = np.zeros((n, len(pairs)))
    B[pairs[:, 0], np.arange(len(pairs))] = 1
    B[pairs[:, 1], np.arange(len(pairs))] = -1
    # Independent direct baseline and analytical derivative from projected edge columns.
    T = (
        P[np.ix_(i[M], i[S])]
        - P[np.ix_(i[M], j[S])]
        - P[np.ix_(j[M], i[S])]
        + P[np.ix_(j[M], j[S])]
    )
    K = -np.sqrt(g[M, None]) * T  # M and S disjoint: whitened derivative / input edge flow
    rows = []
    checks = []
    for budget in ["unit_flux", "unit_energy"]:
        B0 = B.copy()
        if budget == "unit_energy":
            B0 /= np.sqrt(np.sum(B0 * (P @ B0), axis=0))
        Q = direct(n, i, j, g, B0)
        q0 = Q[M] / np.sqrt(g[M, None])
        H = K[None, :, :] * Q[S].T[:, None, :]
        # independent central finite difference for one preselected direction, all candidates
        v = rng.normal(size=len(S))
        v /= np.linalg.norm(v)
        h = 1e-5
        gp = g.copy()
        gm = g.copy()
        gp[S] *= np.exp(h * v)
        gm[S] *= np.exp(-h * v)
        fd = ((direct(n, i, j, gp, B0) - direct(n, i, j, gm, B0)) / (2 * h))[M].T / np.sqrt(g[M])
        pred = H @ v
        fd_err = np.linalg.norm(fd - pred) / max(np.linalg.norm(pred), 1e-30)
        # Within-graph illustrative noise level; 0.1 times median RMS signal for reference 5% log change.
        sigma = max(0.1 * 0.05 * np.median(np.linalg.norm(H, axis=(1, 2))) / np.sqrt(len(M)), 1e-12)
        tau = 0.05
        X = tau * H / sigma
        gr = greedy(X, 5)
        sing = np.argsort([objective(p) for p in X])[-5:][::-1]
        trace = np.argsort(np.sum(X**2, axis=(1, 2)))[-5:][::-1]
        # Spatially unspecific distinct endpoints baseline; same candidate set.
        distinct = []
        used = set()
        for _ in range(5):
            cand = [p for p in range(len(pairs)) if p not in distinct]
            p = max(cand, key=lambda p: (len(set(pairs[p]) - used), -p))
            distinct.append(p)
            used.update(pairs[p])
        methods = [
            ("greedy", 0, gr),
            ("singleton", 0, sing),
            ("trace", 0, trace),
            ("distinct_endpoints", 0, np.array(distinct)),
        ]
        methods += [
            ("random", r, np.sort(rng.choice(len(pairs), 5, replace=False))) for r in range(8)
        ]
        # Exhaustive reduced candidate design: 10 choose 3, independent numerical check of greedy bound.
        small = X[:10]
        smallgr = greedy(small, 3)
        fgreedy = objective(small[smallgr].reshape(-1, len(S)))
        fopt = max(
            objective(small[list(s)].reshape(-1, len(S)))
            for s in itertools.combinations(range(10), 3)
        )
        ratio = fgreedy / fopt if fopt > 0 else 1
        checks.append(
            dict(
                n=n,
                subject=subject,
                budget=budget,
                jacobian_rel_error=fd_err,
                greedy_reduced_ratio=ratio,
                greedy_reduced_bits=fgreedy,
                optimal_reduced_bits=fopt,
                sigma=sigma,
            )
        )
        estimators = []
        for meth, rep, sel in methods:
            for k in [1, 3, 5]:
                idx = sel[:k]
                Z = H[idx].reshape(-1, len(S))
                Xk = Z * tau / sigma
                cov = np.linalg.inv(np.eye(len(S)) + Xk.T @ Xk)
                est = tau / sigma * (cov @ Xk.T)
                estimators.append((meth, rep, k, idx, objective(Xk), np.trace(cov) / len(S), est))
        # Perturbations are generated only after choices are fixed. Both small dense and large sparse out-of-model tests.
        for scenario in ["dense_local", "sparse_large"]:
            for trial in range(12):
                if scenario == "dense_local":
                    u = rng.normal(0, 0.05, len(S))
                else:
                    u = np.zeros(len(S))
                    a = rng.choice(len(S), 3, replace=False)
                    u[a] = rng.choice([-1, 1], 3) * rng.uniform(0.15, 0.25, 3)
                g1 = g.copy()
                g1[S] *= np.exp(u)
                delta = (direct(n, i, j, g1, B0)[M] / np.sqrt(g[M, None]) - q0).T
                obs = delta + rng.normal(0, sigma, delta.shape)
                for meth, rep, k, idx, bits, postvar, est in estimators:
                    uh = est @ obs[idx].ravel()
                    rel = np.linalg.norm(uh - u) / max(np.linalg.norm(u), 1e-30)
                    rows.append(
                        dict(
                            n=n,
                            subject=subject,
                            budget=budget,
                            scenario=scenario,
                            trial=trial + 1,
                            method=meth,
                            rep=rep,
                            probes=k,
                            info_bits=bits,
                            posterior_variance_ratio=postvar,
                            relative_error=rel,
                            rmse=np.sqrt(np.mean((uh - u) ** 2)),
                        )
                    )
    return rows, checks


def summarize(rows, checks, out):
    x = pd.DataFrame(rows)
    c = pd.DataFrame(checks)
    x.to_csv(out / "active_design_trials.csv", index=False)
    c.to_csv(out / "active_design_checks.csv", index=False)
    keys = ["n", "subject", "budget", "scenario", "method", "probes"]
    s = (
        x.groupby(keys)[["relative_error", "rmse", "info_bits", "posterior_variance_ratio"]]
        .mean()
        .reset_index()
    )
    s.to_csv(out / "active_design_subject.csv", index=False)
    summary = (
        s.groupby(["n", "budget", "scenario", "method", "probes"])[
            ["relative_error", "rmse", "info_bits", "posterior_variance_ratio"]
        ]
        .median()
        .reset_index()
    )
    summary.to_csv(out / "active_design_summary.csv", index=False)
    # Participant-level contrasts, bootstrap paired participants and Holm across 3 atlases × 2 budgets × 2 cases × 4 baselines.
    rng = np.random.default_rng(48367)
    contr = []
    for key, ss in s[s.probes == 5].groupby(["n", "budget", "scenario"]):
        pivot = ss.pivot(index="subject", columns="method", values="relative_error")
        for meth in ["random", "singleton", "trace", "distinct_endpoints"]:
            d = (pivot[meth] - pivot["greedy"]).to_numpy()
            bt = np.median(d[rng.integers(len(d), size=(2000, len(d)))], axis=1)
            pv = signed_rank_p(d)
            contr.append(
                dict(
                    n=key[0],
                    budget=key[1],
                    scenario=key[2],
                    baseline=meth,
                    median_error_advantage=np.median(d),
                    ci_low=np.quantile(bt, 0.025),
                    ci_high=np.quantile(bt, 0.975),
                    n_better=int((d > 0).sum()),
                    p=pv,
                )
            )
    ct = pd.DataFrame(contr)
    order = np.argsort(ct.p.to_numpy())
    adj = np.maximum.accumulate(ct.p.to_numpy()[order] * (len(ct) - np.arange(len(ct))))
    ct["p_holm"] = 1.0
    ct.loc[ct.index[order], "p_holm"] = np.minimum(1, adj)
    ct.to_csv(out / "active_design_contrasts.csv", index=False)
    print(
        "max FD error",
        c.jacobian_rel_error.max(),
        "minimum greedy/exact ratio",
        c.greedy_reduced_ratio.min(),
        flush=True,
    )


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
    summarize(rows, checks, a.out)


if __name__ == "__main__":
    main()
