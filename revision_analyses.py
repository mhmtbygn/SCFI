"""Additional structural analyses: actuator selection, practical identifiability, gain normalisation
and the span of the N2 move set.

All sources, actuations and observations are synthetic and run on the HCP graph topologies.

1. Actuator selection under partial readout. The 12 actuated edges of the source-design benchmark
   (active_design.py) are selected by five rules: motif (largest gain x closure), gain, leverage,
   weight and a matched random set with the joint weight-length quartile composition of the motif
   set (five draws). For each set, sensors, candidate sources, noise scale and test writes follow
   active_design.py; five probes are chosen by greedy conditional information under unit reference
   dissipation, and the linear-Gaussian decoder is applied to exact nonlinear writes.
2. Practical identifiability. For the greedy five-probe design of each actuator set, the number of
   write directions whose posterior variance is at most half of the prior variance is counted at
   noise levels of 0.1, 0.3, 1, 3 and 10 times the benchmark noise. For the motif edge sets of
   probe_geometry.py, the eigenvalues of the averaged Gram matrix under one, two and five probes are
   counted above 1/s of the largest eigenvalue, for leading-direction signal-to-noise ratios s of
   10, 1e2, 1e3, 1e4 and 1e6.
3. Gain normalisation. The triangle share sum w_e kappa_e / sum w_e is computed with five edge
   weightings w_e: l^2 (1 - l) (GWTS, dimensionless unit-dipole gain), l^2 (1 - l) / g (dissipation
   norm of the unit-dipole response without normalisation), l (1 - l) (unit-dissipation dipole),
   l (leverage) and g^2 (weight-weighted triangle share of edge_control.py), on the observed graph,
   on the same two short N2 chains as edge_control.py and on five distance-rule graphs.
4. N2 move span. The rank of the matrix of admissible four-cycle moves is compared with the
   dimension of the null space of the strength and length-decile constraints, and the number of
   edges touched by at least one move is recorded.
5. Long-chain clustering (option --long-chains). The four dispersed-start N2 chains of
   null_sensitivity.py are replayed with the same seeds and move order, and the mean Onnela weighted
   clustering coefficient of extended_checks.py is recorded with GWTS at every second-half record,
   so that the GWTS excess over the long-chain reference can be regressed on the clustering excess.
   The replayed GWTS reference reproduces long_null_summary.csv.

Outputs: actuator_selection_subject.csv, practical_identifiability.csv, gain_normalisation.csv,
n2_move_span.csv and, with --long-chains, long_null_clustering.csv.
"""
import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np, pandas as pd
from scipy.io import loadmat
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from graph_helpers import graph
from structural import bins, gw, matrix, moves4, vals
from active_design import direct, greedy, objective
from extended_checks import edr_sample, group_distance, onnela
from null_sensitivity import BURN, CHAINS, EVERY, STEPS, split_rhat_ess

NOISE_MULT = [0.1, 0.3, 1.0, 3.0, 10.0]
SNR_LEVELS = [1e1, 1e2, 1e3, 1e4, 1e6]


def weighted_shares(n, i, j, t, g):
    _, ell, ga, ka, R, tc, P = vals(n, i, j, t, g)
    rho = 1 - ell
    ws = {
        "gwts": ell**2 * rho,
        "raw_dissipation": ell**2 * rho / g,
        "unit_energy": ell * rho,
        "leverage": ell,
        "weight": g**2,
    }
    return {k: float(np.dot(w, ka) / max(w.sum(), 1e-300)) for k, w in ws.items()}


def move_span(n, i, j, g, b):
    m = len(g)
    mv = moves4(n, i, j, b)
    C = np.zeros((n + 10, m))
    C[i, np.arange(m)] = 1
    C[j, np.arange(m)] = 1
    C[n + b, np.arange(m)] = 1
    null_dim = m - np.linalg.matrix_rank(C)
    if not len(mv):
        return dict(edges=m, moves=0, touched=0, move_rank=0, constraint_null_dim=int(null_dim))
    rows = np.repeat(np.arange(len(mv)), 4)
    vals_ = np.tile([1.0, -1.0, 1.0, -1.0], len(mv))
    V = coo_matrix((vals_, (rows, mv.ravel())), shape=(len(mv), m)).tocsr()
    Gm = (V.T @ V).toarray()
    ev = np.linalg.eigvalsh(Gm)
    rank = int((ev > ev.max() * 1e-10).sum())
    return dict(
        edges=m,
        moves=int(len(mv)),
        touched=int(len(np.unique(mv))),
        move_rank=rank,
        constraint_null_dim=int(null_dim),
    )


def actuator_sets(rng, g, ell, ga, ka, st):
    k = 12
    motif = np.argsort(ga * ka, kind="stable")[-k:]
    sets = [
        ("motif", 0, motif),
        ("gain", 0, np.argsort(ga, kind="stable")[-k:]),
        ("leverage", 0, np.argsort(ell, kind="stable")[-k:]),
        ("weight", 0, np.argsort(g, kind="stable")[-k:]),
    ]
    for rep in range(5):
        cc = []
        for z in np.unique(st[motif]):
            cc.extend(rng.choice(np.flatnonzero(st == z), size=(st[motif] == z).sum(), replace=False))
        sets.append(("matched_random", rep + 1, np.array(cc)))
    return sets


def design_for_set(rng, n, i, j, g, ga, P, S):
    remain = np.setdiff1d(np.arange(len(g)), S)
    M = remain[np.argsort(ga[remain], kind="stable")[-12:]]
    M = np.r_[M, rng.choice(np.setdiff1d(remain, M), 12, replace=False)]
    pairs = []
    for e in S:
        uv = tuple(sorted((int(i[e]), int(j[e]))))
        if uv not in pairs:
            pairs.append(uv)
    while len(pairs) < 28:
        uv = tuple(sorted(rng.choice(n, 2, replace=False)))
        if uv not in pairs:
            pairs.append(uv)
    pairs = np.array(pairs)
    B = np.zeros((n, len(pairs)))
    B[pairs[:, 0], np.arange(len(pairs))] = 1
    B[pairs[:, 1], np.arange(len(pairs))] = -1
    B /= np.sqrt(np.sum(B * (P @ B), axis=0))  # unit reference dissipation
    T = P[np.ix_(i[M], i[S])] - P[np.ix_(i[M], j[S])] - P[np.ix_(j[M], i[S])] + P[np.ix_(j[M], j[S])]
    K = -np.sqrt(g[M, None]) * T
    Q = direct(n, i, j, g, B)
    H = K[None, :, :] * Q[S].T[:, None, :]
    return M, B, Q, H


def task(job):
    n, idx, a, D, length = job
    i, j, t = graph(a)
    g = a[i, j].astype(float)
    g /= np.median(g)
    m = len(g)
    _, ell, ga, ka, R, tc, P = vals(n, i, j, t, g)
    out = dict(act=[], prac=[], gain=[], span=[])

    # 1-2. Actuator selection and practical identifiability under partial readout.
    rng = np.random.default_rng(613501 + 1000 * n + idx)
    st = 4 * bins(g, 4) + bins(length[i, j], 4)
    tau = 0.05
    for name, rep, S in actuator_sets(rng, g, ell, ga, ka, st):
        M, B, Q, H = design_for_set(rng, n, i, j, g, ga, P, S)
        sigma = max(0.1 * tau * np.median(np.linalg.norm(H, axis=(1, 2))) / np.sqrt(len(M)), 1e-12)
        X = tau * H / sigma
        sel = {"greedy": greedy(X, 5)}
        for r in range(8):
            sel[f"random{r + 1}"] = np.sort(rng.choice(len(H), 5, replace=False))
        est = {}
        for key, ix in sel.items():
            Z = X[ix].reshape(-1, len(S))
            cov = np.linalg.inv(np.eye(len(S)) + Z.T @ Z)
            est[key] = (ix, tau / sigma * (cov @ Z.T), objective(Z))
            if key == "greedy":
                ev = np.linalg.eigvalsh(Z.T @ Z / tau**2)  # in units of 1 / sigma^2
                for mult in NOISE_MULT:
                    s2 = (mult * sigma) ** 2
                    out["prac"].append(
                        dict(n=n, subject=idx + 1, analysis="partial_readout", selection=name, rep=rep,
                             probes=5, level=mult, recoverable=int((tau**2 * ev / s2 * sigma**2 >= 1).sum()),
                             numerical_rank=int((ev > ev.max() * 1e-10).sum()), actuated=len(S)))
        q0 = Q[M] / np.sqrt(g[M, None])
        errs = {k_: [] for k_ in est}
        for scenario in ["dense_local", "sparse_large"]:
            for trial in range(12):
                if scenario == "dense_local":
                    u = rng.normal(0, tau, len(S))
                else:
                    u = np.zeros(len(S))
                    aa = rng.choice(len(S), 3, replace=False)
                    u[aa] = rng.choice([-1, 1], 3) * rng.uniform(0.15, 0.25, 3)
                g1 = g.copy()
                g1[S] *= np.exp(u)
                delta = (direct(n, i, j, g1, B)[M] / np.sqrt(g[M, None]) - q0).T
                obs = delta + rng.normal(0, sigma, delta.shape)
                for key, (ix, E, bits) in est.items():
                    uh = E @ obs[ix].ravel()
                    errs[key].append((scenario, np.linalg.norm(uh - u) / max(np.linalg.norm(u), 1e-30)))
        for key, lst in errs.items():
            for scenario in ["dense_local", "sparse_large"]:
                e = [x for s_, x in lst if s_ == scenario]
                out["act"].append(dict(n=n, subject=idx + 1, selection=name, rep=rep,
                                       design="greedy" if key == "greedy" else "random",
                                       draw=0 if key == "greedy" else int(key[6:]), scenario=scenario,
                                       relative_error=float(np.mean(e)), info_bits=est[key][2],
                                       mean_leverage=float(ell[S].mean()), mean_gain=float(ga[S].mean())))

    # 2b. Practical identifiability for the motif edge sets of probe_geometry.py (same sources).
    rng2 = np.random.default_rng(49024 + 1000 * n + idx)
    k5 = int(np.ceil(0.05 * m))
    ix = int(np.argmax(ga))
    source = np.zeros((n, 5))
    source[i[ix], 0] = 1 / np.sqrt(2)
    source[j[ix], 0] = -1 / np.sqrt(2)
    source[:, 1:] = rng2.normal(size=(n, 4))
    source -= source.mean(0)
    source /= np.linalg.norm(source, axis=0)
    p = P @ source
    Qp = g[:, None] * (p[i] - p[j])
    S = np.argsort(ga * ka)[-k5:]
    T = P[np.ix_(i[S], i[S])] - P[np.ix_(i[S], j[S])] - P[np.ix_(j[S], i[S])] + P[np.ix_(j[S], j[S])]
    Hs = np.diag(1 / g[S]) - T
    for probes in [1, 2, 5]:
        U = Qp[S, :probes]
        ev = np.clip(np.linalg.eigvalsh(Hs * (U @ U.T) / probes), 0, None)
        er = ev.sum() ** 2 / (ev @ ev) if ev @ ev > 0 else 0.0
        for s in SNR_LEVELS:
            out["prac"].append(dict(n=n, subject=idx + 1, analysis="full_readout_motif", selection="motif",
                                    rep=0, probes=probes, level=s,
                                    recoverable=int((ev >= ev.max() / s).sum()),
                                    numerical_rank=int((ev > max(ev.max() * 1e-10, 1e-18)).sum()),
                                    actuated=k5, eff_rank=float(er)))

    # 3. Gain normalisation on the null states of edge_control.py (same seeds and move order).
    real = weighted_shares(n, i, j, t, g)
    rng3 = np.random.default_rng(712903 + 1000 * n + idx)
    mv = moves4(n, i, j, bins(length[i, j], 10))
    null = []
    for chain in range(2):
        gg = g.copy()
        for _ in range(10):
            for ee in mv[rng3.integers(len(mv), size=max(1200, m // 2))]:
                lo = -min(gg[ee[0]], gg[ee[2]]) * 0.999999
                hi = min(gg[ee[1]], gg[ee[3]]) * 0.999999
                gg[ee] += rng3.uniform(lo, hi) * np.array([1, -1, 1, -1])
            null.append(weighted_shares(n, i, j, t, gg))
    fams = [("N2", null)]
    de = D[i, j]
    gsorted = g[np.argsort(de)]
    null = []
    for _ in range(5):
        s_ = edr_sample(rng3, D, m, np.nanmean(de))
        if s_ is None:
            continue
        ii, jj, dd, lam = s_
        A = np.zeros((n, n))
        wv = np.empty(len(dd))
        wv[np.argsort(dd)] = gsorted
        A[ii, jj] = A[jj, ii] = wv
        i2, j2, t2 = graph(A)
        g2 = A[i2, j2]
        null.append(weighted_shares(n, i2, j2, t2, g2 / np.median(g2)))
    fams.append(("EDR", null))
    for fam, lst in fams:
        if not lst:
            continue
        for key in real:
            out["gain"].append(dict(n=n, subject=idx + 1, null_family=fam, weighting=key,
                                    real=real[key], null=float(np.mean([x[key] for x in lst]))))

    # 4. N2 move span.
    sp = move_span(n, i, j, g, bins(length[i, j], 10))
    sp.update(n=n, subject=idx + 1)
    out["span"].append(sp)
    return out


def long_chain_task(job):
    """Replay the long N2 chains of null_sensitivity.py and record Onnela clustering with GWTS."""
    n, idx, a, length = job
    rng = np.random.default_rng(7523 + n * 1000 + idx)  # seed and call order of null_sensitivity.py
    i, j, t = graph(a)
    g = a[i, j].copy()
    g /= np.median(g)
    b = bins(length[i, j], 10)
    mv = moves4(n, i, j, b)
    real, c_real = gw(n, i, j, t, g), onnela(matrix(n, i, j, g))
    sgn = np.array([1, -1, 1, -1])
    half = (STEPS // EVERY) // 2
    tr_g, tr_c = [], []
    for chain in range(CHAINS):
        x = g.copy()
        for ee, side in zip(mv[rng.integers(len(mv), size=BURN)], rng.integers(2, size=BURN)):
            lo = -min(x[ee[0]], x[ee[2]]) * 0.999999
            hi = min(x[ee[1]], x[ee[3]]) * 0.999999
            x[ee] += (hi if side else lo) * sgn
        rg, rc = [], []
        for k in range(1, STEPS // EVERY + 1):
            for ee in mv[rng.integers(len(mv), size=EVERY)]:
                lo = -min(x[ee[0]], x[ee[2]]) * 0.999999
                hi = min(x[ee[1]], x[ee[3]]) * 0.999999
                x[ee] += rng.uniform(lo, hi) * sgn
            rg.append(gw(n, i, j, t, x))
            rc.append(onnela(matrix(n, i, j, x)) if k > half else np.nan)
        tr_g.append(rg)
        tr_c.append(rc)
    G = np.array(tr_g)[:, half:]
    C = np.array(tr_c)[:, half:]
    rhat_c, ess_c = split_rhat_ess(C)
    return dict(n=n, subject=idx + 1, gwts_real=real, gwts_null=float(G.mean()), onnela_real=c_real,
                onnela_null=float(C.mean()), onnela_rhat=rhat_c, onnela_ess=ess_c,
                onnela_k=int((C >= c_real).sum()), records=int(C.size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--subjects", type=int, default=100)
    ap.add_argument("--long-chains", action="store_true", help="also replay the long N2 chains (about two core-hours)")
    ap.add_argument("--only-long-chains", action="store_true", help="run only the long-chain clustering replay")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    acc = dict(act=[], prac=[], gain=[], span=[], long=[])
    for f in sorted(a.data.glob("*.mat")):
        d = loadmat(f)
        n = len(d["SIFT2"][0, 0])
        D = group_distance(d)
        jobs = [(n, s, d["SIFT2"][0, s], D, d["standard_length"][0, s]) for s in range(a.subjects)]
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            if not a.only_long_chains:
                for r in ex.map(task, jobs):
                    for k in r:
                        acc[k].extend(r[k])
            if a.long_chains or a.only_long_chains:
                acc["long"].extend(ex.map(long_chain_task, [(n, s, d["SIFT2"][0, s], d["standard_length"][0, s])
                                                            for s in range(a.subjects)]))
        print("revision analyses", n, flush=True)
    if not a.only_long_chains:
        pd.DataFrame(acc["act"]).to_csv(a.out / "actuator_selection_subject.csv", index=False)
        pd.DataFrame(acc["prac"]).to_csv(a.out / "practical_identifiability.csv", index=False)
        pd.DataFrame(acc["gain"]).to_csv(a.out / "gain_normalisation.csv", index=False)
        pd.DataFrame(acc["span"]).to_csv(a.out / "n2_move_span.csv", index=False)
    if acc["long"]:
        pd.DataFrame(acc["long"]).to_csv(a.out / "long_null_clustering.csv", index=False)


if __name__ == "__main__":
    main()
