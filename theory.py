"""Synthetic theorem verification (not biological measurements)."""

import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import numpy as np, pandas as pd
from scipy.linalg import null_space, eigvals, expm
from scipy.integrate import solve_ivp
from scipy.special import expit
from scipy.sparse.csgraph import connected_components
from pathlib import Path
from itertools import product
import argparse


def incidence(n, edges):
    B = np.zeros((n, len(edges)))
    for e, (i, j) in enumerate(edges):
        B[i, e] = 1
        B[j, e] = -1
    return B


def proj(B, g):
    n = len(B)
    L = (B * g) @ B.T
    P = np.linalg.inv(L + np.ones_like(L) / n) - np.ones_like(L) / n
    return P, np.eye(len(g)) - g[:, None] * (B.T @ P @ B)


def qsolve(B, g, s, f):
    L = (B * g) @ B.T
    n = len(B)
    p = np.linalg.solve(L + np.ones((n, n)) / n, s - B @ (g * f))
    return g * (B.T @ p + f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(61731)
    tests = []
    for k in range(300):
        n = int(rng.integers(5, 22))
        adj = np.zeros((n, n), bool)
        for i in range(n - 1):
            adj[i, i + 1] = adj[i + 1, i] = 1
        adj |= np.triu(rng.random((n, n)) < 0.18, 1)
        adj |= adj.T
        edges = np.column_stack(np.where(np.triu(adj, 1)))
        B = incidence(n, edges)
        m = len(edges)
        g = np.exp(rng.normal(size=m))
        s = rng.normal(size=n)
        s -= s.mean()
        f = rng.normal(size=m)
        Linv, Pi = proj(B, g)
        q = qsolve(B, g, s, f)
        q0 = qsolve(B, g, s, np.zeros(m))
        e = int(rng.integers(m))
        r = np.expm1(rng.uniform(-1.5, 1.5))
        gg = g.copy()
        gg[e] *= 1 + r
        ell = g[e] * B[:, e] @ Linv @ B[:, e]
        pred = (r * q[e] / (1 + r * ell)) * Pi[:, e]
        actual = qsolve(B, gg, s, f) - q
        # Multi-edge update solves the small KKT Schur system for conductance perturbations.
        S = rng.choice(m, int(rng.integers(1, m + 1)), replace=False)
        dg = g[S] * np.expm1(rng.uniform(-0.5, 0.5, len(S)))
        gg = g.copy()
        gg[S] += dg
        H = B[:, S].T @ Linv @ B[:, S]
        x = np.linalg.solve(np.eye(len(S)) + dg[:, None] * H, dg * q[S] / g[S])
        multi = Pi[:, S] @ x
        act = qsolve(B, gg, s, f) - q
        J = Pi[:, S] * q[S]
        ww = Pi[:, S] / np.sqrt(g)[:, None] * q[S]
        ar = adj.copy()
        for u, v in edges[S]:
            ar[u, v] = ar[v, u] = 0
        pr = len(S) + 1 - connected_components(ar, directed=False)[0]
        rank = np.linalg.matrix_rank(Pi[:, S], tol=1e-8)
        jsrank = np.linalg.matrix_rank(J, tol=1e-8)
        vec = rng.normal(size=m)
        z = Pi @ vec
        grad = vec - z
        energy = lambda v: np.dot(v / g, v)
        # Independent noise readout; correct whitened subspace basis.
        U = null_space(B * np.sqrt(g))
        M = rng.normal(size=(3, m))
        K = (M * np.sqrt(g)) @ U
        lam = np.linalg.eigvalsh(K @ K.T).max()
        rread = np.linalg.matrix_rank(K) if K.size else 0
        power = 1.0
        # feasible isotropic input covariance, not necessarily capacity maximizing
        MI = (
            0.5 * np.linalg.slogdet(np.eye(3) + K @ K.T * power / U.shape[1])[1] / np.log(2)
            if U.shape[1]
            else 0.0
        )
        bound = 0.5 * rread * np.log2(1 + lam * power / rread) if rread else 0.0
        tests.append(
            dict(
                trial=k + 1,
                n=n,
                m=m,
                actuated=len(S),
                predicted_rank=pr,
                rank=rank,
                source_rank=jsrank,
                zero_source_rank=0,
                one_edge_relerr=np.linalg.norm(actual - pred) / max(np.linalg.norm(q), 1e-10),
                multi_relerr=np.linalg.norm(act - multi) / max(np.linalg.norm(q), 1e-10),
                one_edge_signal=np.linalg.norm(actual),
                multi_signal=np.linalg.norm(act),
                passive_residual=np.linalg.norm(Pi @ q0),
                pump_residual=np.linalg.norm(Pi @ q - Pi @ (g * f)),
                energy_error=abs(energy(vec) - energy(z) - energy(grad)) / energy(vec),
                divergence_error=np.linalg.norm(B @ multi),
                capacity_example=MI,
                capacity_bound=bound,
            )
        )
    d = pd.DataFrame(tests)
    assert (
        (d["rank"] == d.predicted_rank).all()
        and (d.source_rank == d.predicted_rank).all()
        and (d.capacity_example <= d.capacity_bound + 1e-10).all()
    )
    d.to_csv(a.out / "theorem_tests.csv", index=False)
    # Compliance: same forcing, matched reversal, settle transients on zero-mean pressure manifold.
    B = incidence(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
    s = np.array([1.0, 0.4, -0.8, -0.6])
    pump = []
    for T in [5.0, 20.0, 80.0]:
        for amp in [0.05, 0.1, 0.2, 0.4]:
            for compliance in [0.0, 1.0]:
                av = []
                for sign in [1, -1]:

                    def g(t):
                        phase = sign * 2 * np.pi * t / T
                        return np.array([1.0, 1.3, 0.7, 1.8, 0.5]) * np.exp(
                            amp * np.array([np.cos(phase), 0, np.sin(phase), 0, 0])
                        )

                    ts = np.linspace(0, T, 1001)
                    if compliance == 0:
                        q = np.array([qsolve(B, g(t), s, np.zeros(5)) for t in ts])
                    else:

                        def ode(t, p):
                            return s - B @ (g(t) * (B.T @ p))

                        p0 = np.zeros(4)
                        for _ in range(5):
                            p0 = solve_ivp(ode, [0, T], p0, rtol=2e-8, atol=1e-10).y[:, -1]
                        sol = solve_ivp(ode, [0, T], p0, t_eval=ts, rtol=2e-8, atol=1e-10)
                        q = np.array([g(t) * (B.T @ v) for t, v in zip(ts, sol.y.T)])
                    av.append(np.trapezoid(q, ts, axis=0) / T)
                odd = (av[0] - av[1]) / 2
                pump.append(
                    dict(
                        period=T,
                        amp=amp,
                        compliance=compliance,
                        odd_norm=np.linalg.norm(odd),
                        div_residual=np.linalg.norm(B @ odd),
                        integrated_odd=T * np.linalg.norm(odd),
                    )
                )
    pd.DataFrame(pump).to_csv(a.out / "compliance.csv", index=False)
    # Stability: linear and Lipschitz tanh, scalar counterexample above threshold.
    stab = []
    for k in range(200):
        a0, b0 = rng.uniform(0.3, 2, 2)
        al = rng.uniform(0.1, 2)
        be = (
            a0 * b0 / al * rng.uniform(0.05, 0.98)
            if k < 100
            else a0 * b0 / al * rng.uniform(1.05, 3)
        )
        n, m = 8, 10
        X = rng.normal(size=(n, n))
        Y = rng.normal(size=(m, m))
        Z = rng.normal(size=(m, m))
        A = a0 * np.eye(n) + X.T @ X / n
        D0 = b0 * np.eye(m) + Y.T @ Y / m + (Z - Z.T) / m
        C = rng.normal(size=(n, m))
        C /= np.linalg.norm(C, 2)
        D = rng.normal(size=(m, n))
        D /= np.linalg.norm(D, 2)
        J = np.block([[-A, al * C], [be * D, -D0]])
        rate = (a0 + b0 - np.sqrt((a0 - b0) ** 2 + 4 * al * be)) / 2
        weight = np.r_[np.repeat(be, n), np.repeat(al, m)]
        x0 = rng.normal(size=n + m)

        def fun(t, x):
            return np.r_[
                -A @ x[:n] + al * np.tanh(C @ x[n:]), -D0 @ x[n:] + be * np.tanh(D @ x[:n])
            ]

        times = np.linspace(0, 8, 33)
        sol = solve_ivp(fun, [0, 8], x0, t_eval=times, rtol=1e-9, atol=1e-11)
        ratio = (
            np.max((sol.y**2).T @ weight / (np.dot(weight, x0 * x0) * np.exp(-2 * rate * times)))
            if k < 100
            else np.nan
        )
        stab.append(
            dict(
                trial=k + 1,
                loop_ratio=al * be / (a0 * b0),
                bound=rate,
                real_eig=eigvals(J).real.max(),
                tanh_max_ratio=ratio,
            )
        )
    pd.DataFrame(stab).to_csv(a.out / "stability.csv", index=False)
    # Adaptive state with a positive floor; instability and two-attractor evidence distinguished.
    mem = []
    floor = 1e-4
    for mu, I in product([0.7, 1.2, 2.0, 3.0], [0.1, 0.4, 1.0, 2.0, 4.0]):
        phi = lambda x: x**mu / (1 + x**mu)
        finals = []
        for init in [[0.1, 0.9], [0.9, 0.1], [0.5, 0.5]]:

            def fun(t, g):
                q = I * g / g.sum()
                return floor + phi(q) - g

            sol = solve_ivp(fun, [0, 500], init, rtol=1e-8, atol=1e-10)
            fin = sol.y[:, -1]
            finals.append(fin)
        el = mu * phi(I / 2) / (max((I / 2) ** mu, 1e-30))  # unregularized elasticity
        el *= phi(I / 2) / (phi(I / 2) + floor)
        gap = abs(finals[0][0] - finals[1][0])
        mem.append(
            dict(
                mu=mu,
                inflow=I,
                elasticity=el,
                symmetric_unstable=el > 1,
                attractor_gap=gap,
                distinct_final_states=gap / max(finals[0].sum(), finals[1].sum(), 1e-12) > 0.01,
                gA=finals[0][0],
                gB=finals[1][0],
            )
        )
    pd.DataFrame(mem).to_csv(a.out / "adaptive.csv", index=False)
    # Write/HOLD/RESET protocol; external inflow pulse, explicit active maintenance.
    mu = 2.0
    I = 0.4

    def fn(t, g):
        q = I * g / g.sum() if t < 150 else np.zeros(2)
        if 20 <= t < 40:
            q = np.array([0.01, I - 0.01])
        if 85 <= t < 105:
            q = np.array([I - 0.01, 0.01])
        return floor + q**mu / (1 + q**mu) - g

    tt = np.linspace(0, 180, 1801)
    sol = solve_ivp(fn, [0, 180], [0.14, 0.01], t_eval=tt, max_step=0.15, rtol=1e-8, atol=1e-10)
    pd.DataFrame(dict(t=tt, g1=sol.y[0], g2=sol.y[1])).to_csv(
        a.out / "memory_trace.csv", index=False
    )
    # NAND using ideal two-phase first-order dynamics under bounded noise and clipping.
    rows = []
    for noise in [0, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]:
        N = 8000
        bits = np.repeat(np.array(list(product([0, 1], repeat=3))), 1000, axis=0)
        inp = rng.uniform(0, 0.1, bits.shape) + 0.9 * bits

        def nand(x, y):
            w = np.clip((x + y) / 2 + rng.uniform(-noise, noise, N), 0, 1)
            z = w + (rng.uniform(0, 1, N) - w) * np.exp(-5)
            des = expit(25 * (0.725 - z))
            return des + (rng.uniform(0, 1, N) - des) * np.exp(-5)

        aa, bb, cc = inp.T
        t = nand(aa, bb)
        x = nand(nand(aa, t), nand(bb, t))
        t2 = nand(x, cc)
        ss = nand(nand(x, t2), nand(cc, t2))
        carry = nand(t, t2)
        ex = [
            1 - (bits[:, 0] & bits[:, 1]),
            bits[:, 0] ^ bits[:, 1],
            bits.sum(1) % 2,
            bits.sum(1) // 2,
        ]
        for fn, y, expected in zip(["NAND", "XOR", "SUM", "CARRY"], [t, x, ss, carry], ex):
            ok = np.where(expected == 1, y >= 0.9, y <= 0.1)
            rows.append(
                dict(
                    noise=noise,
                    operation=fn,
                    n=N,
                    errors=int((~ok).sum()),
                    error_rate=(~ok).mean(),
                    min_high=y[expected == 1].min(),
                    max_low=y[expected == 0].max(),
                )
            )
    pd.DataFrame(rows).to_csv(a.out / "logic.csv", index=False)
    # Exact counterexamples for the stated scope of the circulation and pumping statements.
    C0 = np.array([[1.0, -1, 0], [0, 1, -1], [-1, 0, 1]])
    g = np.array([1.0, 4, 9])
    M = np.array([[2.0, -1, 0]])
    U = null_space(C0 * np.sqrt(g))
    true_gain = float(np.linalg.norm((M * np.sqrt(g)) @ U) ** 2)
    wrong = float(np.linalg.norm((M * np.sqrt(g)) @ null_space(C0)) ** 2)
    pd.DataFrame(
        [
            dict(
                counterexample="wrong_capacity_subspace", wrong_gain=wrong, correct_gain=true_gain
            ),
            dict(counterexample="zero_source_zero_jacobian", wrong_gain=1, correct_gain=0),
        ]
    ).to_csv(a.out / "counterexamples.csv", index=False)
    print(
        "theory checks",
        len(d),
        "max errors",
        d[["one_edge_relerr", "multi_relerr", "passive_residual", "pump_residual"]].max().to_dict(),
        flush=True,
    )


if __name__ == "__main__":
    main()
