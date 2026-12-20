"""Illustrative continuous two-stage active gate feedback, not a biological circuit."""

import numpy as np, pandas as pd
from scipy.integrate import solve_ivp
from scipy.special import expit
from scipy.signal import find_peaks
from pathlib import Path
import argparse


def run(n, inputs, initial, end):
    # each ideal regulated mixing stage dz/dt=(input average)-z, converter dy/dt=sigmoid(...)-y
    def fun(t, w):
        z, y = w[:n], w[n:]
        u = np.array(inputs(t, y))
        return np.r_[u.mean(1) - z, expit(25 * (0.725 - z)) - y]

    t = np.linspace(0, end, int(end * 10) + 1)
    s = solve_ivp(fun, [0, end], initial, t_eval=t, max_step=0.1, rtol=1e-8, atol=1e-10)
    return t, s.y[n:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    def setreset(t):
        return (0 if 10 <= t < 30 else 1, 0 if 75 <= t < 95 else 1)

    def sr(t, y):
        S, R = setreset(t)
        return [[S, y[1]], [R, y[0]]]

    t, y = run(2, sr, [0.5, 1, 0, 1], 150)
    pd.DataFrame(
        dict(
            t=t,
            Q=y[0],
            Qbar=y[1],
            set_n=[setreset(x)[0] for x in t],
            reset_n=[setreset(x)[1] for x in t],
        )
    ).to_csv(a.out / "sr_latch.csv", index=False)

    def signals(t):
        D = int(15 <= t < 65 or 105 <= t < 145)
        E = int(5 <= t < 40 or 80 <= t < 125)
        return D, E

    # gates: inverter D, Sbar, Rbar, Q, Qbar
    def dl(t, y):
        D, E = signals(t)
        return [[D, D], [D, E], [y[0], E], [y[1], y[4]], [y[2], y[3]]]

    t, y = run(5, dl, [0, 0.5, 0.5, 0.5, 1, 1, 1, 1, 0, 1], 170)
    pd.DataFrame(
        dict(t=t, D=[signals(x)[0] for x in t], E=[signals(x)[1] for x in t], Q=y[3], Qbar=y[4])
    ).to_csv(a.out / "d_latch.csv", index=False)

    def ri(t, y):
        return [[y[2], y[2]], [y[0], y[0]], [y[1], y[1]]]

    t, y = run(3, ri, [0.2, 0.8, 0.4, 0.9, 0.1, 0.5], 200)
    idx = find_peaks(y[0], prominence=0.2)[0]
    period = np.median(np.diff(t[idx[t[idx] > 50]])) if (t[idx] > 50).sum() > 2 else np.nan
    pd.DataFrame(dict(t=t, y1=y[0], y2=y[1], y3=y[2])).to_csv(a.out / "ring.csv", index=False)
    pd.DataFrame([dict(ring_peak=float(y[0].max()), ring_period=period)]).to_csv(
        a.out / "sequential_summary.csv", index=False
    )
    print("ring period", period)


if __name__ == "__main__":
    main()
