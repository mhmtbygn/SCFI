"""Held-out Gaussian-copula benchmark for scalar speed square patterns; not vector flow."""

import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm, qmc
from nifti_helpers import read_nii, faces
from fluid import fit, count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    patterns = []
    u = qmc.Sobol(4, scramble=True, seed=21075).random_base2(19)
    z = norm.ppf(np.clip(u, 1e-10, 1 - 1e-10))
    for f in sorted(a.data.glob("*.nii")):
        ar, h = read_nii(f.read_bytes())
        name = f.stem.split("_")[0]
        valid = np.isfinite(ar)
        x = ar[valid]
        vc = np.column_stack(np.where(valid))
        vf = (vc // 16).sum(1) % 2
        for step in [1, 2, 4]:
            for axes in [(0, 1), (0, 2), (1, 2)]:
                c, ix = faces(valid, axes, step)
                plane = "".join("xyz"[k] for k in axes)
                mod = c % 16
                end = mod.copy()
                end[:, list(axes)] += step
                keep = (mod >= 2).all(1) & (end < 14).all(1)
                fold = (c // 16).sum(1) % 2
                for tf in [0, 1]:
                    train = np.sort(x[vf != tf])
                    thr = np.quantile(train, 0.75)
                    tri = ix[keep & (fold != tf)]
                    tei = ix[keep & (fold == tf)]
                    # Rank normal score using only train marginal; midranks handle ties.
                    v = ar.ravel()[tri]
                    lo = np.searchsorted(train, v, "left")
                    hi = np.searchsorted(train, v, "right")
                    q = (lo + hi + 1) / (2 * (len(train) + 1))
                    Y = norm.ppf(np.clip(q, 1e-8, 1 - 1e-8))
                    # Inferred 4D Gaussian copula with arbitrary corner mean and covariance, train only
                    mean = Y.mean(0)
                    cov = np.cov(Y, rowvar=False)
                    ev, V = np.linalg.eigh(cov)
                    C = (V * np.sqrt(np.maximum(ev, 1e-10))) @ V.T
                    threshold = norm.ppf(
                        (np.searchsorted(train, thr, "left") + 0.5) / (len(train) + 1)
                    )
                    draw = mean + z @ C.T
                    cc = np.bincount((draw >= threshold) @ np.array([1, 2, 4, 8]), minlength=16)
                    cp = (cc + 0.5) / (cc.sum() + 8)
                    tr = count(ar, tri, thr)
                    te = count(ar, tei, thr)
                    obs = te / te.sum()
                    models = {
                        "gaussian_copula": cp,
                        "independent": fit(tr, 1)[0],
                        "pairwise_maxent": fit(tr, 2)[0],
                        "third_order_maxent": fit(tr, 3)[0],
                        "saturated": fit(tr, 4)[0],
                    }
                    for m, pr in models.items():
                        loss = -obs @ np.log2(pr)
                        pos = obs > 0
                        kl = np.sum(obs[pos] * np.log2(obs[pos] / pr[pos]))
                        rows.append(
                            dict(
                                mouse=name,
                                step=step,
                                plane=plane,
                                fold=tf,
                                model=m,
                                train_faces=len(tri),
                                test_faces=len(tei),
                                logloss=loss,
                                KL_bits=kl,
                                observed_hot4=obs[-1],
                                predicted_hot4=pr[-1],
                                ratio=obs[-1] / pr[-1],
                            )
                        )
                        for pat in range(16):
                            patterns.append(
                                dict(
                                    mouse=name,
                                    step=step,
                                    plane=plane,
                                    fold=tf,
                                    model=m,
                                    pattern=pat,
                                    observed=obs[pat],
                                    predicted=pr[pat],
                                )
                            )
        print(name, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(a.out / "copula_spatial_scores.csv", index=False)
    pd.DataFrame(patterns).to_csv(a.out / "copula_spatial_patterns.csv", index=False)
    s = d.groupby(["mouse", "step", "model"])[["logloss", "KL_bits", "ratio"]].mean().reset_index()
    s.to_csv(a.out / "copula_animal_scores.csv", index=False)
    s.groupby(["step", "model"])[["logloss", "KL_bits", "ratio"]].median().reset_index().to_csv(
        a.out / "copula_summary.csv", index=False
    )


if __name__ == "__main__":
    main()
