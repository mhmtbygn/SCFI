"""Scalar speed, spatially held-out validation. Never estimates vorticity.
Inputs: public NIfTI archive, not redistributed."""

import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import numpy as np, pandas as pd
import argparse, itertools
from pathlib import Path
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.ndimage import gaussian_filter
from scipy.stats import norm
from nifti_helpers import read_nii, faces

STATE = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float)


def features(order):
    return np.column_stack(
        [
            STATE[:, ix].prod(1)
            for k in range(1, order + 1)
            for ix in itertools.combinations(range(4), k)
        ]
    )


def fit(count, order):
    p = (count + 0.5) / (count.sum() + 8)
    if order == 4:
        return p, 0
    f = features(order)
    tar = p @ f

    def obj(b):
        l = f @ b
        norm = logsumexp(l)
        q = np.exp(l - norm)
        return norm - tar @ b, q @ f - tar

    o = minimize(
        obj, np.zeros(f.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-9, "maxiter": 1500}
    )
    q = np.exp(f @ o.x - logsumexp(f @ o.x))
    err = np.max(abs(q @ f - tar))
    if err > 1e-6:
        raise RuntimeError((err, o.message))
    return q, err


def count(arr, idx, thr):
    return np.bincount((arr.ravel()[idx] >= thr) @ np.array([1, 2, 4, 8]), minlength=16)


def eval_model(rows, train, test, **meta):
    p = test / test.sum()
    pos = p > 0
    for order in [1, 2, 3, 4]:
        q, err = fit(train, order)
        rows.append(
            dict(
                **meta,
                order=order,
                train_faces=int(train.sum()),
                test_faces=int(test.sum()),
                observed_hot4=p[15],
                predicted_hot4=q[15],
                ratio=p[15] / q[15],
                logloss=-np.dot(p, np.log2(q)),
                KL_bits=np.dot(p[pos], np.log2(p[pos] / q[pos])),
                moment_error=err
            )
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    speeds = []
    full = []
    within = []
    sens = []
    pool = {}
    maps = {}
    for f in sorted(a.data.glob("*.nii")):
        ar, h = read_nii(f.read_bytes())
        name = f.stem.split("_")[0]
        valid = np.isfinite(ar)
        x = ar[valid]
        maps[name] = (ar, valid)
        qs = np.quantile(x, [0.5, 0.75, 0.9, 0.99])
        logx = np.log(np.maximum(x, np.finfo(float).tiny))
        models = []
        from scipy.stats import lognorm, gamma, weibull_min

        for key, dist in [("lognormal", lognorm), ("gamma", gamma), ("weibull", weibull_min)]:
            param = dist.fit(x, floc=0)
            models.append((2 * len(param) - 2 * dist.logpdf(x, *param).sum(), key))
        speeds.append(
            dict(
                mouse=name,
                valid_voxels=len(x),
                median=qs[0],
                p75=qs[1],
                p90=qs[2],
                p99=qs[3],
                max=x.max(),
                fraction_gt1=(x > 1).mean(),
                best_AIC=min(models)[1],
                voxel_um=h[0],
            )
        )
        # Smooth log speeds with mask normalization, retain original mask; sensitivity only, not artifact correction.
        la = np.zeros_like(ar)
        la[valid] = np.log(np.maximum(x, 1e-15))
        sm = {}
        for sigma in [0.5, 1.0]:
            y = gaussian_filter(la, sigma) / np.maximum(
                gaussian_filter(valid.astype(float), sigma), 1e-12
            )
            sm[sigma] = np.exp(y)
            sm[sigma][~valid] = np.nan
        for step in [1, 2, 4]:
            for axes in [(0, 1), (0, 2), (1, 2)]:
                c, ix = faces(valid, axes, step)
                plane = "".join("xyz"[k] for k in axes)
                allc = count(ar, ix, qs[1])
                pool[(name, step, plane)] = allc
                eval_model(full, allc, allc, mouse=name, step=step, plane=plane, split="in_sample")
                # Nonoverlapping 16-voxel blocks; discard faces crossing block boundary.
                mod = c % 16
                endpoint = mod.copy()
                endpoint[:, list(axes)] += step
                keep = (mod >= 2).all(1) & (endpoint < 14).all(1)
                fold = (c // 16).sum(1) % 2
                # Estimate threshold from training voxels only; test uses same threshold.
                vc = np.column_stack(np.where(valid))
                vf = (vc // 16).sum(1) % 2
                for testfold in [0, 1]:
                    threshold = np.quantile(x[vf != testfold], 0.75)
                    tr = count(ar, ix[keep & (fold != testfold)], threshold)
                    te = count(ar, ix[keep & (fold == testfold)], threshold)
                    eval_model(
                        within,
                        tr,
                        te,
                        mouse=name,
                        step=step,
                        plane=plane,
                        fold=testfold,
                        split="spatial_blocks",
                    )
                for q in [0.70, 0.75, 0.80]:
                    for sigma, y in [(0, ar), *sm.items()]:
                        th = np.quantile(y[valid], q)
                        cnt = count(y, ix, th)
                        p = cnt / cnt.sum()
                        pr, err = fit(cnt, 2)
                        sens.append(
                            dict(
                                mouse=name,
                                step=step,
                                plane=plane,
                                quantile=q,
                                sigma=sigma,
                                observed=p[15],
                                predicted=pr[15],
                                ratio=p[15] / pr[15],
                                KL_bits=np.sum(
                                    np.where(p > 0, p * np.log2(np.maximum(p, 1e-300) / pr), 0)
                                ),
                            )
                        )
        print(name, len(x), flush=True)
    lo = []
    for (name, step, plane), te in pool.items():
        # Equal weight per other animal: each contributes 100,000 pseudo-counts in proportion to its pattern frequency.
        tr = sum(
            v / v.sum() * 100000
            for (m, s, p), v in pool.items()
            if m != name and s == step and p == plane
        )
        eval_model(lo, tr, te, mouse=name, step=step, plane=plane, split="leave_mouse_out")
    for nm, data in [
        ("speed_summary", speeds),
        ("fluid_insample", full),
        ("fluid_spatial_holdout", within),
        ("fluid_mouse_holdout", lo),
        ("fluid_sensitivity", sens),
    ]:
        pd.DataFrame(data).to_csv(a.out / (nm + ".csv"), index=False)


if __name__ == "__main__":
    main()
