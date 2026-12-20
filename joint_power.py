"""Planning only: joint success for two positive paired contrasts and a nuisance equivalence check."""

import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t, chi2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(71920)
    N = 60000
    rows = []
    # Exact normal-model distribution of sample means and sample covariance via Bartlett factorization.
    for n in (15, 20, 30, 40, 46, 50, 60, 75, 90):
        for d in (0.5, 0.8):
            for rho in (0, 0.5):
                cov = np.array([[1, rho, 0], [rho, 1, 0], [0, 0, 1.0]])
                C = np.linalg.cholesky(cov)
                mu = np.array([d, d, 0.0])
                means = mu + rng.normal(size=(N, 3)) @ C.T / np.sqrt(n)
                # Wishart with df=n-1; independent of mean.
                B = np.zeros((N, 3, 3))
                B[:, 0, 0] = np.sqrt(rng.chisquare(n - 1, N))
                B[:, 1, 1] = np.sqrt(rng.chisquare(n - 2, N))
                B[:, 2, 2] = np.sqrt(rng.chisquare(n - 3, N))
                B[:, 1, 0] = rng.normal(size=N)
                B[:, 2, 0] = rng.normal(size=N)
                B[:, 2, 1] = rng.normal(size=N)
                W = C @ B
                sd = np.sqrt(np.sum(W**2, axis=-1) / (n - 1))
                se = sd / np.sqrt(n)
                critical = t.ppf(0.95, n - 1)
                efficacy = (means[:, :2] - critical * se[:, :2] > 0).all(axis=1)
                equivalence = np.abs(means[:, 2]) + critical * se[:, 2] < 0.5
                rows.append(
                    dict(
                        n=n,
                        standardized_effect=d,
                        efficacy_rho=rho,
                        margin_sd=0.5,
                        trials=N,
                        p_both_efficacy=efficacy.mean(),
                        p_nuisance_equivalence=equivalence.mean(),
                        p_joint=(efficacy & equivalence).mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(a.out / "joint_power.csv", index=False)


if __name__ == "__main__":
    main()
