"""Regenerate the source-design figure and the joint-power figure."""

import argparse
from pathlib import Path
import numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--figures", type=Path, required=True)
    a = p.parse_args()
    a.figures.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(a.results / "active_design_summary.csv")
    e = pd.read_csv(a.results / "ensemble_design_summary.csv")
    z = pd.read_csv(a.results / "joint_power.csv")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
        }
    )
    f, ax = plt.subplots(2, 2, figsize=(10, 7.2), layout="constrained")
    cs = ["#167D83", "#6C8796", "#D5A556", "#BB7772", "#929292"]
    ms = ["greedy", "singleton", "trace", "distinct_endpoints", "random"]
    labels = ["Greedy", "Singleton", "Trace", "Distinct endpoints", "Random"]
    N = [68, 200, 360]
    x = np.arange(3)
    for aa, sc, ttl in [
        (ax[0, 0], "dense_local", "(a) Dense local writes"),
        (ax[0, 1], "sparse_large", "(b) Sparse larger writes"),
    ]:
        d = s[(s.budget == "unit_energy") & (s.scenario == sc) & (s.probes == 5)].pivot(
            index="n", columns="method", values="relative_error"
        )
        for k, m in enumerate(ms):
            aa.bar(x + (k - 2) * 0.15, d.loc[N, m], 0.14, color=cs[k], label=labels[k])
        aa.set_xticks(x, N)
        aa.set_xlabel("Atlas regions")
        aa.set_ylabel("Median relative error")
        aa.set_title(ttl, loc="left")
        aa.set_ylim(0, 0.82)
    ax[0, 0].legend(loc="upper left", fontsize=7, ncol=2, frameon=False)
    d = e[(e.bg_log_sd == 0.3) & (e.noise_rho == 0)].pivot(
        index="n", columns="method", values="relative_error"
    )
    methods = ["nominal", "nominal_robust_decoder", "ensemble", "random_robust_decoder"]
    labs = [
        "Nominal",
        "Nominal + ensemble decoder",
        "Ensemble design + ensemble decoder",
        "Random + ensemble decoder",
    ]
    c2 = ["#BB7772", "#83A7A9", "#167D83", "#929292"]
    for k, m in enumerate(methods):
        ax[1, 0].bar(x + (k - 1.5) * 0.18, d.loc[N, m], 0.17, color=c2[k], label=labs[k])
    ax[1, 0].set_xticks(x, N)
    ax[1, 0].set_xlabel("Atlas regions")
    ax[1, 0].set_ylabel("Median relative error")
    ax[1, 0].set_title("(c) Conductance mismatch (SD 0.3)", loc="left")
    ax[1, 0].legend(fontsize=7, frameon=False)
    d = e[(e.n == 360) & (e.noise_rho == 0.5)].pivot(
        index="bg_log_sd", columns="method", values="relative_error"
    )
    for k, m in enumerate(methods):
        ax[1, 1].plot(d.index, d[m], "-o", color=c2[k], label=labs[k], lw=1.8)
    ax[1, 1].set_xlabel("Log-conductance error SD")
    ax[1, 1].set_ylabel("Median relative error")
    ax[1, 1].set_title("(d) 360 regions; noise correlation 0.5", loc="left")
    ax[1, 1].set_xticks([0, 0.1, 0.3])
    ax[1, 1].axhline(1, color="0.6", ls="--", lw=1)
    ax[1, 1].legend(fontsize=7, frameon=False, loc="upper left")
    f.savefig(a.figures / "fig_source_design.png", dpi=300, bbox_inches="tight")
    plt.close(f)
    fig, aa = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    for d, col in [(0.5, "#167D83"), (0.8, "#B77B42")]:
        for rho, ls in [(0, "--"), (0.5, "-")]:
            v = z[(z.standardized_effect == d) & (z.efficacy_rho == rho)]
            aa.plot(
                v.n,
                100 * v.p_joint,
                marker="o",
                color=col,
                ls=ls,
                label=f"Effect {d}; correlation {rho}",
            )
    aa.axhline(90, ls=":", color="grey")
    aa.set_xlabel("Independent animals (planning only)")
    aa.set_ylabel("Joint success probability (%)")
    aa.set_ylim(0, 102)
    aa.legend(frameon=False, fontsize=8)
    fig.savefig(a.figures / "fig_joint_power.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
