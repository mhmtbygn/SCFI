"""Publication summary plots for the terminal identifiability and copula tests."""

import argparse
from pathlib import Path
import pandas as pd, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--figures", type=Path, required=True)
    a = p.parse_args()
    a.figures.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(a.results / "boundary_recovery_summary.csv")
    r = pd.read_csv(a.results / "boundary_rank_summary.csv")
    c = pd.read_csv(a.results / "copula_animal_scores.csv")
    f, ax = plt.subplots(2, 2, figsize=(10, 7.3), layout="constrained")
    n = [68, 200, 360]
    x = np.arange(3)
    colors = ["#57778A", "#CB7A6A", "#167D83"]
    for k, pol in enumerate(["static", "dynamic"]):
        d = r[(r.terminals == 4) & (r.policy == pol)].set_index("n")
        ax[0, 0].bar(
            x + (k - 0.5) * 0.35, d.loc[n, "rank"], 0.33, label=pol.title(), color=colors[k]
        )
    ax[0, 0].set_xticks(x, n)
    ax[0, 0].set_ylim(0, 15.5)
    ax[0, 0].set_ylabel("Median numerical rank")
    ax[0, 0].set_title("(a) Four terminals, 12 hidden writes")
    ax[0, 0].legend(frameon=False, ncol=2, loc="upper left")
    for aa, mm, ttl in [
        (ax[0, 1], 0, "(b) Four terminals, nominal compliance"),
        (ax[1, 0], 0.3, "(c) Four terminals, compliance mismatch"),
    ]:
        d = s[(s.terminals == 4) & (s.mismatch == mm)].pivot(
            index="n", columns="policy", values="relative_error"
        )
        for k, pol in enumerate(["static", "dynamic", "dynamic_ensemble"]):
            aa.bar(
                x + (k - 1) * 0.24,
                d.loc[n, pol],
                0.22,
                color=colors[k],
                label=["Static", "Dynamic", "Dynamic + ensemble"][k],
            )
        aa.set_xticks(x, n)
        aa.set_ylabel("Median relative error")
        aa.set_title(ttl)
        aa.set_ylim(0, 1.3 * np.nanmax(d.loc[n].to_numpy()))
        aa.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    ax[1, 0].axhline(1, color="0.6", ls="--", lw=1)
    pvt = c.pivot(index=["mouse", "step"], columns="model", values="logloss").reset_index()
    pvt["advantage"] = pvt.gaussian_copula - pvt.pairwise_maxent
    for m, g in pvt.groupby("mouse"):
        ax[1, 1].plot(g.step * 100, g.advantage, "-o", label=m, alpha=0.8)
    ax[1, 1].axhline(0, color="0.6", ls="--")
    ax[1, 1].set_xticks([100, 200, 400])
    ax[1, 1].set_xlabel("Square side (µm)")
    ax[1, 1].set_ylabel("Copula minus pairwise (bits/pattern)")
    ax[1, 1].set_title("(d) Held-out scalar speed patterns")
    ax[1, 1].legend(frameon=False, ncol=2, fontsize=8)
    for aa in ax.flat:
        aa.spines[["top", "right"]].set_visible(False)
    f.savefig(a.figures / "fig_terminal_copula.png", dpi=300, bbox_inches="tight")
    plt.close(f)


if __name__ == "__main__":
    main()
