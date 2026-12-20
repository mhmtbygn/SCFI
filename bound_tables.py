"""Summaries computed from saved outputs only: bound tightness, distributed source against five
dipoles and the R-hat-filtered long-chain contrast.

Inputs (results folder): dipole_bound.csv, probe_bound.csv, dipole_placement.csv,
long_null_summary.csv, long_null_pergraph.csv.

1. Bound tightness. The realised participation rank of each single dipole is divided by the
   dissipation bound, the trace-share bound, the refined bound and the leverage bound (1 + 1/l)^2.
2. Distributed source against five dipoles. Per participant graph, the median effective rank of
   the single balanced distributed source over its three repetitions is paired with the median
   effective rank of the K = 5 dipole stacks. The median paired difference has a percentile
   bootstrap interval (10,000 resamples), the share of graphs with a positive difference an exact
   Clopper-Pearson interval, and the exact signed-rank p-value is Holm-adjusted over the atlases.
3. R-hat filter. The real-minus-null GWTS difference of the long dispersed-start N2 chains is
   summarised over graphs with split R-hat < 1.05, with a bootstrap interval of the median.

Outputs: dipole_bound_ratios.csv, distributed_vs_five_dipoles.csv, rhat_filtered_contrast.csv
(results folder) and fig_bound_tightness.png (figures folder).
"""
import argparse
from pathlib import Path

import numpy as np, pandas as pd
from scipy import stats

from graph_helpers import signed_rank_p

SEED = 20261220


def boot_med(rng, x, B=10000):
    x = np.asarray(x)
    idx = rng.integers(0, len(x), (B, len(x)))
    return np.percentile(np.median(x[idx], 1), [2.5, 97.5])


def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); order = np.argsort(ps)
    adj = np.maximum.accumulate(ps[order] * (m - np.arange(m)))
    out = np.empty(m); out[order] = np.minimum(1, adj)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    ap.add_argument("--figures", type=Path, default=Path(__file__).parent / "figures")
    a = ap.parse_args()
    R = a.results
    rng = np.random.default_rng(SEED)

    db = pd.read_csv(R / "dipole_bound.csv")
    db["r_lev"] = db.eff_rank / db.leverage_bound_single
    db["r_ref"] = db.eff_rank / db.refined_bound
    db["r_share"] = db.eff_rank / db.share_bound
    db["r_l3"] = db.eff_rank / db.lemma3_bound
    db[["n", "subject", "edge", "leverage", "eff_rank", "r_l3", "r_share", "r_ref", "r_lev"]].to_csv(
        R / "dipole_bound_ratios.csv", index=False)

    ls = pd.read_csv(R / "long_null_summary.csv").merge(pd.read_csv(R / "long_null_pergraph.csv"), on=["n", "subject"])
    rows = []
    for n, g in ls.groupby("n"):
        f = g[g.rhat < 1.05]; hi = g[g.rhat >= 1.05]
        ci = boot_med(rng, f["diff"])
        rows.append(dict(n=n, all_n=len(g), all_med=g["diff"].median(), rhat_med=g.rhat.median(), rhat_max=g.rhat.max(),
                         f_n=len(f), f_med=f["diff"].median(), f_ci_lo=ci[0], f_ci_hi=ci[1], f_pos=int((f["diff"] > 0).sum()),
                         f_emp05=int((f.empirical_p < 0.05).sum()), f_signed_rank_p=signed_rank_p(f["diff"].values),
                         hi_n=len(hi), hi_med=hi["diff"].median(), hi_pos=int((hi["diff"] > 0).sum())))
    pd.DataFrame(rows).to_csv(R / "rhat_filtered_contrast.csv", index=False)

    dp = pd.read_csv(R / "dipole_placement.csv"); pb = pd.read_csv(R / "probe_bound.csv")
    dist = dp[dp.source == "random_balanced"].groupby(["n", "subject"]).eff_rank.median().rename("dist")
    five = pb[pb.K == 5].groupby(["n", "subject"]).eff_rank.median().rename("five")
    c = pd.concat([dist, five], axis=1).reset_index(); c["d"] = c.dist - c.five
    out = []
    for n, g in c.groupby("n"):
        ci = boot_med(rng, g.d); k = int((g.d > 0).sum()); N = len(g)
        cp = stats.binomtest(k, N).proportion_ci(method="exact")
        out.append(dict(n=n, dist_med=g.dist.median(), five_med=g.five.median(), d_med=g.d.median(), ci_lo=ci[0], ci_hi=ci[1],
                        k=k, N=N, prop_lo=cp.low, prop_hi=cp.high, p_exact=signed_rank_p(g.d.values), d_min=g.d.min()))
    o = pd.DataFrame(out); o["p_holm"] = holm(o.p_exact)
    o.to_csv(R / "distributed_vs_five_dipoles.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    cols = ["#D98C8C", "#8FA3C8", "#8CC7A1"]; atl = [68, 200, 360]; w = 0.24
    bounds = [("r_l3", "Dissipation"), ("r_share", "Trace\nshare"), ("r_ref", "Refined"), ("r_lev", "Leverage")]
    fig, axs = plt.subplots(1, 2, figsize=(5.7, 2.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    for k, (col, _) in enumerate(bounds):
        for i, n in enumerate(atl):
            ax.boxplot(db.loc[db.n == n, col].values, positions=[k + (i - 1) * w * 1.1], widths=w, whis=(5, 95),
                       showfliers=False, patch_artist=True, medianprops=dict(color="black", lw=1),
                       boxprops=dict(facecolor=cols[i], alpha=0.75, lw=0.6), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    ax.set_xticks(range(4)); ax.set_xticklabels([b for _, b in bounds])
    ax.set_ylabel("Realised rank / bound"); ax.set_ylim(0, 1.05)
    ax.legend(handles=[Patch(facecolor=cols[i], alpha=0.75, label=f"{n} regions") for i, n in enumerate(atl)],
              loc="upper right", frameon=False, fontsize=8)
    ax.set_title("(a) Ratio to each bound", loc="left", fontsize=9)
    ax = axs[1]
    for i, n in enumerate(atl):
        s = db[db.n == n]
        ax.scatter(s.leverage, s.r_lev, s=2, alpha=0.25, color=cols[i], lw=0, rasterized=True)
    edges = np.linspace(0, 1, 11); mids, meds = [], []
    for lo, hi_ in zip(edges[:-1], edges[1:]):
        s = db[(db.leverage >= lo) & (db.leverage < hi_)]
        if len(s) >= 20:
            mids.append(s.leverage.median()); meds.append(s.r_lev.median())
    ax.plot(mids, meds, "-o", color="black", ms=3, lw=1, label="Bin median")
    ax.set_xlabel("Edge leverage"); ax.set_ylabel("Realised rank / leverage bound")
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.36); ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.set_title("(b) Leverage bound against leverage", loc="left", fontsize=9)
    fig.tight_layout()
    a.figures.mkdir(exist_ok=True)
    fig.savefig(a.figures / "fig_bound_tightness.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
