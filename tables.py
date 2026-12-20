"""Summary tables for the extended structural and source checks.

Reads the CSV files written by null_sensitivity.py, weight_remap.py and extended_checks.py and
writes participant-level summaries:

  long_null_pergraph.csv     per-graph empirical p from the second-half long-chain states
  table_long_chains.csv      long dispersed-start N2 chains
  weight_remap_summary.csv   default-schedule N2 excess before and after rank remapping
  table_distance_rule.csv    distance-rule null
  table_clustering.csv       Onnela clustering comparator
  table_dipoles.csv          participation rank and dissipation bound
  table_dipole_bound.csv     dipole-bound checks (single dipoles and probe sums)
  table_edge_control.csv     simpler edge-level controls
"""
import argparse
from pathlib import Path

import numpy as np, pandas as pd
from scipy.stats import linregress, spearmanr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    a = ap.parse_args()
    R = a.results

    L = pd.read_csv(R / "long_null.csv")
    h = L[L.steps > L.steps.max() / 2 + 10000]
    pg = h.groupby(["n", "subject"]).apply(
        lambda d: pd.Series(
            dict(
                states=len(d),
                exceed=int((d.null >= d.real).sum()),
                empirical_p=(1 + (d.null >= d.real).sum()) / (1 + len(d)),
            )
        ),
        include_groups=False,
    ).reset_index()
    pg.to_csv(R / "long_null_pergraph.csv", index=False)
    LS = pd.read_csv(R / "long_null_summary.csv")
    rows = []
    for n, q in LS.groupby("n"):
        p = pg[pg.n == n]
        rows.append(
            dict(
                n=n,
                median_diff=q["diff"].median(),
                positive=int((q["diff"] > 0).sum()),
                rhat_median=q.rhat.median(),
                rhat_max=q.rhat.max(),
                rhat_below_105=int((q.rhat < 1.05).sum()),
                empirical_p_below_05=int((p.empirical_p < 0.05).sum()),
                graphs_with_exceedance=int((p.exceed > 0).sum()),
            )
        )
    pd.DataFrame(rows).to_csv(R / "table_long_chains.csv", index=False)

    W = pd.read_csv(R / "weight_remap.csv").groupby(["n", "subject"]).mean(numeric_only=True)
    W["d"] = 100 * (W.real - W.null)
    W["dr"] = 100 * (W.real - W.null_remapped)
    W.groupby(level=0).agg(
        median_excess=("d", "median"),
        median_excess_remapped=("dr", "median"),
        positive_remapped=("dr", lambda x: int((x > 0).sum())),
        low_share_median=("low_share_null", "median"),
        strength_error_median=("strength_error_remapped", "median"),
    ).to_csv(R / "weight_remap_summary.csv")

    G = pd.read_csv(R / "geometric_null.csv")
    gz = G.groupby(["n", "subject"]).agg(
        real=("real", "first"),
        null=("null", "mean"),
        tr=("triangles_real", "first"),
        tn=("triangles_null", "mean"),
        dr=("mean_distance_real", "first"),
        dn=("mean_distance_null", "mean"),
        dc=("degree_corr", "mean"),
    )
    gz["d"] = 100 * (gz.real - gz.null)
    gz["tri"] = 100 * gz.tn / gz.tr
    gz["dist"] = 100 * (gz.dn / gz.dr - 1)
    gz.groupby(level=0).agg(
        real=("real", "median"),
        null=("null", "median"),
        diff=("d", "median"),
        positive=("d", lambda x: int((x > 0).sum())),
        triangles_kept=("tri", "median"),
        triangles_min=("tri", "min"),
        triangles_max=("tri", "max"),
        mean_distance=("dist", "median"),
        mean_distance_absmax=("dist", lambda x: x.abs().max()),
        degree_r=("dc", "median"),
    ).to_csv(R / "table_distance_rule.csv")

    C = pd.read_csv(R / "clustering_comparator.csv").groupby(["n", "subject", "null_family"]).mean(numeric_only=True).reset_index()
    C["dg"] = 100 * (C.gwts_real - C.gwts_null)
    C["dc"] = 100 * (C.onnela_real / C.onnela_null - 1)
    rows = []
    for (fam, n), q in C.groupby(["null_family", "n"]):
        lr = linregress(q.dc, q.dg)
        rows.append(
            dict(
                null=fam,
                n=n,
                gwts_diff=q.dg.median(),
                gwts_positive=int((q.dg > 0).sum()),
                clustering_diff_pct=q.dc.median(),
                clustering_higher=int((q.dc > 0).sum()),
                spearman=spearmanr(q.dc, q.dg).statistic,
                r2=lr.rvalue**2,
                intercept=lr.intercept,
            )
        )
    pd.DataFrame(rows).to_csv(R / "table_clustering.csv", index=False)

    DB = pd.read_csv(R / "dipole_bound.csv")
    PB = pd.read_csv(R / "probe_bound.csv")
    tb = DB.groupby(["n", "subject"])[["eff_rank", "share_bound", "refined_bound", "leverage_bound_single"]].median().groupby(level=0).median()
    tb["dipoles"] = DB.groupby("n").size()
    tb["max_eff_rank"] = DB.groupby("n").eff_rank.max()
    tb["bound_violations"] = DB.assign(v=DB.eff_rank > DB.share_bound * (1 + 1e-9)).groupby("n").v.sum()
    tb["probe_sums"] = PB.groupby("n").size()
    tb["subadditivity_violations"] = PB.assign(v=PB.eff_rank > PB.sum_single * (1 + 1e-9)).groupby("n").v.sum()
    tb["sum_ratio_median"] = (PB.eff_rank / PB.sum_single).groupby(PB.n).median()
    tb.to_csv(R / "table_dipole_bound.csv")

    E = pd.read_csv(R / "edge_control.csv")
    E["dg"], E["dw"], E["dt"] = 100 * (E.gwts_real - E.gwts_null), 100 * (E.wts_real - E.wts_null), E.tpc_real - E.tpc_null
    rows = []
    for (fam, n), q in E.groupby(["null_family", "n"]):
        lw, lt = linregress(q.dw, q.dg), linregress(q.dt, q.dg)
        rows.append(dict(null=fam, n=n, gwts_diff=q.dg.median(), gwts_positive=int((q.dg > 0).sum()),
                         wts_diff=q.dw.median(), wts_positive=int((q.dw > 0).sum()),
                         detour_rho_diff=q.dt.median(), detour_rho_positive=int((q.dt > 0).sum()),
                         r2_wts=lw.rvalue**2, intercept_wts=lw.intercept, r2_detour=lt.rvalue**2, intercept_detour=lt.intercept))
    pd.DataFrame(rows).to_csv(R / "table_edge_control.csv", index=False)

    P = pd.read_csv(R / "dipole_placement.csv")
    s = P.groupby(["n", "subject", "source"])[["eff_rank", "dissipation_bound"]].mean().reset_index()
    t = s.groupby(["n", "source"])[["eff_rank", "dissipation_bound"]].median().reset_index()
    ratio = P.eff_rank / P.dissipation_bound
    t.to_csv(R / "table_dipoles.csv", index=False)
    print(
        "dissipation bound: cases", len(P),
        "violations", int((P.eff_rank > P.dissipation_bound * (1 + 1e-9)).sum()),
        "ratio median", round(float(np.median(ratio)), 3),
        "range", round(float(ratio.min()), 3), round(float(ratio.max()), 3),
    )


if __name__ == "__main__":
    main()
