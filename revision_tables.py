"""Participant-level summaries of the outputs of revision_analyses.py.

Reads the per-participant files written by revision_analyses.py (and long_null_summary.csv of
null_sensitivity.py for the replay check) and writes:

  table_actuator_selection.csv     median relative recovery error of the greedy five-probe design per
                                   actuator-selection rule, paired Wilcoxon tests of the motif rule
                                   against every other rule with Holm correction over all tests
  table_practical_partial.csv      recoverable write directions (posterior variance <= half the prior)
                                   against noise level, per actuator-selection rule
  table_practical_motif.csv        Gram eigenvalues above 1/s of the largest on the motif edge sets
  table_gain_normalisation.csv     real-minus-null triangle share under five edge weightings
  table_n2_move_span.csv           rank of the N2 move set against the constraint null space
  table_long_clustering.csv        Onnela clustering against the long dispersed-start N2 chains

Matched random selections are averaged over their five draws within participant before testing.
"""
import argparse
from pathlib import Path

import numpy as np, pandas as pd
from scipy.stats import linregress, spearmanr, wilcoxon

RULES = ["motif", "gain", "leverage", "weight", "matched_random"]


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, k in enumerate(o):
        run = max(run, (len(p) - r) * p[k])
        adj[k] = min(run, 1.0)
    return adj


def actuator(R):
    A = pd.read_csv(R / "actuator_selection_subject.csv")
    # error per participant, rule and design: mean over the 12 dense local and 12 sparse larger writes
    A = A.groupby(["n", "subject", "selection", "rep", "design", "draw"]).agg(
        err=("relative_error", "mean"), bits=("info_bits", "first"),
        lev=("mean_leverage", "first"), gain=("mean_gain", "first")).reset_index()
    A = A.groupby(["n", "subject", "selection", "design"]).mean(numeric_only=True).reset_index()
    G = A[A.design == "greedy"].pivot(index=["n", "subject"], columns="selection", values="err")
    Rn = A[A.design == "random"].pivot(index=["n", "subject"], columns="selection", values="err")
    B = A[A.design == "greedy"].pivot(index=["n", "subject"], columns="selection", values="bits")
    L = A[A.design == "greedy"].pivot(index=["n", "subject"], columns="selection", values="lev")
    rows = []
    for n in sorted(G.index.get_level_values(0).unique()):
        g, r, b, l = G.loc[n], Rn.loc[n], B.loc[n], L.loc[n]
        for rule in RULES:
            d = dict(n=n, selection=rule, greedy_error=g[rule].median(), random_error=r[rule].median(),
                     info_bits=b[rule].median(), mean_leverage=l[rule].median(),
                     motif_better=np.nan, diff=np.nan, p=np.nan)
            if rule != "motif":
                diff = g["motif"] - g[rule]
                d.update(diff=diff.median(), motif_better=int((diff < 0).sum()),
                         p=wilcoxon(g["motif"], g[rule]).pvalue)
            rows.append(d)
    T = pd.DataFrame(rows)
    m = T.p.notna()
    T.loc[m, "p_holm"] = holm(T.loc[m, "p"])
    return T


def practical(R):
    P = pd.read_csv(R / "practical_identifiability.csv")
    pr = P[P.analysis == "partial_readout"].groupby(["n", "subject", "selection", "level"]).recoverable.mean()
    pr = pr.groupby(["n", "selection", "level"]).median().unstack("level").reset_index()
    fm = P[P.analysis == "full_readout_motif"]
    fm = fm.groupby(["n", "probes", "level"]).agg(recoverable=("recoverable", "median"),
                                                 numerical_rank=("numerical_rank", "median"),
                                                 eff_rank=("eff_rank", "median"),
                                                 actuated=("actuated", "median")).reset_index()
    return pr, fm


def gain(R):
    Gn = pd.read_csv(R / "gain_normalisation.csv")
    Gn["diff"] = 100 * (Gn.real - Gn.null)
    rows = []
    for (fam, n), q in Gn.groupby(["null_family", "n"]):
        base = q[q.weighting == "gwts"].set_index("subject")["diff"]
        for w, qq in q.groupby("weighting", sort=False):
            x = qq.set_index("subject")["diff"]
            rows.append(dict(null=fam, n=n, weighting=w, diff=x.median(), positive=int((x > 0).sum()),
                             graphs=len(x), ratio_to_gwts=x.median() / base.median(),
                             spearman_with_gwts=spearmanr(x, base.loc[x.index]).statistic))
    return pd.DataFrame(rows)


def span(R):
    S = pd.read_csv(R / "n2_move_span.csv")
    S["deficit"] = S.constraint_null_dim - S.move_rank
    S["span_fraction"] = S.move_rank / S.constraint_null_dim
    S["touched_fraction"] = S.touched / S.edges
    return S.groupby("n").agg(edges=("edges", "median"), moves=("moves", "median"),
                              touched_fraction=("touched_fraction", "median"),
                              move_rank=("move_rank", "median"), null_dim=("constraint_null_dim", "median"),
                              deficit=("deficit", "median"), deficit_min=("deficit", "min"),
                              span_fraction=("span_fraction", "median"),
                              span_fraction_min=("span_fraction", "min"),
                              span_fraction_max=("span_fraction", "max"),
                              full_span=("deficit", lambda x: int((x == 0).sum()))).reset_index()


def long_clustering(R):
    C = pd.read_csv(R / "long_null_clustering.csv")
    ref = pd.read_csv(R / "long_null_summary.csv")
    C = C.merge(ref[["n", "subject", "null"]], on=["n", "subject"])
    C["dg"] = 100 * (C.gwts_real - C.gwts_null)
    C["dc"] = 100 * (C.onnela_real / C.onnela_null - 1)
    C["p_onnela"] = (1 + C.onnela_k) / (1 + C.records)
    rows = []
    for n, q in C.groupby("n"):
        lr = linregress(q.dc, q.dg)
        rows.append(dict(n=n, gwts_diff=q.dg.median(), gwts_positive=int((q.dg > 0).sum()),
                         clustering_diff_pct=q.dc.median(), clustering_higher=int((q.dc > 0).sum()),
                         clustering_p05=int((q.p_onnela < 0.05).sum()),
                         spearman=spearmanr(q.dc, q.dg).statistic, r2=lr.rvalue**2, intercept=lr.intercept,
                         onnela_rhat_median=q.onnela_rhat.median(),
                         onnela_rhat_below_105=int((q.onnela_rhat < 1.05).sum()),
                         replay_max_abs_error=float(np.abs(q.gwts_null - q["null"]).max())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    a = ap.parse_args()
    R = a.results
    actuator(R).to_csv(R / "table_actuator_selection.csv", index=False)
    pr, fm = practical(R)
    pr.to_csv(R / "table_practical_partial.csv", index=False)
    fm.to_csv(R / "table_practical_motif.csv", index=False)
    gain(R).to_csv(R / "table_gain_normalisation.csv", index=False)
    span(R).to_csv(R / "table_n2_move_span.csv", index=False)
    if (R / "long_null_clustering.csv").exists():
        long_clustering(R).to_csv(R / "table_long_clustering.csv", index=False)


if __name__ == "__main__":
    main()
