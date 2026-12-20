"""Regenerate summary tables and figures from saved CSV outputs."""

import os

for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, t
from scipy.stats import nct
from pathlib import Path
from nifti_helpers import read_nii
from graph_helpers import signed_rank_p
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--figures", type=Path, required=True)
    a = p.parse_args()
    R = a.results
    F = a.figures
    F.mkdir(exist_ok=True, parents=True)

    def read(x):
        return pd.read_csv(R / (x + ".csv"))

    def write(d, x):
        d.to_csv(R / (x + ".csv"), index=False)

    rng = np.random.default_rng(92821)
    s = read("structural_subjects")
    nu = read("structural_nulls")
    ab = read("structural_ablation")
    pr = read("probe_geometry")
    fl = read("fluid_insample")
    sp = read("fluid_spatial_holdout")
    lo = read("fluid_mouse_holdout")
    se = read("fluid_sensitivity")
    speed = read("speed_summary")
    # dimensional scales of a 100 um segment from each mouse's speed quantiles.
    kB, Tk, mu, Lm = 1.380649e-23, 310.15, 0.69e-3, 100e-6
    # density as in the viscous relaxation scale of S3; 10 Hz is the upper end of the mouse cardiac frequency
    rho, f_heart = 1000.0, 10.0
    womersley = 0.5 * Lm * np.sqrt(rho * 2 * np.pi * f_heart / mu)
    # Womersley pipe flow: complex conductance relative to the Poiseuille value at this frequency
    from scipy.special import jv

    def wratio(wo):
        zw = (1j) ** 1.5 * wo
        return 8 / (1j * wo**2) * (1 - 2 * jv(1, zw) / (zw * jv(0, zw)))

    gw_ratio, gw_ratio1 = wratio(womersley), wratio(1.0)
    width_wo1 = 2 / np.sqrt(rho * 2 * np.pi * f_heart / mu)  # channel width (m) at which Wo = 1
    prow = []
    for _, r_ in speed.iterrows():
        for q in ["median", "p90", "p99", "max"]:
            U = r_[q]
            prow.append(
                dict(
                    mouse=r_.mouse,
                    quantile=q,
                    speed_um_s=U,
                    advection_s=100 / U,
                    spike_ratio=100 / U / 1e-3,
                    peclet_ion=U * 100 / 390,
                    peclet_macromolecule=U * 100 / 3.9,
                    viscous_over_kTln2=mu * U * 1e-6 * Lm**2 / (kB * Tk * np.log(2)),
                    reynolds=rho * U * 1e-6 * Lm / mu,
                    womersley=womersley,
                    womersley_conductance_abs=float(abs(gw_ratio)),
                    womersley_phase_deg=float(np.degrees(np.angle(gw_ratio))),
                    wo1_conductance_abs=float(abs(gw_ratio1)),
                    wo1_phase_deg=float(np.degrees(np.angle(gw_ratio1))),
                    wo1_width_um=float(1e6 * width_wo1),
                )
            )
    write(pd.DataFrame(prow), "physical_scales")
    th = read("theorem_tests")
    co = read("compliance")
    st = read("stability")
    ad = read("adaptive")
    me = read("memory_trace")
    lg = read("logic")
    sr = read("sr_latch")
    dl = read("d_latch")
    ri = read("ring")
    # Participant means before inference; bootstrap participant differences.
    z = (
        nu.groupby(["n", "subject", "family"])
        .agg(real=("real", "first"), null=("null", "mean"), nrep=("rep", "size"))
        .reset_index()
    )
    z["delta"] = z.real - z.null
    # long dispersed-start N2 chains (null_sensitivity.py) form the primary N2 reference, "N2L";
    # the default-length N2 chains stay in the table as a sensitivity row
    lp = Path(a.results) / "long_null_summary.csv"
    if lp.exists():
        ll = pd.read_csv(lp)
        zl = pd.DataFrame(dict(n=ll.n, subject=ll.subject, family="N2L", real=ll.real, null=ll.null, nrep=4))
        zl["delta"] = zl.real - zl.null
        z = pd.concat([z, zl], ignore_index=True)
    rows = []
    rng_long = np.random.default_rng(92822)  # own stream, so the other families keep their draws
    for (n, f), d in z.groupby(["n", "family"]):
        dd = d.delta.to_numpy()
        rr = rng_long if f == "N2L" else rng
        ci = np.quantile(
            np.median(rr.choice(dd, (10000, len(dd)), replace=True), axis=1), [0.025, 0.975]
        )
        rows.append(
            dict(
                n=n,
                family=f,
                real=d.real.median(),
                null=d.null.median(),
                delta=np.median(dd),
                lo=ci[0],
                hi=ci[1],
                dz=dd.mean() / dd.std(ddof=1),
                positive=(dd > 0).sum(),
                p=signed_rank_p(dd),
                subjects=len(dd),
                reps=d.nrep.min(),
            )
        )
    ns = pd.DataFrame(rows)
    order = np.argsort(ns.p.to_numpy())
    p0 = ns.p.to_numpy()[order]
    adj = np.maximum.accumulate(p0 * np.arange(len(p0), 0, -1))
    ns["p_holm"] = 0.0
    ns.loc[ns.index[order], "p_holm"] = np.minimum(adj, 1)
    write(ns, "null_summary")
    # chain diagnostics (same start, independent RNG paths; not convergence proof)
    n2 = nu[nu.family == "N2"]
    ch = n2.groupby(["n", "subject", "chain"]).null.mean().unstack("chain")
    late = n2.groupby(["n", "subject", "chain"]).apply(
        lambda d: d[d.step >= 6].null.mean() - d[d.step <= 5].null.mean(), include_groups=False
    )
    dg = (
        n2.groupby("n")
        .agg(
            L1=("L1", "median"),
            coverage=("coverage", "median"),
            constraint_error=("constraint_error", "max"),
            moves=("move_count", "median"),
        )
        .reset_index()
    )
    dg["chain_mean_absdiff"] = dg.n.map((ch[1] - ch[2]).abs().groupby("n").median())
    dg["late_minus_early"] = dg.n.map(late.groupby("n").median())
    write(dg, "chain_diagnostics")
    abm = (
        ab.groupby(["n", "subject", "method"])
        .agg(eff_loss=("eff_loss", "mean"), K_change=("K_change", "mean"), cc=("components", "max"))
        .reset_index()
    )
    absum = (
        abm.groupby(["n", "method"])
        .agg(
            eff_loss=("eff_loss", "median"),
            K_change=("K_change", "median"),
            disconnect=("cc", lambda x: (x > 1).sum()),
            N=("cc", "size"),
            finite_K=("K_change", "count"),
        )
        .reset_index()
    )
    write(absum, "ablation_summary")
    pr0 = pr.groupby(["n", "subject", "selection", "probes"]).mean(numeric_only=True).reset_index()
    prs = pr0.groupby(["n", "selection", "probes"]).median(numeric_only=True).reset_index()
    write(prs, "probe_summary")
    # Per animal average over planes/folds. Model improvements are paired and descriptive (n=5).
    fish = []
    for lab, d in [("in_sample", fl), ("spatial", sp), ("mouse_out", lo)]:
        v = (
            d.groupby(["mouse", "step", "order"])[
                ["observed_hot4", "predicted_hot4", "ratio", "logloss", "KL_bits"]
            ]
            .mean()
            .reset_index()
        )
        v["split"] = lab
        fish.append(v)
    fa = pd.concat(fish, ignore_index=True)
    write(fa, "fluid_animal_summary")
    fi = (
        fa.groupby(["split", "step", "order"])[
            ["observed_hot4", "predicted_hot4", "ratio", "logloss", "KL_bits"]
        ]
        .median()
        .reset_index()
    )
    write(fi, "fluid_summary")
    piv = fa.pivot(
        index=["split", "mouse", "step"], columns="order", values="logloss"
    ).reset_index()
    piv["pairwise_gain"] = piv[1] - piv[2]
    piv["third_gain"] = piv[2] - piv[3]
    piv["fourth_gain"] = piv[3] - piv[4]
    write(piv, "fluid_order_increments")
    # Design power normal paired differences; analytic detection and Monte Carlo TOST under true zero.
    power = []
    NMC = 150000
    for n in [15, 19, 24, 34, 36, 46, 60, 90, 123]:
        df = n - 1
        crit = t.ppf(0.975, df)
        nc = 0.8 * np.sqrt(n)
        det = nct.sf(crit, df, nc) + nct.cdf(-crit, df, nc)
        if not np.isfinite(det):
            det = 1.0 - nct.cdf(crit, df, nc)
        if not np.isfinite(det):
            det = np.mean(
                np.abs(rng.normal(0.8, 1 / np.sqrt(n), NMC))
                * np.sqrt(n)
                / np.sqrt(rng.chisquare(df, NMC) / df)
                > crit
            )
        mean = rng.normal(0, 1 / np.sqrt(n), NMC)
        sd = np.sqrt(rng.chisquare(df, NMC) / df)
        half = t.ppf(0.95, df) * sd / np.sqrt(n)
        eq = np.mean((mean - half > -0.5) & (mean + half < 0.5))
        power.append(dict(n=n, detection_dz_0_8=det, equivalence_margin_0_5=eq, simulation_n=NMC))
    pow = pd.DataFrame(power)
    write(pow, "planned_power")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 260,
        }
    )
    cols = ["#43a4c3", "#246ca6", "#753c97"]
    atl = [68, 200, 360]

    # internal panel-set keys mapped to figure file names
    fig_names = {
        3: "fig_connectome",
        4: "fig_mouse_speed",
        5: "fig_theory_checks",
        6: "fig_rank_adaptive",
        7: "fig_logic",
        8: "fig_stability_transport",
        9: "fig_adaptive_physical",
        10: "fig_causal_design",
    }

    def save(fig, num):
        fig.savefig(F / f"{fig_names[num]}.png", dpi=260, facecolor="white")
        plt.close(fig)

    # figure: structural results
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 6.26), layout="constrained")
    fam_order = ["N1", "N2L", "N2", "N3", "N4"] if (ns.family == "N2L").any() else ["N1", "N2", "N3", "N4"]
    fam_label = {"N2L": "N2", "N2": "N2 short"} if "N2L" in fam_order else {}
    for k, n in enumerate(atl):
        d = ns[ns.n == n].set_index("family").loc[fam_order].reset_index()
        x = np.arange(len(fam_order)) + (k - 1) * 0.18
        axs[0, 0].errorbar(
            x,
            100 * d.delta,
            yerr=[100 * (d.delta - d.lo), 100 * (d.hi - d.delta)],
            fmt="o",
            c=cols[k],
            label=str(n),
            capsize=3,
        )
    axs[0, 0].set(
        xticks=range(len(fam_order)),
        xticklabels=[fam_label.get(f, f) for f in fam_order],
        ylabel="Real − null (percentage points)",
        title="(a) Paired GWTS differences",
    )
    axs[0, 0].legend(title="Regions")
    strict = "N2L" if (z.family == "N2L").any() else "N2"
    for k, n in enumerate(atl):
        d = z[(z.n == n) & (z.family == strict)]
        axs[0, 1].scatter(d.null, d.real, s=10, c=cols[k], alpha=0.65, label=str(n))
    n2v = z[z.family == strict]
    lim = [min(n2v.null.min(), n2v.real.min()) - 0.01, max(n2v.null.max(), n2v.real.max()) + 0.01]
    axs[0, 1].plot(lim, lim, "--", c="gray")
    axs[0, 1].set(
        xlabel="N2 mean GWTS, long chains" if strict == "N2L" else "N2 mean GWTS", ylabel="Real GWTS", title="(b) Strict null, every participant"
    )
    names = [
        "GWTS_product",
        "gain",
        "leverage",
        "weight",
        "resistance",
        "triangle_count",
        "matched",
        "closure",
    ]
    labs = ["Motif", "Gain", "Leverage", "Weight", "Resistance", "Triangles", "Matched", "Closure"]
    for k, n in enumerate(atl):
        d = absum[absum.n == n].set_index("method").loc[names]
        axs[1, 0].bar(
            np.arange(len(names)) + (k - 1) * 0.24,
            100 * d.eff_loss,
            width=0.23,
            color=cols[k],
            label=str(n),
        )
    axs[1, 0].set(
        xticks=range(len(names)),
        xticklabels=labs,
        ylabel="Effective-conductance loss (%)",
        title="(c) 5% edge removal",
    )
    axs[1, 0].tick_params(axis="x", rotation=35)
    for k, n in enumerate(atl):
        d = pr0[(pr0.n == n) & (pr0.selection == "motif")]
        q = d.groupby("probes").eff_rank.median()
        axs[1, 1].plot(q.index, q.values, "o-", c=cols[k], label=str(n))
    axs[1, 1].set(
        xticks=[1, 2, 5],
        xlabel="Source probes",
        ylabel="Spectral participation rank",
        title="(d) Source-conditioned write geometry",
    )
    axs[1, 1].legend(title="Regions")
    save(fig, 3)
    # figure: fluid slices + heldout models + residual
    fig = plt.figure(figsize=(8.4, 5.99), layout="constrained")
    gs = fig.add_gridspec(3, 5, height_ratios=[1.15, 1, 1])
    ax = []
    slices = []
    for f in sorted(a.data.glob("*.nii")):
        ar, h = read_nii(f.read_bytes())
        mask = np.isfinite(ar)
        zz = np.argmax(mask.sum((0, 1)))
        sl = ar[:, :, zz].T
        rr = np.flatnonzero(np.isfinite(sl).any(1))
        cc = np.flatnonzero(np.isfinite(sl).any(0))
        slices.append((f, sl[rr[0] : rr[-1] + 1, cc[0] : cc[-1] + 1]))
    hmax = max(x.shape[0] for _, x in slices)
    wmax = max(x.shape[1] for _, x in slices)
    top = gs[0, :].subgridspec(1, 5, wspace=0.02)
    for k, (f, sl) in enumerate(slices):
        # equal canvas for every mouse so that the five panels have equal size and spacing
        pad = np.full((hmax, wmax), np.nan)
        r0, c0 = (hmax - sl.shape[0]) // 2, (wmax - sl.shape[1]) // 2
        pad[r0 : r0 + sl.shape[0], c0 : c0 + sl.shape[1]] = sl
        A = fig.add_subplot(top[0, k])
        ax.append(A)
        im = A.imshow(
            np.log10(np.maximum(pad, 1e-6)),
            origin="lower",
            cmap="viridis",
            vmin=-3,
            vmax=2,
        )
        A.set_title(("(a) " if k == 0 else "") + f.stem.split("_")[0])
        A.axis("off")
    fig.colorbar(im, ax=ax, label="log₁₀ speed (µm/s)", shrink=0.9)
    A = fig.add_subplot(gs[1:, 0:2])
    B = fig.add_subplot(gs[1:, 2:])
    cl = ["#777", "#1a847b", "#c56d26", "#713b91"]
    for k, split in enumerate(["spatial", "mouse_out"]):
        for order in [1, 2, 3, 4]:
            v = fi[(fi.split == split) & (fi.order == order)]
            A.plot(
                v.step * 100,
                v.logloss,
                "o-" if split == "spatial" else "s--",
                c=cl[order - 1],
                alpha=0.9,
            )
        for order in [2, 3, 4]:
            v = fi[(fi.split == split) & (fi.order == order)]
            B.plot(
                v.step * 100,
                v.ratio,
                "o-" if split == "spatial" else "s--",
                c=cl[order - 1],
                label=f"Order {order}, " + ("block" if k == 0 else "mouse"),
            )
    A.set(
        xlabel="Square side (µm)",
        ylabel="Test cross entropy (bits/pattern)",
        title="(b) Held-out full-pattern prediction",
    )
    from matplotlib.lines import Line2D

    hh = [
        Line2D([], [], color=cl[o - 1], marker="o", lw=1.5, label=f"Order {o}")
        for o in [1, 2, 3, 4]
    ]
    hh += [
        Line2D([], [], color="0.35", ls="-", marker="o", label="Block"),
        Line2D([], [], color="0.35", ls="--", marker="s", label="Mouse out"),
    ]
    A.set_ylim(top=3.75)
    A.legend(handles=hh, ncol=3, fontsize=7.5, frameon=False, loc="upper left")
    B.axhline(1, ls="--", c="gray")
    B.set(
        xlabel="Square side (µm)",
        ylabel="Observed / predicted all-high",
        title="(c) Signed higher-order residual",
    )
    B.legend(ncol=1)
    save(fig, 4)
    # figure: theorem checks, compact strip
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.6), layout="constrained")
    x = np.linspace(0, 1, 500)
    axs[0].plot(x, x * np.sqrt(1 - x), color="#168a82")
    axs[0].axvline(2 / 3, ls="--", c="gray")
    axs[0].set(xlabel="Leverage", ylabel="Normalized gain", title="(a) Unit-dipole gain")
    for C, mark in [(0, "o"), (1, "s")]:
        d = co[(co.compliance == C) & (co.period == 20)]
        axs[1].loglog(d.amp, np.maximum(d.odd_norm, 1e-18), mark + "-", label=f"C={C}")
    axs[1].set(
        xlabel="Modulation amplitude", ylabel="Orientation-odd mean", title="(b) Pump example"
    )
    amps = sorted(co[co.period == 20].amp.unique())
    axs[1].set_xticks(amps, [f"{v:g}" for v in amps])
    axs[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[1].legend()
    for r in [1, 5, 20]:
        axs[2].plot(
            np.logspace(-2, 3, 100),
            r / 2 * np.log2(1 + np.logspace(-2, 3, 100) / r),
            label=f"r={r}",
        )
    axs[2].set(
        xscale="log",
        xlabel="Total SNR bound",
        ylabel="Bits per observation",
        title="(c) Gaussian readout bound",
    )
    axs[2].legend()
    save(fig, 5)
    # figure: rank and memory
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.4), layout="constrained")
    axs[0].scatter(th.predicted_rank, th["rank"], s=8, c="#168a82", alpha=0.5)
    x = [0, th.predicted_rank.max()]
    axs[0].plot(x, x, "--", c="gray")
    axs[0].set(
        xlabel="Cographic potential rank", ylabel="Computed rank", title="(a) Topology, 300 trials"
    )
    for k, n in enumerate(atl):
        v = prs[(prs.n == n) & (prs.selection == "motif")]
        axs[1].plot(v.probes, v.eff_rank, "o-", color=cols[k], label=str(n))
    axs[1].set(xticks=[1, 2, 5], xlabel="Probes", ylabel="Effective rank", title="(b) Anisotropy")
    axs[1].legend()
    for ok, marker in [(False, "x"), (True, "o")]:
        d = ad[ad.distinct_final_states == ok]
        axs[2].scatter(
            d.elasticity,
            d.attractor_gap,
            s=35,
            marker=marker,
            label="Two endpoints" if ok else "One endpoint",
        )
    axs[2].axvline(1, ls="--", color="gray")
    axs[2].set(
        xlabel="Local elasticity",
        ylabel="Endpoint conductance gap",
        title="(c) Instability ≠ bistability",
    )
    axs[2].legend()
    save(fig, 6)
    # figure: logic and feedback traces
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 5.9), layout="constrained")
    for op, d in lg.groupby("operation"):
        axs[0, 0].plot(d.noise, 100 * d.error_rate, "o-", label=op)
    axs[0, 0].axvline(0.03, color="gray", ls="--")
    axs[0, 0].set(
        xlabel="Bounded noise", ylabel="Band errors (%)", title="(a) 8,000 trials per operation"
    )
    axs[0, 0].legend()
    axs[0, 1].plot(sr.t, sr.Q, label="Q")
    axs[0, 1].plot(sr.t, sr.Qbar, label="Q̄")
    axs[0, 1].plot(sr.t, 1 - sr.set_n, ls=":", label="Set pulse")
    axs[0, 1].plot(sr.t, 1 - sr.reset_n, ls=":", label="Reset pulse")
    axs[0, 1].set(xlabel="Dimensionless time", title="(b) SR latch", ylim=(-0.05, 1.05))
    axs[0, 1].legend(ncol=2)
    axs[1, 0].step(dl.t, dl.D, label="D", where="post", alpha=0.6)
    axs[1, 0].step(dl.t, dl.E, label="Enable", where="post", alpha=0.6)
    axs[1, 0].plot(dl.t, dl.Q, label="Q", lw=2)
    axs[1, 0].set(xlabel="Dimensionless time", title="(c) Gated D latch")
    axs[1, 0].legend()
    dd = ri[ri.t > 60]
    axs[1, 1].plot(dd.t, dd.y1, label="1")
    axs[1, 1].plot(dd.t, dd.y2, label="2")
    axs[1, 1].plot(dd.t, dd.y3, label="3")
    axs[1, 1].set(xlabel="Dimensionless time", title="(d) Three-stage inverter ring")
    axs[1, 1].legend()
    save(fig, 7)
    # figure: stability and time
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 3.1), layout="constrained")
    axs[0].scatter(st.loop_ratio, st.real_eig, s=8, c="#367eaa")
    axs[0].axvline(1, ls="--", c="gray")
    axs[0].axhline(0, ls=":", c="gray")
    axs[0].set(
        xlabel="Loop gain / decay product", ylabel="Max Re(eigenvalue)", title="(a) Sampled systems"
    )
    d = st[st.bound > 0]
    axs[1].scatter(d.bound, -d.real_eig, s=9, c="#168a82")
    x = [0, max(d.bound.max(), (-d.real_eig).max())]
    axs[1].plot(x, x, "--", c="gray")
    axs[1].set(
        xlabel="Guaranteed decay rate",
        ylabel="Linear asymptotic decay",
        title="(b) Sufficient bound",
    )
    for nm, marker in [("median", "o"), ("p90", "s"), ("p99", "^"), ("max", "x")]:
        axs[2].plot(range(1, 6), 100 / speed[nm], marker + "-", label=nm)
    axs[2].axhline(0.001, ls="--", c="gray")
    axs[2].set(
        yscale="log",
        xticks=range(1, 6),
        xlabel="Mouse",
        ylabel="100 µm advection time (s)",
        title="(c) 100 µm advection times",
    )
    axs[2].legend()
    save(fig, 8)
    # figure: adaptive protocol and physical estimates
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 3), layout="constrained")
    axs[0].plot(me.t, me.g1, label="g₁")
    axs[0].plot(me.t, me.g2, label="g₂")
    axs[0].axvspan(20, 40, alpha=0.12, color="blue")
    axs[0].axvspan(85, 105, alpha=0.12, color="blue")
    axs[0].axvline(150, ls="--", c="gray")
    axs[0].set(
        xlabel="Dimensionless time", ylabel="Conductance", title="(a) Imposed pulses / reset"
    )
    axs[0].legend()
    kb = 1.380649e-23
    T = 310.15
    mu = 0.69e-3
    L = 100e-6
    for nm, marker in [("median", "o"), ("p90", "s"), ("p99", "^"), ("max", "x")]:
        u = speed[nm] * 1e-6
        energy = mu * u * L**2 / (kb * T * np.log(2))
        axs[1].scatter(100 / speed[nm], energy, marker=marker, label=nm)
        axs[2].scatter(speed[nm], speed[nm] * 100 / 390, marker=marker, label=nm)
    axs[1].set(
        xscale="log",
        yscale="log",
        xlabel="Advection time (s)",
        ylabel="Viscous scale / kBT ln 2",
        title="(b) Geometry-dependent scale",
    )
    axs[1].legend()
    axs[2].axhline(1, ls="--", c="gray")
    axs[2].set(
        xscale="log",
        yscale="log",
        xlabel="Speed (µm/s)",
        ylabel="Ion Péclet (D*=390 µm²/s)",
        title="(c) Advection vs diffusion",
    )
    save(fig, 9)
    # figure: proposed design and simulated planning
    fig, axs = plt.subplots(
        1, 2, figsize=(8.4, 5.1), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]}
    )
    ax = axs[0]
    ax.axis("off")
    ax.set_title("(a) Proposed causal contrast")
    boxes = [
        ("Randomize sensory pattern and spatial flow", 0.84),
        ("Write; measure flow, neural state, oxygen", 0.65),
        ("Hold; verify neural silencing / carry-over", 0.46),
        ("Probe; decode held-out compositional task", 0.27),
        ("Compare flexible H1 vs H2; mediator intervention", 0.08),
    ]
    for i, (v, y) in enumerate(boxes):
        ax.text(
            0.5,
            y,
            v,
            ha="center",
            va="center",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=.6", fc="#e7f2f5", ec="#478bad"),
            transform=ax.transAxes,
        )
        if i < 4:
            ax.annotate(
                "",
                xy=(0.5, y - 0.15),
                xytext=(0.5, y - 0.07),
                xycoords="axes fraction",
                arrowprops={"arrowstyle": "->", "color": "#555"},
            )
    ax = axs[1]
    ax.plot(pow.n, pow.detection_dz_0_8, "o-", label="Detection, dz=0.8")
    ax.plot(pow.n, pow.equivalence_margin_0_5, "s-", label="TOST, ±0.5 SD")
    ax.axhline(0.9, color="gray", ls="--")
    ax.set(
        xlabel="Animals (paired design)",
        ylabel="Power under stylized assumptions",
        ylim=(0, 1.03),
        title="(b) Conditional power planning",
    )
    ax.legend(loc="lower right")
    save(fig, 10)
    print(ns.to_string(index=False))
    print(dg.to_string(index=False))
    print(fi.to_string(index=False))
    print(pow.to_string(index=False))


if __name__ == "__main__":
    main()
