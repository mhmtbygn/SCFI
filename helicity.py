"""Signed helicity test of passive Darcy transport on the MR-AIV front-tracking velocity fields.

For any steady isotropic Darcy flow u = -k grad p with scalar k > 0, u . curl u = 0 at every point.
The normalised helicity c = u . curl u / (|u| |curl u|) is a pseudoscalar, so under passive transport
plus mirror-symmetric (achiral) noise its spatial mean has expectation zero. The test
statistic is the mean of c over the valid voxels of the retained blocks (blocks with at least a tenth
of their voxels valid, after trimming the partial edge blocks); its standard error comes from a spatial block bootstrap.
The mask, finite differences and smoothing can break the symmetry, so size and power are checked
on synthetic fields. A regional max-|z| statistic over eight octants, calibrated by a
studentised block bootstrap, covers helicity whose sign differs between regions.

The prespecified primary analysis is the global test at 1-voxel Gaussian smoothing with 12-voxel
(1.2 mm) blocks, combined across the five mice by Fisher's method. Smoothing widths 0 and 2 voxels
and block sizes 8 and 16 voxels are sensitivity analyses. The unsigned median |c| is reported
descriptively beside a noise-free passive reference.

Size and power are estimated on synthetic fields that have the measured smoothed speed, the direction
of the gradient of a smooth random potential and noise with the spatial power spectrum of the measured
high-frequency residual, to which a Beltrami (ABC) component of a fixed fraction of the local speed is
added: right-handed at wavelengths 0.5, 1 and 2 mm, and with opposite handedness in the two halves of
the field (mixed chirality) at 1 mm.

Input: Data.zip of the MR-AIV record (Zenodo 10.5281/zenodo.15345392), which holds
Data/Real_Data/M1..M5/Front_Tracking.mat. Outputs: helicity_test.csv, helicity_power.csv,
helicity_summary.csv.
"""

import argparse, hashlib, io, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np, pandas as pd, scipy, scipy.io
from scipy.ndimage import gaussian_filter
from scipy.stats import chi2, norm

H = 0.1  # grid spacing in mm
DATA_SHA256 = "7e826173cafb3a303174d2d39aaa32bc8bf76ba392bf64999b3cf7fe62066719"
SMOOTH = (0, 1, 2)
BLOCKS = (8, 12, 16)
PRIMARY_SMOOTH, PRIMARY_BLOCK = 1, 12
N_BOOT = 2000
N_CLEAN = 20
N_SIM = 40
FRACTIONS = (0.05, 0.1, 0.25)
CONDITIONS = (("right", 0.5), ("right", 1.0), ("right", 2.0), ("mixed", 1.0))


def grid_field(X):
    ijk = [np.round(X[:, c] / H).astype(int) for c in range(3)]
    ijk = [a - a.min() + 1 for a in ijk]  # one NaN voxel of padding on every side
    V = np.full(tuple(a.max() + 2 for a in ijk) + (3,), np.nan)
    V[ijk[0], ijk[1], ijk[2]] = X[:, 3:6]
    return V


def smooth(V, sigma):
    if sigma == 0:
        return V
    mask = np.isfinite(V[..., 0])
    Vf = np.where(mask[..., None], V, 0.0)
    w = gaussian_filter(mask.astype(float), sigma)
    Vs = np.stack([gaussian_filter(Vf[..., i], sigma) for i in range(3)], -1)
    Vs = Vs / np.maximum(w, 1e-9)[..., None]
    Vs[~mask] = np.nan
    return Vs


def signed_cos(V):
    """Normalised helicity at voxels whose six neighbours are valid (NaN elsewhere)."""
    d = lambda F, ax: (np.roll(F, -1, ax) - np.roll(F, 1, ax)) / (2 * H)
    u, v, w = V[..., 0], V[..., 1], V[..., 2]
    cx, cy, cz = d(w, 1) - d(v, 2), d(u, 2) - d(w, 0), d(v, 0) - d(u, 1)
    ok = np.isfinite(u)
    for ax in range(3):
        for s in (-1, 1):
            ok &= np.isfinite(np.roll(u, s, ax))
    nv = np.sqrt(u**2 + v**2 + w**2)
    nc = np.sqrt(cx**2 + cy**2 + cz**2)
    c = (u * cx + v * cy + w * cz) / (nv * nc + 1e-30)
    c[~ok] = np.nan
    return c


def block_sums(c, B, centre):
    """Sum and count of c in each B^3 block with at least B^3/10 valid voxels, and its octant."""
    ok = np.isfinite(c)
    cz = np.where(ok, c, 0.0)
    shp = [s // B * B for s in c.shape]
    cz, ok = cz[: shp[0], : shp[1], : shp[2]], ok[: shp[0], : shp[1], : shp[2]]
    r = lambda A: A.reshape(shp[0] // B, B, shp[1] // B, B, shp[2] // B, B).sum((1, 3, 5))
    s, m = r(cz), r(ok.astype(float))
    keep = m >= B**3 / 10
    idx = np.argwhere(keep)
    mid = (idx + 0.5) * B
    octant = (mid[:, 0] >= centre[0]) * 4 + (mid[:, 1] >= centre[1]) * 2 + (mid[:, 2] >= centre[2])
    return s[keep], m[keep], octant


def block_test(rng, c, B, centre):
    """Global studentised test and regional max-|z| test of a zero mean signed helicity."""
    s, m, octant = block_sums(c, B, centre)
    est = s.sum() / m.sum()
    I = rng.integers(0, len(s), (N_BOOT, len(s)))
    boot = s[I].sum(1) / m[I].sum(1)
    se = boot.std(ddof=1)
    z = est / se
    regs = [r for r in range(8) if (octant == r).sum() >= 5]
    zr, dev = [], []
    for r in regs:
        sr, mr = s[octant == r], m[octant == r]
        er = sr.sum() / mr.sum()
        J = rng.integers(0, len(sr), (N_BOOT, len(sr)))
        br = sr[J].sum(1) / mr[J].sum(1)
        ser = br.std(ddof=1)
        zr.append(er / ser)
        dev.append(np.abs(br - er) / ser)
    T = float(np.max(np.abs(zr)))
    Tb = np.max(np.array(dev), 0)
    return dict(
        blocks=int(len(s)),
        signed_mean=float(est),
        se=float(se),
        z=float(z),
        p=float(2 * norm.sf(abs(z))),
        regions=len(regs),
        regional_max_z=T,
        p_regional=float((1 + (Tb >= T).sum()) / (N_BOOT + 1)),
    )


def spectral_noise(rng, R, mask):
    """Achiral noise with the amplitude spectrum of each residual component, rescaled to its masked SD."""
    out = np.full(R.shape, np.nan)
    for c in range(3):
        r = np.where(mask, R[..., c], 0.0)
        amp = np.abs(np.fft.rfftn(r))
        ph = np.angle(np.fft.rfftn(rng.normal(size=r.shape)))
        y = np.fft.irfftn(amp * np.exp(1j * ph), s=r.shape)
        y = y / max(y[mask].std(), 1e-30) * R[..., c][mask].std()
        out[..., c] = np.where(mask, y, np.nan)
    return out


def passive(rng, sp, mask):
    phi = gaussian_filter(rng.normal(size=mask.shape), 4)
    g = np.stack(np.gradient(phi, H), -1)
    P = sp[..., None] * g / np.maximum(np.linalg.norm(g, axis=-1), 1e-12)[..., None]
    P[~mask] = np.nan
    return P


def beltrami(rng, shape, wavelength_mm):
    """Unit-normalised ABC field; curl B = k B, so a negative wavelength gives left-handed helicity."""
    k = 2 * np.pi / wavelength_mm
    X, Y, Z = np.meshgrid(*[np.arange(s) * H for s in shape[:3]], indexing="ij")
    a, b, c = rng.uniform(0, 2 * np.pi, 3)
    u = np.sin(k * Z + a) + np.cos(k * Y + b)
    v = np.sin(k * X + c) + np.cos(k * Z + a)
    w = np.sin(k * Y + b) + np.cos(k * X + c)
    Bf = np.stack([u, v, w], -1)
    return Bf / np.maximum(np.linalg.norm(Bf, axis=-1), 1e-12)[..., None]


def analyse_mouse(args):
    path, mi = args
    zf = zipfile.ZipFile(path)
    M = scipy.io.loadmat(io.BytesIO(zf.read(f"Data/Real_Data/M{mi}/Front_Tracking.mat")))
    V = grid_field(M["mat_v"].astype(float))
    mask = np.isfinite(V[..., 0])
    centre = np.median(np.argwhere(mask), 0)
    Vs = smooth(V, 1.0)
    R = V - Vs  # high-frequency residual, used only to shape the noise of the synthetic fields
    sp = np.linalg.norm(Vs, axis=-1)
    nsr = float(np.median(np.linalg.norm(R, axis=-1)[mask] / np.maximum(sp[mask], 1e-12)))
    rng = np.random.default_rng(314159 + mi)
    clean = {s: [] for s in SMOOTH}
    for _ in range(N_CLEAN):
        P = passive(rng, sp, mask)
        for s in SMOOTH:
            clean[s].append(np.nanmedian(np.abs(signed_cos(smooth(P, s)))))
    test = []
    for s in SMOOTH:
        c = signed_cos(smooth(V, s))
        for B in BLOCKS:
            row = dict(mouse=f"M{mi}", smoothing_vox=s, block_vox=B, voxels=int(np.isfinite(c).sum()),
                       voxels_tested=int(block_sums(c, B, centre)[1].sum()))
            row.update(block_test(rng, c, B, centre))
            row.update(
                unsigned_median=float(np.nanmedian(np.abs(c))),
                noise_free_unsigned_median=float(np.median(clean[s])),
                noise_to_signal=nsr,
                primary=(s == PRIMARY_SMOOTH and B == PRIMARY_BLOCK),
            )
            test.append(row)
    half = (np.arange(mask.shape[0]) >= centre[0])[:, None, None, None]
    power = []
    conds = [("none", 0.0, 0.0)] + [(h, lam, f) for h, lam in CONDITIONS for f in FRACTIONS]
    for h, lam, f in conds:
        hits_g = hits_r = 0
        for _ in range(N_SIM):
            Z = passive(rng, sp, mask) + spectral_noise(rng, R, mask)
            if f > 0:
                Bt = beltrami(rng, V.shape, lam)
                if h == "mixed":
                    Bt = np.where(half, beltrami(rng, V.shape, -lam), Bt)
                Z = Z + f * sp[..., None] * Bt
            Z[~mask] = np.nan
            res = block_test(rng, signed_cos(smooth(Z, PRIMARY_SMOOTH)), PRIMARY_BLOCK, centre)
            hits_g += res["p"] < 0.05
            hits_r += res["p_regional"] < 0.05
        power.append(
            dict(
                mouse=f"M{mi}",
                chirality=h,
                wavelength_mm=lam,
                fraction=f,
                reject_global=hits_g / N_SIM,
                reject_regional=hits_r / N_SIM,
                n=N_SIM,
            )
        )
    return test, power


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frontdata", type=Path, required=True, help="Data.zip of the MR-AIV record")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    h = hashlib.sha256()
    with open(a.frontdata, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    if h.hexdigest() != DATA_SHA256:
        raise SystemExit(f"Unexpected SHA-256 for {a.frontdata}: {h.hexdigest()}")
    with ProcessPoolExecutor(a.workers) as ex:
        out = list(ex.map(analyse_mouse, [(str(a.frontdata), mi) for mi in range(1, 6)]))
    test = pd.DataFrame([r for t, _ in out for r in t])
    power = pd.DataFrame([r for _, pw in out for r in pw])
    summ = []
    for (s, B), q in test.groupby(["smoothing_vox", "block_vox"]):
        stat = float(-2 * np.log(q.p).sum())
        stat_r = float(-2 * np.log(q.p_regional).sum())
        summ.append(
            dict(
                smoothing_vox=s,
                block_vox=B,
                mice=len(q),
                fisher_chi2=stat,
                fisher_p=float(chi2.sf(stat, 2 * len(q))),
                fisher_chi2_regional=stat_r,
                fisher_p_regional=float(chi2.sf(stat_r, 2 * len(q))),
                stouffer_z=float(q.z.sum() / np.sqrt(len(q))),
                primary=(s == PRIMARY_SMOOTH and B == PRIMARY_BLOCK),
            )
        )
    a.out.mkdir(parents=True, exist_ok=True)
    for df, name in [(test, "helicity_test.csv"), (power, "helicity_power.csv"), (pd.DataFrame(summ), "helicity_summary.csv")]:
        df["numpy"], df["scipy"] = np.__version__, scipy.__version__
        df.to_csv(a.out / name, index=False)


if __name__ == "__main__":
    main()
