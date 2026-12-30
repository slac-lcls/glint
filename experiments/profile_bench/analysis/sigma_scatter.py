"""Do the integrators' sigmas match the scatter of repeated observations?

For each arm, every observation of a unique reflection (Bijvoet mates kept apart) with at least
``--min-mult`` observations gets the normalised deviation

    delta_i = (I_i - <I>_h) / sqrt(v_i),   v_i = (1 - 2/n_h) sigma_i^2 + sum_j sigma_j^2 / n_h^2

where <I>_h is the unweighted mean of the n_h observations and v_i is the variance of I_i - <I>_h
when the sigma_j are the true standard errors. Then var(delta) = 1 also when the sigmas of one
reflection differ (with equal sigmas v_i reduces to sigma^2 (n_h - 1) / n_h). In still-shot data the observations of one reflection also differ by
partiality and per-frame scale, a spread proportional to <I>, so rms(delta) rises above 1 with
intensity whatever the integrator does. The weak end is where counting noise dominates and the
sigma's scale can be read off. The table bins by <I>_h / median(sigma_h), and the fit is the usual
error model

    var(I_i - <I>_h) = a^2 (sigma_i^2 + (b <I>_h)^2)

by least squares on the binned variances: a is the factor the sigmas are off by, b the fractional
spread that partiality and scaling add. delta is unit-free, so arms in ADU and in photons compare.

    python sigma_scatter.py --work WORK --arms box,profile,crystfel --sg 'P 43 21 2' -o out.json
"""
import argparse
import glob
import json
import os

import gemmi
import numpy as np
import reciprocalspaceship as rs


def read_stream(path, max_chunks=None):
    """(h, k, l, I, sigma) of every reflection in the first max_chunks indexed lattices."""
    lines, chunk, inref = [], -1, False
    with open(path) as f:
        for ln in f:
            if ln.startswith("Reflections measured after indexing"):
                chunk += 1
                if max_chunks and chunk >= max_chunks:
                    break
                inref = True
                next(f)
            elif ln.startswith("End of reflections"):
                inref = False
            elif inref:
                lines.append(ln)
    if not lines:
        return np.zeros((0, 5))
    return np.loadtxt(lines, usecols=(0, 1, 2, 3, 4), ndmin=2)


def reindex(H, op):
    basis = {"h": np.array([1, 0, 0]), "k": np.array([0, 1, 0]), "l": np.array([0, 0, 1])}
    M = np.array([eval(t, {"__builtins__": {}}, basis) for t in op.replace(" ", "").split(",")])
    return H @ M.T


def analyse(x, sg, cell, dmin, min_mult, nbin):
    H = reindex(x[:, :3].astype(int), args.reindex)
    I, s = x[:, 3], x[:, 4]
    ok = (s > 0) & np.isfinite(I) & np.isfinite(s) & (cell.calculate_d_array(H) >= dmin)
    H, I, s = H[ok], I[ok], s[ok]
    Ha, isym = rs.utils.hkl_to_asu(H, sg)
    Ha = Ha.astype(np.int64)
    key = (((Ha[:, 0] + 512) * 1024 + (Ha[:, 1] + 512)) * 1024 + (Ha[:, 2] + 512)) * 2 + (isym % 2)
    u, inv, n = np.unique(key, return_inverse=True, return_counts=True)
    mean = np.bincount(inv, I) / n
    msig = np.zeros(len(u))
    order = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.cumsum(n)[:-1]]
    msig = np.array([np.median(s[order[a:a + c]]) for a, c in zip(starts, n)]) if len(u) < 3e6 else \
        np.bincount(inv, s) / n
    m = n[inv] >= min_mult
    corr = np.sqrt(n[inv] / (n[inv] - 1.0))
    dev = (I - mean[inv]) * corr
    # var(I_i - <I>_h) for independent errors sigma_j: normalise each residual by its own variance
    v = (1 - 2.0 / n[inv]) * s ** 2 + (np.bincount(inv, s ** 2) / n ** 2)[inv]
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = (I - mean[inv]) / np.sqrt(v)
    snr = (mean / msig)[inv]
    m &= np.isfinite(delta)
    dev, delta, snr, s, mI = dev[m], delta[m], snr[m], s[m], mean[inv][m]
    edges = np.r_[-np.inf, np.quantile(snr, np.linspace(0, 1, nbin + 1)[1:-1]), np.inf]
    b = np.clip(np.searchsorted(edges, snr, side="right") - 1, 0, nbin - 1)
    rows, V, S2, M2 = [], [], [], []
    for k in range(nbin):
        q = b == k
        if q.sum() < 50:
            continue
        v, s2, m2 = float(np.mean(dev[q] ** 2)), float(np.mean(s[q] ** 2)), float(np.mean(mI[q] ** 2))
        V.append(v); S2.append(s2); M2.append(m2)
        rows.append(dict(snr_lo=float(np.min(snr[q])), snr_hi=float(np.max(snr[q])), n=int(q.sum()),
                         rms_delta=float(np.sqrt(np.mean(delta[q] ** 2))),
                         mad_delta=float(1.4826 * np.median(np.abs(delta[q] - np.median(delta[q])))),
                         rms_dev_over_rms_sigma=float(np.sqrt(v / s2))))
    V, S2, M2 = map(np.array, (V, S2, M2))
    # V = a^2 S2 + (a b)^2 M2, linear in (a^2, a^2 b^2); relative residuals so every bin counts
    A = np.stack([S2, M2], 1) / V[:, None]
    coef, *_ = np.linalg.lstsq(A, np.ones_like(V), rcond=None)
    a2, ab2 = coef
    a = float(np.sqrt(max(a2, 0)))
    return dict(n_obs=int(m.sum()), n_unique=int((n >= min_mult).sum()),
                mean_mult=float(n[n >= min_mult].mean()), bins=rows,
                error_model=dict(a=a, b=float(np.sqrt(max(ab2, 0)) / a) if a > 0 else None))


ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--arms", default="box,profile,crystfel")
ap.add_argument("--cell", nargs=6, type=float, required=True)
ap.add_argument("--sg", required=True)
ap.add_argument("--reindex", default="h,k,l")
ap.add_argument("--dmin", type=float, required=True)
ap.add_argument("--max-chunks", type=int, default=300, help="per run")
ap.add_argument("--min-mult", type=int, default=4)
ap.add_argument("--nbin", type=int, default=12)
ap.add_argument("-o", "--out", required=True)
args = ap.parse_args()
sg, cell = gemmi.SpaceGroup(args.sg), gemmi.UnitCell(*args.cell)
out = {"work": args.work, "max_chunks_per_run": args.max_chunks, "min_mult": args.min_mult}
for arm in args.arms.split(","):
    files = sorted(glob.glob(f"{args.work}/streams/{arm}/*.stream"))
    x = np.concatenate([read_stream(f, args.max_chunks) for f in files])
    out[arm] = analyse(x, sg, cell, args.dmin, args.min_mult, args.nbin)
    out[arm]["n_runs"] = len(files)
    em = out[arm]["error_model"]
    fmt = lambda v: "undefined" if v is None else f"{v:.3f}"   # b is None when the fit gives a^2 <= 0
    print(f"{arm}: {out[arm]['n_obs']} obs, {out[arm]['n_unique']} unique, a={fmt(em['a'])} b={fmt(em['b'])}")
    for r in out[arm]["bins"]:
        print(f"   <I>/sig {r['snr_lo']:8.2f}..{r['snr_hi']:8.2f}  n={r['n']:8d}  rms(delta)={r['rms_delta']:6.3f}"
              f"  mad(delta)={r['mad_delta']:6.3f}")
json.dump(out, open(args.out, "w"), indent=1)
