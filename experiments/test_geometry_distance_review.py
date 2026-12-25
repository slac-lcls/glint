"""Detector distance and geometry: four defects from an adversarial review of merged PRs.

1. clen (#291, #84). The --peaks route (glint.geom) and the --images route (glint.lute_bridge) read one
   .geom at different distances. --images read a bare number above 10 as mm and a bare HDF5 value of 10
   or less as metres, deciding per event, so an encoder scan crossing 10 mm changed units mid-run.
   --peaks read a bare number as metres and refused `0.12 m` / `120 mm` as "an HDF5 path". CrystFEL
   (libcrystfel datatemplate.c, im_get_length / create_detgeom) reads a bare number as metres, a bare
   HDF5 value as mm, and honours m / mm after either. Both routes now call one reader with that rule;
   a bare number above 10 (CrystFEL: that many metres) is refused with a message saying how to write it.
2. geom_coords._vec (#84) returned (0, 0, 0) for bare-axis directions ('x', '-y'), the form GLINT's own
   stream header writes, so every pixel of such a panel sat on its corner. It now uses glint.geom._vec.
3. GeomRefiner with gamma < 1 (#55) kept the right-hand side b after a solve, so the next solve applied
   most of the step again: a static offset overshot by ~30% and rang.
4. GeomRefiner's beam shift (#55) was one shift in data-array fs/ss for every panel. On quadrants rotated
   0/90/180/270 degrees a lab shift is +fs on one panel and -fs on the opposite one, so the fit cancelled.

The --integrate stream header (#88, #233) is checked in test_xtc_integrate_wavelength.py, which runs the
real xtc route. NumPy and h5py only. Plain script: prints ok/FAIL and exits non-zero on any failure.
"""
import os
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "xtc_bridge"))

import glint.geom as G                                   # noqa: E402
import glint.lute_bridge as LB                           # noqa: E402
from glint.predict import panels_from_geom, predict_spots, project_q   # noqa: E402
from glint.geom_refine import GeomRefiner, refine_geometry             # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail != "" else ""))
    if not ok:
        FAILS.append(name)


def raises(fn):
    try:
        fn()
    except ValueError as e:
        return True, str(e)
    except Exception as e:                                   # anything else is not the refusal asked for
        return False, f"{type(e).__name__}: {e}"
    return False, "no error raised"


N, RES, EV = 256, 5000.0, 9500.0
WL = 12398.42 / EV


def geom(d, clen_line, name="g.geom"):
    t = (f"photon_energy = {EV}\nres = {RES}\ncoffset = 0.0\ndata = /entry_1/data_1/data\n{clen_line}\n"
         f"p0/min_fs = 0\np0/max_fs = {N - 1}\np0/min_ss = 0\np0/max_ss = {N - 1}\n"
         f"p0/corner_x = {-N // 2}\np0/corner_y = {-N // 2}\np0/fs = +1.0x +0.0y\np0/ss = +0.0x +1.0y\n")
    path = os.path.join(d, name)
    Path(path).write_text(t)
    return path


def test_clen_routes_agree(d):
    print("\n[clen] --peaks and --images read one .geom at one distance, CrystFEL's")
    pk = np.array([[30.0, 40.0], [200.0, 90.0], [128.0, 250.0]])
    cxi = os.path.join(d, "run.cxi")
    with h5py.File(cxi, "w") as f:
        f["/entry_1/data_1/data"] = np.zeros((3, N, N), np.float32)
        f["/LCLS/enc"] = np.array([-8.0, 4.5, 120.0])          # mm, as CrystFEL reads a bare HDF5 value
    for line, want in (("clen = 0.12", 0.12), ("clen = 0.12 m", 0.12), ("clen = 120 mm", 0.12),
                       ("clen = 8", 8.0)):
        g = geom(d, line)
        try:
            z_peaks = G.peaks_to_q(pk, G.parse_geom(g), WL)
            pans, clen_p = panels_from_geom(G.parse_geom(g))
            panels, glob = LB.parse_geom(g)
            clen_i = LB.resolve_clen_m(LB.clen_spec_of(panels, glob, g), None, 0, geom_path=g, panels=panels)
            z_images = LB.peaks_to_q(pk[:, 0], pk[:, 1], panels, clen_i, WL)
            ok = (abs(clen_p - want) < 1e-12 and abs(clen_i - want) < 1e-12
                  and np.allclose(z_peaks, z_images, rtol=0, atol=1e-12))
            check(f"`{line}`: --peaks {clen_p:g} m, --images {clen_i:g} m, same q", ok, (clen_p, clen_i))
        except ValueError as e:
            check(f"`{line}`: read on both routes", False, e)
    for line in ("clen = 120", "clen = -450", "clen = 12 cm"):
        g = geom(d, line)
        a = raises(lambda: G.peaks_to_q(pk, G.parse_geom(g), WL))
        b = raises(lambda: panels_from_geom(G.parse_geom(g)))
        c = raises(lambda: LB.frames_from_cxi(cxi, g, peakfinder="stored"))
        check(f"`{line}` refused on --peaks indexing, --peaks prediction and --images", a[0] and b[0] and c[0],
              (a[1][:90], c[1][:90]))
    a = raises(lambda: G.peaks_to_q(pk, G.parse_geom(geom(d, "clen = 120")), WL))[1]
    check("the bare-number refusal says how to write it", "120 mm" in a and "0.12 m" in a, a[:160])
    a = raises(lambda: G.peaks_to_q(pk, G.parse_geom(geom(d, "clen = 0.12 m")), WL))
    check("--peaks no longer calls `0.12 m` an HDF5 path", not a[0], a[1][:100])
    a = raises(lambda: G.peaks_to_q(pk, G.parse_geom(geom(d, "clen = /LCLS/enc")), WL))[1]
    check("--peaks still refuses an HDF5 path, and says so", "HDF5 path" in a, a[:100])
    # a bare HDF5 value is mm for every event, whatever its size (it was metres at 10 or less)
    g = geom(d, "clen = /LCLS/enc")
    panels, glob = LB.parse_geom(g)
    with h5py.File(cxi, "r") as f:
        got = [LB.resolve_clen_m("/LCLS/enc", f, i, geom_path=g) for i in range(3)]
        mm_m = [LB.resolve_clen_m("/LCLS/enc m", f, i, geom_path=g) for i in range(3)]
    check("bare HDF5 clen read as mm on every event, -8 / 4.5 / 120 -> -0.008 / 0.0045 / 0.12 m",
          np.allclose(got, [-0.008, 0.0045, 0.12], rtol=0, atol=1e-15), got)
    check("an HDF5 clen with the unit m is metres", np.allclose(mm_m, [-8.0, 4.5, 120.0]), mm_m)
    # ...so a dataset that holds METRES would read 1000x short. With the panels known, a bare HDF5 clen
    # whose clen + coffset lands under 10 mm is refused and the message says how to write the unit.
    with h5py.File(cxi, "r") as f:
        short = [raises(lambda i=i: LB.resolve_clen_m("/LCLS/enc", f, i, geom_path=g, panels=panels))
                 for i in range(3)]
        far = [dict(p, coffset=0.1) for p in panels]                   # coffset carries the distance
        enc = [raises(lambda i=i: LB.resolve_clen_m("/LCLS/enc", f, i, geom_path=g, panels=far))
               for i in range(3)]
        stated = [raises(lambda i=i, u=u: LB.resolve_clen_m(f"/LCLS/enc {u}", f, i, geom_path=g, panels=panels))
                  for i in range(1, 3) for u in ("m", "mm")]
    check("bare HDF5 clen at 4.5 mm (and -8 mm) with coffset 0 is refused; 120 mm is read",
          short[0][0] and short[1][0] and not short[2][0], [r[1][:80] for r in short])
    check("the refusal names both ways to write the unit",
          "`clen = /LCLS/enc m`" in short[1][1] and "`clen = /LCLS/enc mm`" in short[1][1], short[1][1][:240])
    check("an encoder near 0 with coffset 0.1 m is not refused", not any(r[0] for r in enc), [r[1] for r in enc])
    check("a stated unit is taken as written, even at 4.5 mm", not stated[1][0] and not stated[0][0],
          [r[1][:80] for r in stated])
    check("a tab separates the unit too", abs((LB.literal_clen_m("120\tmm") or 0.0) - 0.12) < 1e-15,
          raises(lambda: LB.literal_clen_m("120\tmm")))
    check("a numeric clen keeps full precision (no 6-digit rounding)",
          G.clen_literal_m(0.10297349) == 0.10297349, G.clen_literal_m(0.10297349))
    check("10.000001 m without a unit is refused, not rounded to 10", raises(lambda: G.clen_literal_m(10.000001))[0])
    check("clen_scale= still overrides, bare number included",
          abs(LB.literal_clen_m("1200", clen_scale=1e-4) - 0.12) < 1e-15)


def test_geom_coords_bare_axis(d):
    print("\n[geom_coords] bare-axis fs/ss directions")
    import geom_coords as GC
    for s, want in (("x", (1, 0, 0)), ("-x", (-1, 0, 0)), ("+y", (0, 1, 0)), ("-y", (0, -1, 0)),
                    ("-0.999882x -0.000169y -0.015358z", (-0.999882, -0.000169, -0.015358)),
                    ("+1.2e-05x +1.0y", (1.2e-05, 1.0, 0.0))):
        got = GC._vec(s)
        check(f"geom_coords._vec({s!r}) = {want}", np.allclose(got, want, rtol=0, atol=1e-15), got)
    t = ("res = 10000\np0/min_fs = 0\np0/max_fs = 3\np0/min_ss = 0\np0/max_ss = 1\n"
         "p0/corner_x = -2\np0/corner_y = -1\np0/fs = x\np0/ss = y\n")
    path = os.path.join(d, "bare.geom"); Path(path).write_text(t)
    X, Y, _ = GC.coords_from_geom(path, (1, 2, 4), 0.1)
    check("a `fs = x` / `ss = y` panel spreads its pixels (X distinct per column)",
          len(np.unique(np.round(X, 6))) == 4 and len(np.unique(np.round(Y, 6))) == 2,
          (np.unique(X).tolist(), np.unique(Y).tolist()))
    Path(path).write_text(t.replace("p0/fs = x", "p0/fs = q"))
    check("an unreadable direction is an error, not a zero vector",
          raises(lambda: GC.coords_from_geom(path, (1, 2, 4), 0.1))[0])


def _rot(seed):
    r = np.random.default_rng(seed)
    q, _ = np.linalg.qr(r.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def _frames(true_panels, clen, lam, n, seed=0, noise=0.3, dmin=3.5):
    base = np.diag([1 / 79.0, 1 / 79.0, 1 / 38.0]); rng = np.random.default_rng(seed); out = []
    for f in range(n):
        R = _rot(100 + f) @ base
        pr = predict_spots(R, true_panels, clen, lam, is_recip=True, dmin=dmin)
        q = np.stack([pr["h"], pr["k"], pr["l"]], 1).astype(float) @ R
        fs, ss, pan = project_q(q, true_panels, clen, lam)
        m = np.stack([fs, ss], 1); m = m[(pan >= 0) & np.isfinite(m).all(1)]
        if len(m) >= 6:
            out.append((R, m + rng.normal(0, noise, m.shape)))
    return out


def _panel(name, fs, ss, cx, cy, ss0, n=512, res=1e4):
    return dict(name=name, fs=np.array([*fs, 0.0]), ss=np.array([*ss, 0.0]), res=res, cx=cx, cy=cy,
                coffset=0.0, min_fs=0, max_fs=n - 1, min_ss=ss0, max_ss=ss0 + n - 1)


def test_geomrefiner_forgetting():
    print("\n[GeomRefiner] gamma < 1 on a static detector: no overshoot")
    clen, lam = 0.10, 1.32
    nominal = [_panel("p0", (1, 0), (0, 1), -256, -256, 0, n=512, res=1e4)]
    true = [dict(nominal[0], cx=-256 - 5.0)]                # beam 5 px off along fs (lab x)
    fr = _frames(true, clen, lam, 72, seed=1, dmin=4.0)
    for gamma in (1.0, 0.99, 0.97):
        gr = GeomRefiner(nominal, clen, lam, gamma=gamma, update_every=12, min_frames=8, gate=30.0, dmin=4.0)
        trace = []
        for R, obs in fr:
            s0 = gr.n_solves
            gr.add_frame(R, obs)
            if gr.n_solves > s0:
                trace.append(gr.dfs)
        err = max(abs(abs(t) - 5.0) for t in trace)
        check(f"gamma {gamma}: every solve within 0.3 px of the 5 px offset (worst {err:.2f})",
              len(trace) >= 5 and err < 0.3, [round(t, 2) for t in trace[:8]])
    for gamma in (1.0, 0.97):                               # legacy_update keeps the old overshoot (opt-in)
        gr = GeomRefiner(nominal, clen, lam, gamma=gamma, update_every=12, min_frames=8, gate=30.0, dmin=4.0,
                         legacy_update=True)
        trace = []
        for R, obs in fr:
            s0 = gr.n_solves
            gr.add_frame(R, obs)
            if gr.n_solves > s0:
                trace.append(gr.dfs)
        err = max(abs(abs(t) - 5.0) for t in trace)
        want = err < 0.3 if gamma >= 1.0 else err > 1.0
        check(f"legacy_update, gamma {gamma}: {'no effect' if gamma >= 1.0 else 'the old overshoot'} (worst {err:.2f})",
              len(trace) >= 5 and want, [round(t, 2) for t in trace[:8]])


def test_geomrefiner_rotated_quadrants():
    print("\n[GeomRefiner] a lab-frame beam shift on quadrants rotated 0/90/180/270 degrees")
    clen, lam = 0.10, 1.32
    vecs = [((1, 0), (0, 1)), ((0, 1), (-1, 0)), ((-1, 0), (0, -1)), ((0, -1), (1, 0))]
    corners = [(5, 5), (-5, 5), (-5, -5), (5, -5)]

    def quads(shift):
        return [_panel(f"q{k}", fs, ss, corners[k][0] + shift[0], corners[k][1] + shift[1], k * 256, n=256)
                for k, (fs, ss) in enumerate(vecs)]

    def flat(shift):                                        # one unrotated panel covering the same area
        return [_panel("p0", (1, 0), (0, 1), -256 + shift[0], -256 + shift[1], 0, n=512)]
    for shift in ((3.0, -3.0), (6.0, 0.0)):
        frq = _frames(quads(shift), clen, lam, 24, seed=2, dmin=4.0)
        frf = _frames(flat(shift), clen, lam, 24, seed=2, dmin=4.0)
        cq = refine_geometry(quads((0, 0)), clen, lam, frq, passes=3, gate=30.0, dmin=4.0).correction()
        cf = refine_geometry(flat((0, 0)), clen, lam, frf, passes=3, gate=30.0, dmin=4.0).correction()
        want_mm = -np.array(shift) / 1e4 * 1e3              # the pattern moves opposite to the corners
        for c in (cq, cf):                                  # older refiners: panel 0 is +x/+y, res 1e4 px/m
            c.setdefault("dx_mm", c["dfs"] * 0.1); c.setdefault("dy_mm", c["dss"] * 0.1)
        got = np.array([cq["dx_mm"], cq["dy_mm"]])
        check(f"lab shift {shift} px: quadrants report ({got[0]:+.4f}, {got[1]:+.4f}) mm, "
              f"single panel ({cf['dx_mm']:+.4f}, {cf['dy_mm']:+.4f}), want ({want_mm[0]:+.4f}, {want_mm[1]:+.4f})",
              np.allclose(got, want_mm, atol=0.005) and np.allclose([cf["dx_mm"], cf["dy_mm"]], want_mm, atol=0.005))
    # dfs/dss stay panel 0's pixels: on an identity panel 0 they are lab x/y in pixels
    c = cq
    check("dfs/dss are the shift in panel 0's pixels (panel 0 is +x/+y here)",
          abs(c["dfs"] - c["dx_mm"] * 10) < 1e-9 and abs(c["dss"] - c["dy_mm"] * 10) < 1e-9, c)


def test_solve_returns_panel_pixels():
    print("\n[GeomRefiner] solve() returns the shift in panel 0's pixels, as correction() does")
    clen, lam = 0.10, 1.32
    vecs = [((0, 1), (-1, 0))]                                # a rotated panel: lab x is -ss here
    nominal = [_panel("q", vecs[0][0], vecs[0][1], 5, 5, 0, n=256)]
    true = [dict(nominal[0], cx=5 + 4.0)]
    fr = _frames(true, clen, lam, 16, seed=3, dmin=4.0)
    gr = GeomRefiner(nominal, clen, lam, update_every=10 ** 6, min_frames=1, gate=30.0, dmin=4.0)
    for R, obs in fr:
        gr.add_frame(R, obs)
    before = (gr.dfs, gr.dss)
    d = gr.solve()
    step = (gr.dfs - before[0], gr.dss - before[1])
    check(f"solve()[1:] {np.round(d[1:], 3)} equals the dfs/dss step {np.round(step, 3)}",
          d is not None and np.allclose(d[1:], step, atol=1e-9) and abs(step[0]) + abs(step[1]) > 1.0)


def test_mixed_spelling_panels(d):
    print("\n[clen] `/x` on one panel and `/x mm` on another: the bare-unit check uses the bare panel only")
    h5p = os.path.join(d, "enc.h5")
    with h5py.File(h5p, "w") as f:
        f["/LCLS/enc"] = np.array([4.5, 4.5])
    tpl = ("{n}/min_fs = 0\n{n}/max_fs = 9\n{n}/min_ss = 0\n{n}/max_ss = 9\n{n}/fs = +1.0x\n{n}/ss = +1.0y\n"
           "{n}/corner_x = 0\n{n}/corner_y = {cy}\n{n}/res = 10000\n{n}/clen = {clen}\n{n}/coffset = {co}\n")
    a = dict(n="a", cy=0, clen="/LCLS/enc", co=0.1)
    b = dict(n="b", cy=20, clen="/LCLS/enc mm", co=0)
    with h5py.File(h5p, "r") as h5:
        for label, pans in (("bare", [a]), ("mm", [b]), ("both", [a, b])):
            g = os.path.join(d, f"mix_{label}.geom")
            Path(g).write_text("".join(tpl.format(**p) for p in pans))
            panels, glob = LB.parse_geom(g)
            try:
                z = LB.resolve_clen_m(LB.clen_spec_of(panels, glob, g), h5, 0, None, g, panels)
            except ValueError as e:
                z = str(e)
            check(f"{label}: reads 4.5 mm ({z})", isinstance(z, float) and abs(z - 0.0045) < 1e-12)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test_clen_routes_agree(d)
        test_geom_coords_bare_axis(d)
        test_mixed_spelling_panels(d)
    test_geomrefiner_forgetting()
    test_geomrefiner_rotated_quadrants()
    test_solve_returns_panel_pixels()
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + '; '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
