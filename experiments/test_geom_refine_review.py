"""GeomRefiner: two defects from an adversarial review of merged PRs (split from #305).

1. With gamma < 1 (#55) solve() kept the right-hand side b, so the next solve applied most of the step
   again: a static offset overshot by ~30% and rang. `legacy_update=True` keeps that update on request.
2. The beam shift (#55) was one shift in data-array fs/ss for every panel. On quadrants rotated
   0/90/180/270 degrees a lab shift is +fs on one panel and -fs on the opposite one, so the fit cancelled.
   solve() and correction() report the shift in panel 0's pixels.

NumPy only. Plain script: prints ok/FAIL and exits non-zero on any failure.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from glint.predict import predict_spots, project_q        # noqa: E402
from glint.geom_refine import GeomRefiner, refine_geometry  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail != "" else ""))
    if not ok:
        FAILS.append(name)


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


if __name__ == "__main__":
    test_geomrefiner_forgetting()
    test_geomrefiner_rotated_quadrants()
    test_solve_returns_panel_pixels()
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + '; '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
