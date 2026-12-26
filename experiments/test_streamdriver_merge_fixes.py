"""StreamDriver merge fixes found by an adversarial review of merged PRs (December 2026).

Split from glint#306 (the adaptive_relock part stays there and stacks on this). Each test fails on the
code before the fix and passes after it. CPU only (`use_gpu=False`), synthetic frames, the indexers
injected through the seams the other driver tests use.

  * zero-intensity in-frame reflections are merged: the off-frame test is sig > 0, not I != 0 (#19);
    default path; a box on pixels the driver's mask excludes is not (Glint-PR's review);
  * stats() gives a double-hit rate on the null's own denominator (#99); double_hit=True only;
  * a refined, non-idealized reference no longer refuses every blind candidate as ambiguous: the
    class's own operators are exempt, a pseudo-symmetry still is not (#274); the per-lattice scrambled
    null rebases by the same rule (per_lattice=True only); the bare 4/mmm merge default exempts nothing
    (Glint-PR's review).

Run: `PYTHONPATH=. python experiments/test_streamdriver_merge_fixes.py` (exit 0/1) or `pytest`.
"""
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                              # test_cell_registry (the torch stub)
sys.path.insert(0, os.path.dirname(HERE))

import glint.stream_driver as sd  # noqa: E402
from glint.lattice import cell_to_Ar  # noqa: E402
from glint.predict import integrate_spots  # noqa: E402
from test_cell_registry import _no_torch_needed  # noqa: E402


def _panels(N):
    return [dict(name="p0", fs=np.array([1.0, 0, 0]), ss=np.array([0, 1.0, 0]), res=1e4,
                 cx=-N / 2, cy=-N / 2, coffset=0.0, min_fs=0, max_fs=N - 1, min_ss=0, max_ss=N - 1)]


LYSO = cell_to_Ar(79.1, 79.1, 38.0, 90, 90, 90)


def _driver(Mc, N=64, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sd.StreamDriver(Mc, _panels(N), 0.1, 1.3, (N, N), use_gpu=False, **kw)



def _cell(a, b, c, al, be, ga):
    al, be, ga = np.radians([al, be, ga])
    A = np.array([a, 0, 0]); B = np.array([b * np.cos(ga), b * np.sin(ga), 0])
    cx = c * np.cos(be); cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    return np.c_[A, B, [cx, cy, np.sqrt(c * c - cx * cx - cy * cy)]]



def _rot(rng):
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return Q * np.sign(np.linalg.det(Q))



def test_zero_intensity_in_frame_reflections_are_merged():
    N = 1024
    drv = _driver(LYSO, N=N, dmin=2.5)
    th = np.radians(23)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    M = R @ drv.Mc
    pred = drv.grid.predict(drv._standardize(M, ref=drv.grid.Mc_ref), drv.panels, 0.1, 1.3, tol=drv.tol)
    img = np.zeros((N, N), np.uint16)                 # zero background, one photon on every 3rd spot
    for p in pred[::3]:
        img[int(round(p["ss"])), int(round(p["fs"]))] = 1
    I, sig, _, _ = integrate_spots(img, pred)
    in_frame = int((sig > 0).sum())
    assert in_frame > int((I != 0).sum()), "test frame must have in-frame boxes that integrate to 0"
    drv._ring[0][...] = img; drv._q[0] = np.zeros((10, 3)); drv._idx[0] = 0
    seen = {}
    orig = drv.acc.add_frame
    drv.acc.add_frame = lambda h, I, s, f: (seen.setdefault("n", len(I)), orig(h, I, s, f))
    drv._integrate_one(0, M, drv.grid, drv.acc, known_cell=True)
    assert seen.get("n") == in_frame, (seen.get("n"), in_frame)



def test_a_box_on_masked_pixels_is_not_merged():
    """sig > 0 also keeps a box on a masked ASIC: integrate_spots clamps sigma to 1, so it merged as
    I = 0 +/- 1 (Glint-PR's review of glint#307). The driver's mask now gates the boxes, not only the finder."""
    N = 1024
    mask = np.ones((N, N), bool); mask[:, : N // 2] = False   # the left half is a dead ASIC
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        drv = sd.StreamDriver(LYSO, _panels(N), 0.1, 1.3, (N, N), use_gpu=False, dmin=2.5, mask=mask)
    th = np.radians(23)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    M = R @ drv.Mc
    pred = drv.grid.predict(drv._standardize(M, ref=drv.grid.Mc_ref), drv.panels, 0.1, 1.3, tol=drv.tol)
    img = np.full((N, N), 5, np.uint16); img[:, : N // 2] = 0
    _, sig, _, _ = integrate_spots(img, pred)
    h = drv.half
    cf = np.rint(pred["fs"]).astype(int)
    clear = (sig > 0) & (cf - h >= N // 2)
    assert 0 < clear.sum() < (sig > 0).sum(), "test frame needs boxes on both sides of the mask edge"
    drv._ring[0][...] = img; drv._q[0] = np.zeros((10, 3)); drv._idx[0] = 0
    seen = {}
    orig = drv.acc.add_frame
    drv.acc.add_frame = lambda hh, I, s, f: (seen.setdefault("n", len(I)), orig(hh, I, s, f))
    drv._integrate_one(0, M, drv.grid, drv.acc, known_cell=True)
    assert seen.get("n") == int(clear.sum()), (seen.get("n"), int(clear.sum()), int((sig > 0).sum()))



def test_the_merge_default_does_not_exempt_a_swap():
    """Under the bare 4/mmm merge default (no laue=, no lattice_type in the header) the a<->b swap of an
    orthorhombic cell with a ~ b was exempt as a class operator, so each frame got one of the two settings
    by chance (Glint-PR's review of glint#307). It is refused as ambiguous again, as on main; a class the
    caller names still exempts its own operators."""
    rng = np.random.default_rng(7)
    orth = _cell(60, 60.005, 90, 90, 90, 90)          # a and b agree within the frames' noise
    frames = [_rot(rng) @ _cell(60 * (1 + rng.normal() * 2e-3), 60.005 * (1 + rng.normal() * 2e-3),
                                90 * (1 + rng.normal() * 2e-3), 90, 90, 90) for _ in range(12)]
    for kw in (dict(), dict(stream_symmetry={"centering": "C"})):
        drv = _driver(orth, **kw)
        assert drv._class_ops() is None, kw
        ok, amb = _rebase_counts(drv, frames, orth)
        assert ok == 0 and amb == 12, (kw, ok, amb)
    drv = _driver(orth, laue="4/mmm")
    ok, amb = _rebase_counts(drv, frames, orth)
    assert (ok, amb) == (12, 0), (ok, amb)



def test_double_hit_rate_on_the_nulls_denominator():
    with _no_torch_needed():                          # double_hit imports the blind indexer; injected below
        _double_hit_rate_on_the_nulls_denominator()



def _double_hit_rate_on_the_nulls_denominator():
    drv = _driver(LYSO, double_hit=True, dmin=3.0)

    def rotv(ax, deg):
        ax = np.asarray(ax, float); ax /= np.linalg.norm(ax); t = np.radians(deg)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    M1 = drv.Mc
    M2 = rotv([1, 2, 3], 40) @ M1
    rng = np.random.default_rng(0)

    def q_of(M, n):
        h = rng.integers(-8, 9, (n, 3)); h = h[np.abs(h).sum(1) > 0]
        return h @ np.linalg.inv(M)
    drv._dh_index = lambda q, k: [(M2, 1.0)]
    frames = [q_of(M1, 40) for _ in range(3)] + [np.vstack([q_of(M1, 40), q_of(M2, 30)])]
    for i, q in enumerate(frames):
        drv._q[i] = q; drv._idx[i] = i
        drv._integrate_one(i, M1, drv.grid, drv.acc, known_cell=True)
    s = drv.stats()
    assert s["n_double"] == 1 and s["indexed"] == 4, s
    assert s["n_dh_searched"] == 1, s.get("n_dh_searched")
    assert s["double_hit_rate_searched"] == 1.0 and s["double_hit_rate"] == 0.25, s



def _rebase_counts(drv, frames, ref):
    ok = 0
    for fr in frames:
        ok += drv._rebase(fr, ref) is not None
    return ok, getattr(drv, "n_setting_ambiguous", 0)



def test_a_refined_reference_does_not_refuse_its_own_symmetry():
    rng = np.random.default_rng(0)
    mono = _cell(50, 60, 70, 90.02, 105, 89.98)       # refined: alpha/gamma not exactly 90
    drv = _driver(mono, laue="2/m_uab")
    frames = [_rot(rng) @ _cell(50 * (1 + rng.normal() * 2e-3), 60 * (1 + rng.normal() * 2e-3),
                                70 * (1 + rng.normal() * 2e-3), 90 + rng.normal() * 0.2,
                                105 + rng.normal() * 0.2, 90 + rng.normal() * 0.2) for _ in range(20)]
    ok, amb = _rebase_counts(drv, frames, mono)
    assert (ok, amb) == (20, 0), (ok, amb)
    cub = _cell(78, 78.02, 77.99, 90.01, 89.99, 90.01)
    drv = _driver(cub, laue="m-3m")
    frames = [_rot(rng) @ _cell(*(78 * (1 + rng.normal(size=3) * 2e-3)), *(90 + rng.normal(size=3) * 0.2))
              for _ in range(15)]
    ok, amb = _rebase_counts(drv, frames, cub)
    assert (ok, amb) == (15, 0), (ok, amb)



def test_a_pseudo_symmetry_is_still_refused_under_the_class_operators():
    rng = np.random.default_rng(4)
    near = _cell(50, 60, 70, 90, 90.02, 90)           # beta ~ 90: the mirror is NOT a 2/m operator
    drv = _driver(near, laue="2/m_uab")
    frames = [_rot(rng) @ _cell(50 * (1 + rng.normal() * 2e-3), 60 * (1 + rng.normal() * 2e-3),
                                70 * (1 + rng.normal() * 2e-3), 90 + rng.normal() * 0.05,
                                90.02 + rng.normal() * 0.05, 90 + rng.normal() * 0.05) for _ in range(15)]
    ok, amb = _rebase_counts(drv, frames, near)
    assert ok == 0 and amb == 15, (ok, amb)



def test_the_per_lattice_null_rebases_by_the_real_swaps_rule():
    with _no_torch_needed():                          # per_lattice imports the blind indexer; injected below
        _the_per_lattice_null_rebases_by_the_real_swaps_rule()



def _the_per_lattice_null_rebases_by_the_real_swaps_rule():
    """(c) The scrambled null of the per-lattice rescue rebased without the cell's operators, so on a
    refined 2/m_uab reference it refused what the real swap accepts and the null rate read low."""
    import glint.multilattice as ml
    mono = _cell(50, 60, 70, 90.02, 105, 89.98)
    rng = np.random.default_rng(11)
    drv = _driver(mono, laue="2/m_uab", per_lattice=True)
    M2 = _rot(rng) @ _cell(50.05, 60.1, 69.9, 90.1, 105.1, 89.9)
    h = rng.integers(-6, 7, (60, 3)); h = h[np.abs(h).sum(1) > 0]
    resid = h @ np.linalg.inv(M2)
    drv._q[0] = resid; drv._idx[0] = 0
    drv._rej = {0: (mono, 0, None)}
    drv._second_lattice = lambda q, M, k=0: (dict(accepted=False, M2=M2, misorientation=40.0, raw=False), resid)
    orig = (ml.second_lattice_verdict, ml.scramble_azimuth)
    ml.second_lattice_verdict = lambda rs, M, idx, **kw: dict(accepted=True, M2=M2, misorientation=40.0, raw=True)
    ml.scramble_azimuth = lambda q, rng: q
    try:
        drv._per_lattice_rescue([0])
    finally:
        ml.second_lattice_verdict, ml.scramble_azimuth = orig
    assert drv.n_pl_null_tested == 1 and drv.n_pl_null_found == 1, (drv.n_pl_null_tested, drv.n_pl_null_found)
    assert drv.n_pl_null_rescued == 1, drv.n_pl_null_rescued


TESTS = (test_zero_intensity_in_frame_reflections_are_merged,
         test_a_box_on_masked_pixels_is_not_merged,
         test_the_merge_default_does_not_exempt_a_swap,
         test_double_hit_rate_on_the_nulls_denominator,
         test_a_refined_reference_does_not_refuse_its_own_symmetry,
         test_a_pseudo_symmetry_is_still_refused_under_the_class_operators,
         test_the_per_lattice_null_rebases_by_the_real_swaps_rule)

if __name__ == "__main__":
    ok = 0
    for t in TESTS:
        try:
            t(); ok += 1; print(f"PASS  {t.__name__}")
        except Exception as e:
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"{ok}/{len(TESTS)} passed")
    raise SystemExit(0 if ok == len(TESTS) else 1)
