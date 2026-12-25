#!/usr/bin/env python3
"""Geometry QA check in the idle-GPU reference validation (glint/gpu_pool.py).

The check radially integrates a reference frame and correlates the profile against a
baseline; a detector that has shifted since the baseline gives a lower correlation.

These tests exist because the first version of the check never ran: it handed the
integrator a peak list where an image was expected, mishandled its (q, I) tuple return,
and swallowed the resulting exception -- so it reported nothing and passed everything.
Hence the assertions below: the check must FIRE (produce a correlation), must DROP on a
shifted geometry, and a check that errors must NOT read as healthy.

CPU-only; no GPU or torch required. Uses the drp-benchmarks RadialIntegrator when it is importable
and otherwise a plain numpy radial binning with the same integrate(image) -> (q, I) contract, so the
check's logic is exercised on a bare CI runner too (the integrator itself is drp-benchmarks' to test).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))   # test_gpu_pool_reference's helpers
import glint.gpu_pool as gpu_pool  # noqa: E402
from glint.gpu_pool import GPUPool, _profile_corr  # noqa: E402

H = W = 96
NBIN = 100


def _qmap(cx, cy):
    """Per-pixel |q|, standing in for a detector geometry with beam centre (cx, cy)."""
    yy, xx = np.mgrid[0:H, 0:W]
    return np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) * 0.002


def _rings(cx, cy, radii=(12.0, 21.0, 33.0, 44.0), width=1.6, seed=0):
    """A frame with concentric Bragg-like rings about (cx, cy), plus Poisson background."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    img = rng.poisson(20.0, size=(H, W)).astype(float)
    for i, r0 in enumerate(radii):
        img += (900.0 / (i + 1)) * np.exp(-0.5 * ((r - r0) / width) ** 2)
    return img


class _NumpyRadial:
    """Mean intensity in NBIN equal-width |q| bins; NaN where a bin is empty (as the CSR one)."""

    def __init__(self, q_per_pixel, nbin=NBIN):
        q = np.asarray(q_per_pixel, float).ravel()
        edges = np.linspace(q.min(), q.max(), nbin + 1)
        self.idx = np.clip(np.searchsorted(edges, q, side='right') - 1, 0, nbin - 1)
        self.n = np.bincount(self.idx, minlength=nbin).astype(float)
        self.qc = 0.5 * (edges[1:] + edges[:-1])
        self.nbin = nbin

    def integrate(self, image):
        s = np.bincount(self.idx, weights=np.asarray(image, float).ravel(), minlength=self.nbin)
        with np.errstate(invalid='ignore', divide='ignore'):
            return self.qc, np.where(self.n > 0, s / self.n, np.nan)


def _integrator(qmap):
    return gpu_pool._drp_radial(qmap, nbin=NBIN) if gpu_pool._drp_radial is not None else _NumpyRadial(qmap)


def _pool(cx=W / 2, cy=H / 2, **kw):
    """A pool whose integrator is built on the geometry centred at (cx, cy)."""
    pool = GPUPool(n_gpus=1, use_threading=False,
                   reference_cell=np.eye(3), integrator=_integrator(_qmap(cx, cy)), **kw)
    assert pool._integrator is not None
    return pool


def _validate(pool, image):
    """Run only the geometry check (other checks need torch/an indexer)."""
    return pool.validate_reference(np.zeros((0, 3)), image=image)['geometry']


def test_check_actually_fires():
    """A configured check must produce a correlation -- the original bug was silence."""
    pool = _pool()
    seeded = _validate(pool, _rings(W / 2, H / 2, seed=1))
    assert seeded['stability'] == 'seeded', seeded
    assert 'error' not in seeded, seeded

    second = _validate(pool, _rings(W / 2, H / 2, seed=2))
    assert 'profile_correlation' in second, f"check did not fire: {second}"
    assert second.get('error') is None, second


def test_same_geometry_is_stable():
    """Same detector, different noise -> the rings still line up."""
    pool = _pool()
    _validate(pool, _rings(W / 2, H / 2, seed=1))
    r = _validate(pool, _rings(W / 2, H / 2, seed=2))
    assert r['profile_correlation'] > 0.95, r
    assert r['stability'] == 'stable', r


def test_shifted_geometry_drifts():
    """Detector shifted since the baseline -> rings fall in different q bins -> drift."""
    pool = _pool()
    _validate(pool, _rings(W / 2, H / 2, seed=1))
    r = _validate(pool, _rings(W / 2 + 9.0, H / 2 - 6.0, seed=2))
    assert r['profile_correlation'] < 0.90, f"drift not detected: {r}"
    assert r['stability'] == 'drift', r


def test_drift_fails_overall_validation():
    """A drifted geometry must sink all_agree, not just annotate it."""
    pool = _pool()
    pool.validate_reference(np.zeros((0, 3)), image=_rings(W / 2, H / 2, seed=1))
    res = pool.validate_reference(np.zeros((0, 3)),
                                  image=_rings(W / 2 + 9.0, H / 2 - 6.0, seed=2))
    assert res['geometry']['stability'] == 'drift', res['geometry']
    assert res['validation']['all_agree'] is False, res['validation']


def test_broken_check_is_not_healthy():
    """A check that cannot run must report 'error' and fail validation, not pass quietly."""
    pool = _pool()
    pool._integrator = None
    pool._geom_init_error = 'simulated integrator failure'
    res = pool.validate_reference(np.zeros((0, 3)), image=_rings(W / 2, H / 2))
    assert res['geometry']['stability'] == 'error', res['geometry']
    assert res['validation']['all_agree'] is False, res['validation']
    assert pool.reference_stats()['geometry_error_count'] == 1, pool.reference_stats()


def test_no_image_skips_cleanly():
    """Geometry check is opt-in: without an image it is skipped, not errored."""
    pool = _pool()
    geom = pool.validate_reference(np.zeros((0, 3)))['geometry']
    assert geom == {}, geom


def test_stats_report_drift():
    pool = _pool()
    _validate(pool, _rings(W / 2, H / 2, seed=1))
    _validate(pool, _rings(W / 2, H / 2, seed=2))
    _validate(pool, _rings(W / 2 + 9.0, H / 2 - 6.0, seed=3))
    s = pool.reference_stats()
    assert s['geometry_drift_count'] == 1, s
    assert s['geometry_stable_count'] == 1, s
    assert s['geometry_profile_correlation_min'] < 0.90, s


def test_first_injection_baseline_measures_change_only():
    """With no supplied baseline the first injection IS the baseline: a geometry that is wrong
    from the start reads 'seeded' then 'stable'. The result says which baseline it used, so a
    'stable' here is not read as 'the calibration is right'."""
    pool = _pool(W / 2 + 9.0, H / 2 - 6.0)                  # mis-centred from the start
    first = _validate(pool, _rings(W / 2, H / 2, seed=1))
    later = _validate(pool, _rings(W / 2, H / 2, seed=2))
    assert first['stability'] == 'seeded' and first['baseline'] == 'first_injection', first
    assert later['stability'] == 'stable' and later['baseline'] == 'first_injection', later


def test_supplied_baseline_catches_a_wrong_initial_calibration():
    """A baseline profile from a trusted calibration lets injection 1 already read 'drift'."""
    good = _integrator(_qmap(W / 2, H / 2))
    baseline = good.integrate(_rings(W / 2, H / 2, seed=0))                # (q, I)
    pool = _pool(W / 2 + 9.0, H / 2 - 6.0, reference_profile=baseline)   # wrong geometry
    r = _validate(pool, _rings(W / 2, H / 2, seed=1))
    assert r['baseline'] == 'supplied', r
    assert r['stability'] == 'drift' and r['profile_correlation'] < 0.90, r
    ok = _pool(reference_profile=baseline)                                  # right geometry
    assert _validate(ok, _rings(W / 2, H / 2, seed=1))['stability'] == 'stable'


def test_supplied_baseline_catches_a_wrong_distance():
    """A wrong distance rescales the pool's q map. An auto-ranging integrator's bins stretch with it,
    so a bin-by-bin comparison read q x 1.3 as 'stable' (corr 1.0); in |q| the rings move."""
    good = _integrator(_qmap(W / 2, H / 2))
    baseline = good.integrate(_rings(W / 2, H / 2, seed=0))
    for scale in (1.3, 1.1, 1 / 1.1):
        pool = GPUPool(n_gpus=1, use_threading=False, reference_cell=np.eye(3),
                       integrator=_integrator(_qmap(W / 2, H / 2) * scale), reference_profile=baseline)
        r = _validate(pool, _rings(W / 2, H / 2, seed=1))
        assert r['stability'] == 'drift', (scale, r)
    same = GPUPool(n_gpus=1, use_threading=False, reference_cell=np.eye(3),
                   integrator=_integrator(_qmap(W / 2, H / 2)), reference_profile=baseline)
    assert _validate(same, _rings(W / 2, H / 2, seed=1))['stability'] == 'stable'


def test_a_baseline_without_its_q_axis_is_refused():
    """A bare intensity profile cannot catch a distance error, so it is refused, not compared by bin."""
    _, I = _integrator(_qmap(W / 2, H / 2)).integrate(_rings(W / 2, H / 2, seed=0))
    try:
        GPUPool(n_gpus=1, use_threading=False, reference_cell=np.eye(3),
                integrator=_integrator(_qmap(W / 2, H / 2)), reference_profile=I)
    except ValueError as e:
        assert "(q, I)" in str(e), e
    else:
        raise AssertionError("a bare intensity baseline was accepted")


def test_geometry_asked_for_without_an_integrator_is_an_error():
    """detector_geometry given but the drp-benchmarks integrator not importable: the check the
    caller asked for cannot run, which must read 'error', not an empty (healthy-looking) {}."""
    saved = gpu_pool._drp_radial
    gpu_pool._drp_radial = None
    try:
        pool = GPUPool(n_gpus=1, use_threading=False, reference_cell=np.eye(3),
                       detector_geometry=_qmap(W / 2, H / 2))
    finally:
        gpu_pool._drp_radial = saved
    # Every other check passes (60 exact peaks, both indexers find the true basis, the meter
    # clears), so the missing integrator is the only thing that can fail validation.
    from test_gpu_pool_reference import _meter, _reference_frame
    q, Mc, M_true = _reference_frame(seed=3)
    cb = dict(known_indexer=lambda qs, M: [M_true for _ in qs], blind_indexer=lambda qs: [M_true for _ in qs],
              same_lattice_fn=lambda A, B: True, spurious_meter=_meter([]))
    pool.reference_cell = Mc
    res = pool.validate_reference(q, image=_rings(W / 2, H / 2), **cb)
    assert res['geometry'].get('stability') == 'error', res['geometry']
    assert 'RadialIntegrator' in res['geometry']['error'], res['geometry']
    assert res['validation']['all_agree'] is False, res
    control = GPUPool(n_gpus=1, use_threading=False, reference_cell=Mc)       # no geometry asked for
    ok = control.validate_reference(q, image=_rings(W / 2, H / 2), **cb)
    assert ok['validation']['all_agree'] is True, (ok['known_cell'], ok['spurious'], ok['geometry'])


def test_integrator_search_paths_are_all_searchable():
    """Every search path must support .exists(): a bare str raised AttributeError, the blanket except
    ended the search, and a host without ~/git/drp-benchmarks (S3DF included) never found the
    integrator under /sdf/group."""
    import glint.gpu_pool as gp
    assert gp._drp_search_paths, "no search paths"
    for p in gp._drp_search_paths:
        p.exists()                                   # raises on a str


def test_profile_corr_handles_empty_bins():
    """Integrator returns NaN for unpopulated bins; compare only where both are finite."""
    a = np.array([1.0, 2.0, 3.0, np.nan, 5.0])
    assert abs(_profile_corr(a, a.copy()) - 1.0) < 1e-12
    flat = np.ones(5)
    assert _profile_corr(flat, flat) == 0.0          # no variance -> no information
    assert _profile_corr(np.full(5, np.nan), a) == 0.0


def test_profile_corr_does_not_bridge_unresolved_bins():
    """NaN bins (an unresolved ring) are not filled by interpolation: an unchanged geometry stays 1.0.
    np.interp used to bridge the gap with a straight line, giving 0.69, which reads as drift."""
    q = np.linspace(0.05, 1.0, 100)
    I = np.exp(-((q - 0.4) / 0.02) ** 2) + np.exp(-((q - 0.7) / 0.02) ** 2) + 0.05
    J = I.copy()
    J[(q > 0.33) & (q < 0.47)] = np.nan
    c = _profile_corr(J, I, q, q)
    assert abs(c - 1.0) < 1e-9, c


def test_profile_corr_coverage_counts_finite_bins():
    """Coverage counts finite resampled bins, not the span between the end points: 5 finite bins of
    100, spread over the range, are under half the baseline and read inconsistent (0.0)."""
    q = np.linspace(0.05, 1.0, 100)
    I = np.exp(-((q - 0.4) / 0.02) ** 2) + np.exp(-((q - 0.7) / 0.02) ** 2) + 0.05
    K = np.full_like(I, np.nan)
    K[::20] = I[::20]
    assert _profile_corr(K, I, q, q) == 0.0
    shifted = _profile_corr(I, I, q * 1.001, q)       # a resampled, fully covered profile still scores
    assert shifted > 0.9, shifted


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:                                  # noqa: BLE001
            fails += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print("all geometry-QA tests passed" if not fails else f"{fails} test(s) FAILED")
    sys.exit(1 if fails else 0)
