"""StreamDriver's primary subcell check (glint/primary_check.py): does it flag a primary that is an index-2
supercell of the frames' cell, and leave a right primary alone?

CPU only (`use_gpu=False`), synthetic frames, the known-cell indexer injected through the `_known_index`
seam the other driver tests use.

  * a supercell primary (the true cell with c doubled) fires, is confirmed by the refit and is reported;
    under the default it is never replaced;
  * a right primary never fires, and the refit never runs without the screen;
  * a genuine supercell whose odd reflections are weak warns under the default and is never replaced;
  * primary_check = "replace" makes the subcell an active cell and retires the primary, and the relock
    vote cannot bring the primary back;
  * with more than one subcell firing it reports and never replaces; unknown modes are refused.

Run: `PYTHONPATH=. python experiments/test_primary_check.py` (exit 0/1) or `pytest`.
"""
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                              # test_cell_registry (the torch stub)
sys.path.insert(0, os.path.dirname(HERE))

import glint.stream_driver as sd  # noqa: E402
import glint.primary_check as pchk  # noqa: E402
from glint.lattice import cell_to_Ar  # noqa: E402

LYSO = cell_to_Ar(79.1, 79.1, 38.0, 90, 90, 90)
DOUBLED = LYSO @ np.diag([1.0, 1.0, 2.0])             # c doubled: an index-2 supercell of LYSO


def _panels(N):
    return [dict(name="p0", fs=np.array([1.0, 0, 0]), ss=np.array([0, 1.0, 0]), res=1e4,
                 cx=-N / 2, cy=-N / 2, coffset=0.0, min_fs=0, max_fs=N - 1, min_ss=0, max_ss=N - 1)]


def _driver(Mc, N=64, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = sd.StreamDriver(Mc, _panels(N), 0.1, 1.3, (N, N), use_gpu=False, laue="-1", **kw)
    d.n_fits = 0

    def known(qs, X, B=1, **k):                       # a perfect known-cell fit: the frames are unrotated,
        d.n_fits += len(qs)                           # axes shortest-first as the engines return them
        X = np.asarray(X, float)
        X = X[:, np.argsort(np.linalg.norm(X, axis=0), kind="stable")]
        return [X for _ in qs]
    d._known_index = known
    return d


def _frames(C, rng, n, n_peaks=40, odd_frac=None):
    """n frames of cell C, n_peaks reflections each. odd_frac: the share of odd-l reflections (a genuine
    c-doubled cell whose odd layers are weak); None draws l freely."""
    out = []
    for _ in range(n):
        h = rng.integers(-6, 7, (n_peaks, 3))
        if odd_frac is not None:
            n_odd = int(round(odd_frac * n_peaks))
            h[:, 2] = 2 * rng.integers(-3, 4, n_peaks)
            h[:n_odd, 2] += 1
        out.append(h @ np.linalg.inv(C))
    return out


def _feed(d, qs, through_integrate=True):
    """Each frame accepted by the primary: through _integrate_one (peaks-in slot, no pixels), then the
    check runs as it does at the end of a batch."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for q in qs:
            if through_integrate:
                d._q[0] = q; d._idx[0] = d.n_pushed; d._haspix[0] = False; d.n_pushed += 1
                M = d._known_index([q], d.Mc)[0]
                assert d._integrate_one(0, M, d.grid, d.acc, cell_id=0, known_cell=True)
            else:
                d._primary_check_frame(q, d.Mc)
            if d._pchk_due:
                d._primary_check_run()
    return [str(x.message) for x in w if "index-2 subcell" in str(x.message)]


def test_a_supercell_primary_is_flagged_and_reported_only():
    d = _driver(DOUBLED)
    msgs = _feed(d, _frames(LYSO, np.random.default_rng(1), 64))
    assert len(msgs) == 1, msgs
    assert "wrong index-2 supercell lock" in msgs[0] and "too weak" in msgs[0] and "index-2 subcells only" in msgs[0]
    s = d.stats()["primary_check"]
    assert [f["parity"] for f in s["fired"]] == [(0, 0, 1)] and s["fired"][0]["confirmed"], s
    assert s["fired"][0]["action"] == "report" and s["retired"] == [] and not d.extra
    assert sd.same_lattice(d.primary_check_log[0]["subcell"], LYSO)


def test_a_right_primary_never_fires_and_the_refit_never_runs_alone():
    d = _driver(LYSO)
    msgs = _feed(d, _frames(LYSO, np.random.default_rng(2), 256))
    s = d.stats()["primary_check"]
    assert not msgs and not s["fired"] and s["checks"] == 2, s    # at 64 and 128, then backed off to 1024
    assert d.n_fits == 256                             # only the frames' own fits: no refit ran


def test_a_weak_odd_supercell_warns_and_is_never_replaced_by_default():
    d = _driver(DOUBLED, adaptive_relock=True)
    msgs = _feed(d, _frames(DOUBLED, np.random.default_rng(3), 64, odd_frac=0.05))
    assert len(msgs) == 1 and "reported only" in msgs[0].lower(), msgs
    assert d.n_relock == 0 and not d.extra and not d._retired
    assert sd.StreamDriver.primary_check == "report"


def test_replace_retires_the_primary_and_the_vote_cannot_bring_it_back():
    d = _driver(DOUBLED, adaptive_relock=True)
    d.primary_check = "replace"
    msgs = _feed(d, _frames(LYSO, np.random.default_rng(4), 64))
    assert len(msgs) == 1 and "primary is retired" in msgs[0], msgs
    assert d._retired == {0} and d.n_relock == 1 and sd.same_lattice(d.extra[0]["Mc"], LYSO)
    assert d.registry[1]["source"] == "primary_check"
    # frames of the retired primary's lattice, whose blind candidates are the primary itself
    rng = np.random.default_rng(5)
    for i, q in enumerate(_frames(DOUBLED, rng, 3)):
        d._q[i] = q; d._idx[i] = i
    d._fanout = lambda Q, k: [[(DOUBLED, 1.0)] for _ in Q]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d._watchdog([0, 1, 2]); d._watchdog([0, 1, 2])
    assert d.n_relock == 1 and d._retired == {0} and len(d.extra) == 1
    assert d._relock_votes([DOUBLED], d._all_cells()) == []
    assert d.n_watchdog_rescued == 0                   # and no frame was rescued into the retired primary


def test_more_than_one_subcell_firing_reports_and_never_replaces():
    d = _driver(LYSO @ np.diag([2.0, 1.0, 2.0]), adaptive_relock=True)      # index 4: three parities fire
    d.primary_check = "replace"
    msgs = _feed(d, _frames(LYSO, np.random.default_rng(6), 64), through_integrate=False)
    assert len(msgs) >= 2 and all("never replaced" in m for m in msgs), msgs
    assert not d._retired and not d.extra


def test_a_centered_primary_skips_its_forbidden_parity_and_modes_are_checked():
    assert all((1, 1, 1) not in o for o in pchk.parity_orbits(LYSO, 0.05, "I"))
    assert len(pchk.parity_orbits(cell_to_Ar(50, 60, 70, 90, 90, 90), 0.05)) == 7
    d = _driver(LYSO)
    d.primary_check = "lenient"
    try:
        d._primary_check_frame(LYSO, LYSO)
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown primary_check mode was accepted")
    d.primary_check = "replace"                       # without adaptive_relock
    try:
        d._primary_check_frame(LYSO, LYSO)
    except ValueError:
        pass
    else:
        raise AssertionError("primary_check='replace' was accepted without adaptive_relock")
    d.primary_check = "off"
    _feed(d, _frames(DOUBLED, np.random.default_rng(7), 64))
    assert d._pchk is None


TESTS = (test_a_supercell_primary_is_flagged_and_reported_only,
         test_a_right_primary_never_fires_and_the_refit_never_runs_alone,
         test_a_weak_odd_supercell_warns_and_is_never_replaced_by_default,
         test_replace_retires_the_primary_and_the_vote_cannot_bring_it_back,
         test_more_than_one_subcell_firing_reports_and_never_replaces,
         test_a_centered_primary_skips_its_forbidden_parity_and_modes_are_checked)

if __name__ == "__main__":
    ok = 0
    for t in TESTS:
        try:
            t(); ok += 1; print(f"PASS  {t.__name__}")
        except Exception as e:
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"{ok}/{len(TESTS)} passed")
    raise SystemExit(0 if ok == len(TESTS) else 1)
