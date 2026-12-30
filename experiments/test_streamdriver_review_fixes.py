"""StreamDriver adaptive_relock defects found by an adversarial review of merged PRs (December 2026).

The merge fixes that were here (zero-intensity reflections, the double-hit rate on the null's
denominator, a refined reference's own symmetry and the per-lattice null) moved with their code to
experiments/test_streamdriver_merge_fixes.py, which this PR stacks on. Each test fails on the code before the fix and passes after it. CPU only (`use_gpu=False`), synthetic
frames, the blind fan-out and the indexers injected through the seams the other driver tests use.

  * a relocked cell whose metric the driver's Laue class does not fit (tested element by element) is
    merged under the largest class its own metric fits, that class sets its frames' setting, and its
    chunks carry the header's lattice only when its metric fits the header's holohedry; a cell that
    fits still inherits the class (#54, #186);
  * the watchdog's relock vote ignores candidates that are active cells, so a long run's unrescued
    primary misses no longer block a new sample's relock, and a doubled-axis sample still votes (#54);
  * the rebase and the per-lattice null use the extra's own operators (_cell_sym), not the primary's;
  * round 2 (Copilot on glint#306): an extra's own low class reaches the known-cell engines; a
    primitive rhombohedral extra merges under -3m_R; explicit ops= still get the header-holohedry stamp
    test; an extra's class is chosen from its lattice's point group, set in the basis its class assumes
    (hexagonal at gamma 60, tetragonal with the 4-fold along a) or kept in its own primitive basis for
    a centered lattice; an index-2 relative is dropped only against an active cell on the same frame.

Run: `PYTHONPATH=. python experiments/test_streamdriver_review_fixes.py` (exit 0/1) or `pytest`.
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


def _exact_known_index(drv):
    """The known-cell search as a fake that returns the cell itself: the synthetic frames are unrotated, so
    the evidence rule's counts are exact, and the tests run the same with or without torch (CPU-only CI
    has no known-cell search, where "evidence" falls back to "strict")."""
    drv._known_index = lambda qs, M, B=32, **k: [np.asarray(M, float) for _ in qs]
    return drv


def _relock(drv, C, rng, n=3):
    for i in range(n):
        h = rng.integers(-5, 6, (40, 3))
        drv._q[i] = h @ np.linalg.inv(C); drv._idx[i] = i
    drv._fanout = lambda Q, k: [[(C, 1.0)] for _ in Q]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        drv._watchdog(list(range(n)))
    return [str(x.message) for x in w]


def test_a_relocked_cell_the_class_does_not_fit_is_merged_under_its_own_class():
    ortho = cell_to_Ar(40.0, 60.0, 80.0, 90, 90, 90)
    drv = _driver(LYSO, adaptive_relock=True, stream_symmetry=dict(lattice_type="tetragonal", centering="P",
                                                                    unique_axis="c"))
    msgs = _relock(drv, ortho, np.random.default_rng(1))
    assert drv.n_relock == 1, drv.n_relock
    e = drv.extra[0]
    assert sd._op_set(e["acc"].ops) == sd._op_set(sd.laue_ops("mmm")), len(e["acc"].ops)
    assert e["nth"] == sd.theoretical_unique(e["Mc"], drv.dmin, sd.laue_ops("mmm"))
    keys = sd._asu_key(np.array([[1, 2, 3], [2, -1, 3]]), e["acc"].ops)
    assert keys[0] != keys[1], "inequivalent reflections co-merged"
    assert drv._chunk_symmetry(1)["lattice_type"] == "triclinic" and "unique_axis" not in drv._chunk_symmetry(1)
    assert drv._chunk_symmetry(0)["lattice_type"] == "tetragonal"
    assert drv.stats()["extra_cells"][0]["laue"] == "mmm"
    assert any("the holohedry of its own lattice" in m for m in msgs), msgs


def test_a_relocked_cell_the_class_fits_still_inherits_it():
    other_tet = cell_to_Ar(60.0, 60.0, 90.0, 90, 90, 90)  # another tetragonal crystal: 4/mmm is right for it
    drv = _driver(LYSO, adaptive_relock=True)
    msgs = _relock(drv, other_tet, np.random.default_rng(2))
    assert drv.n_relock == 1, drv.n_relock
    assert sd._op_set(drv.extra[0]["acc"].ops) == sd._op_set(drv.ops)
    assert not any("does not have the metric" in m for m in msgs), msgs


def test_unrescued_primary_misses_do_not_block_a_new_cells_relock():
    C = cell_to_Ar(40.0, 60.0, 80.0, 90, 90, 90)
    rng = np.random.default_rng(3)
    drv = _driver(LYSO, adaptive_relock=True)
    for b in range(5):                                # 20 misses whose blind top-1 is the primary itself
        for i in range(4):
            drv._q[i] = rng.normal(size=(30, 3)) * 0.05; drv._idx[i] = 10 * b + i
        drv._fanout = lambda Q, k: [[(LYSO, 1.0)] for _ in Q]
        drv._watchdog(list(range(4)))
    for i in range(6):                                # then the sample changes
        h = rng.integers(-6, 7, (40, 3)); drv._q[i] = h @ np.linalg.inv(C); drv._idx[i] = 1000 + i
    drv._fanout = lambda Q, k: [[(C, 1.0)] for _ in Q]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        drv._watchdog(list(range(6)))
    assert drv.n_relock == 1, (drv.n_relock, drv._watch.leaders()[1:])


def test_relock_votes_drop_active_cells_and_their_index_two_relatives():
    drv = _driver(LYSO, adaptive_relock=True)
    doubled = LYSO @ np.diag([2.0, 1.0, 1.0])         # index-2 supercell of the primary
    other = cell_to_Ar(40.0, 60.0, 80.0, 90, 90, 90)
    kept = drv._relock_votes([LYSO, doubled, other], drv._all_cells())
    assert len(kept) == 1 and sd.same_lattice(kept[0], other), [np.linalg.norm(k, axis=0) for k in kept]


# ---- Glint-PR review of #306 (25 Dec 2026) --------------------------------------------------------
def test_an_anisotropic_extra_does_not_inherit_a_class_it_does_not_fit():
    """(a) The metric test is per element: a 100/120/20 orthorhombic cell's a and b differ by 44 %, but
    by 1 % of the largest diagonal (1/20 squared), and 4/mmm then co-merged (1,0,0) with (0,1,0)."""
    flat = cell_to_Ar(100.0, 120.0, 20.0, 90, 90, 90)
    drv = _driver(LYSO, adaptive_relock=True, stream_symmetry=dict(lattice_type="tetragonal", centering="P",
                                                                    unique_axis="c"))
    msgs = _relock(drv, flat, np.random.default_rng(5))
    assert drv.n_relock == 1, drv.n_relock
    e = drv.extra[0]
    assert e["laue"] == "mmm", (e["laue"], len(e["ops"]))
    keys = sd._asu_key(np.array([[1, 0, 0], [0, 1, 0]]), e["acc"].ops)
    assert keys[0] != keys[1], "(1,0,0) and (0,1,0) co-merged"
    assert any("does not have the metric" in m for m in msgs), msgs


def test_the_chunk_stamp_follows_the_header_holohedry_not_the_merge_class():
    """(d) A -1 driver fits any extra, but a 40/60/80 extra is not tetragonal: stamped triclinic P, not the
    header's tetragonal I. An mmm extra under an oC header is a primitive cell: stamped orthorhombic P."""
    ortho = cell_to_Ar(40.0, 60.0, 80.0, 90, 90, 90)
    drv = _driver(LYSO, adaptive_relock=True, laue="-1",
                  stream_symmetry=dict(lattice_type="tetragonal", centering="I", unique_axis="c"))
    _relock(drv, ortho, np.random.default_rng(6))
    assert drv.n_relock == 1, drv.n_relock
    st = drv._chunk_symmetry(1)
    assert (st.get("lattice_type"), st.get("centering")) == ("triclinic", "P"), st
    assert drv._chunk_symmetry(0)["centering"] == "I"
    base = cell_to_Ar(30.0, 50.0, 90.0, 90, 90, 90)
    drv = _driver(base, adaptive_relock=True, laue="mmm",
                  stream_symmetry=dict(lattice_type="orthorhombic", centering="C"))
    _relock(drv, ortho, np.random.default_rng(7))
    assert drv.n_relock == 1, drv.n_relock
    st = drv._chunk_symmetry(1)
    assert (st.get("lattice_type"), st.get("centering")) == ("orthorhombic", "P"), st


def test_a_doubled_axis_relative_does_not_relock_under_the_strict_rule():
    """relock_relative_rule = "strict": an index-2 relative of the active cell never votes, even on frames
    whose candidates do not include the active cell, so a supercell with 3+ votes does not relock."""
    doubled = LYSO @ np.diag([1.0, 1.0, 2.0])
    drv = _driver(LYSO, adaptive_relock=True)
    drv.relock_relative_rule = "strict"
    assert drv._relock_votes([doubled], drv._all_cells()) == []
    assert drv._relock_votes([LYSO, doubled], drv._all_cells()) == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _relock(drv, doubled, np.random.default_rng(8), n=5)
    assert drv.n_relock == 0, (drv.n_relock, drv._watch.leaders()[1:])
    halved = LYSO @ np.diag([0.5, 1.0, 1.0])                     # a sub-cell is a relative too
    assert drv._relock_votes([halved], drv._all_cells()) == []


def test_the_primarys_alias_does_not_relock_by_default():
    """Default "evidence" rule: frames the primary explains, whose blind candidate is the primary with c
    doubled, give the supercell no vote, so 5 such frames do not relock it."""
    doubled = LYSO @ np.diag([1.0, 1.0, 2.0])
    drv = _exact_known_index(_driver(LYSO, adaptive_relock=True))
    assert drv.relock_relative_rule == "evidence"
    rng = np.random.default_rng(8)
    for i in range(5):
        drv._q[i] = rng.integers(-5, 6, (40, 3)) @ np.linalg.inv(LYSO); drv._idx[i] = i
    drv._fanout = lambda Q, k: [[(doubled, 1.0)] for _ in Q]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        drv._watchdog(list(range(5)))
    assert drv.n_relock == 0, (drv.n_relock, drv._watch.leaders()[1:])
    assert drv.n_relock_evidence_fits > 0


def test_a_doubled_axis_sample_relocks_when_its_frames_back_it():
    """Default "evidence" rule: frames of a genuine doubled-c sample (half the peaks at odd l, which the
    primary cannot index) back the supercell, so it relocks at the vote's threshold."""
    doubled = LYSO @ np.diag([1.0, 1.0, 2.0])
    drv = _exact_known_index(_driver(LYSO, adaptive_relock=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _relock(drv, doubled, np.random.default_rng(8))
    assert drv.n_relock == 1, (drv.n_relock, drv._watch.leaders()[1:])
    assert sd.same_lattice(drv.extra[0]["Mc"], doubled)


def test_a_wrong_subcell_primary_gains_the_true_cell():
    """Default "evidence" rule: locked on the true cell with c halved, frames of the true cell (odd-l peaks
    the subcell cannot index) let the true cell, its index-2 supercell, vote and relock."""
    halved = LYSO @ np.diag([1.0, 1.0, 0.5])
    drv = _exact_known_index(_driver(halved, adaptive_relock=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _relock(drv, LYSO, np.random.default_rng(9))
    assert drv.n_relock == 1, (drv.n_relock, drv._watch.leaders()[1:])
    assert sd.same_lattice(drv.extra[0]["Mc"], LYSO)


def test_a_doubled_axis_sample_can_relock_with_the_lone_rule():
    """(e) relock_relative_rule = "lone" restores #306's rule: an index-2 relative votes when no active
    cell appears among that frame's candidates."""
    doubled = LYSO @ np.diag([1.0, 1.0, 2.0])
    drv = _driver(LYSO, adaptive_relock=True)
    drv.relock_relative_rule = "lone"
    assert len(drv._relock_votes([doubled], drv._all_cells())) == 1
    assert len(drv._relock_votes([LYSO, doubled], drv._all_cells())) == 0   # the active cell's own alias
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _relock(drv, doubled, np.random.default_rng(8))
    assert drv.n_relock == 1, (drv.n_relock, drv._watch.leaders()[1:])
    assert sd.StreamDriver.relock_relative_rule == "evidence"      # the instance setting did not leak
    drv.relock_relative_rule = "lenient"
    try:
        drv._relock_votes([doubled], drv._all_cells())
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown relock_relative_rule was accepted")


def test_an_extras_frames_land_in_settings_its_own_class_merges():
    """(b) An extra merged under its own class gets its frames' setting from that class too. Before, a
    52/61/71 extra on a 4/mmm driver was merged under -1 while its frames were standardized by the
    primary's 4/mmm rule, landing in 4 settings that differ by 2-fold flips: one reflection under
    4/mmm, different ones under -1, so the extra's data split. Every frame's change of basis from the
    extra's reference must now be one of the extra's own operators."""
    C = cell_to_Ar(52.0, 61.0, 71.0, 90, 90, 90)
    drv = _driver(LYSO, adaptive_relock=True)
    _relock(drv, C, np.random.default_rng(9))
    assert drv.n_relock == 1, drv.n_relock
    e = drv.extra[0]
    ref = e["grid"].Mc_ref
    seen = []

    class _Stop(Exception):
        pass

    def predict(M, *a, **k):
        seen.append(np.asarray(M, float)); raise _Stop
    e["grid"].predict = predict
    rng = np.random.default_rng(10)
    perms = [np.array(p) for p in (
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, -1, 0], [0, 0, -1]], [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
        [[0, 1, 0], [1, 0, 0], [0, 0, -1]], [[0, 0, 1], [1, 0, 0], [0, 1, 0]])]
    Rs = []
    for j, P in enumerate(perms):
        R = _rot(rng); Rs.append(R)
        drv._ring[0][...] = 0; drv._q[0] = np.zeros((10, 3)); drv._idx[0] = j
        try:
            drv._integrate_one(0, R @ ref @ P, e["grid"], e["acc"], cell_id=1, known_cell=False)
        except _Stop:
            pass
    assert len(seen) == len(perms), len(seen)
    T = [np.round(np.linalg.inv(R @ ref) @ M).astype(int) for R, M in zip(Rs, seen)]
    ok = [sd._is_class_op(t, e["ops"]) or sd._is_class_op(-t, e["ops"]) for t in T]
    assert all(ok), (e["laue"], [t.tolist() for t in T])


def _G(M):
    R = sd.recip_from_M(np.asarray(M, float))
    return R @ R.T


class _StubRGB:
    """Stands in for glint.replica_gpu_batch: records the keyword arguments index_fused is called with."""
    def __init__(self):
        self.kw = []

    def index_fused(self, qs, Mc, B=32, **kw):
        self.kw.append(kw)
        return [None] * len(qs)


def test_an_extras_own_low_class_reaches_the_known_cell_engine():
    """A monoclinic extra (beta 90.6) under a 4/mmm primary is merged under its 2/m class, and the
    known-cell engines now get that laue for it (the setting step; ede1403 gave {} and installed no wrapper,
    so 7 of 12 synthetic frames came back flipped by a non-2/m_b operator). The primary still gets none."""
    old = sd.rgb
    sd.rgb = stub = _StubRGB()
    try:
        drv = _driver(LYSO, adaptive_relock=True)
        _relock(drv, _cell(50, 60, 70, 90, 90.6, 90), np.random.default_rng(3))
        assert drv.n_relock == 1, drv.n_relock
        e = drv.extra[0]
        assert e["laue"] in ("2/m_uaa", "2/m_uab", "2/m_uac"), e["laue"]
        assert drv._kc_kw(e["Mc"]) == {"laue": e["laue"]}, drv._kc_kw(e["Mc"])
        assert drv._kc_kw() == {} and drv._kc_kw(drv.Mc) == {}
        stub.kw.clear()
        drv._known_index([np.zeros((5, 3))], e["Mc"], B=1)
        assert stub.kw and stub.kw[-1].get("laue") == e["laue"], stub.kw
    finally:
        sd.rgb = old


def test_a_primitive_rhombohedral_extra_merges_under_its_class():
    """50/50/50 at 75 or 100 degrees fits all 12 -3m_R operators; ede1403 fell through to -1."""
    for al in (75, 100):
        drv = _driver(LYSO, adaptive_relock=True)
        _relock(drv, _cell(50, 50, 50, al, al, al), np.random.default_rng(4))
        e = drv.extra[0]
        assert e["laue"] == "-3m_R", (al, e["laue"])
        assert len(e["acc"].ops) == 12 and drv._metric_fits(_G(e["Mc"]), e["ops"])


def test_explicit_ops_keep_the_operators_but_the_stamp_is_tested():
    """ops= are kept verbatim, but a 40/60/80 extra under a tetragonal-I header is no longer stamped
    tetragonal I (ede1403 copied the header on the explicit-ops path)."""
    drv = _driver(LYSO, adaptive_relock=True, ops=sd.laue_ops("-1"),
                  stream_symmetry=dict(lattice_type="tetragonal", centering="I", unique_axis="c"))
    _relock(drv, cell_to_Ar(40.0, 60.0, 80.0, 90, 90, 90), np.random.default_rng(5))
    e = drv.extra[0]
    assert sd._op_set(e["ops"]) == sd._op_set(sd.laue_ops("-1"))
    st = drv._chunk_symmetry(1)
    assert st["lattice_type"] == "triclinic" and st["centering"] == "P", st


def test_a_centered_extra_in_a_primitive_basis_keeps_its_lattice_symmetry():
    """mC as ((a+b)/2, (a-b)/2, c) has a 2-fold swapping the first two axes, and tI as (a, b, (a+b+c)/2)
    its full 4/mmm group; no axis-aligned class represents either, and ede1403 gave both -1. They now
    merge under their lattice's group in their own basis."""
    mC = _cell(60, 90, 70, 90, 105, 90) @ np.array([[.5, .5, 0], [.5, -.5, 0], [0, 0, 1]])
    # 60/60/100, not 79/79/38: a body-centred cell of the primary's own metric is its index-2 sub-cell,
    # which the relock vote lets vote only when its frame's peaks back it; this test is about the extra's class
    tI = cell_to_Ar(60, 60, 100, 90, 90, 90) @ np.array([[1, 0, .5], [0, 1, .5], [0, 0, .5]])
    for M, n in ((mC, 4), (tI, 16)):
        drv = _driver(LYSO, adaptive_relock=True)
        _relock(drv, M, np.random.default_rng(6))
        e = drv.extra[0]
        assert len(e["ops"]) == n and e["laue"].endswith("(cell basis)"), (n, e["laue"], len(e["ops"]))
        assert sd.same_lattice(e["Mc"], M) and drv._metric_fits(_G(e["Mc"]), e["ops"])
        assert e["nth"] == sd.theoretical_unique(e["Mc"], drv.dmin, e["ops"])


def test_an_extras_class_is_chosen_in_its_own_setting():
    """A hexagonal extra at gamma 60 is 6/mmm (ede1403: 2/m_uac), its basis moved to the setting 6/mmm
    assumes; a tetragonal extra under an mmm primary is 4/mmm (ede1403: mmm), 4-fold in c."""
    drv = _driver(LYSO, adaptive_relock=True)
    _relock(drv, _cell(60, 60, 90, 90, 90, 60), np.random.default_rng(7))
    e = drv.extra[0]
    assert e["laue"] == "6/mmm" and drv._metric_fits(_G(e["Mc"]), sd.laue_ops("6/mmm")), e["laue"]
    assert abs(abs(np.linalg.det(e["Mc"])) - abs(np.linalg.det(_cell(60, 60, 90, 90, 90, 60)))) < 1e-6
    drv = _driver(cell_to_Ar(40.0, 60.0, 80.0, 90, 90, 90), laue="mmm", adaptive_relock=True)
    _relock(drv, cell_to_Ar(38.0, 79.0, 79.0, 90, 90, 90), np.random.default_rng(8))
    e = drv.extra[0]
    assert e["laue"] == "4/mmm" and drv._metric_fits(_G(e["Mc"]), sd.laue_ops("4/mmm")), e["laue"]
    assert abs(np.linalg.norm(e["Mc"][:, 2]) - 38.0) < 1e-6, np.linalg.norm(e["Mc"], axis=0)


def test_a_relative_is_dropped_only_against_an_active_cell_on_the_frame():
    """With the "lone" rule: cells A and B active; a frame showing A and B with c doubled (no B) keeps B2's
    vote (ede1403: 0). Without the frame's peaks the default rule drops B2 on both frames."""
    drv = _driver(LYSO)
    A = np.diag([50., 60., 70.]); B = np.diag([45., 62., 90.]); B2 = np.diag([45., 62., 180.])
    assert len(drv._relock_votes([A, B2], [A, B])) == 0
    assert len(drv._relock_votes([B, B2], [A, B])) == 0
    assert len(sd.StreamDriver._relock_votes(None, [A, B2], [A, B])) == 0   # unbound call: the default
    drv.relock_relative_rule = "lone"
    assert len(drv._relock_votes([A, B2], [A, B])) == 1
    assert len(drv._relock_votes([B, B2], [A, B])) == 0          # the alias case is still dropped


def test_the_evidence_rule_keeps_a_relative_only_when_the_frame_backs_it():
    """The "evidence" rule: a doubled-c supercell votes on a frame where half the peaks have odd l (it
    explains clearly more than the active cell) and not on a frame whose peaks the active cell explains as
    well; a subcell of a wrong supercell primary votes when it explains the same peaks. The known-cell search
    is a fake that returns the cell itself, so the counts are exact."""
    drv = _driver(LYSO)
    drv._known_index = lambda qs, M, B=32, **k: [np.asarray(M, float) for _ in qs]
    drv.relock_evidence_tau = (2.0, 0.5)
    rng = np.random.default_rng(0)
    B = np.diag([45., 62., 90.]); B2 = np.diag([45., 62., 180.])
    def frame(M, odd):
        h = rng.integers(-6, 7, (30, 3)); h[:, 2] = 2 * rng.integers(-4, 5, 30) + (np.arange(30) < odd)
        return h @ np.linalg.inv(M)
    q_odd, q_even = frame(B2, 15), frame(B2, 0)
    assert len(drv._relock_votes([B2], [B], q=q_odd)) == 1      # 30 vs 15 inliers: the supercell is backed
    assert len(drv._relock_votes([B2], [B], q=q_even)) == 0     # 30 vs 30: the active cell explains it
    assert len(drv._relock_votes([B], [B2], q=q_even)) == 1     # subcell of a wrong supercell primary
    assert len(drv._relock_votes([B], [B2], q=q_odd)) == 0      # the supercell's extra peaks are real
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert len(drv._relock_votes([B2], [B])) == 0           # no peaks: falls back to strict
    assert drv.n_relock_evidence_fits == 8                     # one fit per candidate and per active cell
    assert sd.StreamDriver.relock_evidence_tau == sd.RELOCK_EVIDENCE_TAU


def test_the_evidence_rules_fallback_and_failures_are_reported():
    """When "evidence" cannot run (no known-cell search, or no peaks) the relative is dropped as under
    "strict", with one warning per driver and a count per frame; a known-cell search that raises is
    counted, warned and read as not backed. stats() reports the fits, the kept relatives, the fallbacks
    and the errors."""
    B = np.diag([45., 62., 90.]); B2 = np.diag([45., 62., 180.])
    q = np.random.default_rng(0).integers(-6, 7, (30, 3)) @ np.linalg.inv(B2)
    drv = _driver(LYSO, adaptive_relock=True)
    drv._known_index = None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert drv._relock_votes([B2], [B], q=q) == []
        assert drv._relock_votes([B2], [B], q=q) == []
        assert len(drv._relock_votes([np.diag([40., 50., 60.])], [B], q=q)) == 1   # no relative: no fallback
    msgs = [str(x.message) for x in w if "cannot run" in str(x.message)]
    assert len(msgs) == 1 and "known-cell search" in msgs[0], msgs
    assert drv.n_relock_evidence_fallback == 2
    drv.relock_relative_rule = "strict"                          # chosen, not a fallback
    assert drv._relock_votes([B2], [B], q=q) == [] and drv.n_relock_evidence_fallback == 2

    drv = _driver(LYSO, adaptive_relock=True)
    def boom(qs, M, B=32, **k):
        raise RuntimeError("dead indexer")
    drv._known_index = boom
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        kept = drv._relock_votes([B2, np.diag([40., 50., 60.])], [B], q=q)
    assert len(kept) == 1 and np.allclose(kept[0], np.diag([40., 50., 60.]))
    assert drv.n_relock_evidence_errors == 1
    assert any("dead indexer" in str(x.message) for x in w)

    drv._known_index = lambda qs, M, B=32, **k: [np.asarray(M, float) for _ in qs]
    drv.relock_evidence_tau = (2.0, 0.5)
    h = np.random.default_rng(1).integers(-6, 7, (30, 3)); h[:, 2] = 2 * h[:, 2] + (np.arange(30) < 15)
    assert len(drv._relock_votes([B2], [B], q=h @ np.linalg.inv(B2))) == 1
    s = drv.stats()
    assert s["relock_relative_rule"] == "evidence"
    assert (s["n_relock_evidence_fits"], s["n_relock_evidence_kept"]) == (3, 1), s   # the raising fit counts
    assert (s["n_relock_evidence_fallback"], s["n_relock_evidence_errors"]) == (0, 1), s


def _ewald_frame(M, rng, n, junk, dmin=2.5, lam=1.3, sig=2e-4):
    """n reflections of cell M nearest the Ewald sphere in a random orientation, plus `junk` lattice-free
    peaks on the sphere; returns (q, oriented cell)."""
    K = 1.0 / lam; Mo = _rot(rng) @ M
    hm = np.ceil(np.linalg.norm(M, axis=0) / dmin).astype(int)
    g = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in hm], indexing="ij"), -1).reshape(-1, 3)
    q = g[np.any(g != 0, 1)] @ np.linalg.inv(Mo); q = q[np.linalg.norm(q, axis=1) < 1 / dmin]
    q = q[np.argsort(np.abs(np.linalg.norm(q + [0, 0, K], axis=1) - K))[:n]] + rng.normal(scale=sig, size=(n, 3))
    th = np.arccos(1 - rng.uniform(0, 1 - np.cos(2 * np.arcsin(lam / (2 * dmin))), junk))
    ph = rng.uniform(0, 2 * np.pi, junk)
    s1 = K * np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)] - [0, 0, K]
    return np.r_[q, s1], Mo


def test_the_primarys_alias_does_not_vote_when_the_search_misses_the_primary():
    """With the driver's real known-cell search (skipped without one): a frame reaches the relock vote
    because the search missed the active cell, and asked again it misses it again, while the active cell
    with c doubled, in the frame's orientation, explains every lattice peak. Counting the active cell in
    the alias's orientation keeps the alias from voting; frames of a genuine doubled-c sample still vote."""
    drv = _driver(LYSO, adaptive_relock=True, min_inliers=10, min_inlier_frac=0.25)
    if drv._known_index is None:
        print("SKIP  no known-cell search (torch not available)")
        return
    cells, D2, rng = drv._all_cells(), np.diag([1.0, 1.0, 2.0]), np.random.default_rng(6)
    al = n_miss = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while n_miss < 10:
            q, Mo = _ewald_frame(LYSO, rng, 15, 15)
            if not drv._fits(q, Mo):
                continue
            r = drv._known_index([q], LYSO, B=1)[0]
            if r is not None and drv._fits(q, r):
                continue
            n_miss += 1; al += len(drv._relock_votes([Mo @ D2], cells, q=q))
        gen = n_gen = 0
        while n_gen < 5:
            q, Mo = _ewald_frame(LYSO @ D2, rng, 30, 10)
            r = drv._known_index([q], LYSO, B=1)[0]
            if r is not None and drv._fits(q, r):
                continue
            n_gen += 1; gen += len(drv._relock_votes([Mo], cells, q=q))
    assert al == 0, (al, n_miss)                                 # 81e3571: 3 of these 10 voted
    assert gen == n_gen, (gen, n_gen)


def test_a_mis_set_evidence_threshold_raises():
    """relock_evidence_tau must be (c0, c1): a single number raised inside the fit guard on every frame and
    read as a failed fit, so the rule acted as "strict"; it is now refused before any fit."""
    drv = _exact_known_index(_driver(LYSO))
    B = np.diag([45., 62., 90.]); B2 = np.diag([45., 62., 180.])
    q = np.random.default_rng(0).integers(-6, 7, (30, 3)) @ np.linalg.inv(B2)
    for bad in (3.0, (1.0,), (1.0, np.nan)):
        drv.relock_evidence_tau = bad
        try:
            drv._relock_votes([B2], [B], q=q)
        except ValueError as e:
            assert "relock_evidence_tau" in str(e)
        else:
            raise AssertionError(f"relock_evidence_tau={bad!r} was accepted")
    assert getattr(drv, "n_relock_evidence_errors", 0) == 0


# ---- index-3 relatives (the #310 rule extended) ----------------------------------------------------
def test_index_three_relatives_are_relatives_too():
    """An index-3 sub- or super-cell of the active cell is a relative: "strict" drops it, as at index 2, and
    relock_relative_index = 2 restores the earlier set, where an index-3 relative votes as any cell."""
    tripled = LYSO @ np.diag([1.0, 1.0, 3.0]); third = LYSO @ np.diag([1.0, 1.0, 1 / 3])
    drv = _driver(LYSO, adaptive_relock=True)
    drv.relock_relative_rule = "strict"
    assert drv._relock_votes([tripled], drv._all_cells()) == []
    assert drv._relock_votes([third], drv._all_cells()) == []
    drv.relock_relative_index = 2
    assert len(drv._relock_votes([tripled], drv._all_cells())) == 1
    drv.relock_relative_index = 4
    try:
        drv._relock_votes([tripled], drv._all_cells())
    except ValueError as e:
        assert "relock_relative_index" in str(e)
    else:
        raise AssertionError("relock_relative_index=4 was accepted")


def test_the_primarys_tripled_alias_does_not_relock_by_default():
    """Default "evidence" rule: frames the primary explains, whose blind candidate is the primary with c
    tripled, give the supercell no vote, so 5 such frames do not relock it."""
    tripled = LYSO @ np.diag([1.0, 1.0, 3.0])
    drv = _exact_known_index(_driver(LYSO, adaptive_relock=True))
    rng = np.random.default_rng(8)
    for i in range(5):
        drv._q[i] = rng.integers(-5, 6, (40, 3)) @ np.linalg.inv(LYSO); drv._idx[i] = i
    drv._fanout = lambda Q, k: [[(tripled, 1.0)] for _ in Q]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        drv._watchdog(list(range(5)))
    assert drv.n_relock == 0, (drv.n_relock, drv._watch.leaders()[1:])
    assert drv.n_relock_evidence_fits > 0


def test_a_tripled_axis_sample_relocks_when_its_frames_back_it():
    """Default "evidence" rule: frames of a genuine tripled-c sample (two thirds of the peaks at l not a
    multiple of 3, which the primary cannot index) back the supercell, so it relocks."""
    tripled = LYSO @ np.diag([1.0, 1.0, 3.0])
    drv = _exact_known_index(_driver(LYSO, adaptive_relock=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _relock(drv, tripled, np.random.default_rng(8))
    assert drv.n_relock == 1, (drv.n_relock, drv._watch.leaders()[1:])
    assert sd.same_lattice(drv.extra[0]["Mc"], tripled)


def test_a_wrong_index_three_subcell_primary_gains_the_true_cell():
    """Default "evidence" rule: locked on the true cell with c divided by 3, frames of the true cell let the
    true cell, its index-3 supercell, vote and relock."""
    third = LYSO @ np.diag([1.0, 1.0, 1 / 3])
    drv = _exact_known_index(_driver(third, adaptive_relock=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _relock(drv, LYSO, np.random.default_rng(9))
    assert drv.n_relock == 1, (drv.n_relock, drv._watch.leaders()[1:])
    assert sd.same_lattice(drv.extra[0]["Mc"], LYSO)


def test_the_primarys_tripled_alias_does_not_vote_when_the_search_misses_the_primary():
    """As the index-2 test above, with c tripled and the driver's real known-cell search (skipped without
    one): the alias does not vote on frames of the primary the search missed, and frames of a genuine
    tripled-c sample do. Before index-3 relatives were relatives, the alias voted on all 10 missed frames."""
    drv = _driver(LYSO, adaptive_relock=True, min_inliers=10, min_inlier_frac=0.25)
    if drv._known_index is None:
        print("SKIP  no known-cell search (torch not available)")
        return
    cells, D3, rng = drv._all_cells(), np.diag([1.0, 1.0, 3.0]), np.random.default_rng(6)
    al = n_miss = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while n_miss < 10:
            q, Mo = _ewald_frame(LYSO, rng, 15, 15)
            if not drv._fits(q, Mo):
                continue
            r = drv._known_index([q], LYSO, B=1)[0]
            if r is not None and drv._fits(q, r):
                continue
            n_miss += 1; al += len(drv._relock_votes([Mo @ D3], cells, q=q))
        gen = n_gen = 0
        while n_gen < 5:
            q, Mo = _ewald_frame(LYSO @ D3, rng, 30, 10)
            r = drv._known_index([q], LYSO, B=1)[0]
            if r is not None and drv._fits(q, r):
                continue
            n_gen += 1; gen += len(drv._relock_votes([Mo], cells, q=q))
    assert al == 0, (al, n_miss)
    assert gen == n_gen, (gen, n_gen)


def test_a_sheared_extra_is_named_in_the_basis_it_is_moved_to():
    """name_point_group conjugated each op the reverse way, so the class it named held in M @ inv(T)
    while _extra_class moved the cell to M @ T (Glint-PR's review). Sheared hexagonal and tetragonal
    cells in basis (a, b, c + a), where T is not its own inverse."""
    drv = _driver(LYSO)
    shear = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1]])
    for M, want in ((_cell(60, 60, 90, 90, 90, 60) @ shear, "6/mmm"),
                    (cell_to_Ar(79.0, 79.0, 38.0, 90, 90, 90) @ shear, "4/mmm")):
        P = sd.lattice_point_group(M, drv.EXTRA_METRIC_TOL)
        name, T = sd.name_point_group(P, drv.EXTRA_FALLBACK)
        assert name == want and drv._metric_fits(_G(M @ T), sd.laue_ops(name)), (want, name, T)


def test_a_lattice_point_group_is_closed():
    """Near the edge of the per-element tolerance the passing operators were not a group: a relock onto
    50/50.457/50.284, 90.43/89.46/89.03 gave 16 non-closed ones (Glint-PR's review), used as merge ops."""
    rng = np.random.default_rng(0)
    cells = [(50, 50.457, 50.284, 90.43, 89.46, 89.03)] + [
        tuple(50 * (1 + rng.uniform(-0.02, 0.02, 3))) + tuple(90 * (1 + rng.uniform(-0.02, 0.02, 3)))
        for _ in range(300)]
    bad = []
    for c in cells:
        P = [np.asarray(p, int) for p in sd.lattice_point_group(cell_to_Ar(*c), sd.StreamDriver.EXTRA_METRIC_TOL)]
        codes = {p.tobytes() for p in P}
        if not all((a @ b).tobytes() in codes for a in P for b in P) or len(P) not in sd._HOLOHEDRY_BY_ORDER:
            bad.append((c, len(P)))
    assert not bad, (len(bad), bad[:3])


TESTS = (test_a_relocked_cell_the_class_does_not_fit_is_merged_under_its_own_class,
         test_the_evidence_rule_keeps_a_relative_only_when_the_frame_backs_it,
         test_a_relocked_cell_the_class_fits_still_inherits_it,
         test_unrescued_primary_misses_do_not_block_a_new_cells_relock,
         test_relock_votes_drop_active_cells_and_their_index_two_relatives,
         test_an_anisotropic_extra_does_not_inherit_a_class_it_does_not_fit,
         test_the_chunk_stamp_follows_the_header_holohedry_not_the_merge_class,
         test_a_doubled_axis_relative_does_not_relock_under_the_strict_rule,
         test_the_primarys_alias_does_not_relock_by_default,
         test_a_doubled_axis_sample_relocks_when_its_frames_back_it,
         test_a_wrong_subcell_primary_gains_the_true_cell,
         test_a_doubled_axis_sample_can_relock_with_the_lone_rule,
         test_an_extras_frames_land_in_settings_its_own_class_merges,
         test_an_extras_own_low_class_reaches_the_known_cell_engine,
         test_a_primitive_rhombohedral_extra_merges_under_its_class,
         test_explicit_ops_keep_the_operators_but_the_stamp_is_tested,
         test_a_centered_extra_in_a_primitive_basis_keeps_its_lattice_symmetry,
         test_an_extras_class_is_chosen_in_its_own_setting,
         test_a_relative_is_dropped_only_against_an_active_cell_on_the_frame,
         test_the_evidence_rules_fallback_and_failures_are_reported,
         test_the_primarys_alias_does_not_vote_when_the_search_misses_the_primary,
         test_a_mis_set_evidence_threshold_raises,
         test_a_sheared_extra_is_named_in_the_basis_it_is_moved_to,
         test_a_lattice_point_group_is_closed,
         test_index_three_relatives_are_relatives_too,
         test_the_primarys_tripled_alias_does_not_relock_by_default,
         test_a_tripled_axis_sample_relocks_when_its_frames_back_it,
         test_a_wrong_index_three_subcell_primary_gains_the_true_cell,
         test_the_primarys_tripled_alias_does_not_vote_when_the_search_misses_the_primary)

if __name__ == "__main__":
    ok = 0
    for t in TESTS:
        try:
            t(); ok += 1; print(f"PASS  {t.__name__}")
        except Exception as e:
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"{ok}/{len(TESTS)} passed")
    raise SystemExit(0 if ok == len(TESTS) else 1)
