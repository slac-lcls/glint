"""Unit tests for glint.recurrence (CPU, no torch)."""
import math, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from glint.recurrence import RecurrenceEvidence, RecurrenceTest, binom_sf, recurrence_p


def cellmat(a, b, c, al=90, be=90, ga=90):
    al, be, ga = np.radians([al, be, ga])
    cx = c * np.cos(be); cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    return np.column_stack([[a, 0, 0], [b * np.cos(ga), b * np.sin(ga), 0], [cx, cy, np.sqrt(c * c - cx * cx - cy * cy)]])


def rand_cell(rng):
    a, b, c = np.sort(rng.uniform(20, 120, 3))
    return cellmat(a, b, c, *rng.uniform(75, 105, 3))


def test_binom_sf_matches_direct_sum():
    for n, p, s in [(10, 0.3, 4), (400, 0.0025, 9), (50, 0.5, 0), (5, 0.1, 6)]:
        direct = sum(math.comb(n, k) * p**k * (1 - p)**(n - k) for k in range(s, n + 1))
        assert abs(binom_sf(s, n, p) - direct) < 1e-12 * max(1, direct), (n, p, s)


def test_matches_is_same_lattice():
    from glint.multishot import same_lattice
    from glint.recurrence import fingerprint, matches
    rng = np.random.default_rng(3)
    base = [rand_cell(rng) for _ in range(40)]
    agree = 0; total = 0
    for A in base:
        for B in [A @ np.diag(1 + rng.normal(0, 0.03, 3)) for _ in range(5)] + base[:10]:
            total += 1
            agree += bool(matches(fingerprint(A), fingerprint(B)[None])[0]) == same_lattice(A, B)
    assert agree == total, f"{total - agree}/{total} disagree"


def stream(rng, n, rate, truth):
    T = RecurrenceTest(n_null=1)
    for i in range(n):
        real = [truth if rng.random() < rate else rand_cell(rng)]
        d = T.update(real, [[rand_cell(rng)]])
        if d is not None:
            return T, d
    return T, None


def test_low_rate_true_cell_locks():
    truth = cellmat(79.17, 79.17, 37.96)
    rng = np.random.default_rng(1)
    T, d = stream(rng, 1000, 0.03, truth)
    assert d is not None, "no lock at a 3% hit rate in 1000 frames"
    from glint.multishot import same_lattice
    assert same_lattice(d["cell"], truth), d


def test_pure_chance_stream_never_locks():
    truth = cellmat(79.17, 79.17, 37.96)
    locks = 0
    for seed in range(20):
        T, d = stream(np.random.default_rng(100 + seed), 500, 0.0, truth)
        locks += d is not None
    assert locks == 0, f"{locks}/20 chance streams locked"


def test_cell_that_recurs_in_the_null_too_is_refused():
    # a cell the scramble also produces at the same rate is not evidence
    common = cellmat(50, 60, 70)
    rng = np.random.default_rng(7)
    T = RecurrenceTest(n_null=1)
    d = None
    for i in range(600):
        real = [common if rng.random() < 0.05 else rand_cell(rng)]
        null = [common if rng.random() < 0.05 else rand_cell(rng)]
        d = T.update(real, [null]) or d
    assert d is None, d


def test_finer_lattices_contain_the_true_cell():
    from glint.recurrence import finer_lattices
    from glint.multishot import same_lattice
    T = cellmat(79.17, 79.17, 37.96)
    for H in (np.diag([1, 1, 3]), np.array([[2, 1, 0], [0, 1, 0], [0, 0, 1]]), np.diag([2, 2, 1])):
        C = T @ H
        assert any(same_lattice(F, T) for _, F in finer_lattices(C)), H


def test_finer_lattices_come_reduced():
    """Every index 2-4 supercell of a tetragonal cell, reduced as the blind search reduces it: the finer lattice
    that is the true one must come as 38/79/79 and not as a sheared basis of it. On the unreduced M @ inv(H), 40 of
    these 55 came sheared, and same_lattice cannot see it because it reduces both sides."""
    from glint.alias_gate import hnf_matrices
    from glint.lattice import buerger_reduce, reduced_params
    from glint.recurrence import finer_lattices
    T = cellmat(79.0, 79.0, 38.0)
    n = 0
    for d in (2, 3, 4):
        for H in hnf_matrices(d):
            S = buerger_reduce(T @ H)
            hits = [F for dd, F in finer_lattices(S) if dd == d
                    and np.allclose(reduced_params(F)[0], [38, 79, 79], atol=0.5)
                    and reduced_params(F)[1].max() < 0.01]
            assert hits, (d, H)
            for F in hits:
                assert np.allclose(np.sort(np.linalg.norm(F, axis=0)), [38, 79, 79], atol=0.5), (d, H, F)
                n += 1
    assert n >= 55, n


def test_recurrence_p_is_the_exact_test_of_equal_rates():
    assert abs(recurrence_p(7, 0) - 2.0 ** -7) < 1e-12 and abs(recurrence_p(3, 1) - 5 / 16) < 1e-12
    assert recurrence_p(0, 5) == 1.0
    assert abs(recurrence_p(3, 0, 4) - 0.2 ** 3) < 1e-12 and abs(recurrence_p(2, 1, 4) - (3 * .04 * .8 + .008)) < 1e-12


def test_four_copies_lock_sooner_than_one():
    """The same low-rate stream, cell never seen in a scramble: n_null = 4 needs 0.43 times the sightings of 1."""
    truth = cellmat(79.17, 79.17, 37.96)
    frames = {1: [], 4: []}
    for seed in range(5):
        for k in frames:
            rng = np.random.default_rng(seed)
            hits = rng.random(3000) < 0.03
            R = RecurrenceTest(n_null=k)
            for h in hits:
                if R.update([truth if h else rand_cell(rng)], [[rand_cell(rng)] for _ in range(k)]) is not None:
                    break
            assert R.decision is not None, (k, seed)
            frames[k].append(R.n)
    assert np.median(frames[4]) < 0.7 * np.median(frames[1]), frames


def test_every_copy_is_counted():
    c = cellmat(50, 60, 70)
    R = RecurrenceTest(n_null=4)
    R.update([c], [[c], [c], [], [c]])
    R.update([c], [[], [c], [], []])
    assert R.support[0] == 2 and R.null_count(0) == 4, (R.support, R.null_count(0))
    for bad in ([], [[c]], [[c]] * 5):                  # a copy left out would make every p-value too small
        try:
            R.update([c], bad)
        except ValueError:
            continue
        raise AssertionError(f"{len(bad)} copies accepted with n_null = 4")


def test_frames_that_favour_one_cell_do_not_lock_it():
    """Calibration of n_null = 4 when chance is not the same on every frame: one frame in ten gives the cell half
    the time, real and scrambled alike (as a frame's |q| list can), so a frame's copies agree with each other."""
    common = cellmat(50, 60, 70)
    locks = 0
    for seed in range(200):
        rng = np.random.default_rng(1000 + seed)
        R = RecurrenceTest(alpha=0.05, sub_alpha=None, n_null=4)
        for _ in range(300):
            p = 0.5 if rng.random() < 0.1 else 0.0
            R.update([common] if rng.random() < p else [], [[common] if rng.random() < p else [] for _ in range(4)])
        locks += R.decision is not None
    assert locks <= 200 * 0.05, f"{locks}/200 locked"


def test_a_cell_equally_common_in_both_arms_locks_no_more_than_alpha():
    """One cell on 5% of the real frames and, independently, 5% of the scrambled ones. At alpha = 0.05 the old
    plug-in binomial locked it on 22 of these 200 streams."""
    common = cellmat(50, 60, 70)
    locks = old = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        R = RecurrenceTest(alpha=0.05, sub_alpha=None, n_null=1)
        was = False
        for n in range(1, 401):
            before = int(R.support.max()) if len(R.support) else 0
            R.update([common] if rng.random() < 0.05 else [], [[common] if rng.random() < 0.05 else []])
            s = int(R.support.max()) if len(R.support) else 0
            if s > before and s >= 3:
                was = was or binom_sf(s, n, (R.null_count(0) + 1) / (n + 1)) * (s - 2) < 0.05
        locks += R.decision is not None
        old += was
    assert locks <= 200 * 0.05, f"{locks}/200 locked"
    assert old > 200 * 0.05, f"the old test locked only {old}/200: this stream cannot tell the two apart"


def supercell_stream(seed, sub_alpha, rate_true=0.015, rate_super=0.04, n=1500, n_null=1):
    """P8's r0016-unrefined failure in miniature: an index-3 supercell recurs MORE often than the true cell."""
    T = cellmat(79.33, 79.46, 38.41)
    C = T @ np.diag([1, 1, 3])
    rng = np.random.default_rng(seed)
    R = RecurrenceTest(sub_alpha=sub_alpha, n_null=n_null)
    for i in range(n):
        u = rng.random()
        real = [T if u < rate_true else C if u < rate_true + rate_super else rand_cell(rng)]
        d = R.update(real, [[rand_cell(rng)] for _ in range(n_null)])
        if d is not None:
            return R, d, T, C
    return R, None, T, C


def test_supercell_locks_without_the_check():
    # the instrument can fail: with the check off, this stream locks the supercell
    from glint.multishot import same_lattice
    wrong = 0
    for seed in range(5):
        R, d, T, C = supercell_stream(seed, None)
        wrong += d is not None and same_lattice(d["cell"], C)
    assert wrong >= 4, f"only {wrong}/5 locked the supercell with the check off"


def test_finer_check_locks_the_true_cell_instead():
    # true cell and its index-3 supercell recurring at comparable rates (r0016 unrefined: 13 of 21 orders
    # still locked the true cell without the check). Defaults: defer on >= 2 real frames, patience 4x.
    from glint.multishot import same_lattice
    true = sum(same_lattice(supercell_stream(seed, 0.01, rate_true=0.03, rate_super=0.04)[1]["cell"],
                            cellmat(79.33, 79.46, 38.41)) for seed in range(10))
    assert true >= 9, f"{true}/10"
    got = [supercell_stream(seed, 0.01, rate_true=0.03, rate_super=0.04, n_null=4)[1] for seed in range(10)]
    true = sum(d is not None and same_lattice(d["cell"], cellmat(79.33, 79.46, 38.41)) for d in got)
    assert true >= 9, f"{true}/10 with four copies"


def test_finer_check_leaves_a_lone_supercell_alone():
    # nothing finer recurs: the check must not invent a cell
    from glint.multishot import same_lattice
    R, d, T, C = supercell_stream(3, 0.01, rate_true=0.0, rate_super=0.04)
    assert d is not None and same_lattice(d["cell"], C) and "sub_index" not in d, d



def test_finer_check_takes_the_division_at_the_centre_of_its_frames():
    """P11: the supercell r0016-unrefined locked on order shuffle_s1 (P9). finer_lattices enumerates a
    sheared index-3 division (4.1 deg off 90) before the reference one (1.1 deg), and matches() counts both
    against the same frames, so support ties. The frames sit around the reference; the lock must too."""
    from glint.recurrence import finer_lattices, fingerprint
    from glint.multishot import same_lattice
    rep = np.array([[52.497778527044154, -56.985909885240886, -62.65125679762756],
                    [51.48997193138414, 65.79641104011984, 12.455679350737206],
                    [-31.42371507239701, 10.13722384351845, -90.93759131090896]])
    ref = cellmat(79.327, 79.461, 38.406, 90.111, 89.981, 90.083)
    divs = [F for d, F in finer_lattices(rep, 4) if d == 3]
    i_true = next(i for i, F in enumerate(divs) if same_lattice(F, ref))
    from glint.recurrence import matches
    i_shear = next(i for i, F in enumerate(divs) if i < i_true and not same_lattice(F, ref)
                   and matches(fingerprint(F), np.array([fingerprint(divs[i_true])])).all())
    sheared, true = divs[i_shear], divs[i_true]
    R = RecurrenceTest(n_null=1)
    rng = np.random.default_rng(0)
    R.n = 1500
    jitter = lambda F: F @ (np.eye(3) + rng.normal(0, 0.004, (3, 3)))
    fps = [fingerprint(jitter(true)) for _ in range(18)] + [fingerprint(rand_cell(rng)) for _ in range(200)]
    R.real_fp = np.array(fps); R.real_frame = np.arange(len(fps))
    out = R._finer_check(dict(cell=rep, support=11, null=0, p=1e-7))
    assert out is not None and same_lattice(out["cell"], ref), out
    # the instrument can fail: both divisions are counted on the same frames, so support alone cannot choose
    assert matches(fingerprint(sheared), np.array([fingerprint(true)])).all()
    l, c = __import__("glint.lattice", fromlist=["x"]).reduced_params(out["cell"])
    assert np.degrees(np.arcsin(c.max())) < 2.0, c


def test_deferred_lock_gets_a_look_at_the_deadline_on_blank_frames():
    """A supercell passes while a finer lattice is alive but not passing, so the lock defers. The stream then
    goes blank: no support rises, and the old rule never looked again. One look is due at the deadline."""
    T = cellmat(79.33, 79.46, 38.41)
    C = T @ np.diag([1, 1, 3])
    rng = np.random.default_rng(5)
    R = RecurrenceTest(n_null=1)
    i = 0
    for real in ([T], [T]) + ([C],) * 30:              # the finer lattice twice (alive, not passing), then C
        R.update(list(real), [[rand_cell(rng)]])
        i += 1
        if R._defer_n0 is not None:
            break
    assert R._defer_n0 is not None and R.decision is None, (i, R.sub_deferrals)
    deadline = int(np.ceil(R.sub_patience * R._defer_n0))
    for _ in range(10):                                 # C keeps recurring while the lock waits...
        R.update([C], [[rand_cell(rng)]])
    assert R.decision is None and R.n < deadline, (R.n, deadline)
    while R.n < deadline + 5 and R.decision is None:
        R.update([], [[rand_cell(rng)]])                 # ...then blank frames: nothing can rise
    assert R.decision is not None and R.n == deadline, (R.n, deadline)


def test_deadline_resolves_a_proposal_that_no_longer_passes():
    """A deferred supercell passed when it was proposed. Later looks and clusters tighten the threshold without
    new evidence about it (support 8, no scrambled sighting, 13 clusters: look 6 passes, look 7 does not). The
    deadline must still resolve it, and the finer lattices must still be checked."""
    from glint.multishot import same_lattice
    T = cellmat(79.33, 79.46, 38.41)
    C = T @ np.diag([1, 1, 3])
    rng = np.random.default_rng(5)
    R = RecurrenceTest(n_null=4)
    for _ in range(12):                                  # 12 other cells, each seen twice: m = 13 with C
        c = rand_cell(rng)
        for _ in range(2):
            R.update([c], [[] for _ in range(4)])
    for _ in range(2):                                   # the true cell twice: alive, not passing
        R.update([T], [[] for _ in range(4)])
    # (C's finer lattices are alive on those two; its own cluster makes m = 14, so one sighting more)
    while R._defer_n0 is None:
        R.update([C], [[] for _ in range(4)])
        assert R.n < 60
    assert R.decision is None
    R.looks += 20                                        # what rising supports elsewhere would do
    assert recurrence_p(int(R.support.max()) - 1, 0, 4) * np.sum(R.support >= 2) * (R.looks + 1) > R.alpha
    deadline = int(np.ceil(R.sub_patience * R._defer_n0))
    while R.n < deadline + 5 and R.decision is None:
        R.update([], [[] for _ in range(4)])
    assert R.decision is not None and R.n == deadline, (R.n, deadline)
    assert same_lattice(R.decision["cell"], C) or same_lattice(R.decision["cell"], T), R.decision


def test_deferred_proposal_is_dropped_when_scrambled_copies_catch_up():
    """Same setup as the deadline test, but after the deferral the supercell keeps turning up on the scrambled
    copies (four per frame): its current p-value is no longer below what it passed at, so nothing locks on
    the saved proposal (Copilot on #285)."""
    T = cellmat(79.33, 79.46, 38.41)
    C = T @ np.diag([1, 1, 3])
    rng = np.random.default_rng(5)
    R = RecurrenceTest(n_null=4)
    for _ in range(12):
        c = rand_cell(rng)
        for _ in range(2):
            R.update([c], [[] for _ in range(4)])
    for _ in range(2):
        R.update([T], [[] for _ in range(4)])
    while R._defer_n0 is None:
        R.update([C], [[] for _ in range(4)])
        assert R.n < 60
    assert R.decision is None and R._deferred is not None
    deadline = int(np.ceil(R.sub_patience * R._defer_n0))
    while R.n < deadline + 5 and R.decision is None:
        R.update([], [[C], [C], [C], [C]])               # the null now sees C on every copy
    assert R.decision is None and R._deferred is None, (R.n, R.decision)


def test_dropped_proposal_does_not_hand_its_deadline_to_the_next_one():
    """After a deferred proposal is dropped, the next supercell must get its own patience window. Leaving the
    first window's start in place made a later, unrelated supercell inherit an expired deadline and lock at its
    first look, before its finer lattice had any time (Copilot on #285)."""
    T = cellmat(79.33, 79.46, 38.41)
    C = T @ np.diag([1, 1, 3])
    rng = np.random.default_rng(5)
    R = RecurrenceTest(n_null=4)
    for _ in range(12):
        c = rand_cell(rng)
        for _ in range(2):
            R.update([c], [[] for _ in range(4)])
    for _ in range(2):
        R.update([T], [[] for _ in range(4)])
    while R._defer_n0 is None:
        R.update([C], [[] for _ in range(4)])
        assert R.n < 60
    first_n0 = R._defer_n0
    deadline = int(np.ceil(R.sub_patience * first_n0))
    while R.n < deadline + 5 and R.decision is None:
        R.update([], [[C], [C], [C], [C]])
    assert R.decision is None and R._deferred is None, (R.n, R.decision)
    # a second, unrelated lattice and its supercell, past the first window's deadline
    T2 = cellmat(52.1, 61.7, 88.3)
    C2 = T2 @ np.diag([1, 2, 1])
    for _ in range(2):
        R.update([T2], [[] for _ in range(4)])
    while R.decision is None and (R._defer_n0 is None or R._defer_n0 == first_n0):
        R.update([C2], [[] for _ in range(4)])
        assert R.n < deadline + 200
    assert R.decision is None, ("locked on the first look, on the old window", R.n, R.decision)
    assert R._defer_n0 > first_n0, (R._defer_n0, first_n0)


def test_n_null_is_an_integer():
    assert type(RecurrenceTest(n_null=4.0).n_null) is int
    for bad in (0, 2.5, -1):
        try:
            RecurrenceTest(n_null=bad)
        except ValueError:
            continue
        raise AssertionError(f"n_null={bad} accepted")



def _feed(T, ev, cells_at, n, rng):
    """Push n frames: cells_at(i) gives frame i's real top-1 cell (or None for no candidate)."""
    for i in range(n):
        c = cells_at(i)
        cells = [] if c is None else [c]
        T.update(cells, [[rand_cell(rng)] for _ in range(T.n_null)])
        ev.add(T.n - 1, np.full((3, 3), float(i)), cells, T.last_clusters, T.support)


def _frames_of(ev):
    return sorted(int(q[0, 0]) for q, _ in ev)


def test_evidence_is_bounded_on_a_null_stream():
    rng = np.random.default_rng(5)
    T = RecurrenceTest(alpha=1e-3, n_null=4, sub_alpha=None)
    ev = RecurrenceEvidence(recent=200, per_cluster=16, max_kept=300)
    _feed(T, ev, lambda i: rand_cell(rng), 3000, rng)
    assert T.decision is None
    assert ev.n_evicted > 0 and len(ev) <= 200 + 300 + 16, (len(ev), len(ev.kept), ev.n_evicted)


def test_evidence_cap_evicts_the_least_supported_cluster_first():
    rng = np.random.default_rng(9)
    TRUE = cellmat(79, 79, 38)
    T = RecurrenceTest(alpha=1e-300, n_null=4, sub_alpha=None)
    ev = RecurrenceEvidence(recent=50, per_cluster=16, max_kept=60)
    _feed(T, ev, lambda i: TRUE if i % 10 == 0 else rand_cell(rng), 3000, rng)
    from glint.multishot import same_lattice
    j = next(k for k in range(len(T.cells)) if same_lattice(T.cells[k], TRUE))
    assert j in ev.kept and len(ev.kept[j]) == 16 and ev.n_evicted > 0, (list(ev.kept), ev.n_evicted)


def test_evidence_skips_frames_without_candidates():
    rng = np.random.default_rng(6)
    T = RecurrenceTest(alpha=1e-3, n_null=4, sub_alpha=None)
    ev = RecurrenceEvidence(recent=50, per_cluster=16)
    _feed(T, ev, lambda i: None if i % 2 else rand_cell(rng), 40, rng)
    assert _frames_of(ev) == list(range(0, 40, 2)), _frames_of(ev)


def test_evidence_keeps_the_early_voters_of_a_cell_that_recurs():
    # TRUE on frames 10, 150, 400 and 700; the window holds 200 frames. Frame 10 is still in the window when
    # TRUE recurs at 150, so it is kept; the noise frames of that time are not.
    rng = np.random.default_rng(7)
    TRUE = cellmat(79, 79, 38)
    T = RecurrenceTest(alpha=1e-12, n_null=4, sub_alpha=None)
    ev = RecurrenceEvidence(recent=200, per_cluster=16)
    _feed(T, ev, lambda i: TRUE if i in (10, 150, 400, 700) else rand_cell(rng), 900, rng)
    from glint.multishot import same_lattice
    voters = sorted(int(q[0, 0]) for q, cells in ev if any(same_lattice(c, TRUE) for c in cells))
    assert voters == [10, 150, 400, 700], voters
    assert 10 not in [int(q[0, 0]) for (_, q, _), _ in ev.recent]       # kept although out of the window


def test_evidence_caps_each_recurring_cell():
    rng = np.random.default_rng(8)
    TRUE = cellmat(79, 79, 38)
    T = RecurrenceTest(alpha=1e-300, n_null=4, sub_alpha=None)
    ev = RecurrenceEvidence(recent=20, per_cluster=16)
    _feed(T, ev, lambda i: TRUE, 300, rng)
    assert len(ev.kept) == 1 and len(next(iter(ev.kept.values()))) == 16
    assert len(ev) == 16 + 20 - len(set(range(16)) & set(range(280, 300))), len(ev)

if __name__ == "__main__":
    fails = 0
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f(); print("ok  ", name)
            except AssertionError as e:
                fails += 1; print("FAIL", name, e)
    print("ALL PASS" if not fails else f"FAILURES: {fails}")
    sys.exit(1 if fails else 0)
