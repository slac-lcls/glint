"""Unit tests for glint.recurrence (CPU, no torch)."""
import math, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from glint.recurrence import RecurrenceTest, binom_sf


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
    T = RecurrenceTest()
    for i in range(n):
        real = [truth if rng.random() < rate else rand_cell(rng)]
        d = T.update(real, [rand_cell(rng)])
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
    T = RecurrenceTest()
    d = None
    for i in range(600):
        real = [common if rng.random() < 0.05 else rand_cell(rng)]
        null = [common if rng.random() < 0.05 else rand_cell(rng)]
        d = T.update(real, null) or d
    assert d is None, d


def test_finer_lattices_contain_the_true_cell_in_both_bases():
    from glint.recurrence import finer_lattices
    from glint.multishot import same_lattice
    T = cellmat(79.17, 79.17, 37.96)
    for H in (np.diag([1, 1, 3]), np.array([[2, 1, 0], [0, 1, 0], [0, 0, 1]]), np.diag([2, 2, 1])):
        C = T @ H
        assert any(same_lattice(F, T) for _, F in finer_lattices(C)), H
        Tr, Cr = np.linalg.inv(T).T, np.linalg.inv(C).T
        assert any(same_lattice(F, Tr) for _, F in finer_lattices(Cr)), ("recip", H)


def supercell_stream(seed, sub_alpha, rate_true=0.015, rate_super=0.04, n=1500):
    """P8's r0016-unrefined failure in miniature: an index-3 supercell recurs MORE often than the true cell."""
    T = cellmat(79.33, 79.46, 38.41)
    C = T @ np.diag([1, 1, 3])
    rng = np.random.default_rng(seed)
    R = RecurrenceTest(sub_alpha=sub_alpha)
    for i in range(n):
        u = rng.random()
        real = [T if u < rate_true else C if u < rate_true + rate_super else rand_cell(rng)]
        d = R.update(real, [rand_cell(rng)])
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
    R = RecurrenceTest()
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
    R = RecurrenceTest()
    i = 0
    for real in ([T], [T]) + ([C],) * 30:              # the finer lattice twice (alive, not passing), then C
        R.update(list(real), [rand_cell(rng)])
        i += 1
        if R._defer_n0 is not None:
            break
    assert R._defer_n0 is not None and R.decision is None, (i, R.sub_deferrals)
    deadline = int(np.ceil(R.sub_patience * R._defer_n0))
    for _ in range(10):                                 # C keeps recurring while the lock waits...
        R.update([C], [rand_cell(rng)])
    assert R.decision is None and R.n < deadline, (R.n, deadline)
    while R.n < deadline + 5 and R.decision is None:
        R.update([], [rand_cell(rng)])                   # ...then blank frames: nothing can rise
    assert R.decision is not None and R.n == deadline, (R.n, deadline)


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
