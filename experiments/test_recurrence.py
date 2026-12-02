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
