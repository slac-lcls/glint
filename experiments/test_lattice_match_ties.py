"""same_lattice and its copies give one verdict per lattice, whichever reduced basis buerger_reduce returns.

WHY THIS EXISTS (review r3, finding D-01). A reduced basis is the three shortest independent lattice vectors, and
it is not unique when vectors tie in length. A face-centered cubic lattice has six shortest pairs, so refinement
noise decides between |cos| (0.5, 0.5, 0.5) and (0, 0.5, 0.5); rhombohedral cells with c/a above about 2.45 and
some body-centered orthorhombic cells have the same ties. same_lattice compared the sorted |cos| of one basis
each, so it called right cells wrong: hybrid_index dropped correctly indexed frames and the consensus split one
lattice in two. The same comparison accepted some different lattices, because sorting |cos| loses the signs and
which angle belongs to which axes.

The truth here comes from how each pair is made (an integer change of basis, or not), never from the fingerprint.

  PYTHONPATH=. python experiments/test_lattice_match_ties.py      # exit 0 = all pass  (numpy only)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from glint import alias_gate, lattice, multishot                             # noqa: E402
from glint.lattice import cell_to_Ar, random_rotation                   # noqa: E402
from glint.multishot import consensus_cell, same_lattice, same_lattice_many   # noqa: E402
from glint.recurrence import fingerprint, matches                       # noqa: E402
from glint.running_consensus import RunningConsensus                    # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}{'  ' + str(detail) if detail != '' else ''}", flush=True)
    if not ok:
        FAILS.append(name)


F = .5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.]])
I = .5 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1.]])


def hR(a, c):
    return np.column_stack([[a / 2, a / (2 * 3 ** .5), c / 3], [-a / 2, a / (2 * 3 ** .5), c / 3],
                            [0, -a / 3 ** .5, c / 3]])


TIED = [("cF a=80", 80 * F), ("hR 60/180", hR(60, 180)), ("hR 60/300", hR(60, 300)),
        ("oI 50/70/90", np.diag([50., 70, 90]) @ I)]
PLAIN = [("cP 60", 60 * np.eye(3)), ("cI a=66", 66 * I), ("tP 79/79/38", np.diag([79., 79, 38])),
         ("hP 60/60/100", cell_to_Ar(60, 60, 100, 90, 90, 120)), ("hR 60/120", hR(60, 120)),
         ("aP 50/60/70/80/85/95", cell_to_Ar(50, 60, 70, 80, 85, 95))]
rng = np.random.default_rng(3)
_U = [u for u in rng.integers(-1, 2, (3000, 3, 3)) if abs(round(np.linalg.det(u))) == 1]


def copies(M, n, noise=0.002):
    """n crystals of lattice M: random orientation, random integer basis, `noise` relative error on the cell."""
    return [random_rotation(rng) @ M @ (np.eye(3) + rng.normal(0, noise, (3, 3))) @ _U[rng.integers(len(_U))]
            for _ in range(n)]


print("noisy copies of one lattice match its cell and each other, in both argument orders")
for name, M in TIED + PLAIN:
    X = copies(M, 60)
    ref = sum(same_lattice(x, M) and same_lattice(M, x) for x in X)
    pair = sum(same_lattice(a, b) and same_lattice(b, a) for a, b in zip(X, X[1:]))
    check(f"{name}", ref == 60 and pair == 59, f"to the cell {ref}/60, pairs {pair}/59")

print("\nevery cached copy of the rule agrees: one lattice is one group")
reduced = getattr(lattice, "reduced_cell", lattice.reduced_params)
for name, M in TIED:
    X = copies(M, 60)
    check(f"{name}: consensus_cell support", consensus_cell(X)[1] == 60, consensus_cell(X)[1])
    for merge in (True, False):
        rc = RunningConsensus(merge=merge)
        rc.add_frame(X)
        check(f"{name}: RunningConsensus(merge={merge}) support", rc.leaders()[1:] == (60, 0), rc.leaders()[1:])
    k = int(matches(fingerprint(M), np.array([fingerprint(x) for x in X])).sum())
    check(f"{name}: recurrence.matches", k == 60, f"{k}/60")
    k = sum(alias_gate._family_index([reduced(M)], x) == 0 for x in X)
    check(f"{name}: alias_gate._family_index", k == 60, f"{k}/60")

print("\ndifferent lattices with the same lengths and the same sorted |cos| do not match")
for name, a, b in (("the 80 degree angle between other axes", (50, 60, 70, 80, 90, 90), (50, 60, 70, 90, 90, 80)),
                   ("an 84 degree angle between other axes", (50, 60, 70, 84, 90, 90), (50, 60, 70, 90, 90, 84)),
                   ("an 86 degree angle between other axes", (50, 60, 70, 86, 90, 90), (50, 60, 70, 90, 90, 86)),
                   ("an 84 degree angle, axes 7 % apart swapped", (50, 65, 70, 90, 90, 84), (50, 65, 70, 90, 84, 90)),
                   ("three acute angles against three obtuse", (50, 60, 70, 78, 78, 78), (50, 60, 70, 102, 102, 102))):
    A, B = cell_to_Ar(*a), cell_to_Ar(*b)
    check(f"same_lattice: {name}", not same_lattice(A, B) and not same_lattice(B, A))
    check(f"consensus_cell: {name}", consensus_cell(copies(A, 6) + copies(B, 5))[1] == 6)
    check(f"recurrence.matches: {name}", not matches(fingerprint(A), fingerprint(B)[None])[0])

print("\nno new false match: sublattices, near misses, and noise on a right angle")
bad = 0
for name, M in TIED + PLAIN:
    D = alias_gate.derivative_lattices(M, 3)[1:]
    bad += sum(same_lattice(x, d) for d in D for x in copies(M, 1) + copies(d * 1.06, 1))
check("index-2 and index-3 sublattices, and copies 6 % larger", bad == 0, f"{bad} matched")
check("cF against the cP, cI cells of the same volume",
      not any(same_lattice(80 * F, X) for X in (80 * 4 ** (-1 / 3) * np.eye(3), 80 * 2 ** (-1 / 3) * I)))
check("one orthogonal cell refined to 92 and to 88 degrees still matches",
      same_lattice(cell_to_Ar(50, 60, 70, 92, 92, 92), cell_to_Ar(50, 60, 70, 88, 88, 88)))

print("\nthe alias gate's family check is the rule of same_lattice: lengths against the mean, and the volume")
W = cell_to_Ar(100, 120, 140, 90, 90, 90)
for name, cell, want in (("one axis 5.1 % longer", (105.1, 120, 140), True), ("one axis 6 % longer", (106, 120, 140), False),
                         ("all axes 4.5 % longer, 14 % in volume", (104.5, 125.4, 146.3), False)):
    M = cell_to_Ar(*cell, 90, 90, 90)
    got = [alias_gate._family_index([reduced(x)], y) == 0 for x, y in ((M, W), (W, M))]
    check(name, got == [want, want] and bool(same_lattice(M, W)) == want, got)

print("\nsame_lattice_many, the batched engine's check, gives same_lattice's verdict on every basis")
for name, M in TIED + PLAIN:
    X = (copies(M, 30) + copies(M, 30, 0.02) + copies(M, 30, 0.05)
         + copies(M @ np.diag([1.04, 1, 0.97]), 10) + [2 * M, M @ np.diag([1, 1, 2]), np.zeros((3, 3)),
                                                       np.full((3, 3), np.nan), M[:, [0, 1, 1]], M @ np.diag([1, 1, 1e-4])])
    with np.errstate(all="ignore"):
        one = [bool(same_lattice(x, M)) for x in X]
        many = same_lattice_many(np.array(X), M).tolist()
    check(name, one == many and 30 <= sum(one) < len(X), f"{sum(one)}/{len(X)} match, {sum(a != b for a, b in zip(one, many))} differ")
flat = np.array([[60., 0, 0], [0, 70, 0], [0, 0, 1.]]).T
for x, name in ((flat, "a very flat cell"), (80 * F, "cF")):
    l, c = lattice.reduced_cells(np.array([x, x]))
    L, C = lattice.reduced_cell(x)
    check(f"reduced_cells agrees with reduced_cell on {name}", np.allclose(l, L) and np.allclose(c, C, atol=1e-12))
check("an empty batch gives an empty mask", same_lattice_many(np.zeros((0, 3, 3)), 80 * F).shape == (0,))

print("\nthe vote: one pass per group gives the groups of the cell-by-cell loop, for far fewer comparisons")


def by_cell(reps, RP, rtol, ctol, vtol):
    """First match wins, one cell at a time: the definition the vote has to keep."""
    groups = []
    for idx, w in reps:
        (l, c), d = RP[idx]
        for g in groups:
            (lj, cj), dj = RP[g[0]]
            if (abs(d - dj) <= vtol * 0.5 * (d + dj) and (np.abs(l - lj) <= rtol * 0.5 * (l + lj)).all()
                    and lattice.same_angles(l, c, lj, cj, rtol, ctol)):
                g[1] += w; g[2].append(idx)
                break
        else:
            groups.append([idx, w, [idx]])
    return sorted(groups, key=lambda g: g[1], reverse=True)


rng = np.random.default_rng(5)
false = [cell_to_Ar(*np.sort(rng.uniform(35, 130, 3)), *rng.uniform(70, 110, 3)) for _ in range(400)]
pool = false + [x for _, M in TIED[:3] + PLAIN[:3] for x in copies(M, 25, 0.03)]
pool += [np.zeros((3, 3)), np.zeros((3, 3)), np.full((3, 3), np.nan), np.full((3, 3), np.inf), pool[0], pool[0]]
pool = [pool[i] for i in rng.permutation(len(pool))]
reps = [(i, int(w)) for i, w in enumerate(rng.integers(1, 4, len(pool)))]
with np.errstate(all="ignore"):
    RP = [(lattice.reduced_cell(M), abs(np.linalg.det(M))) for M in pool]
    real, calls = multishot.same_angles, [0]
    old = os.environ.get("GLINT_CONSENSUS_STABLE")
    os.environ["GLINT_CONSENSUS_STABLE"] = "0"                # arrival order, so the loop above sees the same order
    multishot.same_angles = lambda *x: (calls.__setitem__(0, calls[0] + 1), real(*x))[1]
    try:
        for tol in ((0.05, 0.06, 0.10), (0.10, 0.12, 0.30)):
            want, got = by_cell(reps, RP, *tol), []
            calls[0] = 0
            multishot._grp_reduced(reps, RP, *tol, groups_out=got)
            check(f"tolerances {tol}", got == want and 20 < len(got) < len(pool) - 100 and calls[0] <= len(got),
                  f"{len(got)} groups of {len(pool)} cells, {calls[0]} angle comparisons")
    finally:
        multishot.same_angles = real
        os.environ.pop("GLINT_CONSENSUS_STABLE")
        if old is not None:
            os.environ["GLINT_CONSENSUS_STABLE"] = old

print(f"\n{'FAILURES: ' + ', '.join(FAILS) if FAILS else 'ALL PASS'}")
if FAILS:
    print(f"{len(FAILS)} checks failed")
sys.exit(1 if FAILS else 0)
