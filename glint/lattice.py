"""Unit-cell / lattice conventions.

Crystallographic convention, no 2*pi factor:

    Ar  = real-space basis, columns (a, b, c)           [Angstrom]
    Br  = reciprocal basis,  columns (a*, b*, c*)        [1/Angstrom]
        = inv(Ar).T          so that  Ar.T @ Br = I  (a*.a = 1, a*.b = 0, ...)

A reciprocal-lattice node h = (h,k,l) sits at  g = Br @ h.
With a crystal orientation R in SO(3) the *observed* node is  g = R @ Br @ h.

Key identity used throughout the indexer
-----------------------------------------
Let  M = R @ Ar  (columns are the rotated *real* lattice vectors R a, R b, R c).
Then the observed reciprocal vectors satisfy

    g = M^{-T} h          (since (R Ar)^{-T} = R Br)
    h = round(M.T @ g)    (recover Miller indices once M is known)

So indexing == finding M, and the FFT of the observed point cloud {g_i}
peaks at the columns of M and their integer combinations (the direct lattice).
"""

from __future__ import annotations

import numpy as np


def cell_to_Ar(a, b, c, alpha, beta, gamma):
    """Cell parameters (lengths in A, angles in degrees) -> real basis Ar (columns a,b,c).

    Standard crystallographic setup: a along x, b in the xy-plane.
    """
    al, be, ga = np.radians([alpha, beta, gamma])
    ca, cb, cg = np.cos([al, be, ga])
    sg = np.sin(ga)
    # volume factor
    vfac = np.sqrt(max(1.0 - ca**2 - cb**2 - cg**2 + 2 * ca * cb * cg, 1e-12))
    av = np.array([a, 0.0, 0.0])
    bv = np.array([b * cg, b * sg, 0.0])
    cv = np.array([c * cb, c * (ca - cb * cg) / sg, c * vfac / sg])
    return np.column_stack([av, bv, cv])


def Ar_to_Br(Ar):
    """Reciprocal basis (columns a*,b*,c*) from real basis."""
    return np.linalg.inv(Ar).T


def cell_params(Ar):
    """(a,b,c,alpha,beta,gamma) from a real basis matrix (columns a,b,c)."""
    a, b, c = Ar.T
    la, lb, lc = (np.linalg.norm(v) for v in (a, b, c))
    ang = lambda u, v: np.degrees(
        np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))
    )
    return (la, lb, lc, ang(b, c), ang(a, c), ang(a, b))


# Two axis lengths count as "equal" -- a tetragonal/hexagonal a = b pair -- when they agree to this
# relative tolerance: the rtol same_lattice / consensus_cell (glint.multishot) already use to call two
# edge lengths the same edge, reused here rather than inventing a second notion of equality. A
# per-frame unconstrained refine scatters a and b of a tetragonal crystal by well under 1%, so every
# frame lands on the same branch of standardize_axes as the reference cell. The tolerance is NOT
# taken as proof that the pair is symmetry-equivalent: a genuinely orthorhombic cell whose a and b
# happen to fall inside it (100/103/150) is still standardized by lengths alone, a the shorter of
# the pair, so every frame of it lands in ONE setting too -- which is all the hkl grid, the merge
# and the CrystFEL handoff need from a setting.
AXIS_EQUAL_RTOL = 0.05


# Which axis rule a Laue class implies. The class is what a length rule cannot know, and guessing it
# from lengths alone is where the setting used to go unstable (glint#185 review): a cell whose three
# axes are all within the tolerance has no "equal pair" a tolerance can identify.
UNIQUE_C_LAUE = ("4/m", "4/mmm", "-3", "-3m1", "-31m", "6/m", "6/mmm")   # one unique axis, goes to c
LENGTH_ORDER_LAUE = ("mmm",)                                            # a <= b <= c IS the setting
# Everything else -- triclinic, the monoclinic settings, the rhombohedral settings and the cubic
# classes -- is left exactly as handed in: no length rule locates a monoclinic unique axis or a
# rhombohedral 3-fold, and for cubic every axis is equivalent so any permutation is already standard.

# The classes for which the known-cell engines seed the third axis at both hands whatever its tilt
# (replica_gpu._both_hands). The engines place the longest axis analytically from the other two; its mirror
# seed is a lattice vector only if a 2-fold of the lattice lies along it, and these classes do not guarantee
# one there: triclinic, monoclinic (the unique axis need not be the longest) and the rhombohedral-axes
# classes (-3_R has no 2-fold; -3m_R's lie along [1-10], never along a cell axis).
LOW_LAUE = ("-1", "2/m", "2/m_uaa", "2/m_uab", "2/m_uac", "-3_R", "-3m_R")


def standardize_axes(M, laue=None, rtol=AXIS_EQUAL_RTOL, centering=None):
    """Bravais-aware standard setting of a real-space basis (columns of ``M`` = a, b, c).

    The ONE axis-setting rule behind ``predict._canonical_axes`` (the per-frame setting the merge and
    the CrystFEL ``--indexing=file`` handoff use) and ``stream_driver._conventional_tetragonal`` (the
    reference cell the ``HKLGrid`` and the merge operators are built on). Those used to be two rules
    -- sort-by-length (long, long, short) versus most-equal-pair -- which agree for c < a (lysozyme
    79/79/38) and disagree for c > a: (long, long, short) puts the 4-fold axis of 58/58/130 in b, so
    a frame in that setting was predicted against a grid built for (58, 58, 130) and lost ~19% of its
    reflections, and the merge folded (h,0,0) with (0,k,0) while keeping (h,0,0) apart from its true
    equivalent (0,0,l) (glint#181).

    ``laue`` names the Laue class the caller is merging under (``stream_driver.laue_name`` keys, e.g.
    "4/mmm", "mmm", "2/m_uab", "-3m1"), and it decides the rule:

      * ``UNIQUE_C_LAUE`` (tetragonal, trigonal, hexagonal) -- the class guarantees exactly one
        unique axis, so the closest-length pair becomes a, b (a the SHORTER of the two) and the
        outlier becomes c, the axis the operators rotate about, whether c is short or long.
      * ``LENGTH_ORDER_LAUE`` (orthorhombic) -- a <= b <= c, with NO tolerance anywhere in the
        decision.
      * anything else, and ``laue=None`` on a caller that knows no class -- see below.

    Passing the class is what makes the setting stable. Deciding it from lengths alone cannot work
    when all three are similar: 100/103/106 has TWO pairs inside a 5% tolerance, so a closest-pair
    rule picked (103, 106) while a refine-sized change to 100/102.8/106 picked (100, 102.8) -- the
    same clearly ordered orthorhombic axes standardizing to different unique axes on consecutive
    frames, which ``mmm`` cannot absorb and which puts the grid and the merge back in disagreement
    (Copilot review of glint#185).

    So without a class this refuses to guess: the equal-pair rule is applied only when EXACTLY ONE
    pair lies within ``rtol`` -- the unambiguous case, 79/79/38 or 58/58/130 or a pseudo-tetragonal
    100/103/150 -- and otherwise the cell falls back to (long, long, short), the order
    ``_canonical_axes`` has always produced. Both cells of the example above take that fallback and
    land in the same setting, which is the property the caller needs.

    In every branch the setting is a function of the three LENGTHS alone, never of the order the
    indexer happened to hand the columns back in (a <= b always inside a chosen pair). For a true
    tetragonal cell a <-> b is a 4/mmm operator, so which of two equal-to-the-jitter axes is called a
    cannot affect the merge or the grid.

    KNOWN LIMIT -- the classes where a <-> b is NOT an operator. 4/m, -3 and 6/m contain only powers
    of the c-axis rotation plus inversion, so the reindexing that relates [a, b, c] to [b, a, -c] (a
    2-fold about [110]) lies outside the group, and two frames of the same crystal whose refined a
    and b differ only by noise can be sorted into settings the merge then treats as inequivalent.
    This is the ordinary merohedral indexing ambiguity of those classes, not something the sort
    introduces: the two settings are indistinguishable from the cell metric, which is all any
    standardizer sees, and resolving them needs the INTENSITIES (a Brehm-Diederichs-style pass over
    the merged data). Sorting by length at least makes the choice deterministic per frame rather than
    inheriting the indexer's column order. Nothing in the merge currently resolves it, so results
    merged under 4/m, -3 or 6/m carry that ambiguity; the tetragonal work in this repo runs under
    4/mmm, where a <-> b is an operator and the question does not arise (Copilot review of glint#185).

    The result is a column permutation of ``M``; when that permutation is odd one column is negated so
    det > 0 (a proper, right-handed basis). WHICH column is the same function of the setting rule in
    every branch: the unique-axis-c rule negates c, the length-order rule negates a. It has to be the
    same on both sides, because ``predict._canonical_axes`` (no class) and ``_conventional_tetragonal``
    (laue="4/mmm") standardize the SAME left-handed cell and must land on the same basis -- when the
    class-free path flipped a while the class-aware path flipped c, the two disagreed by 2|c| on
    58/58/130 and the frames were predicted against a grid in the other setting (glint#185). Either
    flip is a merge operator of the class that selects the rule -- (h,k,l) -> (h,k,-l) for 4/mmm and
    mmm, (h,k,l) -> (-h,k,l) for mmm -- so neither can move a reflection out of its ASU. Idempotent:
    ``standardize_axes(standardize_axes(M, laue), laue)`` equals ``standardize_axes(M, laue)``.
    """
    M = np.asarray(M, float)
    if str(centering or "").upper() in ("A", "B", "C"):
        # A base-centered cell names the centered face by the axes it is written on: permute them and
        # oC becomes oA, so the standardized cell no longer matches its own centering letter, the
        # systematic absences it implies, or the label written into the stream. Refused on EVERY
        # branch, not only the orthorhombic one -- an oC cell with two near-equal axes reaches the
        # unique-axis-c rule down the class-free path as well (glint#185).
        P = M.copy()
        if np.linalg.det(P) < 0:
            P *= -1
        return P
    L = np.linalg.norm(M, axis=0)
    pairs = [(0, 1, 2), (0, 2, 1), (1, 2, 0)]

    def _reldiff(i, j):
        den = max(L[i], L[j])
        return abs(L[i] - L[j]) / den if den > 0 else 0.0

    def _sorted_order():
        o = np.argsort(L, kind="stable")
        return [int(o[0]), int(o[1]), int(o[2])]

    def _unique_c_order():
        i, j, k = min(pairs, key=lambda p: _reldiff(p[0], p[1]))
        if L[j] < L[i]:
            i, j = j, i                            # a the shorter of the pair: lengths decide the
        return [i, j, k]                           # order inside it, never the incoming columns

    if laue is not None and laue in UNIQUE_C_LAUE:
        order, unique_c = _unique_c_order(), True
    elif laue is not None and laue in LENGTH_ORDER_LAUE:
        order, unique_c = _sorted_order(), False   # a <= b <= c, no tolerance in the decision
    elif laue is not None:
        return M.copy()                            # triclinic / monoclinic / rhombohedral / cubic
    else:
        near = [p for p in pairs if _reldiff(p[0], p[1]) <= rtol]
        if len(near) == 1:                         # exactly one candidate: unambiguous, use it
            order, unique_c = _unique_c_order(), True
        else:                                      # none, or an ambiguous near-cubic cell
            if L[1] >= L[0] >= L[2]:               # already (middle, long, short), including ties
                order, unique_c = [0, 1, 2], False
            else:
                o = np.argsort(L, kind="stable")   # -> (long, long, short), the historical order
                order, unique_c = [int(o[1]), int(o[2]), int(o[0])], False
    P = M[:, order].copy()
    if (laue in ("-3", "-3m1", "-31m", "6/m", "6/mmm")
            and np.dot(P[:, 0], P[:, 1]) > 0):
        P[:, 1] = -P[:, 1]                     # conventional hexagonal gamma is obtuse (120 degrees)
    if np.linalg.det(P) < 0:
        # The RULE decides the flip, not the caller's class: the class-free path takes the
        # unique-axis-c rule too, and must flip the same column the class-aware path does or the
        # frames and the reference cell land 2|c| apart (glint#185).
        P[:, 2 if unique_c else 0] *= -1        # keep a proper (right-handed) basis
    return P


# Monoclinic classes -> the column their 2-fold (unique) axis belongs in; "2/m" means unique axis b.
MONO_UNIQUE_SLOT = {"2/m": 1, "2/m_uaa": 0, "2/m_uab": 1, "2/m_uac": 2}
# Locating the 2-fold: each axis's worst |cos| to the other two. The 2-fold is perpendicular to both
# (worst |cos| ~ 0); the other two meet at beta, so theirs is |cos beta|. The 2-fold must be within
# MONO_PERP_COS of perpendicular (~2 degrees: a triclinic cell has no such axis) AND beat the runner-up
# by MONO_PERP_MARGIN (~0.3 degrees, above a consensus cell's angular scatter). An absolute threshold
# alone is not enough: a pseudo-orthorhombic crystal with beta 90.5-92 degrees has ALL three axes
# within 2 degrees of perpendicular, and refusing it left the 2-fold in the wrong column -- the very
# defect this exists to fix (Copilot review of glint#301).
MONO_PERP_COS = 0.035
MONO_PERP_MARGIN = 0.005


def monoclinic_unique_axis(M, tol=MONO_PERP_COS, margin=MONO_PERP_MARGIN):
    """Index of the column of ``M`` that is the clear 2-fold candidate, or None.

    The column whose worst |cos| to the other two is smallest, provided it is at most ``tol`` and at
    least ``margin`` below the next column's. None when no axis is near-perpendicular to both others
    (triclinic metric; or a centred monoclinic lattice whose reduced cell lacks the 2-fold as an axis,
    which no permutation fixes), or when the best two are tied within ``margin`` (an orthogonal, or
    beta within ~0.3 degrees of 90, metric gives nothing to choose by)."""
    M = np.asarray(M, float)
    U = M / np.linalg.norm(M, axis=0)
    C = np.abs(U.T @ U)
    worst = np.array([max(C[i, (i + 1) % 3], C[i, (i + 2) % 3]) for i in range(3)])
    o = np.argsort(worst, kind="stable")
    if worst[o[0]] > tol or worst[o[1]] - worst[o[0]] < margin:
        return None
    return int(o[0])


def place_monoclinic_unique_axis(M, laue, tol=MONO_PERP_COS, margin=MONO_PERP_MARGIN):
    """Put a monoclinic cell's 2-fold axis in the column ``laue`` names (b for 2/m and 2/m_uab).

    For a CONSENSUS cell only. A blind lock hands over a Buerger-reduced cell whose columns are in
    length order, so the 2-fold sits wherever its length puts it, while the 2/m_ua* operators fold
    about a fixed column: a b-unique crystal whose b is not the middle length was merged about the
    wrong axis (Copilot review of glint#186). Frames are not passed through here; the known-cell path
    relabels them into this reference's column order (stream_driver._relabel_like).

    A cyclic shift moves the axis, so handedness is kept and no column is negated. Identity for any
    other class, and for a cell with no single perpendicular axis."""
    M = np.asarray(M, float)
    t = MONO_UNIQUE_SLOT.get(laue)
    u = monoclinic_unique_axis(M, tol, margin) if t is not None else None
    if u is None or u == t:
        return M.copy()
    return M[:, [(u - t + i) % 3 for i in range(3)]].copy()


_BR = np.arange(-3, 4)
_BN = np.array(np.meshgrid(_BR, _BR, _BR, indexing="ij")).reshape(3, -1).T
_BN = _BN[np.any(_BN != 0, axis=1)]


def buerger_reduce(M):
    """Reduced basis = 3 shortest independent lattice vectors (columns).

    Canonicalizes a basis up to point group, so a non-primitive expression of a
    lattice (e.g. 'true c-axis + true a-axis + a face DIAGONAL' that fits a couple
    extra spots) collapses onto the true primitive cell. Returns the reduced 3x3,
    or the input unchanged if the lattice vectors are degenerate (collinear/coplanar
    within the search box)."""
    M = np.asarray(M, float)
    V = (M @ _BN.T).T
    L = np.linalg.norm(V, axis=1)
    o = np.argsort(L); V, L = V[o], L[o]
    v1 = V[0]; v2 = None
    for k in range(1, len(V)):
        if np.linalg.norm(np.cross(V[k], v1)) > 1e-3 * L[k] * L[0]:
            v2 = V[k]; break
    if v2 is None:
        return M
    nrm = np.cross(v1, v2); v3 = None
    for k in range(1, len(V)):
        if abs(V[k] @ nrm) > 1e-3 * L[k] * np.linalg.norm(nrm):
            v3 = V[k]; break
    if v3 is None:
        return M
    return np.column_stack([v1, v2, v3])


def reduced_params(M):
    """(sorted axis lengths, sorted |cos angle|) of the Buerger-reduced cell --
    a rotation-invariant summary. It is NOT basis-invariant when the reduced lengths tie (cF, hR, some oI): two
    bases of one lattice can give different cosines. To compare lattices use multishot.same_lattice."""
    R = buerger_reduce(M); cols = [R[:, i] for i in range(3)]
    lens = np.array([np.linalg.norm(c) for c in cols])
    cs = np.array([abs(cols[0] @ cols[1]) / (lens[0] * lens[1]),
                   abs(cols[0] @ cols[2]) / (lens[0] * lens[2]),
                   abs(cols[1] @ cols[2]) / (lens[1] * lens[2])])
    return np.sort(lens), np.sort(cs)


def reduced_cell(M):
    """(axis lengths ascending, signed cosines (c12, c13, c23) of those same axes) of the Buerger-reduced cell.

    What the lattice comparisons cache per cell. reduced_params sorts the |cos| apart from the axes, and that
    loses which angle belongs to which pair; setting_gap needs the pairing and the signs."""
    R = buerger_reduce(M)
    l = np.sqrt((R * R).sum(0)); o = np.argsort(l, kind="stable")
    R, l = R[:, o], l[o]
    with np.errstate(all="ignore"):                            # a zero or non-finite axis gives nan: matches nothing
        return l, np.array([R[:, 0] @ R[:, 1] / (l[0] * l[1]), R[:, 0] @ R[:, 2] / (l[0] * l[2]),
                            R[:, 1] @ R[:, 2] / (l[1] * l[2])])


def reduced_cells(Ms, K=12):
    """reduced_cell of every basis in Ms (F, 3, 3) at once -> (F, 3) lengths, (F, 3) cosines.

    The same sort and the same two picks as buerger_reduce, looked for among the K shortest vectors of each lattice;
    a basis that has no pick there (a very flat or degenerate one) goes through reduced_cell itself."""
    Ms = np.asarray(Ms, float); ar = np.arange(len(Ms))[:, None]
    with np.errstate(all="ignore"):
        V = np.swapaxes(Ms @ _BN.T, 1, 2)
        L = np.linalg.norm(V, axis=2)
        o = np.argsort(L, axis=1)[:, :K]; V, L = V[ar, o], L[ar, o]
        v1 = V[:, 0]
        new = np.linalg.norm(np.cross(V, v1[:, None]), axis=2) > 1e-3 * L * L[:, :1]
        new[:, 0] = False; v2 = V[ar[:, 0], new.argmax(1)]
        nrm = np.cross(v1, v2)
        out = np.abs((V * nrm[:, None]).sum(2)) > 1e-3 * L * np.linalg.norm(nrm, axis=1)[:, None]
        out[:, 0] = False; v3 = V[ar[:, 0], out.argmax(1)]
        R = np.stack([v1, v2, v3], 1)                          # rows here, in length order
        l = np.sqrt((R * R).sum(2))
        c = np.stack([(R[:, i] * R[:, j]).sum(1) / (l[:, i] * l[:, j]) for i, j in ((0, 1), (0, 2), (1, 2))], 1)
    for f in np.flatnonzero(~(new.any(1) & out.any(1))):
        l[f], c[f] = reduced_cell(Ms[f])
    return l, c


# Every basis of a lattice built from {-1, 0, 1} combinations of a reduced basis: the 13 such vectors up to sign,
# and the ordered triples of them with |det| 1. The signs of a triple only act on its cosines (SETTING_FLIPS).
SETTING_VECS = _BN[(np.abs(_BN) <= 1).all(1)]
SETTING_VECS = SETTING_VECS[[tuple(v) > (0, 0, 0) for v in SETTING_VECS.tolist()]].astype(float)
SETTING_TRIPLES = np.array([t for t in np.ndindex(13, 13, 13)
                            if abs(round(np.linalg.det(SETTING_VECS[list(t)]))) == 1])
SETTING_FLIPS = np.array([[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]])


def _settings(l, c):
    """Lengths and cosines of every SETTING_TRIPLES basis of the cells (l, c), both (K, 3) -> two (K, n, 3)."""
    G = np.empty(l.shape[:1] + (3, 3))
    for i in range(3):
        G[:, i, i] = l[:, i] ** 2
    for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
        G[:, i, j] = G[:, j, i] = c[:, k] * l[:, i] * l[:, j]
    G = SETTING_VECS @ G @ SETTING_VECS.T
    s = np.sqrt(np.maximum(np.diagonal(G, axis1=1, axis2=2), 0.0))
    G = G / (s[:, :, None] * s[:, None, :])
    i, j, k = SETTING_TRIPLES.T
    return s[:, SETTING_TRIPLES], np.stack([G[:, i, j], G[:, i, k], G[:, j, k]], 2)


def setting_gap(l1, c1, l2, c2, rtol=0.05, ctol=0.06, atol=None):
    """Largest signed-cosine difference between one reduced cell and each row of a table, in the best common setting.

    l1, c1: the (3,) arrays of reduced_cell. l2, c2: (3,) or (K, 3). Returns a float or a (K,) array; inf where no
    setting has its three lengths within rtol. same_angles turns it into a verdict. With atol, a setting counts only
    if each |cos| also agrees with the one it is paired with, within atol.

    A reduced basis is not unique when lattice vectors tie in length. The six shortest vector pairs of a
    face-centered cubic lattice are equal, so noise decides between |cos| (0.5, 0.5, 0.5) and (0, 0.5, 0.5), and
    the same happens for rhombohedral cells with c/a above about 2.45 and for some body-centered orthorhombic
    ones. Comparing one fingerprint each called two copies of such a lattice different. Here the other bases of
    the lattice (integer change of basis, |det| 1) are tried too, so the answer no longer depends on which of the
    tied bases buerger_reduce returned, except for a noisy pair close to the tolerance. Signs and pairing count: two lattices whose |cos| agree only after sorting
    are different. The sign-only settings are tried first, and they settle nearly every real match."""
    one = np.ndim(l2) == 1
    l2, c2 = np.reshape(l2, (-1, 3)), np.reshape(c2, (-1, 3))
    gap = np.abs(SETTING_FLIPS * c1 - c2[:, None]).max(2).min(1)
    if atol is not None:
        gap[~(np.abs(np.abs(c1) - np.abs(c2)) <= atol).all(1)] = np.inf
    todo = np.flatnonzero(~(gap <= ctol))
    if len(todo):
        with np.errstate(all="ignore"):
            # both directions, so that the relation is symmetric: cell 1 moved onto the row, the row onto cell 1
            first = _settings(np.reshape(l1, (1, 3)), np.reshape(c1, (1, 3)))
            for a in range(0, len(todo), 128):
                t = todo[a:a + 128]
                best = np.full(len(t), np.inf)
                for (L, C), l, c in ((first, l2[t, None], c2[t, None]), (_settings(l2[t], c2[t]), l1, c1)):
                    r, n = np.nonzero((np.abs(L - l) <= rtol * 0.5 * (L + l)).all(2))
                    if len(r):
                        C = C[r if len(C) > 1 else 0, n]
                        c = c[r] if np.ndim(c) == 3 else c
                        d = np.abs(SETTING_FLIPS * C[:, None] - c).max(2).min(1)
                        if atol is not None:
                            d[~(np.abs(np.abs(C) - np.abs(np.reshape(c, (-1, 3)))) <= atol).all(1)] = np.inf
                        np.minimum.at(best, r, np.where(np.isnan(d), np.inf, d))
                gap[t] = best
    return float(gap[0]) if one else gap


def same_angles(l1, c1, l2, c2, rtol=0.05, ctol=0.06):
    """The angle half of the same_lattice rule: one reduced cell against a (3,) cell (bool) or (K, 3) table (mask).
    The callers have already matched the volume and the ascending lengths.

    True when some integer change of basis brings all lengths within rtol and all signed cosines within ctol.
    Noise on an orthogonal cell gives 92 degrees in one copy and 88 in the other. So the signed cosines may differ by
    up to 2 ctol when every |cos| agrees within ctol with the one it is paired with: the extra room is for the sign of
    a cosine near 0, not for its size. An 84 degree angle between a and b is not one between b and c."""
    gap = np.atleast_1d(setting_gap(l1, c1, l2, c2, rtol, ctol))
    ok = gap <= ctol
    L2, C2 = np.reshape(l2, (-1, 3)), np.reshape(c2, (-1, 3))
    t = np.flatnonzero(~ok)
    if len(t):
        t = t[(np.abs(np.sort(np.abs(c1)) - np.sort(np.abs(C2[t]), axis=1)) <= ctol).all(1)]
        if len(t):
            ok[t] = setting_gap(l1, c1, L2[t], C2[t], rtol, 2 * ctol, atol=ctol) <= 2 * ctol
    return bool(ok[0]) if np.ndim(l2) == 1 else ok


def random_rotation(rng):
    """Uniform random rotation matrix in SO(3) (Shoemake)."""
    u1, u2, u3 = rng.random(3)
    q = np.array(
        [
            np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
            np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
            np.sqrt(u1) * np.sin(2 * np.pi * u3),
            np.sqrt(u1) * np.cos(2 * np.pi * u3),
        ]
    )
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


SYMMETRIES = ["cubic", "tetragonal", "orthorhombic", "hexagonal",
              "trigonal", "monoclinic", "triclinic"]


def random_cell(rng, symmetry="random", lo=30.0, hi=120.0):
    """Random cell parameters (a,b,c,alpha,beta,gamma) of a given symmetry class.

    'monoclinic' and 'triclinic' are the sheared cases. 'random' picks a class
    uniformly. Triclinic angles are redrawn until the cell volume is non-degenerate.
    """
    if symmetry == "random":
        symmetry = SYMMETRIES[rng.integers(len(SYMMETRIES))]
    L = lambda: rng.uniform(lo, hi)
    if symmetry == "cubic":
        a = L(); return (a, a, a, 90.0, 90.0, 90.0)
    if symmetry == "tetragonal":
        return (lambda a: (a, a, L(), 90.0, 90.0, 90.0))(L())
    if symmetry == "orthorhombic":
        return (L(), L(), L(), 90.0, 90.0, 90.0)
    if symmetry == "hexagonal":
        return (lambda a: (a, a, L(), 90.0, 90.0, 120.0))(L())
    if symmetry == "trigonal":                       # rhombohedral setting
        a = L(); ang = rng.uniform(70.0, 110.0); return (a, a, a, ang, ang, ang)
    if symmetry == "monoclinic":
        return (L(), L(), L(), 90.0, rng.uniform(95.0, 125.0), 90.0)
    if symmetry == "triclinic":
        while True:
            al, be, ga = rng.uniform(70.0, 110.0, 3)
            ca, cb, cg = np.cos(np.radians([al, be, ga]))
            if 1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg > 0.1:
                return (L(), L(), L(), al, be, ga)
    raise ValueError(f"unknown symmetry: {symmetry}")
