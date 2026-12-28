"""Is the locked primary cell an index-2 supercell of the crystal's true cell?

A primary P that doubles one direction of the true cell T explains every peak T explains, so the relock
vote never sees a frame P misses and a wrong supercell lock has no way out on its own. But P leaves a
trace on the frames it accepts: T's reflections fall on the half of P's index nodes with h.v even, for the
parity vector v (one of the 7 nonzero vectors of (Z/2)^3) that names T as P's index-2 subcell S_v. So for
each accepted frame, Delta_v = the number of P-inliers with h.v odd is the evidence for P over S_v, and it
costs one rounding of q @ M, no search.

A frame backs S_v when Delta_v <= tau(n) = c0 + c1*sqrt(n) and its n_P - Delta_v inliers still clear the
live gate's floors; it backs P when Delta_v > tau(n); otherwise it abstains. The screen fires for v when a
window of accepted frames holds at least min_decisive decisive frames and at least frac of them back S_v.
A firing is then confirmed by refitting S_v on the window's frames with the driver's own known-cell
search; the screen alone is never acted on, and the refit is never run without it (the refit alone can
back a wrong subcell on a subcell primary).

Two readings fit a firing, and the data cannot tell them apart: P is a wrong index-2 supercell of S_v, or
P is right and its odd reflections are too weak to be found. The check therefore reports by default. It
covers index-2 subcells only, and the parity vectors a centered primary forbids are never tested.

The frames' matrices arrive in the merge setting, which for a metric-symmetric P can differ from P's own
basis by a metric symmetry U (q @ M = hkl_P @ U). Such a U maps the parity vector v to U @ v (mod 2), so
the 7 vectors are grouped into orbits under P's metric symmetries and each frame scores an orbit by its
lowest Delta. A frame whose metric does not match P's within tol_metric abstains.

Scoring a size-2 orbit by its minimum makes backing the subcell easier than tau's calibration assumes (tau
was fitted on single parity vectors): on a correct primary it raises the fraction of frames backing a
subcell by about 0.15 at the window maximum, with no firing. Before "replace" becomes the default, score
each frame's own vector instead, after registering its matrix onto P's basis (the metric symmetry that maps
it there). That registration can run on the window's frames at check time only, cached per frame in the
ring, so it stays off the per-frame path.
"""
import itertools

import numpy as np

# tau for Delta_v (see the module docstring): the 99th percentile of Delta_v between a true primary and its
# index-2 supercells, on real frames each indexed under its own supercell lock, fitted against sqrt(n_peaks).
# Re-fit for another detector, peak finder or search depth.
PRIMARY_CHECK_TAU = (2.787, 1.227)
PRIMARY_CHECK_MODES = ("off", "report", "replace")
HKL_TOL = 0.15

PARITY_VECTORS = tuple(v for v in itertools.product((0, 1), repeat=3) if any(v))
# The parity vectors a centered cell already forbids: its own subcell there is its primitive cell, not a
# smaller lattice.
CENTERING_PARITY = {"P": (), "R": (), "I": ((1, 1, 1),), "C": ((1, 1, 0),), "A": ((0, 1, 1),),
                    "B": ((1, 0, 1),), "F": ((1, 1, 0), (0, 1, 1), (1, 0, 1))}


def even_basis(v):
    """Integer rows spanning {h in Z^3 : h.v even}, det 2."""
    v = np.asarray(v, int)
    i = int(np.flatnonzero(v)[0])
    B = np.eye(3, dtype=int)
    B[i, i] = 2
    for j in range(3):
        if j != i and v[j]:
            B[j, i] = 1                                    # e_j + e_i has even parity
    return B


def subcell(P, v):
    """The index-2 subcell of P whose reflections are P's with h.v even (same q @ M = hkl convention)."""
    return np.asarray(P, float) @ np.linalg.inv(even_basis(v))


def _rel_metric_err(G, H):
    return float(np.abs(G - H).max() / np.abs(H).max())


def metric_symmetries(P, tol):
    """The integer changes of basis U (entries in {-1, 0, 1}, det +-1) with U^T G U = G within tol, G = P^T P."""
    from glint.stream_driver import _unimodular
    P = np.asarray(P, float)
    G = P.T @ P
    W = _unimodular(False).astype(float)
    E = np.abs(np.einsum("nji,jk,nkl->nil", W, G, W) - G).max((1, 2)) / np.abs(G).max()
    return W[E <= tol].astype(int)


def parity_orbits(P, tol, centering="P"):
    """The parity vectors grouped into orbits under P's metric symmetries, minus every orbit that holds a
    vector the centering forbids. A list of tuples of vectors."""
    H = metric_symmetries(P, tol)
    excl = set(CENTERING_PARITY.get((centering or "P").upper(), ()))
    seen, out = set(), []
    for v in PARITY_VECTORS:
        if v in seen:
            continue
        orb = sorted({tuple(int(x) for x in (U @ np.asarray(v)) % 2) for U in H} | {v})
        seen.update(orb)
        if not excl.intersection(orb):
            out.append(tuple(orb))
    return out


class PrimaryCheck:
    """The screen's state: a ring of the last `ring` accepted frames of the primary, checked every `every`
    frames and, after `clean_checks` checks in a row that fire nothing, every `backoff` frames."""

    def __init__(self, P, tau=PRIMARY_CHECK_TAU, floors=(0, 0.0, (0.0, 0.0, 0.0)), centering="P",
                 ring=128, every=64, backoff=1024, clean_checks=2, min_decisive=32, frac=0.9, tol_metric=0.05):
        self.P = np.asarray(P, float)
        self.G = self.P.T @ self.P
        self.tau = tuple(float(x) for x in tau)
        self.min_inl, self.min_frac, self.nf = floors
        self.orbits = parity_orbits(self.P, tol_metric, centering)
        self._V = np.array([v for orb in self.orbits for v in orb], int)          # rows: every tested vector
        self._seg = np.cumsum([0] + [len(o) for o in self.orbits])
        self.ring, self.every, self.backoff, self.clean_checks = int(ring), int(every), int(backoff), int(clean_checks)
        self.min_decisive, self.frac, self.tol_metric = int(min_decisive), float(frac), float(tol_metric)
        self.win = []                                    # (q, n_peaks, n_P, Delta per orbit)
        self.n_seen = self.n_abstain_basis = self.n_checks = 0
        self._next = self.every
        self._clean = 0

    def add(self, q, M):
        """Score one accepted frame. Returns True when a check is due."""
        self.n_seen += 1
        q = np.asarray(q, float)
        M = np.asarray(M, float)
        if len(self.orbits) and _rel_metric_err(M.T @ M, self.G) <= self.tol_metric:
            hf = q @ M
            h = np.rint(hf).astype(int)
            inl = np.abs(hf - h).max(1) < HKL_TOL
            odd = ((h[inl] @ self._V.T) % 2).sum(0)
            d = [int(odd[a:b].min()) for a, b in zip(self._seg[:-1], self._seg[1:])]
            self.win.append((q, len(q), int(inl.sum()), d))
            if len(self.win) > self.ring:
                del self.win[0]
        else:
            self.n_abstain_basis += 1
        return self.n_seen >= self._next

    def _floor_ok(self, n, npk):
        a, b, c = self.nf
        return (n >= self.min_inl and (not self.min_frac or n >= self.min_frac * npk)
                and n >= a * npk + b + c * np.sqrt(npk))

    def verdict(self, npk, n_p, delta):
        """+1 the frame backs the subcell, -1 it backs P, 0 it abstains."""
        if delta > self.tau[0] + self.tau[1] * np.sqrt(npk):
            return -1
        return 1 if self._floor_ok(n_p - delta, npk) else 0

    def fires(self, verdicts):
        dec = sum(1 for x in verdicts if x)
        sb = sum(1 for x in verdicts if x > 0)
        return dec >= self.min_decisive and sb >= self.frac * dec, sb, dec

    def screen(self):
        """Run one check on the window: the orbits that fire, as (orbit index, n backing, n decisive)."""
        self.n_checks += 1
        out = []
        for j in range(len(self.orbits)):
            ok, sb, dec = self.fires([self.verdict(npk, n_p, d[j]) for _, npk, n_p, d in self.win])
            if ok:
                out.append((j, sb, dec))
        self._clean = 0 if out else self._clean + 1
        self._next = self.n_seen + (self.backoff if self._clean >= self.clean_checks else self.every)
        return out
