"""Recurrence test: decide a run's cell from how often it recurs, against a chance floor measured on the same run.

Why. The stream vote's pool-share gate (lock_frac / lock_lead) asks the leading cell to hold a share of all pooled
candidates. That works when most frames carry the lattice. On a low-hit-rate run it cannot: on mfx100848724 r51
about 2% of frames give the true cell as their top blind candidate, and the batch consensus refused it with
"best cluster 269 = 0.8% of 32199 pooled" although nothing else came close (J18). A share is the wrong statistic.
The right question is whether a cell recurs more often than chance cells recur on frames from the same run.

How. Every frame is searched 1 + n_null times: as recorded, and as n_null copies with the peaks scrambled in
azimuth (scramble_azimuth keeps |q| and the peak count, destroys the lattice). Each real top-k candidate votes once
per frame for its lattice cluster (same_lattice). A cluster C has support s on the real frames, and c0 of the
n_null-times-as-many scrambled copies hold a cell of its lattice in their top-k. If C were chance, each of those
s + c0 sightings would be equally likely to fall on any of a frame's 1 + n_null searches, so the p-value is
P(X >= s) for X ~ Binomial(s + c0, 1 / (1 + n_null)): the exact test of equal rates, whatever the rate is, and
however much it differs between frames (several sightings on one frame only narrow the distribution). More copies
make a sighting on the real frame worth more: with c0 = 0, p = (1 + n_null)^-s, so a given p takes
ln 2 / ln 5 = 0.43 as many real sightings at n_null = 4 as at 1. The frame that founded the cluster is left out
of s, because a cluster is only ever founded by a real frame. (A first version used a binomial tail at p0 = (c0 + 1) / (n + 1), as if the
scrambled rate were known. It is estimated from the same few sightings, and a cell equally common in both arms then
locked 1-3 % of the time at alpha = 0.001.)

Multiplicity. Two sources, both Bonferroni:
  - look-elsewhere over cells: m = number of clusters with support >= 2 so far (a cluster with support 1 cannot
    pass and is not a hypothesis anyone would act on);
  - repeated looks over time: L = number of looks so far, where a look happens only when some cluster's support
    rises to >= min_support (between rises no p-value can fall).
  A cluster passes when p * m * L < alpha. If two unrelated clusters pass at once, nothing is decided.

Supercells. A cell and its own supercell (a coarser real-space lattice, finer in reciprocal space) index the
same spots, so recurrence alone cannot tell them apart. That happened end to end on mfx..r0016 with unrefined
geometry (P8, S3DF jobs 48700037/8): 8 of 21 orders locked an index-3 supercell (V/Vref ~ 3). So before a
passing cell is locked, its finer lattices of index 2..sub_max_index (the cells it is a supercell of) are
counted the same way, against the same scrambled copies; if one of them also recurs above chance
(the same test x number of candidates < sub_alpha), the finest such lattice is locked instead (highest
index, then the smallest tail; equal-index divisions that match the same frames go to the one closest to
the median of those frames). Any real
recurrence of the finer lattice is evidence for it, because every spot it indexes the supercell indexes too.
A supercell can pass first, while the finer lattice has only a frame or two (it did in every synthetic case
tried), so the lock is DEFERRED while any finer lattice recurs on >= sub_min_alive real frames, at a higher rate
than on scrambled copies, for up to sub_patience x the frames seen at the first deferral; then the supercell locks if nothing finer
has passed. A supercell with no finer recurrence at all locks at once.
When several cells pass at one look and all of them are supercells of the finest one, that finest cell is
the decision; unrelated passing cells still decide nothing. sub_alpha=None turns the check off.

The test is calibrated by measurement, not by these bounds: run it on a stream of scrambled frames with an
independent scramble as the null, and count locks (experiments/recurrence_replay.py).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .alias_gate import hnf_matrices
from .lattice import buerger_reduce, reduced_cell, same_angles


def binom_sf(s: int, n: int, p: float) -> float:
    """P(X >= s) for X ~ Binomial(n, p), summed in log space (no scipy)."""
    if s <= 0:
        return 1.0
    if s > n or p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    lc = math.lgamma(n + 1)
    terms = [lc - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * lp + (n - k) * lq for k in range(s, n + 1)]
    mx = max(terms)
    return min(1.0, math.exp(mx) * sum(math.exp(t - mx) for t in terms))


def recurrence_p(s: int, c0: int, n_null: int = 1) -> float:
    """P-value that a cell seen on s real frames and c0 scrambled copies (n_null copies per frame) recurs no more
    on the real ones: each sighting is real with probability 1 / (1 + n_null) under the null."""
    return binom_sf(s, s + c0, 1.0 / (1 + n_null))


def fingerprint(M):
    """(volume, reduced lengths ascending, signed cosines of those axes): what same_lattice compares, computed once."""
    M = np.asarray(M, float)
    lens, cs = reduced_cell(M)
    return np.r_[abs(np.linalg.det(M)), lens, cs]


def matches(fp, table, rtol=0.05, ctol=0.06, vtol=0.10):
    """Boolean mask over the rows of `table` (k x 7 fingerprints): row matches fp under exactly the
    same_lattice rule (volume within vtol of the mean, lengths within rtol of the mean, signed cosines within ctol in
    some common setting, see lattice.same_angles)."""
    if len(table) == 0:
        return np.zeros(0, bool)
    v, L, C = table[:, 0], table[:, 1:4], table[:, 4:7]
    ok = np.abs(v - fp[0]) <= vtol * 0.5 * (v + fp[0])
    ok &= np.all(np.abs(L - fp[1:4]) <= rtol * 0.5 * (L + fp[1:4]), axis=1)
    t = np.flatnonzero(ok)
    if len(t):
        ok[t] = same_angles(fp[1:4], fp[4:7], L[t], C[t], rtol, ctol)
    return ok


def _centre_distance(fp, rows):
    """Distance of fingerprint fp from the median of `rows`, lengths relative and |cos| absolute."""
    if len(rows) == 0:
        return np.inf
    c = np.median(rows, axis=0)
    cs, cc = np.sort(np.abs(fp[4:7])), np.median(np.sort(np.abs(rows[:, 4:7]), axis=1), axis=0)
    return float(np.sqrt(np.sum(((fp[1:4] - c[1:4]) / c[1:4]) ** 2) + np.sum((cs - cc) ** 2)))


def finer_lattices(M, max_index=4):
    """The lattices the real-space basis M (columns a, b, c in Angstrom) is a supercell of, index 2..max_index,
    as (index, matrix): M @ inv(H) for H an index-d HNF, and its transpose, to cover every superlattice.
    Each comes Buerger-reduced, as the blind search's own cells do. M @ inv(H) itself is usually a sheared basis
    of the right lattice (38 / 79 / 111.7 for 38 / 79 / 79): the driver's lock only permutes axes, so the merge
    operators would fold inequivalent reflections."""
    M = np.asarray(M, float)
    out, seen = [], np.zeros((0, 7))
    for d in range(2, int(max_index) + 1):
        for H in hnf_matrices(d):
            for X in (H, H.T):
                F = buerger_reduce(M @ np.linalg.inv(X))
                fp = fingerprint(F)
                if matches(fp, seen, rtol=0.01, ctol=0.01, vtol=0.01).any():
                    continue
                seen = np.vstack([seen, fp])
                out.append((d, F))
    return out


@dataclass
class RecurrenceTest:
    alpha: float = 1e-3
    min_support: int = 3
    top_k: int = 1
    same_kw: dict = field(default_factory=dict)
    sub_alpha: float | None = 0.01
    sub_max_index: int = 4
    sub_patience: float = 4.0
    sub_min_alive: int = 2
    n_null: int = 4                            # scrambled copies of each frame that update() is given

    def __post_init__(self):
        if int(self.n_null) != self.n_null or self.n_null < 1:
            raise ValueError(f"n_null must be a positive integer, got {self.n_null!r}")
        self.n_null = int(self.n_null)
        self.reps = np.zeros((0, 7))          # cluster representative fingerprints (first member)
        self.cells: list[np.ndarray] = []      # cluster representative matrices
        self.support = np.zeros(0, int)
        self.null_fp = np.zeros((0, 7))        # all scrambled-copy candidate fingerprints
        self.null_copy = np.zeros(0, int)      # which scrambled copy (frame * n_null + copy) each row came from
        self.real_fp = np.zeros((0, 7))        # all real-frame candidate fingerprints (for the finer-lattice check)
        self.real_frame = np.zeros(0, int)
        self.sub_switches = 0                  # decisions moved from a supercell to a finer lattice
        self.sub_deferrals = 0                 # looks at which a passing cell waited for a finer lattice
        self._defer_n0 = None                  # frames seen at the first deferral
        self._deferred = None                  # the proposal that waits (its cluster has passed once)
        self._deadline_looked = False          # the one extra look at the patience deadline has been taken
        self.n = 0
        self.looks = 0
        self.ambiguous_looks = 0
        self.decision = None
        self.last_clusters = ()

    def update(self, real_cells, null_cells):
        """Add one frame: its real top candidates (real-space 3x3, best first), and the same for each of its
        n_null scrambled copies (a list of n_null lists). Returns the decision dict once one is made, else None."""
        if len(null_cells) != self.n_null:
            raise ValueError(f"got candidates of {len(null_cells)} scrambled copies, expected n_null = {self.n_null}")
        frame = self.n
        self.n += 1
        for k, copy_cells in enumerate(null_cells):
            nf = [fingerprint(c) for c in copy_cells[: self.top_k]]
            if nf:
                self.null_fp = np.vstack([self.null_fp, nf])
                self.null_copy = np.r_[self.null_copy, [frame * self.n_null + k] * len(nf)]
        voted = set()
        rose = False
        rf = [fingerprint(c) for c in real_cells[: self.top_k]]
        if rf:
            self.real_fp = np.vstack([self.real_fp, rf])
            self.real_frame = np.r_[self.real_frame, [frame] * len(rf)]
        for c, fp in zip(real_cells[: self.top_k], rf):
            hit = np.flatnonzero(matches(fp, self.reps, **self.same_kw))
            if len(hit):
                j = int(hit[0])                # first-created matching cluster, as greedy grouping does
                if j not in voted:             # one vote per frame per cluster
                    voted.add(j)
                    self.support[j] += 1
                    rose = rose or self.support[j] >= self.min_support
            else:
                self.reps = np.vstack([self.reps, fp])
                self.cells.append(np.asarray(c, float))
                self.support = np.r_[self.support, 1]
                voted.add(len(self.support) - 1)
        self.last_clusters = tuple(sorted(voted))   # clusters this frame's real candidates joined or founded
        # A deferred supercell lock also gets one look when its patience runs out, even if no support
        # rose on this frame (blank frames or new singletons would otherwise hold it past the deadline).
        due = (self._defer_n0 is not None and not self._deadline_looked
               and self.n >= self.sub_patience * self._defer_n0)
        if self.decision is None and (rose or due):
            self._deadline_looked = self._deadline_looked or due
            self.decision = self._look()
        return self.decision

    def null_count(self, j):
        """Scrambled copies so far whose top-k holds a cell of cluster j's lattice."""
        m = matches(self.reps[j], self.null_fp, **self.same_kw)
        return len(np.unique(self.null_copy[m]))

    def _frames_matching(self, fp, table, frames):
        return len(np.unique(frames[matches(fp, table, **self.same_kw)]))

    def _finer_check(self, dec):
        """Replace a passing cell by the finest of its finer lattices that also recurs above chance; defer
        (return None) while a finer lattice shows real recurrence but has not passed yet."""
        if self.sub_alpha is None:
            return dec
        cands = finer_lattices(dec["cell"], self.sub_max_index)
        K = max(1, len(cands))
        best = None
        alive = False
        for d, F in cands:
            fp = fingerprint(F)
            s = self._frames_matching(fp, self.real_fp, self.real_frame)
            if s < 1:
                continue
            c0 = self._frames_matching(fp, self.null_fp, self.null_copy)
            alive = alive or (s >= self.sub_min_alive and s * self.n_null > c0)
            p = recurrence_p(s, c0, self.n_null)
            # Finest index first, then the best supported. Equal-index divisions of one supercell can match
            # the SAME frames (matches() allows |cos| within 0.06, ~3.4 deg), so support ties exactly and the
            # enumeration order used to decide: on r0016 unrefined it picked a division 4.1 deg off 90 while
            # the frames it matched sat 1.7 deg off, centred on the reference (P11). Ties now go to the
            # division closest to the median of the frames it matched.
            key = (-d, p, -s, _centre_distance(fp, self.real_fp[matches(fp, self.real_fp, **self.same_kw)]))
            if s >= 2 and p * K < self.sub_alpha and (best is None or key < best[0]):
                best = (key, d, F, s, c0, p)
        if best is None:
            if alive:
                if self._defer_n0 is None:
                    self._defer_n0 = self.n
                if self.n < self.sub_patience * self._defer_n0:
                    self.sub_deferrals += 1
                    self._deferred = dec
                    return None
            return dict(dec, frames=self.n, sub_deferred_from=self._defer_n0) if self._defer_n0 is not None else dec
        _, d, F, s, c0, p = best
        self.sub_switches += 1
        return dict(dec, frames=self.n, cell=F, support=s, null=c0, p=p, sub_from=dec["cell"], sub_index=d,
                    sub_from_support=dec["support"], sub_candidates=K)

    def _look(self):
        self.looks += 1
        m = max(1, int(np.sum(self.support >= 2)))
        passing = []
        for j in np.flatnonzero(self.support >= self.min_support):
            c0 = self.null_count(j)
            p = recurrence_p(int(self.support[j]) - 1, c0, self.n_null)     # - 1: the founding frame is not evidence
            if p * m * self.looks < self.alpha:
                passing.append(dict(cell=self.cells[j], support=int(self.support[j]), null=c0, p=p, m=m,
                                    looks=self.looks, frames=self.n, cluster=int(j)))
        # A proposal that passed and was deferred stays one while its evidence holds: m and looks keep growing
        # while it waits, so the same evidence could fail a later, stricter look and the deadline would then
        # resolve nothing. Its p-value is recomputed on the current counts (scrambled copies may have matched
        # it since) and held to the multiplicity it passed at; if that fails, the proposal is dropped.
        if self._deferred is not None and all(d["cluster"] != self._deferred["cluster"] for d in passing):
            j = self._deferred["cluster"]
            c0 = self.null_count(j)
            p = recurrence_p(int(self.support[j]) - 1, c0, self.n_null)
            if p * self._deferred["m"] * self._deferred["looks"] < self.alpha:
                passing.append(dict(self._deferred, support=int(self.support[j]), null=c0, p=p, frames=self.n))
            else:
                # dropped: the patience window was this proposal's, so the next deferral starts its own
                self._deferred, self._defer_n0, self._deadline_looked = None, None, False
        if not passing:
            return None
        if len(passing) > 1:
            # several cells beat chance: decide only if all of them are supercells of the finest one
            passing.sort(key=lambda d: abs(np.linalg.det(np.asarray(d["cell"], float))))
            fine = fingerprint(passing[0]["cell"])
            if not all(matches(fine, np.array([fingerprint(F) for _, F in finer_lattices(d["cell"],
                                                                                    self.sub_max_index)]),
                               **self.same_kw).any() for d in passing[1:]):
                self.ambiguous_looks += 1
                return None
        return self._finer_check(passing[0])


class RecurrenceEvidence:
    """Bounded per-frame evidence for the alias gate on a recurrence decision.

    The gate needs frames that voted for the decided lattice, and at a low hit rate those can be far older
    than the 256 frames the vote's own gate buffer keeps. Keeping every frame until the decision grows
    without bound on a stream that never decides. This keeps:
      - the last `recent` frames that had at least one candidate (a newly forming cluster's first voters);
      - for each cluster that has recurred (support >= min_support), its first `per_cluster` voters,
        including those still in the recent window when it reached min_support.
    Chance recurrences still accumulate on a long stream, so the kept frames are capped at `max_kept` in
    total, evicting the clusters with the least support first. Memory is at most recent + max_kept +
    per_cluster frames, whatever the stream does. A frame is filed under the
    clusters its real top-k candidates joined (RecurrenceTest.last_clusters), so a frame that held the
    decided lattice only below top-k is kept only while it is recent.

    Iterating yields (q, cells) pairs, each retained frame once, as _gate_lock expects."""

    def __init__(self, recent=1024, per_cluster=64, min_support=2, max_kept=4096):
        self.recent = deque(maxlen=int(recent))   # ((frame, q, cells), clusters)
        self.kept = {}                            # cluster -> [(frame, q, cells)], first voters, capped
        self.per_cluster = int(per_cluster)
        self.min_support = int(min_support)
        self.max_kept = int(max_kept)             # total over all clusters
        self.n_kept = 0
        self.n_evicted = 0                        # clusters dropped to stay under max_kept

    def add(self, frame, q, cells, clusters, support):
        if not cells:
            return                                # a frame with no candidate cannot testify
        e = (frame, q, cells)
        self.recent.append((e, tuple(clusters)))
        for j in clusters:
            if support[j] < self.min_support:
                continue
            if j not in self.kept:                # just recurred: take its voters still in the window
                self.kept[j] = [e0 for e0, cl in self.recent if j in cl][: self.per_cluster]
                self.n_kept += len(self.kept[j])
            elif len(self.kept[j]) < self.per_cluster:
                self.kept[j].append(e)
                self.n_kept += 1
        while self.n_kept > self.max_kept and len(self.kept) > 1:
            # Chance recurrences pile up on a long stream. Drop the cluster with the least support (oldest on
            # a tie): a decision needs the most support, so its evidence goes last.
            k = min(self.kept, key=lambda c: (support[c], c))
            self.n_kept -= len(self.kept.pop(k))
            self.n_evicted += 1

    def _frames(self):
        seen = set()
        for lst in self.kept.values():
            for e in lst:
                if e[0] not in seen:
                    seen.add(e[0]); yield e
        for e, _ in self.recent:
            if e[0] not in seen:
                seen.add(e[0]); yield e

    def __iter__(self):
        for _, q, cells in self._frames():
            yield q, cells

    def __len__(self):
        return sum(1 for _ in self._frames())
