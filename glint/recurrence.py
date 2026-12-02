"""Recurrence test: decide a run's cell from how often it recurs, against a chance floor measured on the same run.

Why. The stream vote's pool-share gate (lock_frac / lock_lead) asks the leading cell to hold a share of all pooled
candidates. That works when most frames carry the lattice. On a low-hit-rate run it cannot: on mfx100848724 r51
about 2% of frames give the true cell as their top blind candidate, and the batch consensus refused it with
"best cluster 269 = 0.8% of 32199 pooled" although nothing else came close (J18). A share is the wrong statistic.
The right question is whether a cell recurs more often than chance cells recur on frames from the same run.

How. Every frame is searched twice: as recorded, and with its peaks scrambled in azimuth (scramble_azimuth keeps
|q| and the peak count, destroys the lattice). Each real top-k candidate votes once per frame for its lattice
cluster (same_lattice). For a cluster C with support s after n real frames, the chance rate is the fraction of
the n scrambled frames whose top-k holds a cell of C's lattice, p0 = (c0 + 1) / (n + 1) (the +1 keeps p0 > 0 and
errs high). The p-value is the binomial tail P(X >= s | n, p0).

Multiplicity. Two sources, both Bonferroni:
  - look-elsewhere over cells: m = number of clusters with support >= 2 so far (a cluster with support 1 cannot
    pass and is not a hypothesis anyone would act on);
  - repeated looks over time: L = number of looks so far, where a look happens only when some cluster's support
    rises to >= min_support (between rises no p-value can fall by more than the slow growth of n).
  A cluster passes when p * m * L < alpha. If two unrelated clusters pass at once, nothing is decided.

The test is calibrated by measurement, not by these bounds: run it on a stream of scrambled frames with an
independent scramble as the null, and count locks (experiments/recurrence_replay.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .lattice import reduced_params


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


def fingerprint(M):
    """(volume, sorted reduced lengths, sorted reduced |cos|): what same_lattice compares, computed once."""
    M = np.asarray(M, float)
    lens, cs = reduced_params(M)
    return np.r_[abs(np.linalg.det(M)), lens, cs]


def matches(fp, table, rtol=0.05, ctol=0.06, vtol=0.10):
    """Boolean mask over the rows of `table` (k x 7 fingerprints): row matches fp under exactly the
    same_lattice rule (volume within vtol of the mean, lengths within rtol of the mean, |cos| within ctol)."""
    if len(table) == 0:
        return np.zeros(0, bool)
    v, L, C = table[:, 0], table[:, 1:4], table[:, 4:7]
    ok = np.abs(v - fp[0]) <= vtol * 0.5 * (v + fp[0])
    ok &= np.all(np.abs(L - fp[1:4]) <= rtol * 0.5 * (L + fp[1:4]), axis=1)
    ok &= np.all(np.abs(C - fp[4:7]) <= ctol, axis=1)
    return ok


@dataclass
class RecurrenceTest:
    alpha: float = 1e-3
    min_support: int = 3
    top_k: int = 1
    same_kw: dict = field(default_factory=dict)

    def __post_init__(self):
        self.reps = np.zeros((0, 7))          # cluster representative fingerprints (first member)
        self.cells: list[np.ndarray] = []      # cluster representative matrices
        self.support = np.zeros(0, int)
        self.null_fp = np.zeros((0, 7))        # all scrambled-frame candidate fingerprints
        self.null_frame = np.zeros(0, int)     # which scrambled frame each row came from
        self.n = 0
        self.looks = 0
        self.ambiguous_looks = 0
        self.decision = None

    def update(self, real_cells, null_cells):
        """Add one frame: its real top candidates and the scrambled copy's top candidates (real-space 3x3,
        best first). Returns the decision dict once one is made, else None."""
        frame = self.n
        self.n += 1
        nf = [fingerprint(c) for c in null_cells[: self.top_k]]
        if nf:
            self.null_fp = np.vstack([self.null_fp, nf])
            self.null_frame = np.r_[self.null_frame, [frame] * len(nf)]
        voted = set()
        rose = False
        for c in real_cells[: self.top_k]:
            fp = fingerprint(c)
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
        if self.decision is None and rose:
            self.decision = self._look()
        return self.decision

    def null_count(self, j):
        """Scrambled frames so far whose top-k holds a cell of cluster j's lattice."""
        m = matches(self.reps[j], self.null_fp, **self.same_kw)
        return len(np.unique(self.null_frame[m]))

    def _look(self):
        self.looks += 1
        m = max(1, int(np.sum(self.support >= 2)))
        passing = []
        for j in np.flatnonzero(self.support >= self.min_support):
            c0 = self.null_count(j)
            p0 = (c0 + 1) / (self.n + 1)
            p = binom_sf(int(self.support[j]), self.n, p0)
            if p * m * self.looks < self.alpha:
                passing.append(dict(cell=self.cells[j], support=int(self.support[j]), null=c0, p=p, m=m,
                                    looks=self.looks, frames=self.n))
        if not passing:
            return None
        if len(passing) > 1:
            # two cells both beat chance (two lattices, or a cell and its super/subcell): not a decision
            self.ambiguous_looks += 1
            return None
        return passing[0]
