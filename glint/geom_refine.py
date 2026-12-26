"""Live detector-geometry refinement -- a running accumulator, in the shape of MergeAccumulator.

The detector geometry (distance ``clen``; beam-center shift ``dfs``,``dss``) is a
FRAME-INVARIANT global, exactly like the unit cell. So the same "pool weak per-frame evidence
into a consensus" move GLINT uses to recover the cell refines the geometry: each indexed frame
contributes predicted-vs-observed peak residuals, and pooled across frames they over-determine
a small correction. The Jacobian w.r.t. ``clen`` is taken NUMERICALLY through
``predict.project_q``, so the exact multi-panel ``.geom`` model is used with no hand-derived
derivatives; the beam-center columns are analytic (a global shift of the predicted pattern).

Two signatures make the three parameters identifiable and separable:
  * a beam-center error shifts every peak UNIFORMLY IN THE LAB FRAME. Each panel sees that shift in its
    own data-array fs/ss, through its own basis: on quadrants rotated 0/90/180/270 degrees the same
    lab shift is +fs on one panel and -fs on the opposite one. It used to be one shift in data-array
    fs/ss for all panels, so on such a detector the panels cancelled and a 6 px error was reported as
    0.2 px (adversarial review of #55) ;
  * a distance error BREATHES them radially           (dU/d(clen) via project_q).
They separate as soon as peaks span a range of radii -- i.e. given orientation diversity, which
serial data supplies for free.

``gamma`` < 1 turns on EXPONENTIAL FORGETTING so the estimate TRACKS a slowly drifting detector
(thermal creep) instead of averaging it away; ``gamma`` = 1 is a static calibration (the normal
equations reset after each solve, an ICP-style outer loop). With forgetting the information N is kept
across a solve, and the right-hand side is moved to the new estimate (b -= N d, the residuals' first-order
change under the step). It used to keep b as it was, so the next solve applied most of the last step
again: a static 5 px offset read 6.5 px and rang for ~300 frames at gamma 0.99. The estimate is now the
exact exponentially weighted fit, with a window of ~1/(1-gamma) frames and a lag of ~gamma/(1-gamma) frames
behind a drifting detector: choose gamma for the drift rate (0.5 follows a +-4 px, 80-frame wander to
0.2 px). The old update tracked such a wander faster because the re-applied step acted as extra gain.
``legacy_update=True`` keeps that old update (b left as it was after a solve) for anyone who relied on its
faster tracking: at gamma 0.8 it follows the same wander to 0.07 px (0.71 px with the exact fit), but a static
5 px offset overshoots to 7.0 px at gamma 0.99 and 6.4 px at gamma 0.97 (update_every 12) and rings before
settling. It has no effect at gamma 1.

``dfs``/``dss`` in correction() are the lab-frame shift expressed in PANEL 0's data-array pixels (what
StreamDriver turns into det_shift with panel 0's basis); ``dx_mm``/``dy_mm`` are the same shift in lab mm.

This PR is DIAGNOSTIC-ONLY: ``correction()`` reports the running (clen, dfs, dss). Feeding the
correction back into indexing/prediction (closing the live-recalibration loop) is the flagged
next step. NOTES: per-shot wavelength and per-panel metrology are more columns, same machinery.
"""
import numpy as np
from glint.predict import project_q, predict_spots


class GeomRefiner:
    """Pool per-frame residuals into a 3-parameter geometry correction (clen, dfs, dss).

    add_frame() one indexed frame at a time (like MergeAccumulator.add_frame); every
    ``update_every`` frames it solves the pooled 3x3 and applies the step. Read the running
    estimate with correction().
    """

    def __init__(self, panels, clen_m, wavelength_A, *, gamma=1.0, update_every=32,
                 gate=8.0, huber=3.0, fd_clen=1e-4, min_frames=8, dmin=2.0, tol=0.006,
                 legacy_update=False):
        self.panels = panels
        self.clen0 = float(clen_m)
        self.lam = float(wavelength_A)
        self.gamma = float(gamma)
        self.legacy_update = bool(legacy_update)   # pre-#305 forgetting update (see module docstring)
        self.update_every = int(update_every)
        self.gate = float(gate)
        self.huber = float(huber)
        self.fd_clen = float(fd_clen)                 # finite-difference step for d/dclen (m)
        self.min_frames = int(min_frames)
        self.dmin, self.tol = float(dmin), float(tol)
        self.dclen = 0.0                              # correction to clen0 (m)
        self.dxy = np.zeros(2)                        # beam-center shift in LAB x/y (m)
        # lab metres -> each panel's local (fs, ss) pixels: res * inv([fs_xy ss_xy]) (predict.project_q
        # solves res*X_xy - corner = [fs_xy ss_xy] @ [lf, ls]).
        self._lab_to_px = np.stack([float(p["res"]) * np.linalg.inv(
            np.array([[p["fs"][0], p["ss"][0]], [p["fs"][1], p["ss"][1]]], float)) for p in panels])
        self.N = np.zeros((3, 3))
        self.b = np.zeros(3)
        self.n_frames = 0
        self.n_resid = 0
        self.n_solves = 0

    @property
    def clen_m(self):
        return self.clen0 + self.dclen

    @property
    def dfs(self):
        """The lab shift in panel 0's fast-axis pixels (identity panel: lab x in pixels)."""
        return float((self._lab_to_px[0] @ self.dxy)[0])

    @property
    def dss(self):
        return float((self._lab_to_px[0] @ self.dxy)[1])

    def correction(self):
        return dict(clen_m=self.clen_m, dclen_m=self.dclen, dfs=self.dfs, dss=self.dss,
                    dx_mm=float(self.dxy[0] * 1e3), dy_mm=float(self.dxy[1] * 1e3),
                    n_frames=self.n_frames, n_resid=self.n_resid, n_solves=self.n_solves)

    def _project(self, q, clen):
        fs, ss, pan = project_q(q, self.panels, clen, self.lam)
        return np.stack([fs, ss], 1), pan

    def _frame_normal_eqs(self, R, obs, pred):
        """(N, b) contribution of one frame at the current (clen, dfs, dss)."""
        if pred is None:
            pr = predict_spots(R, self.panels, self.clen_m, self.lam,
                               dmin=self.dmin, tol=self.tol, is_recip=True)
        else:
            pr = pred
        hkl = np.stack([pr["h"], pr["k"], pr["l"]], 1).astype(float)
        if len(hkl) == 0:
            return np.zeros((3, 3)), np.zeros(3), 0
        q = hkl @ R
        m0, pan = self._project(q, self.clen_m)
        ok = (pan >= 0) & np.isfinite(m0).all(1)
        q, m0, pan = q[ok], m0[ok], pan[ok]
        L = self._lab_to_px[pan]                                 # (k, 2, 2): lab m -> this panel's (fs, ss) px
        m = m0 + L @ self.dxy
        if len(m) == 0:
            return np.zeros((3, 3)), np.zeros(3), 0
        d2 = ((m[:, None, :] - obs[None, :, :]) ** 2).sum(2)     # nearest observed peak per prediction
        j = d2.argmin(1)
        sel = d2[np.arange(len(m)), j] < self.gate * self.gate
        q, m, om, L, m0, pan = q[sel], m[sel], obs[j[sel]], L[sel], m0[sel], pan[sel]
        k = len(m)
        if k == 0:
            return np.zeros((3, 3)), np.zeros(3), 0
        m1, pan1 = self._project(q, self.clen_m + self.fd_clen)
        dclen_col = (m1 - m0) / self.fd_clen                     # d(fs,ss)/d(clen); the lab shift does not depend on clen
        dclen_col[pan1 != pan] = np.nan                          # stepped onto another panel: no derivative
        N, b = np.zeros((3, 3)), np.zeros(3)
        for ax in (0, 1):                                        # fs row, then ss row
            r = om[:, ax] - m[:, ax]
            J = np.column_stack([dclen_col[:, ax], L[:, ax, 0], L[:, ax, 1]])
            good = np.isfinite(J).all(1) & np.isfinite(r)
            J, r = J[good], r[good]
            w = np.where(np.abs(r) <= self.huber, 1.0, self.huber / np.maximum(np.abs(r), 1e-9))
            N += (J * w[:, None]).T @ J
            b += (J * w[:, None]).T @ r
        return N, b, k

    def add_frame(self, R, obs, pred=None):
        """Pool one indexed frame. R: recip rows (3x3). obs: (n,2) observed (fs,ss) peaks.
        pred: optional predicted-reflection record (needs fields h,k,l) to reuse the driver's
        prediction; if None, predicts internally."""
        obs = np.asarray(obs, float)
        if obs.ndim != 2 or obs.shape[0] == 0:
            return
        dN, db, k = self._frame_normal_eqs(np.asarray(R, float), obs, pred)
        if k == 0:
            return
        self.N = self.gamma * self.N + dN
        self.b = self.gamma * self.b + db
        self.n_frames += 1
        self.n_resid += k
        if self.n_frames >= self.min_frames and self.n_frames % self.update_every == 0:
            self.solve()

    def solve(self):
        """Solve the pooled 3x3 and apply the step. Returns the applied delta (or None) as (d clen [m],
        d fs, d ss) with the shift in panel 0's pixels, the units of correction()'s dfs/dss."""
        try:
            d = np.linalg.solve(self.N + 1e-9 * np.eye(3), self.b)
        except np.linalg.LinAlgError:
            return None
        self.dclen += float(d[0])
        self.dxy += d[1:]
        self.n_solves += 1
        if self.gamma >= 1.0:                # static calibration: re-linearise at the new estimate
            self.N[:] = 0.0
            self.b[:] = 0.0
        elif not self.legacy_update:         # forgetting: keep N, move b to the new estimate (r -> r - J d)
            self.b -= self.N @ d
        # legacy_update: keep b as it was, so the next solve re-applies most of this step (extra gain)
        return np.r_[d[0], self._lab_to_px[0] @ d[1:]]   # the fit is in lab metres; report panel-0 pixels


def refine_geometry(panels, clen_m, wavelength_A, frames, *, passes=6, gamma=1.0, **kw):
    """Offline batch driver: run `passes` sweeps over `frames` = [(R, obs_fsss), ...].

    Returns the fitted GeomRefiner. With gamma=1 (default) it recomputes residuals at the current
    estimate each pass (ICP-style); with gamma<1 it streams with forgetting."""
    gr = GeomRefiner(panels, clen_m, wavelength_A, gamma=gamma, update_every=len(frames) or 1,
                     min_frames=1, **kw)
    for _ in range(passes):
        for R, obs in frames:
            gr.add_frame(R, obs)
    return gr
