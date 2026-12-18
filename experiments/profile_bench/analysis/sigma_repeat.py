"""Synthetic sigma check: one expected image, many Poisson draws; per reflection, std(I) over the draws
against rms(sigma), for the profile and box integrators. Run from the checkout:
    python experiments/profile_bench/analysis/sigma_repeat.py [n_draws] [same]
("same" gives every spot one shape, so the neighbour-pooled profile is the true one)."""
import sys
import numpy as np
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from glint.profile_integrate import profile_integrate_frames
from glint.predict import integrate_spots
import test_profile_integrate as T

H, W = T.H, T.W
rng = np.random.default_rng(0)
SAME = len(sys.argv) > 2 and sys.argv[2] == "same"
print("identical shapes" if SAME else "random shapes")
n = 160
yy, xx = np.mgrid[0:H, 0:W]
lam = np.full((H, W), 3.0)
fs = rng.uniform(4, W - 5, n); ss = rng.uniform(4, H - 5, n)
amp = np.where(rng.uniform(size=n) < 0.5, rng.uniform(200, 3000, n), rng.uniform(0, 80, n))
for f, s, a in zip(fs, ss, amp):
    sx, sy, rho = (1.2, 1.2, 0.0) if SAME else (rng.uniform(0.9, 1.6), rng.uniform(0.9, 1.6), rng.uniform(-0.4, 0.4))
    dx, dy = xx - f, yy - s
    z = (dx / sx) ** 2 - 2 * rho * dx * dy / (sx * sy) + (dy / sy) ** 2
    lam += a * np.exp(-0.5 * z / (1 - rho ** 2)) / (2 * np.pi * sx * sy * np.sqrt(1 - rho ** 2))
pred = np.zeros(n, dtype=[("fs", float), ("ss", float), ("panel", int)])
pred["fs"], pred["ss"] = fs + rng.uniform(-0.3, 0.3, n), ss + rng.uniform(-0.3, 0.3, n)
pred["panel"] = [T.panel_of(np.rint(a), np.rint(b)) for a, b in zip(pred["fs"], pred["ss"])]
pred = pred[pred["panel"] >= 0]; amp = amp[:len(pred)]
R = int(sys.argv[1]) if len(sys.argv) > 1 else 400
imgs = [rng.poisson(lam).astype(np.float64) for _ in range(R)]
for name, run in [
    ("profile", lambda: profile_integrate_frames(imgs, [pred] * R, T.PANELS, None, batch=50)),
    ("box", lambda: [integrate_spots(im, pred)[:2] for im in imgs]),
]:
    out = run()
    I = np.stack([o[0] for o in out]); S = np.stack([o[1] for o in out])
    ok = (S > 0).all(0)
    sd = I[:, ok].std(0, ddof=1); rs = np.sqrt((S[:, ok] ** 2).mean(0)); mI = I[:, ok].mean(0)
    r = sd / rs
    print(f"{name}: {ok.sum()} reflections kept in every draw, of {len(pred)}; {R} draws")
    for lo, hi in [(-1e9, 20), (20, 100), (100, 500), (500, 1e9)]:
        q = (mI >= lo) & (mI < hi)
        if q.any():
            print(f"   <I> in [{lo:g},{hi:g}): n={q.sum():3d}  median std/rms(sigma)={np.median(r[q]):.3f}"
                  f"  [{np.quantile(r[q], .1):.3f}, {np.quantile(r[q], .9):.3f}]")
