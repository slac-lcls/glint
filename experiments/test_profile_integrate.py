"""glint.profile_integrate must reproduce laue-dials' profile-fitting integrator frame by frame.

The reference is the laue-dials code itself: ``laue_dials.algorithms.integration.Integrator``, driven
the way ``laue_dials.command_line.integrate.integrate_image`` drives it. That means radius from the
full predicted set in the shared frame, the per-panel mask-dilation drop, the MIN_WINDOW_PIXELS drop
and re-construction, fit(maxiter), and a skipped image on RuntimeError. Point LAUE_DIALS_INTEGRATION
at a copy of laue-dials' ``src/laue_dials/algorithms/integration.py``, or have ``laue_dials`` importable.
Without either, the reference checks are SKIPPED, loudly, and the port's own consistency checks still
run.

Frames are synthetic: a 2x2-panel 240x260 detector, ~160 anisotropic Gaussian spots of mixed strength
on a Poisson background, a bad-pixel mask, and spots near panel edges, so windows overhang. Cases:
  A  integer counts, auto radius, maxiter=2 (the laue.integrate default);
  B  integer counts, fixed radius 4, maxiter=6, where the Poisson score's early stop can fire;
  C  float (gain-corrected) counts, where the score is inf and the stop never fires;
  D  a frame with one prediction, which must fail (sigma = 0 everywhere);
  E  sparse frames (four or five strong spots) where the mask drops some predictions. Fewer strong
     spots than k + 1 leaves unused neighbour slots, and those can point at a dropped reflection,
     whose intensity is nan inside the fit. The fit must match laue-dials, the same frame batched
     beside a dense one and, at a fixed radius, the same frame with the dropped predictions never
     given (glint#282).
Checks: float64 CPU and CUDA against the reference to 1e-8 relative; one batch of all frames
against each frame alone, bit for bit on a device; float32 CUDA against float64 to 1e-3 of sigma.

Run: `PYTHONPATH=. python experiments/test_profile_integrate.py` (exit 1 on any failure).
"""
import importlib.util
import os
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

try:
    import torch  # noqa: F401  (glint.profile_integrate needs it)
except ImportError:
    print(f"SKIP {os.path.basename(__file__)} -- no torch")
    sys.exit(0)

from glint.profile_integrate import profile_integrate_frames

FAIL = []


def check(ok, msg):
    print(("  ok   " if ok else "  FAIL ") + msg)
    if not ok:
        FAIL.append(msg)


def load_reference():
    path = os.environ.get("LAUE_DIALS_INTEGRATION")
    if path:
        spec = importlib.util.spec_from_file_location("ld_integration", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    try:
        from laue_dials.algorithms import integration
        return integration
    except Exception:
        return None


H, W = 240, 260
PANELS = []
for i, (r0, r1) in enumerate([(0, 119), (120, 239)]):
    for j, (c0, c1) in enumerate([(0, 129), (130, 259)]):
        # identity orientation, corner at the window origin: lab pixels == data-array pixels
        PANELS.append(dict(name=f"p{i}{j}", fs=np.array([1.0, 0.0]), ss=np.array([0.0, 1.0]), res=1.0,
                           cx=float(c0), cy=float(r0), coffset=0.0, min_fs=c0, max_fs=c1,
                           min_ss=r0, max_ss=r1, slab=None))


def panel_of(fs, ss):
    for pi, p in enumerate(PANELS):
        if p["min_fs"] <= fs <= p["max_fs"] and p["min_ss"] <= ss <= p["max_ss"]:
            return pi
    return -1


def make_frame(seed, n=160, integer=True):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    lam = np.full((H, W), 2.0 + rng.uniform(0, 1.5))
    fs = rng.uniform(1, W - 2, n); ss = rng.uniform(1, H - 2, n)
    amp = np.where(rng.uniform(size=n) < 0.6, rng.uniform(200, 3000, n), rng.uniform(0, 60, n))
    for f, s, a in zip(fs, ss, amp):
        sx, sy, rho = rng.uniform(0.9, 1.6), rng.uniform(0.9, 1.6), rng.uniform(-0.4, 0.4)
        dx, dy = xx - f, yy - s
        z = (dx / sx) ** 2 - 2 * rho * dx * dy / (sx * sy) + (dy / sy) ** 2
        lam += a * np.exp(-0.5 * z / (1 - rho ** 2)) / (2 * np.pi * sx * sy * np.sqrt(1 - rho ** 2))
    img = rng.poisson(lam).astype(np.float64)
    if not integer:
        img = img * 1.37 + rng.normal(0, 0.3, img.shape)
    # predictions: the true centres, jittered by up to half a pixel
    pf = fs + rng.uniform(-0.5, 0.5, n); ps = ss + rng.uniform(-0.5, 0.5, n)
    pan = np.array([panel_of(np.rint(a), np.rint(b)) for a, b in zip(pf, ps)])
    on = pan >= 0
    pred = np.zeros(int(on.sum()), dtype=[("fs", float), ("ss", float), ("panel", int)])
    pred["fs"], pred["ss"], pred["panel"] = pf[on], ps[on], pan[on]
    mask = np.ones((H, W), bool)
    bad = rng.integers(0, H * W, 60)
    mask.flat[bad] = False
    mask[50:53, 30:34] = False
    return img, pred, mask


def make_sparse_frame(seed, n_strong):
    """A frame with ``n_strong`` bright spots, a dozen weak ones, and a mask that drops three
    predictions (a bad block over each). Returns (img, pred, mask, dropped)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    n = n_strong + 12
    lam = np.full((H, W), 2.5)
    # a jittered grid, so the spots are well apart and each sits inside its panel
    gx, gy = np.meshgrid(np.linspace(20, W - 21, 6), np.linspace(20, H - 21, 5))
    pick = rng.permutation(gx.size)[:n]
    fs = gx.flat[pick] + rng.uniform(-3, 3, n); ss = gy.flat[pick] + rng.uniform(-3, 3, n)
    amp = np.r_[rng.uniform(1500, 3000, n_strong), rng.uniform(0, 15, n - n_strong)]
    for f, s_, a in zip(fs, ss, amp):
        sx, sy = rng.uniform(1.0, 1.5, 2)
        lam += a * np.exp(-0.5 * (((xx - f) / sx) ** 2 + ((yy - s_) / sy) ** 2)) / (2 * np.pi * sx * sy)
    img = rng.poisson(lam).astype(np.float64)
    pred = np.zeros(n, dtype=[("fs", float), ("ss", float), ("panel", int)])
    pred["fs"], pred["ss"] = fs, ss
    pred["panel"] = [panel_of(np.rint(a), np.rint(b)) for a, b in zip(fs, ss)]
    mask = np.ones((H, W), bool)
    dropped = np.zeros(n, bool)
    for i in range(n_strong, n_strong + 3):                   # weak spots: the strong set is unchanged
        r, c = int(np.rint(ss[i])), int(np.rint(fs[i]))
        mask[r - 1:r + 2, c - 1:c + 2] = False
        dropped[i] = True
    return img, pred, mask, dropped


def reference(ld, img, pred, mask, radius, k, isigi, maxiter):
    """laue.integrate's integrate_image on GLINT inputs. Returns (I, sigma) aligned with pred."""
    n = len(pred)
    I = np.zeros(n); U = np.zeros(n)
    pix = [img[p["min_ss"]:p["max_ss"] + 1, p["min_fs"]:p["max_fs"] + 1] for p in PANELS]
    pm = [mask[p["min_ss"]:p["max_ss"] + 1, p["min_fs"]:p["max_fs"] + 1] for p in PANELS]
    pid = pred["panel"].astype(int)
    mn_fs = np.array([PANELS[i]["min_fs"] for i in pid]); mn_ss = np.array([PANELS[i]["min_ss"] for i in pid])
    spots = np.stack([pred["fs"] + 0.5 - mn_fs, pred["ss"] + 0.5 - mn_ss], 1)      # panel-local (x, y)
    nbc = np.stack([pred["fs"], pred["ss"]], 1)                                  # lab frame
    keep = np.arange(n)
    if n < 2:
        return I, U
    R = radius if radius is not None else ld.estimate_integration_radius(nbc)
    # unmasked_selection_per_panel, with skimage's isotropic_dilation written out
    sel = np.ones(n, bool)
    x = np.floor(spots[:, 0]).astype(int); y = np.floor(spots[:, 1]).astype(int)
    for q in np.unique(pid):
        m = pm[q]
        if m.all():
            continue
        on = pid == q
        expanded = ~(distance_transform_edt(m) <= R)
        sel[on] = expanded.flatten()[x[on] + m.shape[1] * y[on]]
    keep, spots, pid, nbc = keep[sel], spots[sel], pid[sel], nbc[sel]
    if len(keep) == 0:
        return I, U
    kw = dict(panel_ids=pid, panel_masks=pm, neighbor_coords=nbc, radius=R, k=k, isigi_cutoff=isigi)
    integ = ld.Integrator(pix, spots, **kw)
    enough = integ.window_valid.sum(-1) >= max(6, 0.25 * integ.m)
    if not enough.all():
        if not enough.any():
            return I, U
        keep, spots, pid, nbc = keep[enough], spots[enough], pid[enough], nbc[enough]
        kw.update(panel_ids=pid, neighbor_coords=nbc)
        integ = ld.Integrator(pix, spots, **kw)
    try:
        integ.fit(maxiter=maxiter)
    except RuntimeError:
        return I, U
    I[keep] = integ.intensity; U[keep] = integ.uncertainty
    return I, U


def rel(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b)))) if len(a) else 0.0


def main():
    import torch
    ld = load_reference()
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    cases = {
        "A integer, auto radius, maxiter=2": dict(seeds=[1, 2, 3], integer=True, radius=None, maxiter=2),
        "B integer, radius 4, maxiter=6": dict(seeds=[4, 5], integer=True, radius=4, maxiter=6),
        "C float counts, auto radius": dict(seeds=[6, 7], integer=False, radius=None, maxiter=3),
    }
    for name, c in cases.items():
        print(name)
        data = [make_frame(s, integer=c["integer"]) for s in c["seeds"]]
        imgs, preds, masks = zip(*data)
        kw = dict(radius=c["radius"], k=5, isigi_cutoff=3.0, maxiter=c["maxiter"])
        refs = [reference(ld, *d, c["radius"], 5, 3.0, c["maxiter"]) for d in data] if ld else None
        for dev in devs:
            got = profile_integrate_frames(list(imgs), list(preds), PANELS, list(masks), device=dev,
                                           batch=len(data), **kw)
            if refs is not None:
                worst = max(max(rel(g[0], r[0]), rel(g[1], r[1])) for g, r in zip(got, refs))
                same_set = all(np.array_equal(g[1] > 0, r[1] > 0) for g, r in zip(got, refs))
                nint = sum(int((r[1] > 0).sum()) for r in refs)
                check(same_set and worst < 1e-8,
                      f"{dev} float64 vs laue-dials: {nint} integrated, same kept set={same_set}, "
                      f"max rel |d| = {worst:.2e}")
            solo = [profile_integrate_frames([i], [p], PANELS, [m], device=dev, **kw)[0]
                    for i, p, m in data]
            # one-frame and many-frame batches pad to different N, so cdist and reductions may differ
            # in the last ulp; the batch must still be the per-frame answer
            worst = max(max(rel(g[0], s[0]), rel(g[1], s[1])) for g, s in zip(got, solo))
            check(worst < 1e-9, f"{dev} batch of {len(data)} vs each frame alone: max rel |d| = {worst:.1e}")
        if "cuda" in devs:
            g64 = profile_integrate_frames(list(imgs), list(preds), PANELS, list(masks), device="cuda",
                                           batch=len(data), **kw)
            g32 = profile_integrate_frames(list(imgs), list(preds), PANELS, list(masks), device="cuda",
                                           batch=len(data), dtype=torch.float32, **kw)
            same = all(np.array_equal(a[1] > 0, b[1] > 0) for a, b in zip(g64, g32))
            dI = max(float(np.max(np.abs(a[0] - b[0]) / np.maximum(a[1], 1e-9), initial=0))
                     for a, b in zip(g64, g32))
            check(same and dI < 1e-3, f"cuda float32 vs float64: same kept set={same}, max |dI|/sigma = {dI:.1e}")
    print("D one prediction")
    img, pred, mask = make_frame(9)
    one = profile_integrate_frames([img], [pred[:1]], PANELS, [mask], device=devs[-1])[0]
    check(bool(np.all(one[1] == 0)), "a frame with one prediction fails: sigma == 0")
    print("E sparse frames, predictions dropped by the mask")
    dense = make_frame(10)
    for n_strong in (4, 5):
        img, pred, mask, dropped = make_sparse_frame(20 + n_strong, n_strong)
        for radius in (4, None):
            kw = dict(radius=radius, k=5, isigi_cutoff=3.0, maxiter=4)
            tag = f"{n_strong} strong, radius {radius or 'auto'}"
            for dev in devs:
                got = profile_integrate_frames([img], [pred], PANELS, [mask], device=dev, **kw)[0]
                check(bool(np.all(got[1][dropped] == 0)) and bool(np.all(got[1][~dropped] > 0)),
                      f"{dev} {tag}: the mask drops exactly the three blocked predictions")
                if radius is not None:      # the auto radius comes from every prediction, dropped or not
                    kept = profile_integrate_frames([img], [pred[~dropped]], PANELS, [mask], device=dev,
                                                    **kw)[0]
                    d = max(rel(got[0][~dropped], kept[0]), rel(got[1][~dropped], kept[1]))
                    check(d < 1e-9, f"{dev} {tag}: same as never giving the dropped predictions, "
                                    f"max rel |d| = {d:.1e}")
                pair = profile_integrate_frames([dense[0], img], [dense[1], pred], PANELS,
                                                [dense[2], mask], device=dev, batch=2, **kw)[1]
                d = max(rel(pair[0], got[0]), rel(pair[1], got[1]))
                check(d < 1e-9, f"{dev} {tag}: same batched beside a dense frame, max rel |d| = {d:.1e}")
                if ld is not None:
                    ref = reference(ld, img, pred, mask, radius, 5, 3.0, 4)
                    d = max(rel(got[0], ref[0]), rel(got[1], ref[1]))
                    check(d < 1e-8, f"{dev} {tag}: vs laue-dials, max rel |d| = {d:.1e}")
    print("F non-finite masked pixels, argument checks, stacked masks")
    img, pred, mask = make_frame(9)
    assert (~mask).any()
    zero, bad = img.astype(float), img.astype(float)
    zero[~mask], bad[~mask] = 0.0, np.nan              # a masked pixel's value must not matter
    for dm in (False, True):
        for dev in devs:
            a = profile_integrate_frames([zero, dense[0]], [pred, dense[1]], PANELS, [mask, dense[2]],
                                         device=dev, batch=2, drop_masked=dm)[0]
            b = profile_integrate_frames([bad, dense[0]], [pred, dense[1]], PANELS, [mask, dense[2]],
                                         device=dev, batch=2, drop_masked=dm)[0]
            ok = bool(np.all(np.isfinite(b[0]))) and max(rel(b[0], a[0]), rel(b[1], a[1])) < 1e-12
            check(ok, f"{dev} drop_masked={dm}: NaN in masked pixels gives the zero-filled answer")
    for name, v in (("batch", 0), ("batch", -1), ("k", 0), ("maxiter", 0), ("radius", -2), ("radius", 2.7)):
        try:
            profile_integrate_frames([img], [pred], PANELS, [mask], device="cpu", **{name: v})
            check(False, f"{name}={v!r} is refused")
        except ValueError:
            check(True, f"{name}={v!r} is refused")
    sp_img, sp_pred, sp_mask, _ = make_sparse_frame(25, 5)
    fr, pr = [dense[0], sp_img], [dense[1], sp_pred]
    as_list = profile_integrate_frames(fr, pr, PANELS, [dense[2], sp_mask], device="cpu", batch=2)
    stacked = profile_integrate_frames(fr, pr, PANELS, np.stack([dense[2], sp_mask]), device="cpu", batch=2)
    d = max(max(rel(x[0], y[0]), rel(x[1], y[1])) for x, y in zip(stacked, as_list))
    check(d == 0.0, f"an (F, H, W) mask array is one mask per frame, as a list is: max rel |d| = {d:.1e}")
    print("G the CLI routes give the profile fit the .geom mask")
    from glint.predict import _ProfileQueue, _geom_mask
    q = _ProfileQueue(PANELS, dict(batch=2))
    ra, rb = {}, {}
    q.add(ra, dense[0], dense[1], dense[2]); q.add(rb, sp_img, sp_pred, sp_mask)
    direct = profile_integrate_frames(fr, pr, PANELS, [dense[2], sp_mask], device="cpu", batch=2)
    keep = (direct[1][1] > 0) & np.isfinite(direct[1][0])
    check(len(rb["I"]) == int(keep.sum()) and rel(rb["I"], direct[1][0][keep]) == 0.0,
          "_ProfileQueue passes each frame's mask to the fit")
    try:
        import h5py, tempfile
    except ImportError:
        h5py = None
        print("  SKIPPED the .geom mask reader: no h5py")
    if h5py is not None:
        with tempfile.TemporaryDirectory() as d:
            img_f, mask_f = os.path.join(d, "img.h5"), os.path.join(d, "mask.h5")
            bad = (~sp_mask).astype(np.uint8)                      # 0 = good, the .geom default
            with h5py.File(img_f, "w") as f:
                f["/m2"] = bad; f["/m3"] = np.stack([np.zeros_like(bad), bad])
            with h5py.File(mask_f, "w") as f:
                f["/m"] = bad * 7
            sh = sp_img.shape
            check(_geom_mask({}, None, img_f, 0, sh) is None, "no mask key: no mask")
            check(np.array_equal(_geom_mask({"mask": "/m2"}, None, img_f, 0, sh), sp_mask),
                  "a mask in the image file")
            check(np.array_equal(_geom_mask({"mask": "/m3"}, None, img_f, 1, sh), sp_mask)
                  and bool(_geom_mask({"mask": "/m3"}, None, img_f, 0, sh).all()), "a per-event mask")
            g = {"mask": "/m", "mask_file": mask_f, "mask_good": "0"}
            check(np.array_equal(_geom_mask(g, None, img_f, 0, sh), sp_mask), "a mask from mask_file")
            for bad_g, what in (({"mask": "/nope"}, "a missing mask"),
                                ({"mask": "/m2"}, "a mask that does not fit the frame")):
                try:
                    _geom_mask(bad_g, None, img_f, 0, (sh[0] + 1, sh[1]) if "fit" in what else sh)
                    check(False, f"{what} is refused")
                except ValueError:
                    check(True, f"{what} is refused")
    if ld is None:
        print("SKIPPED the laue-dials reference checks: set LAUE_DIALS_INTEGRATION to laue-dials' "
              "src/laue_dials/algorithms/integration.py")
    if FAIL:
        print(f"\n{len(FAIL)} FAILED")
        sys.exit(1)
    print("\nall passed")


if __name__ == "__main__":
    main()
