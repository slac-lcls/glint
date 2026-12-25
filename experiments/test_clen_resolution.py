"""The detector distance comes from the .geom's clen or the run stops: no default distance.

WHY. `--images` read `clen = 120 mm`, `clen = 0.12 m`, a clen written per panel, a missing clen and an HDF5 path
absent from the .cxi all as 0.1 m, without a message. Every |q| was then scaled by the wrong distance, and with
--cell the run still looked indexed. `--peaks --integrate` indexed a per-panel clen correctly and integrated at
0.1 m (glint review r3, F-02 and C-03).

WHAT IT CHECKS, on one synthetic .cxi with stored peaks at a true distance of 0.12 m:
  * every way of writing that distance gives the q-vectors of 0.12 m, and integrate_cxi predicts at 0.12 m;
  * a distance that cannot be read raises ValueError naming the clen, from the peak bridge, from the
    --ring-focus mask and from integrate_cxi;
  * prediction on the --peaks route uses the z each panel was indexed at;
  * a panel at clen + coffset = 0 is refused on both routes;
  * a frame whose distance could not be read gets a chunk with no camera length;
  * a distance that cannot be read is reported when no frame has enough peaks to index, too, and one bad reading on
    a blank frame does not stop the other frames;
  * panels are compared under clen_scale=, which overrides their units;
  * the --ring-focus mask follows the distance from event to event;
  * the stream states each frame's distance with --images and --peaks, with and without --integrate and for frames
    with no crystal (the CLI runs here with the search stubbed, so no torch is needed);
  * parse_geom alone still accepts a .geom without clen (the xtc route supplies the distance itself).

NumPy + h5py, no torch. Run: PYTHONPATH=. python experiments/test_clen_resolution.py
"""
import contextlib
import gc
import io
import os
import re
import sys
import tempfile
import warnings
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py                                                                       # noqa: E402

from glint import geom as G                                                       # noqa: E402
from glint import lute_bridge as LB                                               # noqa: E402
from glint import ring_mask as RM                                                 # noqa: E402
from glint.lattice import cell_to_Ar                                              # noqa: E402
from glint.predict import integrate_cxi, integrate_frames, panels_from_geom                         # noqa: E402

FAILS = []
TRUE, EV, N = 0.12, 12000.0, 400
WL = LB.lambda_from_eV(EV)
RNG = np.random.default_rng(3)
PK = RNG.uniform(5, N - 5, (2, 30, 2))                                            # (event, peak, fs/ss)


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}{'' if ok else '  <- ' + str(detail)}")
    if not ok:
        FAILS.append(name)


def geom_text(clen="", p0="", p1="", coffset="coffset = 0.0"):
    """Two half-detector panels; each argument is one or more whole .geom lines."""
    t = f"photon_energy = {EV}\nres = 5000\n{coffset}\ndata = /entry_1/data_1/data\n{clen}\n"
    for k, extra in ((0, p0), (1, p1)):
        t += (f"p{k}/min_fs = {k * N // 2}\np{k}/max_fs = {(k + 1) * N // 2 - 1}\np{k}/min_ss = 0\np{k}/max_ss = {N - 1}\n"
              f"p{k}/corner_x = {k * N // 2 - N // 2}\np{k}/corner_y = {-N // 2}\np{k}/fs = +1.0x +0.0y\n"
              f"p{k}/ss = +0.0x +1.0y\n{extra}\n")
    return t


GOOD = {
    "a plain number in metres": dict(clen="clen = 0.12"),
    "a number with the unit m": dict(clen="clen = 0.12 m"),
    "a number with the unit mm": dict(clen="clen = 120 mm"),
    "an HDF5 path, encoder in mm as before": dict(clen="clen = /LCLS/enc_mm"),
    "an HDF5 path with the unit mm": dict(clen="clen = /LCLS/enc_mm mm"),
    "an HDF5 path with the unit m": dict(clen="clen = /LCLS/enc_m m"),
    "the same clen on every panel": dict(p0="p0/clen = 0.12", p1="p1/clen = 0.12"),
    "the same clen on every panel, two spellings": dict(p0="p0/clen = 0.12", p1="p1/clen = 120 mm"),
    "panels that override a global clen": dict(clen="clen = 0.3", p0="p0/clen = 0.12", p1="p1/clen = 0.12"),
}
BAD = {
    "no clen": dict(),
    "an HDF5 path that is not in the file": dict(clen="clen = /LCLS/detector_1/EncoderValue"),
    "a unit CrystFEL does not have": dict(clen="clen = 12 cm"),
    # CrystFEL reads a bare number as metres; 120 m is no detector, and GLINT used to read it as mm here
    "a plain number above 10 (CrystFEL: metres)": dict(clen="clen = 120"),
    "panels at different clen": dict(p0="p0/clen = 0.12", p1="p1/clen = 0.13"),
    "a number that is not finite": dict(clen="clen = nan"),
    "an HDF5 value that is not finite": dict(clen="clen = /LCLS/enc_nan"),
    "an HDF5 array with no entry for the event": dict(clen="clen = /LCLS/enc_other"),
    "a number that is 0": dict(clen="clen = 0"),
    "an encoder that reads 0": dict(clen="clen = /LCLS/enc_zero mm"),
    "a clen that the coffset cancels": dict(clen="clen = 0.12", coffset="coffset = -0.12"),
    "a clen that the coffset of one panel cancels": dict(clen="clen = 0.12", p1="p1/coffset = -0.12"),
}


def make_cxi(d):
    cxi = os.path.join(d, "run.cxi")
    with h5py.File(cxi, "w") as f:
        f["/entry_1/data_1/data"] = RNG.poisson(5.0, (2, N, N)).astype(np.float32)
        f["/LCLS/enc_mm"] = np.array([120.0, 120.0]); f["/LCLS/enc_m"] = np.array([0.12, 0.12])
        f["/LCLS/enc_nan"] = np.array([np.nan, np.nan]); f["/LCLS/enc_other"] = np.full((2, 3), 120.0)
        f["/LCLS/enc_zero"] = np.zeros(2)
        f["/LCLS/enc_scan"] = np.array([120.0, 240.0]); f["/LCLS/enc_jitter"] = np.array([120.0, 120.01])
        f["/entry_1/result_1/nPeaks"] = np.array([30, 30])
        f["/entry_1/result_1/peakXPosRaw"] = PK[..., 0]; f["/entry_1/result_1/peakYPosRaw"] = PK[..., 1]
        f["/entry_1/result_1/peakTotalIntensity"] = RNG.uniform(1, 2, (2, 30))
    return cxi


def put(d, **kw):
    path = os.path.join(d, "g.geom")
    with open(path, "w") as f:
        f.write(geom_text(**kw))
    return path


def true_q(i):
    """q straight from the flat-panel formula at 0.12 m, so no GLINT distance code is in the reference."""
    r = np.c_[(PK[i] - N // 2) / 5000.0, np.full(30, TRUE)]
    return (r / np.linalg.norm(r, axis=1, keepdims=True) - [0, 0, 1]) / WL


def refused(fn):
    try:
        fn()
    except ValueError as e:
        return "clen" in str(e), str(e)
    return False, "no error raised"


def results(cxi):
    return [dict(M=cell_to_Ar(60, 70, 80, 90, 90, 90), image=cxi, event=i, n_peaks=30) for i in range(2)]


def test_readable_distances(d, cxi):
    for name, kw in GOOD.items():
        g = put(d, **kw)
        fr, _ = LB.frames_from_cxi(cxi, g, peakfinder="stored")
        err = max(np.abs(f - true_q(i)).max() for i, f in enumerate(fr)) if len(fr) == 2 else np.inf
        check(f"--images q: {name}", err < 1e-9, err)
        res = results(cxi)
        n, tot = integrate_cxi(res, g, dmin=3.0)
        check(f"--images --integrate: {name}", n == 2 and tot > 0 and all(abs(r["clen_m"] - TRUE) < 1e-12 for r in res),
              (n, tot, [r.get("clen_m") for r in res]))


def test_unreadable_distances_stop(d, cxi):
    for name, kw in BAD.items():
        g = put(d, **kw)
        for route, fn in (("peaks", lambda: LB.frames_from_cxi(cxi, g, peakfinder="stored")),
                          ("ring focus", lambda: LB.frames_from_cxi(cxi, g, ring_focus=((60, 70, 80, 90, 90, 90), 0.0))),
                          ("--integrate", lambda: integrate_cxi(results(cxi), g, dmin=3.0))):
            check(f"refused, {route}: {name}", *refused(fn))


def test_unit_and_explicit_scale(d, cxi):
    check("a stated unit is taken as written", LB.literal_clen_m("12 m") == 12.0 and LB.literal_clen_m("8 mm") == 0.008,
          (LB.literal_clen_m("12 m"), LB.literal_clen_m("8 mm")))
    fr, _ = LB.frames_from_cxi(cxi, put(d, clen="clen = 1200"), peakfinder="stored", clen_scale=1e-4)
    check("clen_scale= is applied as given", np.abs(fr[0] - true_q(0)).max() < 1e-9)


def test_unreadable_distance_with_few_peaks(d, cxi):
    few = os.path.join(d, "few.cxi")
    with h5py.File(cxi, "r") as a, h5py.File(few, "w") as b:
        for k in ("entry_1", "LCLS"):
            a.copy(k, b)
        b["/entry_1/result_1/nPeaks"][...] = 3
        b["/entry_1/data_1/data"][...] = 0
    for name, kw in BAD.items():
        g = put(d, **kw)
        for pf in ("stored", "v4"):
            check(f"refused with too few peaks in every frame, {pf}: {name}",
                  *refused(lambda: LB.frames_from_cxi(few, g, peakfinder=pf)))
    fr, _ = LB.frames_from_cxi(few, put(d, clen="clen = 0.12"), peakfinder="stored")
    check("a readable distance: frames with too few peaks still come back empty", [len(q) for q in fr] == [0, 0], fr)


def test_bad_reading_on_one_frame(d, cxi):
    """A frame with no readable distance is harmless when it is blank, and an error when it has peaks to index."""
    nan, g = np.nan, put(d, clen="clen = /enc mm")

    def make(name, n_peaks, enc):
        path = os.path.join(d, name)
        with h5py.File(cxi, "r") as a, h5py.File(path, "w") as b:
            a.copy("entry_1", b)
            b["/entry_1/result_1/nPeaks"][...] = n_peaks
            b["/enc"] = np.array(enc)
        return path

    def read(path, **k):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            fr, im = LB.frames_from_cxi(path, g, **{"peakfinder": "stored", **k})
        return [len(q) for q in fr], [i.get("clen_m") for i in im], err.getvalue()
    bad_blank = make("a.cxi", [30, 0], [120.0, nan])
    size, clen, err = read(bad_blank)
    check("NaN on a blank frame: the run goes on and says so",
          size == [30, 0] and clen == [0.12, None] and "1 event(s)" in err and "clen" in err, (size, clen, err))
    size, clen, _ = read(bad_blank, min_peaks=0)
    check("the same with min_peaks=0", size == [30, 0] and clen == [0.12, None], (size, clen))
    n_open = []

    def count(*a, real=LB.parse_geom):                                            # files open as each one is started
        n_open.append(sum(1 for o in gc.get_objects() if isinstance(o, h5py.File) and o))
        return real(*a)
    many = os.path.join(d, "many.lst")
    with open(many, "w") as f:
        f.write("\n".join(make(f"m{i}.cxi", [30, 0], [120.0, nan]) for i in range(4)) + "\n")
    gc.collect()
    with mock.patch.object(LB, "parse_geom", count):
        read(many)
    check("a .lst does not keep the files with a bad reading open", len(n_open) == 4 and len(set(n_open)) == 1, n_open)
    check("NaN on a frame with peaks: refused", *refused(lambda: read(make("b.cxi", [30, 30], [120.0, nan]))))
    good, blank = make("good.cxi", [30, 30], [120.0, 120.0]), make("blank.cxi", [0, 0], [nan, nan])
    for name, files, stops in (("a good file and a blank one", (good, blank), False), ("only blank ones", (blank, blank), True)):
        lst = os.path.join(d, "f.lst")
        with open(lst, "w") as f:
            f.write("\n".join(files) + "\n")
        stopped, why = refused(lambda: read(lst))
        check(f"a .lst of {name}, no readable distance in the blank: {'refused' if stops else 'runs'}", stopped == stops, why)
    for rf in (None, ((60, 70, 80, 90, 90, 90), 0.15)):                           # the finder route: peaks on event 0 only
        calls = []

        def finder(img, mask=None, **k):
            calls.append(mask)
            m = 30 if len(calls) == 1 else 0
            return dict(x=PK[0][:m, 0], y=PK[0][:m, 1])
        with mock.patch.object(LB, "_get_finder", lambda n: finder):
            size, clen, err = read(bad_blank, peakfinder="v4", ring_focus=rf)
        check(f"the same with the peak finder{', --ring-focus' if rf else ''}", size == [30, 0] and clen == [0.12, None], (size, clen))
    calls = []

    def found(img, mask=None, **k):                                               # two hits; a mask hides what is under it
        calls.append(mask)
        x, y = PK[0][:, 0], PK[0][:, 1]
        ok = np.ones(30, bool) if mask is None or len(calls) == 1 else mask[y.astype(int), x.astype(int)]
        return dict(x=x[ok], y=y[ok])
    with mock.patch.object(LB, "_get_finder", lambda n: found):
        check("--ring-focus: NaN on a hit off the last distance's rings is refused, not taken for a blank",
              *refused(lambda: read(bad_blank, peakfinder="v4", ring_focus=rf)))


def test_explicit_scale_compares_panels(d, cxi):
    two = dict(p0="p0/clen = 0.12 m", p1="p1/clen = 120 mm")                     # one distance, two under a scale
    for name, fn in (("peaks", lambda g, s: LB.frames_from_cxi(cxi, g, peakfinder="stored", clen_scale=s)),
                     ("--integrate", lambda g, s: integrate_cxi(results(cxi), g, dmin=3.0, clen_scale=s))):
        check(f"{name}: clen_scale= makes 0.12 m and 120 mm two distances, refused", *refused(lambda: fn(put(d, **two), 1e-3)))
        check(f"{name}: without it they are one", not refused(lambda: fn(put(d, **two), None))[0])
        same = dict(p0="p0/clen = 120 m", p1="p1/clen = 120 mm")                 # and the reverse
        check(f"{name}: clen_scale= makes 120 m and 120 mm one distance", not refused(lambda: fn(put(d, **same), 1e-3))[0])
        path = dict(p0="p0/clen = /LCLS/enc_mm mm", p1="p1/clen = /LCLS/enc_mm")  # one dataset, read two ways
        check(f"{name}: clen_scale= replaces the unit after an HDF5 path", not refused(lambda: fn(put(d, **path), 1e-3))[0])
        check(f"{name}: without it, a bare HDF5 path is mm too, so `/x mm` and `/x` are one",
              not refused(lambda: fn(put(d, **path), None))[0])
        path_m = dict(p0="p0/clen = /LCLS/enc_mm m", p1="p1/clen = /LCLS/enc_mm")  # m against the mm default
        check(f"{name}: `/x m` and `/x` are two readings, refused", *refused(lambda: fn(put(d, **path_m), None)))


def test_ring_focus_follows_the_distance(d, cxi):
    cell, real = (60, 70, 80, 90, 90, 90), RM.ring_qmask
    for name, key, want in (("a distance that moves", "/LCLS/enc_scan", [0.12, 0.24]),
                            ("encoder noise of 10 um", "/LCLS/enc_jitter", [0.12]),
                            ("a constant distance", "/LCLS/enc_mm", [0.12])):
        built, used = [], []

        def build(pans, clen, *a, **k):
            built.append((clen, real(pans, clen, *a, **k)))
            return built[-1][1]

        def finder(img, mask=None, **k):
            used.append(mask)
            return dict(x=np.zeros(0), y=np.zeros(0))
        with mock.patch.object(RM, "ring_qmask", build), mock.patch.object(LB, "_get_finder", lambda n: finder):
            LB.frames_from_cxi(cxi, put(d, clen=f"clen = {key} mm"), ring_focus=(cell, 0.15))
        check(f"ring masks built, {name}", np.allclose([c for c, _ in built], want, atol=1e-12) and len(built) == len(want),
              [c for c, _ in built])
        check(f"each event is searched on its own distance's mask, {name}",
              len(used) == 2 and np.array_equal(used[0], built[0][1]) and np.array_equal(used[1], built[-1][1]))
        if len(want) == len(built) == 2:
            check("the two masks differ", not np.array_equal(built[0][1], built[1][1]))


def test_ring_mask_tolerance_uses_the_panel_z(d, cxi):
    """The mask is rebuilt by the change of clen + coffset, and of the nearest panel, with clen and coffset of either sign."""
    for name, steps, kw, n in (("1% of z", [120.0, 121.2], {}, 2),
                               ("0.12% of z with a coffset of opposite sign", [-450.0, -449.85], dict(coffset="coffset = 0.57"), 2),
                               ("0.04% of one panel's z, 0.5% of the near one's", [120.0, 120.05],
                                dict(p1="p1/coffset = -0.11"), 2),
                               ("0.02% of z", [120.0, 120.024], {}, 1)):
        with h5py.File(cxi, "a") as f:
            f.pop("/LCLS/step", None); f["/LCLS/step"] = np.array(steps)
        built = []
        with mock.patch.object(RM, "ring_qmask", lambda pans, clen, *a, **k: (built.append(clen), np.ones((N, N), bool))[1]), \
                mock.patch.object(LB, "_get_finder", lambda n: lambda img, **k: dict(x=np.zeros(0), y=np.zeros(0))):
            LB.frames_from_cxi(cxi, put(d, clen="clen = /LCLS/step mm", **kw), ring_focus=((60, 70, 80, 90, 90, 90), 0.15))
        check(f"a step of {name}: {n} mask(s)", len(built) == n, built)


def test_ring_focus_on_a_panel_stack(d, cxi):
    """(event, slab, ss, fs) data with a bad-pixel mask: each slab of each event gets its own rings, bad pixels out."""
    cell, S, path = (60, 70, 80, 90, 90, 90), N // 2, os.path.join(d, "stack.cxi")
    scan, good = [0.12, 0.16, 0.20], RNG.random((2, N, S)) > 0.1
    with h5py.File(path, "w") as f:
        f["/entry_1/data_1/data"] = np.zeros((3, 2, N, S), np.float32)
        f["/mask"] = (~good).astype(np.int32); f["/enc"] = np.array(scan)
    g = os.path.join(d, "stack.geom")
    with open(g, "w") as f:
        f.write(f"photon_energy = {EV}\nres = 5000\ncoffset = 0.0\nclen = /enc m\ndata = /entry_1/data_1/data\nmask = /mask\n"
                "mask_good = 0\ndim0 = %\n" + "".join(
                    f"p{k}/dim1 = {k}\np{k}/min_fs = 0\np{k}/max_fs = {S - 1}\np{k}/min_ss = 0\np{k}/max_ss = {N - 1}\n"
                    f"p{k}/corner_x = {k * S - S}\np{k}/corner_y = {-S}\np{k}/fs = +1.0x +0.0y\np{k}/ss = +0.0x +1.0y\n"
                    for k in (0, 1)))
    used, pans = [], LB.parse_geom(g)[0]
    with mock.patch.object(LB, "_get_finder", lambda n: lambda img, mask=None, **k: (used.append(mask), dict(x=np.zeros(0), y=np.zeros(0)))[1]):
        LB.frames_from_cxi(path, g, ring_focus=(cell, 0.15))
    want = [RM.ring_qmask([pans[k]], z, WL, cell, (N, S), qlow=0.15) & good[k] for z in scan for k in (0, 1)]
    check("(precondition) the masks differ between slabs and between distances",
          not np.array_equal(want[0], want[1]) and not np.array_equal(want[0], want[2]))
    check("ring masks on a panel stack: every event and slab", len(used) == 6 and all(map(np.array_equal, used, want)), len(used))


def headers(d, args, mode="sparse"):
    """Run the CLI with the search stubbed (event 0 gets a crystal, event 1 none) -> camera lengths in the stream."""
    try:
        import torch                                                              # noqa: F401
    except ImportError:
        sys.modules["torch"] = mock.MagicMock()                                   # the search is stubbed below
    from glint import glint_cli, hybrid_stream as H
    M, first = cell_to_Ar(60, 70, 80, 90, 90, 90), true_q(0)[0]

    def nbest(q, k):                                                              # event 0 by its first peak's azimuth
        return [(M, 30.0)] if len(q) and abs(q[0, 0] * first[1] - q[0, 1] * first[0]) < 1e-6 else []
    out = os.path.join(d, "o.stream")
    argv = ["glint", *args, "-o", out, "--mode", mode, *(["--cell", "60 70 80 90 90 90"] if mode == "sparse" else [])]
    with mock.patch.object(H, "index_blind_nbest", nbest), mock.patch.object(H, "index_known_gpu_cell", lambda *a, **k: None), \
            mock.patch("glint.glint_fast.index_blind_cluster_seeded", lambda q, *a, **k: (nbest(q, 1) or [(None, 0)])[0][0]), \
            mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
        glint_cli.main()
    with open(out) as f:
        text = f.read()
    return ([float(v) for v in re.findall(r"average_camera_length = (\S+) m", text)],
            re.findall(r"indexed_by = (\S+)", text))


def test_stream_states_the_distance(d, cxi):
    peaks = os.path.join(d, "peaks.stream")
    img = [os.path.join(d, f"e{i}.h5") for i in range(2)]
    with open(peaks, "w") as f:
        for i in range(2):
            with h5py.File(img[i], "w") as h:
                h["/entry_1/data_1/data"] = np.full((N, N), 5.0, np.float32)
            f.write(f"----- Begin chunk -----\nImage filename: {img[i]}\nEvent: //0\nPeaks from peak search\n"
                    "  fs/px   ss/px (1/d)/nm^-1   Intensity  Panel\n"
                    + "".join(f"{a:.8f} {b:.8f} 1.0 100.0 p0\n" for a, b in PK[i])
                    + "End of peak list\n----- End chunk -----\n")
    for name, kw, want in (("120 mm", dict(clen="clen = 120 mm"), [0.12, 0.12]),
                           ("an HDF5 path that moves", dict(clen="clen = /LCLS/enc_scan mm"), [0.12, 0.24]),
                           ("per panel", GOOD["the same clen on every panel"], [0.12, 0.12])):
        for extra in ([], ["--integrate", "--int-dmin", "3"]):
            got = headers(d, ["--images", cxi, "--geom", put(d, **kw), "--peakfinder", "stored", *extra])
            check(f"--images {' '.join(extra[:1])} header, crystal and no crystal: {name}", got == (want, ["file", "none"]), got)
    got = headers(d, ["--images", cxi, "--geom", put(d, clen="clen = /LCLS/enc_scan mm"), "--peakfinder", "stored"], mode="dense")
    check("--images --mode dense header, crystal and no crystal", got == ([0.12, 0.24], ["file", "none"]), got)
    for name, kw in (("first panel with no clen, distance in coffset", dict(p0="p0/coffset = 0.12", p1="p1/clen = 0.12")),
                     ("global", dict(clen="clen = 0.12")), ("per panel", GOOD["the same clen on every panel"]),
                     ("panels that override a global clen", GOOD["panels that override a global clen"])):
        for extra in ([], ["--integrate", "--int-dmin", "3", "--image-dir", d]):
            got = headers(d, ["--peaks", peaks, "--geom", put(d, **kw), *extra])
            check(f"--peaks {' '.join(extra[:1])} header, crystal and no crystal: {name}", got == ([0.12, 0.12], ["file", "none"]), got)


def test_peaks_route_predicts_where_it_indexed(d, cxi):
    for name, kw in {"global clen": dict(clen="clen = 0.12"), "clen on every panel": GOOD["the same clen on every panel"],
                     "panels at different clen": BAD["panels at different clen"],
                     "panels that override a global HDF5 path": dict(clen="clen = /LCLS/enc_m", p0="p0/clen = 0.12",
                                                                     p1="p1/clen = 0.12"),
                     "one panel with no clen, its distance in coffset": dict(p0="p0/clen = 0.12", p1="p1/coffset = 0.12"),
                     "the same, first panel": dict(p0="p0/coffset = 0.12", p1="p1/clen = 0.12"),
                     "no clen, distance in coffset": dict(coffset="coffset = 0.12")}.items():
        g = G.parse_geom(put(d, **kw))
        try:
            pans, clen = panels_from_geom(g)
        except ValueError as e:
            check(f"--peaks prediction z = indexing z: {name}", False, e)
            continue
        z = {p["name"]: clen + p["coffset"] for p in pans}
        want = {nm: G._panel_z(nm, p) for nm, p in g["panels"].items()}
        check(f"--peaks prediction z = indexing z: {name}", all(abs(z[k] - want[k]) < 1e-12 for k in want), (z, want))


def test_a_panel_at_no_distance_is_refused(d, cxi):
    """--peaks: at clen + coffset = 0 every predicted spot falls on the beam centre, so one pixel was integrated for all."""
    M, peaks = cell_to_Ar(60, 70, 80, 90, 90, 90), PK[0]
    h5 = os.path.join(d, "frame.h5")
    with h5py.File(h5, "w") as f:
        f["/entry_1/data_1/data"] = np.full((N, N), 5.0, np.float32)
    for name, kw in (("no clen, no coffset", {}), ("clen = 0", dict(clen="clen = 0")), ("clen = nan", dict(clen="clen = nan")),
                     ("clen = inf", dict(clen="clen = inf")),
                     ("one panel with neither", dict(p0="p0/clen = 0.12")),
                     ("a coffset that cancels clen", dict(clen="clen = 0.12", coffset="coffset = -0.12"))):
        g = G.parse_geom(put(d, **kw))
        check(f"--peaks prediction, {name}: refused", *refused(lambda: panels_from_geom(g)))
        check(f"--peaks indexing, {name}: refused", *refused(lambda: G.peaks_to_q(peaks, g, WL)))
        check(f"integrate_frames, {name}: refused", *refused(
            lambda: integrate_frames([{"image": h5, "event": 0, "M": M}], g, image_dir=d, data_path="/entry_1/data_1/data")))
    for name, kw in (("coffset only", dict(coffset="coffset = 0.12")), ("clen only", dict(clen="clen = 0.12"))):
        g = G.parse_geom(put(d, **kw)); r = [{"image": h5, "event": 0, "M": M}]
        n, tot = integrate_frames(r, g, image_dir=d, data_path="/entry_1/data_1/data", dmin=3.0)
        spots = len({(round(float(a), 1), round(float(b), 1)) for a, b in zip(r[0]["pred"]["fs"], r[0]["pred"]["ss"])})
        check(f"integrate_frames, {name}: runs, spots spread over the detector", n == 1 and tot > 20 and spots > 20, (n, tot, spots))


    g = G.parse_geom(put(d, clen="clen = -0.12"))
    stopped, why = refused(lambda: (panels_from_geom(g), G.peaks_to_q(peaks, g, WL)))
    # #291 pinned this as accepted; #305 refuses it: a .geom puts the detector at +z, and an LCLS encoder of -1
    # (PV not recorded) gives z < 0 that indexed without a message (geom.check_panel_z)
    check("a negative distance is refused", stopped and "behind the sample" in why, why)
    blank = os.path.join(d, "blank.stream")                                       # no peaks, so peaks_to_q checks nothing
    with open(blank, "w") as f:
        f.write(f"----- Begin chunk -----\nImage filename: {h5}\nEvent: //0\nPeaks from peak search\n"
                "  fs/px   ss/px (1/d)/nm^-1   Intensity  Panel\nEnd of peak list\n----- End chunk -----\n")
    for kw, stops in ((dict(clen="clen = 0"), True), (dict(clen="clen = 0.12"), False)):
        stopped, why = refused(lambda: headers(d, ["--peaks", blank, "--geom", put(d, **kw), "--min-peaks", "0"]))
        check(f"--peaks --min-peaks 0, blank frames only, {kw['clen']}: {'refused' if stops else 'runs'}", stopped == stops, why)


def test_peaks_route_needs_no_pixel_bounds(d, cxi):
    """A single-panel .geom may leave out min_fs etc. Indexing never needed them, so reading its distance may not either."""
    peaks, geom = os.path.join(d, "nb.stream"), os.path.join(d, "nb.geom")
    with open(peaks, "w") as f:
        for pk in (PK[0], PK[1][:0]):                                             # one frame with peaks, one blank
            f.write("----- Begin chunk -----\nImage filename: x.h5\nEvent: //0\nPeaks from peak search\n"
                    "  fs/px   ss/px (1/d)/nm^-1   Intensity  Panel\n"
                    + "".join(f"{a:.8f} {b:.8f} 1.0 100.0 p0\n" for a, b in pk) + "End of peak list\n----- End chunk -----\n")
    for lines, want in (("clen = 0.12", [0.12, 0.12]), ("p0/clen = 0.12", [0.12, 0.12]), ("coffset = 0.12", [0.0, 0.0]),
                        ("clen = 0", None), ("", None), ("clen = 0.12\ncoffset = -0.12", None), ("clen = /LCLS/enc_mm", None)):
        with open(geom, "w") as f:
            f.write(f"photon_energy = {EV}\nres = 5000\n{lines}\np0/corner_x = {-N // 2}\np0/corner_y = {-N // 2}\n"
                    "p0/fs = +1.0x +0.0y\np0/ss = +0.0x +1.0y\n")
        got = []
        stopped, why = refused(lambda: got.append(headers(d, ["--peaks", peaks, "--geom", geom, "--min-peaks", "0"])))
        check(f"--peaks, no pixel bounds, {lines.splitlines() or 'no clen'}: {'refused' if want is None else 'runs'}",
              stopped if want is None else got == [(want, ["file", "none"])], (got, why))


def test_one_value_in_any_shape(d, cxi):
    """One value serves every event, and a column gives one per event. NumPy 1.25 warns on float(array of one element)
    and 2.5 refuses it, so the warning counts as a failure here."""
    path = os.path.join(d, "shapes.cxi")
    with h5py.File(cxi) as src, h5py.File(path, "w") as f:
        src.copy("entry_1", f)
        for nm, shape in (("scalar", ()), ("one", (1,)), ("one_one", (1, 1))):
            f[f"/mm/{nm}"] = np.full(shape, 120.0); f[f"/ev/{nm}"] = np.full(shape, EV)
        f["/mm/column"] = np.array([[120.0], [240.0]]); f["/ev/column"] = np.array([[EV], [EV]])
        f["/mm/short"] = np.array([120.0, 120.0])[:, None].repeat(2, 1)           # two values per event
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*(ndim > 0|0-dimensional).*")
        for nm, want in (("scalar", [0.12, 0.12]), ("one", [0.12, 0.12]), ("one_one", [0.12, 0.12]), ("column", [0.12, 0.24])):
            try:
                got = [m["clen_m"] for m in LB.frames_from_cxi(path, put(d, clen=f"clen = /mm/{nm} mm"), peakfinder="stored")[1]]
            except Exception as e:
                got = repr(e)
            check(f"--images, encoder stored as {nm}", got == want, got)
            geom = put(d, clen="clen = 0.12")
            with open(geom) as f:
                text = f.read().replace(f"photon_energy = {EV}", f"photon_energy = /ev/{nm}")
            with open(geom, "w") as f:
                f.write(text)
            try:
                q = LB.frames_from_cxi(path, geom, peakfinder="stored")[0]
                ok, why = len(q) == 2 and all(np.allclose(q[i], true_q(i), atol=1e-6) for i in range(2)), len(q)
            except Exception as e:
                ok, why = False, repr(e)
            check(f"--images, photon energy stored as {nm}", ok, why)
        check("--images, two encoder values per event: refused", *refused(
            lambda: LB.frames_from_cxi(path, put(d, clen="clen = /mm/short mm"), peakfinder="stored")))


def test_unknown_distance_is_not_stated(d, cxi):
    """--min-peaks 0 keeps a blank frame whose encoder cannot be read; its chunk said 0.15 m."""
    path = os.path.join(d, "unknown.cxi")
    with h5py.File(cxi) as src, h5py.File(path, "w") as f:
        src.copy("entry_1", f)
        f["/entry_1/result_1/nPeaks"][...] = [30, 0]
        f["/enc"] = np.array([120.0, np.nan])
    g = put(d, clen="clen = /enc mm")
    for extra in ([], ["--integrate", "--int-dmin", "3"]):
        with contextlib.redirect_stderr(io.StringIO()):
            got = headers(d, ["--images", path, "--geom", g, "--peakfinder", "stored", "--min-peaks", "0", *extra])
        check(f"--images --min-peaks 0 {' '.join(extra[:1])}: two chunks, one distance, the one that was read",
              got == ([0.12], ["file", "none"]), got)
    from glint.predict import StreamWriter, write_stream_integrated
    from glint.stream import write_stream
    out = os.path.join(d, "w.stream")

    def one_by_one(rs, p, **k):
        with StreamWriter(p, **k) as w:
            for r in rs:
                w.write(r)
    for fn in (write_stream, write_stream_integrated, one_by_one):
        fn([{"event": 0, "clen_m": None}, {"event": 1}, {"event": 2, "clen_m": 0.2}], out, clen_m=0.3)
        with open(out) as f:
            got = re.findall(r"average_camera_length = (\S+) m|End chunk", f.read())
        check(f"{fn.__name__}: None = no line, absent = the run's, a number = the frame's",
              got == ["", "0.300000", "", "0.200000", ""], got)


def test_parse_geom_needs_no_clen(d, cxi):
    pans, glob = LB.parse_geom(put(d))
    check("parse_geom reads a .geom without clen", len(pans) == 2 and "clen" not in glob)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        path = make_cxi(tmp)
        for fname, test in sorted((k, v) for k, v in globals().items() if k.startswith("test_")):
            print(fname)
            test(tmp, path)
    print(f"\n{'ALL PASS' if not FAILS else 'FAILURES: ' + str(len(FAILS))}")
    sys.exit(1 if FAILS else 0)
