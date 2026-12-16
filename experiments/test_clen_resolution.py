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
  * parse_geom alone still accepts a .geom without clen (the xtc route supplies the distance itself).

NumPy + h5py, no torch. Run: PYTHONPATH=. python experiments/test_clen_resolution.py
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py                                                                       # noqa: E402

from glint import geom as G                                                       # noqa: E402
from glint import lute_bridge as LB                                               # noqa: E402
from glint.lattice import cell_to_Ar                                              # noqa: E402
from glint.predict import integrate_cxi, panels_from_geom                         # noqa: E402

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
    "a plain number above 10, read as mm as before": dict(clen="clen = 120"),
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
    "panels at different clen": dict(p0="p0/clen = 0.12", p1="p1/clen = 0.13"),
}


def make_cxi(d):
    cxi = os.path.join(d, "run.cxi")
    with h5py.File(cxi, "w") as f:
        f["/entry_1/data_1/data"] = RNG.poisson(5.0, (2, N, N)).astype(np.float32)
        f["/LCLS/enc_mm"] = np.array([120.0, 120.0]); f["/LCLS/enc_m"] = np.array([0.12, 0.12])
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
    check("a stated unit wins over the above-10 rule", LB.literal_clen_m("12 m") == 12.0 and LB.literal_clen_m("8 mm") == 0.008,
          (LB.literal_clen_m("12 m"), LB.literal_clen_m("8 mm")))
    fr, _ = LB.frames_from_cxi(cxi, put(d, clen="clen = 1200"), peakfinder="stored", clen_scale=1e-4)
    check("clen_scale= is applied as given", np.abs(fr[0] - true_q(0)).max() < 1e-9)


def test_peaks_route_predicts_where_it_indexed(d, cxi):
    for name, kw in {"global clen": dict(clen="clen = 0.12"), "clen on every panel": GOOD["the same clen on every panel"],
                     "panels at different clen": BAD["panels at different clen"],
                     "panels that override a global HDF5 path": dict(clen="clen = /LCLS/enc_m", p0="p0/clen = 0.12",
                                                                     p1="p1/clen = 0.12"),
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
