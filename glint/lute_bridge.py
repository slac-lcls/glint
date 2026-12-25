"""Bridge from CrystFEL geometry + Cheetah/CXI peak lists to reciprocal q-vectors,
so fftindex can be benchmarked on the SAME real LCLS peaks an indexer (xgandalf) sees.

CrystFEL .geom defines, per panel: fs/ss basis vectors (lab frame), res (px/m),
corner_(x,y) in px, coffset (m), and the panel's [min/max fs,ss] slab in the data
array. A peak at data-array (fs,ss) -> find its panel -> lab position
    r = (corner + (fs-min_fs)*fs_vec + (ss-min_ss)*ss_vec)/res   (x,y in m)
    z = clen + coffset                                            (m)
-> scattered unit vector s_hat = r/|r|, q = (1/lambda)(s_hat - z_hat).

lambda from photon_energy (eV); clen and photon_energy are usually h5 paths in the
geom (read per-event from the CXI). NOTE: the peak (fs,ss) -> panel mapping for a
panel-stacked (dim0='%') detector needs confirming against a real CXI -- see
experiments/bench_lute.py `inspect`.
"""

from __future__ import annotations

import sys

import numpy as np

from glint.geom import Q_FLOOR, _q_from_panels, clean_q   # one geometry core, two panel schemas -- see geom.py
from glint.geom import _vec             # ...and one fs/ss direction parser, so the routes agree
from glint.geom import (CLEN_UNIT_M, PATH_CLEN_MIN_Z_M, _check_basis, check_panel_z, clen_literal_m, clen_path_scale, is_bad_region,
                        split_clen, warn_bad_regions)

HC_EV_A = 12398.419843320026     # h*c in eV*Angstrom -> lambda[A] = HC/E[eV]


def parse_geom(path):
    """Return (panels, globals). panels: list of dicts; globals: raw key->value.

    Each panel's ``coffset`` is its own, or the global ``coffset`` when it has none (CrystFEL: a
    top-level value is the default for the panels), so a panel's z is clen + p["coffset"]. Callers
    pass the bare clen as ``clen_m``; adding the global coffset to it as well counts it twice."""
    panels, glob = {}, {}
    with open(path) as f:
        for line in f:
            line = line.split(";")[0].strip()
            if not line or "=" not in line:
                continue
            key, val = (x.strip() for x in line.split("=", 1))
            if "/" in key and not key.startswith("/"):
                pn, prop = key.split("/", 1)
                panels.setdefault(pn, {})[prop] = val
            else:
                glob[key] = val
    out = []
    gres = glob.get("res")                                  # res may be global or per-panel
    # CrystFEL bad regions are not panels -- the same rule glint.geom.parse_geom applies, so the two
    # parsers agree on what a panel is (the corner_x test below also skipped them, but by accident).
    warn_bad_regions(path, [n for n in panels if is_bad_region(n)])
    for name, d in panels.items():
        if is_bad_region(name) or "fs" not in d or "corner_x" not in d:
            continue
        p = dict(
            name=name, fs=_vec(d["fs"]), ss=_vec(d["ss"]), res=float(d.get("res", gres)),
            cx=float(d["corner_x"]), cy=float(d["corner_y"]),
            coffset=float(d.get("coffset", glob.get("coffset", 0.0))),
            min_fs=int(d["min_fs"]), max_fs=int(d["max_fs"]),
            min_ss=int(d["min_ss"]), max_ss=int(d["max_ss"]))
        _check_basis(name, p["fs"][0], p["fs"][1], p["ss"][0], p["ss"][1])
        if d.get("clen", glob.get("clen")) is not None:
            p["clen"] = d.get("clen", glob.get("clen"))     # raw text, for clen_spec_of; no z is taken from it here
        # Carry the dimN keys through in geom.parse_geom's convention -- integers as floats, axis
        # names ('%', 'ss', 'fs') as strings -- so predict._panel_slab reads the slab mapping off
        # THESE panels too. This schema dropped them, which left integrate_cxi's layout decision
        # blind to a slab-mapped geometry: a 2-slab/4-panel stack then fell through the
        # "leading axis != n_panels -> events" rule and data[ev] integrated slab ev as an
        # assembled frame, which is glint#148 on the --images route (Copilot review of #183).
        for k in ("dim0", "dim1", "dim2", "dim3"):
            if k in d:
                try:
                    p[k] = float(d[k])
                except ValueError:
                    p[k] = d[k]
        out.append(p)
    return out, glob


def slab_rects(panels, shape):
    """Each panel's rectangle in a 2-D data array, as half-open (ss0, ss1, fs0, fs1), when the geometry
    tiles that array with MORE than one panel -- the case where a local peak finder (v4/pf9) has to run
    per panel, or its ring, local-max window and labelling reach across a panel seam into rows that
    are somewhere else in the lab. See peakfinder_v4.PerPanelFinder.

    None means "one finder over the whole array", exactly as before, for:
      * one panel, or panels that all share one rectangle;
      * a 3-D/4-D layout, i.e. a panel with an integer dimN key (its slab is on a leading axis, which
        a 2-D frame does not have);
      * a rectangle that does not fit inside `shape`, rectangles that overlap, or panels without the
        min/max_fs/ss keys -- geometries this cannot split honestly, so they are left alone."""
    H, W = int(shape[0]), int(shape[1])
    rects = []
    try:
        for p in panels:
            for k in ("dim0", "dim1", "dim2", "dim3"):
                v = p.get(k)
                if v is not None and not isinstance(v, str) and float(v).is_integer():
                    return None
            rc = (int(p["min_ss"]), int(p["max_ss"]) + 1, int(p["min_fs"]), int(p["max_fs"]) + 1)
            if not (0 <= rc[0] < rc[1] <= H and 0 <= rc[2] < rc[3] <= W):
                return None
            if rc not in rects:
                rects.append(rc)
    except (KeyError, TypeError, ValueError):
        return None
    if len(rects) < 2:
        return None
    for i, a in enumerate(rects):
        for b in rects[i + 1:]:
            if a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]:
                return None
    return rects


def panel_of(fs, ss, panels):
    fi, si = int(np.floor(fs)), int(np.floor(ss))   # fractional peak -> the pixel it lands in
    for i, p in enumerate(panels):
        if p["min_fs"] <= fi <= p["max_fs"] and p["min_ss"] <= si <= p["max_ss"]:
            return i
    return -1


def peaks_to_q(fs_arr, ss_arr, panels, clen_m, wavelength_A):
    """Detector peak (fs,ss) arrays -> (n,3) reciprocal vectors q [1/A].

    clen_m: the .geom clen [m] (per event), WITHOUT coffset: each panel adds its own (parse_geom).
    wavelength_A: [A].

    Peaks that land on no panel come back as NaN rows, and so do NON-FINITE inputs (NaN/inf
    fs or ss) -- they match no panel rather than raising, which the per-peak predecessor did
    via int(np.floor(x)). Callers are expected to filter, as stream_driver and frames_from_cxi do
    with glint.geom.q_rows_ok (which also drops a beam-centre row, |q| ~ 0); a bad coordinate is
    dropped exactly like an off-panel peak.
    """
    # Geometry lives in glint.geom._q_from_panels, shared with geom.peaks_to_q -- the two used to
    # carry independent copies and drifted (see that function). This wrapper only adapts the schema:
    # panels are a LIST here (first match wins, as panel_of did), the basis vectors are 3-vectors,
    # and z comes from the per-event clen rather than the .geom.
    specs = [dict(lo_fs=p["min_fs"], hi_fs=p["max_fs"], lo_ss=p["min_ss"], hi_ss=p["max_ss"],
                  off_fs=p["min_fs"], off_ss=p["min_ss"],
                  fsx=p["fs"][0], fsy=p["fs"][1], ssx=p["ss"][0], ssy=p["ss"][1],
                  cx=p["cx"], cy=p["cy"], res=p["res"], z=clen_m + p["coffset"])
             for p in panels]
    return _q_from_panels(fs_arr, ss_arr, specs, wavelength_A)


def lambda_from_eV(eV):
    return HC_EV_A / float(eV)


def _meta(spec, h5, i, default):
    """A .geom global value: a plain float, or an h5 path ('/...') read per event from the CXI.

    A dataset that holds one value, in any shape, gives that value for every event."""
    if spec is None:
        return default
    try:
        return float(spec)
    except (TypeError, ValueError):
        pass
    if isinstance(spec, str) and spec.startswith("/") and h5 is not None and spec in h5:
        v = h5[spec]
        x = np.asarray(v[i] if getattr(v, "ndim", 0) >= 1 and v.shape[0] > i else v[()])
        return float(x.item())                           # not float(x): NumPy 2.5 refuses an array of one element
    return default


_CLEN_UNIT_M = CLEN_UNIT_M
# Relative change of the panel distance before --ring-focus builds a new mask. |q| moves by at most this
# fraction, so by 3e-4 1/A at ring_qmask's qmax = 0.6: a tenth of its annulus half-width.
RING_CLEN_TOL = 5e-4


def _split_clen(spec):
    """A .geom clen -> (number or HDF5 path as text, metres per unit or None). See glint.geom.split_clen."""
    return split_clen(spec)


def literal_clen_m(spec, clen_scale=None):
    """The distance [m] a .geom clen states as a number, or None for an HDF5 path or no clen.

    CrystFEL's reading (glint.geom.clen_literal_m): a bare number is metres, a unit is honoured, and a bare
    number above 10 is refused. It used to be read as mm here and as metres on --peaks."""
    return clen_literal_m(spec, clen_scale)


def clen_spec_of(panels, glob, geom_path="", clen_scale=None):
    """The one clen of a parsed .geom (parse_geom): the global key, or the panels' own when they all agree.

    A panel's own value wins over the global one, as for every other CrystFEL panel default. The --images
    route carries a single distance per event, so panels at different clen are refused here and not read
    at one of the values. The values are compared under the caller's clen_scale, which overrides their units:
    0.12 m and 120 mm are one distance without it and two with it."""
    specs = {p["clen"] if "clen" in p else glob.get("clen") for p in panels} or {glob.get("clen")}
    try:
        metres = {s: literal_clen_m(s, clen_scale) for s in specs}
    except ValueError as e:
        raise ValueError(f"{geom_path}: {e}") from None

    def key(s):                                                    # 0.12 == 120 mm; a path by its name and unit
        if metres[s] is not None:
            return round(metres[s], 9)
        if s is None:
            return s
        name, unit = _split_clen(s)
        return (name, clen_path_scale(unit, clen_scale))           # `/x` and `/x mm` are one reading (mm)
    distinct = {key(s) for s in specs}
    if len(distinct) > 1:
        raise ValueError(
            f"{geom_path}: the panels give different clen values ({', '.join(sorted(map(str, specs)))}). The "
            f"--images route reads one clen per event: write one global clen and put the differences in "
            f"each panel's coffset.")
    return min(specs, key=str)


def resolve_clen_m(spec, h5, i, clen_scale=None, geom_path="", panels=()):
    """Detector distance [m] of event i, WITHOUT coffset, from a .geom clen (number or HDF5 path, unit optional).

    Raises ValueError when the distance cannot be read. It used to fall back to 0.1 m without a message,
    which scaled every |q| of the run by the wrong distance (glint review r3 F-02). With `panels`, also when one of
    them ends at clen + coffset = 0, e.g. for an encoder that reads 0."""
    clen = _read_clen_m(spec, h5, i, clen_scale, geom_path)
    for p in panels:
        try:
            check_panel_z(p["name"], clen + p["coffset"])
        except ValueError as e:
            raise ValueError(f"{geom_path}: `clen = {spec}`, event {i}: {e}") from None
    if panels and clen_scale is None and literal_clen_m(spec, None) is None:
        text, unit = _split_clen(spec)
        # only panels whose own clen has no unit: `/x` and `/x mm` are one reading, and clen_spec_of may
        # have picked the bare spelling for a panel that wrote `mm`
        bare = [p for p in panels if _split_clen(str(p.get("clen", spec)))[1] is None]
        if unit is None and bare:                                  # the default mm reading of an HDF5 value
            near = min(bare, key=lambda p: abs(clen + p["coffset"]))
            z = clen + near["coffset"]
            if abs(z) < PATH_CLEN_MIN_Z_M:
                raise ValueError(
                    f"{geom_path}: `clen = {spec}`, event {i}: the HDF5 value {clen * 1e3:g} has no unit, so it "
                    f"is read as mm (as CrystFEL reads it), and panel {near['name']} ends at clen + coffset = "
                    f"{z * 1e3:g} mm. No detector is that close. If the dataset holds metres, write "
                    f"`clen = {text} m`; if it really is mm, write `clen = {text} mm`.")
    return clen


def _read_clen_m(spec, h5, i, clen_scale, geom_path):
    """resolve_clen_m without the panels: the number, or a ValueError that says why there is none."""
    fix = "Write the distance in the .geom, e.g. `clen = 0.12` (metres) or `clen = 120 mm`."
    if spec is None:
        raise ValueError(f"{geom_path}: the .geom has no clen, so the detector distance is unknown. {fix}")
    try:
        literal = literal_clen_m(spec, clen_scale)
        text, unit = _split_clen(spec)
    except ValueError as e:                                        # a bare number above 10, a unit CrystFEL lacks
        raise ValueError(f"{geom_path}: {e}") from None
    if literal is not None:
        if not np.isfinite(literal):
            raise ValueError(f"{geom_path}: `clen = {spec}` is not finite. {fix}")
        return literal
    try:
        value = _meta(text, h5, i, None)
    except (TypeError, ValueError) as e:                           # a group, a string, an array with no entry for i
        raise ValueError(f"{geom_path}: `clen = {spec}` cannot be read for event {i} ({e}). {fix}") from e
    if value is None:
        why = (f"is an HDF5 path that is not in {getattr(h5, 'filename', 'the data file')}"
               if text.startswith("/") else "is neither a number, with or without the unit m or mm, nor an HDF5 path")
        raise ValueError(f"{geom_path}: `clen = {spec}` {why}. {fix}")
    resolved = value * clen_path_scale(unit, clen_scale)    # CrystFEL: a bare HDF5 value is mm, every event
    if not np.isfinite(resolved):
        raise ValueError(f"{geom_path}: `clen = {spec}` is not finite for event {i}. {fix}")
    return resolved


def _get_finder(name):
    """Peakfinder dispatch. v4/pf9 self-peak-find the image (portable numpy/cupy DRP finders)."""
    if name == "v4":
        from glint.peakfinder_v4 import peakfinder_v4; return peakfinder_v4
    if name == "pf9":
        from glint.peakfinder9 import peakfinder9; return peakfinder9
    if name == "pf8":
        raise SystemExit("frames_from_cxi: peakfinder='pf8' needs a per-pixel q map + radial.py (not yet "
                         "vendored). Use 'stored' to reuse the .cxi's own peakfinder8 peaks, or 'v4'/'pf9'.")
    raise SystemExit("frames_from_cxi: unknown peakfinder %r (use v4|pf9|pf8|stored)" % name)


def frames_from_cxi(cxi_path, geom_path, wavelength_A=None, n=0, min_peaks=6, data_key=None,
                    clen_scale=None, peakfinder="v4", top_n=0, ring_focus=None, per_panel=False,
                    event_axis=None, _unread=None, **pf_kw):
    """Self-contained GLINT front end: read a .cxi and bridge detector peaks to reciprocal q-vectors -- no
    CrystFEL peak-search stream in between. Returns (frames [(N,3) q in 1/A], images [{image,event,clen_m}]),
    where clen_m is the distance [m] that event was read at, without coffset (None if it could not be read).

    peakfinder: 'v4' (default) / 'pf9' -> self peak-find each image with the vendored DRP finder; 'stored'
    -> REUSE the .cxi's own peakfinder8/Cheetah peaks in /entry_1/result_1 (no redundant peak-find -- the
    efficient path when FindPeaksSFX/Cheetah already stored them); 'pf8' -> not yet vendored (needs a q-map).
    top_n: keep only the N strongest peaks per frame (0 = all; guards a finder that over-finds on background).
    per_panel: on a multi-panel slab, run the finder once per panel rectangle (slab_rects), so nothing it
    computes reaches across a panel seam. Off by default: one finder per panel costs a fixed overhead per panel.
    clen/photon_energy may be per-event h5 paths. clen may carry a unit (m or mm); clen_scale overrides it, and
    without either, CrystFEL's rule: a number is metres (one above 10 is refused), an HDF5 value is mm. A clen that cannot be read raises ValueError (resolve_clen_m)
    for an event with enough peaks to index, and at the end when no event has enough. One bad reading on a blank
    event does not stop a run: it is counted on stderr. (_unread: the .list recursion collects those here.)

    cxi_path may also be a CrystFEL .list/.lst of .cxi files (FindPeaksSFX's result); frames from all listed
    .cxi are concatenated so IndexGLINT is a drop-in for the .list that feeds CrystFELIndexer.

    LAYOUT (self peak-find). The image dataset goes through the SAME layout decision as integrate_cxi and
    the --peaks route's _load_image (``predict._leading_axis_is_events``), so the three cannot read one
    file differently. An ``(event, ss, fs)`` stack or a 2-D frame is one assembled frame per event, as
    before. An un-assembled ``(panel, ss, fs)`` stack is ONE event, and a 4-D ``(event, panel, ss, fs)``
    file is one panel stack per event: each slab is peak-found on its own and its peaks are mapped only
    through the panels the .geom's integer ``dimN`` keys put on that slab, then the slabs of an event are
    joined into one frame. Until this was added, ``data[i]`` of a panel stack was read as event ``i`` and
    every panel's peaks went through panel 0's corner and basis, silently; a 4-D file crashed in the
    finder. A panel stack with no slab mapping is refused by name, and so is the ambiguous case
    (leading axis == panel count, no per-event metadata). ``event_axis`` (True = events, False = panels,
    None = ask the file) is the override, ``--event-axis`` on the CLI. glint#148."""
    if str(cxi_path).endswith((".list", ".lst")):
        with open(cxi_path) as fh:
            paths = [ln.split()[0] for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
        frames, images, unread = [], [], []
        for pth in paths:
            remaining = (n - len(frames)) if n else 0   # pass the REMAINING budget so we don't read whole files
            fr, im = frames_from_cxi(pth, geom_path, wavelength_A=wavelength_A, n=remaining, min_peaks=min_peaks,
                                     data_key=data_key, clen_scale=clen_scale, peakfinder=peakfinder,
                                     top_n=top_n, ring_focus=ring_focus, per_panel=per_panel,
                                     event_axis=event_axis, _unread=unread, **pf_kw)
            frames += fr; images += im
            if n and len(frames) >= n:
                break
        if unread and not any(len(q) for q in frames):
            raise unread[0]
        return (frames[:n], images[:n]) if n else (frames, images)
    import h5py
    from glint.predict import _leading_axis_is_events, _panel_slab
    panels, glob = parse_geom(geom_path)
    # The slab mapping, built exactly as integrate_cxi builds it: all-or-nothing, multi-panel only.
    _slabs = [_panel_slab(p) for p in panels]
    panel_slabs = _slabs if len(panels) > 1 and all(s is not None for s in _slabs) else None
    n_slabs_geom = len(set(panel_slabs)) if panel_slabs is not None else 0
    data_key = data_key or glob.get("data", "/entry_1/data_1/data")
    clen_spec = clen_spec_of(panels, glob, geom_path, clen_scale)
    en_spec, mask_key = glob.get("photon_energy"), glob.get("mask")
    f = h5py.File(cxi_path, "r")
    dropped = [0, 0]                                                # rows dropped by _q, frames they were in
    unread = []                                                     # the error of each event whose distance is unreadable

    def _event(i):                                                  # metadata of event i, its distance included
        # Read for every event, before any peak count: a run whose frames all have too few peaks used to end in
        # "no frames" when the real fault was a distance that cannot be read. None = unreadable; _q raises it.
        # no coffset here: peaks_to_q adds each panel's (parse_geom)
        images.append({"image": cxi_path, "event": i, "clen_m": None})
        try:
            images[-1]["clen_m"] = resolve_clen_m(clen_spec, f, i, clen_scale, geom_path, panels)
        except ValueError as e:
            unread.append(ValueError(str(e)))                       # a copy: the traceback of e would keep f open
        return images[-1]["clen_m"]

    def _q(xarr, yarr, i, clen, pans=panels, clean=True):           # (fs,ss) peaks -> q for event i, at its clen
        if clen is None:
            raise unread[-1]
        wl = wavelength_A
        if wl is None:
            eV = _meta(en_spec, f, i, None)
            wl = lambda_from_eV(eV) if eV else None
        if wl is None:
            raise SystemExit("frames_from_cxi: no wavelength (geom photon_energy path or --wavelength)")
        # peaks_to_q keeps a NaN row for a peak on no panel (its streaming caller needs the positions);
        # these frames have no positional use for it, and handed on, ONE such row made hybrid_index drop
        # the whole frame without a word (glint review s7-05). Drop it here, with a beam-centre row
        # (|q| <= Q_FLOOR), by the same rule every indexer applies (glint.geom.q_rows_ok).
        q = peaks_to_q(np.asarray(xarr, float), np.asarray(yarr, float), pans, clen, wl)
        return _clean(q) if clean else q

    def _clean(q):                                                  # drop and count unusable rows
        kept = clean_q(q)
        if len(kept) < len(q):
            dropped[0] += len(q) - len(kept); dropped[1] += 1
        return kept

    def _report_dropped():
        if dropped[0]:                                              # a .geom that does not tile the data array
            sys.stderr.write(
                f"glint: {cxi_path}: dropped {dropped[0]} peak(s) in {dropped[1]} frame(s) that fall on no "
                f".geom panel or at |q| <= {Q_FLOOR:g} 1/A (the beam centre); the rest of each frame is kept.\n")

    def _report_unread():
        if _unread is not None:
            _unread.extend(unread)
        elif unread and not any(len(q) for q in frames):            # nothing to index: the distance is the fault to name
            raise unread[0]
        if unread:
            sys.stderr.write(f"glint: the distance of {len(unread)} event(s) with too few peaks to index could not be "
                             f"read, and they are kept as empty frames. The first: {unread[0]}\n")

    frames, images = [], []
    if peakfinder == "stored":                                     # reuse the .cxi's own peakfinder8/Cheetah peaks
        if n_slabs_geom > 1:
            # A stored peak is an (x, y) and nothing else. Under a slab-mapped .geom the panel windows
            # are slab-LOCAL and overlap across slabs, so (x, y) does not say which slab it came from,
            # and peaks_to_q's first-match-wins put every peak through the slab-0 panels' geometry --
            # the self-peak-find defect below, on this branch (glint#148). Refuse rather than guess.
            raise NotImplementedError(
                f"{geom_path} maps its {len(panels)} panels onto {n_slabs_geom} data slabs (integer "
                f"dimN keys), so a stored peak's (x, y) is slab-local and does not name its slab: "
                f"mapping it would put every peak through the first matching panel's geometry "
                f"(glint#148). Use peakfinder='v4' or 'pf9', which peak-find each slab and map its "
                f"peaks through that slab's own panels.")
        rl = glob.get("peak_list", "/entry_1/result_1")
        px, py, npk = f[rl + "/peakXPosRaw"], f[rl + "/peakYPosRaw"], f[rl + "/nPeaks"]
        # top_n MUST work here too. It used to be applied only on the self-peak-find path below, so
        # with peakfinder='stored' -- the LUTE default -- `top_peaks` was a silent no-op: the config
        # validated and the peak list came through untruncated. Cheetah/peakfinder8 write the
        # intensities alongside the positions, so rank by them and match what v4/pf9 mean by
        # "strongest"; a flag must not change meaning when the peak SOURCE changes. Files without
        # the dataset fall back to stored order rather than failing.
        # Ranking needs intensities that actually VARY. experiments/cf_peaks.cxi carries
        # peakTotalIntensity = 1000.0 for all 16545 peaks (std 0, one unique value) -- a placeholder
        # some writers emit. Sorting a constant array yields an ARBITRARY subset unrelated to peak
        # strength, so a present-but-degenerate dataset is worse than an absent one: it looks like a
        # ranked selection and is not. Detect it and fall back to stored order.
        ipath = rl + "/peakTotalIntensity"
        pint = f[ipath] if (top_n and ipath in f) else None
        if pint is not None:
            probe = np.concatenate([np.asarray(pint[i, :int(npk[i])], float)
                                    for i in range(min(len(npk), 32))]) if len(npk) else np.empty(0)
            if probe.size == 0 or np.ptp(probe) == 0:
                sys.stderr.write(
                    f"glint: {ipath} is constant ({probe[0] if probe.size else 'empty'}) -- it carries "
                    f"no ranking information, so top_n={top_n} falls back to stored peak order.\n")
                pint = None
        nfr = min(n, px.shape[0]) if n else px.shape[0]
        for i in range(nfr):
            clen, k = _event(i), int(npk[i])
            x, y = np.asarray(px[i, :k], float), np.asarray(py[i, :k], float)
            if top_n and k > top_n:
                if pint is not None:
                    keep = np.argsort(np.asarray(pint[i, :k], float))[::-1][:top_n]
                else:
                    keep = np.arange(top_n)
                x, y = x[keep], y[keep]
            q = _q(x, y, i, clen) if len(x) and len(x) >= min_peaks else np.empty((0, 3))
            frames.append(q if len(q) >= min_peaks else np.empty((0, 3)))     # min_peaks counts usable rows
        _report_dropped(); _report_unread()
        return frames, images

    data = f[data_key]
    # LAYOUT: what ONE EVENT is in this dataset, decided as integrate_cxi and _load_image decide it
    # (glint#148). `stack` = each event is an un-assembled (slab, ss, fs) panel stack, peak-found slab by
    # slab; otherwise each event is one assembled 2-D frame -- the only reading this front end had, so a
    # (panel, ss, fs) stack came back as one "event" per panel, all mapped through panel 0's geometry.
    stack = False
    if data.ndim >= 4:
        if data.ndim > 4 or event_axis is False:
            raise NotImplementedError(
                f"{cxi_path}:{data_key} has shape {data.shape}; the self peak-find front end reads a 4-D "
                f"dataset as (event, panel, ss, fs) only, so it cannot honour "
                f"{'event_axis=False / --event-axis panel' if event_axis is False else 'more than 4 axes'} "
                f"here (glint#148).")
        nfr, stack = data.shape[0], True
    elif data.ndim == 3:
        stacked = data.shape[0] > 1 or event_axis is not None
        is_event = (_leading_axis_is_events(f, data, cxi_path, data_key, n_panels=len(panels),
                                            event_axis=event_axis, panel_slabs=panel_slabs)
                    if stacked else None)
        if is_event is False or (is_event is None and panel_slabs is not None):
            nfr, stack = 1, True                                   # ONE event: (slab, ss, fs)
        else:
            nfr = data.shape[0]                                    # (event, ss, fs), or a (1, ss, fs) frame
    else:
        nfr = 1
    H, W = data.shape[-2], data.shape[-1]
    if not stack and n_slabs_geom > 1:
        raise NotImplementedError(
            f"{cxi_path}:{data_key} {data.shape} is read as one assembled 2-D frame per event, but "
            f"{geom_path} maps its panels onto {n_slabs_geom} data slabs with integer dimN keys, so its "
            f"panel windows are slab-local and overlap: a peak's (fs, ss) names no slab and would go "
            f"through the first matching panel's geometry (glint#148). The data and the geometry "
            f"disagree about the layout.")
    if stack:
        nslab = data.shape[-3]
        if panel_slabs is None:
            if nslab > 1 and len(panels) > 1:
                raise NotImplementedError(
                    f"{cxi_path}:{data_key} {data.shape} reads as a stack of {nslab} PANELS per event, "
                    f"but none of the geometry's {len(panels)} panels maps to a slab, so nothing says "
                    f"whose corner and basis a slab's peaks take; reading slab i as event i put every "
                    f"panel's peaks through panel 0's geometry (glint#148). Declare each panel's slab "
                    f"in the .geom with an integer dimN key (e.g. `p1/dim0 = 1`, or `p1/dim1 = 1` "
                    f"under `dim0 = %` for 4-D data); or, if this file really is one frame per EVENT, "
                    f"pass event_axis=True / --event-axis event.")
            groups = {0: panels}       # one slab, or a one-panel geometry: slab 0 IS the frame (as _load_image)
        else:
            # every panel must address the data, checked up front as integrate_spots_stack does: a
            # mismatch is a geometry/data disagreement, not a frame with no peaks on that panel
            for p, sl in zip(panels, panel_slabs):
                if not 0 <= sl < nslab:
                    raise ValueError(
                        f"panel {p['name']}: slab {sl} does not address the {nslab}-slab stack "
                        f"{cxi_path}:{data_key} {data.shape} (glint#148)")
                if not (0 <= p["min_fs"] <= p["max_fs"] < W and 0 <= p["min_ss"] <= p["max_ss"] < H):
                    raise ValueError(
                        f"panel {p['name']}: window fs {p['min_fs']}..{p['max_fs']} x ss "
                        f"{p['min_ss']}..{p['max_ss']} does not address the slab shape {(H, W)}; in a "
                        f"slab-mapped .geom (integer dimN) min/max fs/ss lie WITHIN the panel's slab "
                        f"(glint#148)")
            groups = {sl: [p for p, ps in zip(panels, panel_slabs) if ps == sl]
                      for sl in sorted(set(panel_slabs))}
    else:
        groups = {None: panels}
    if n:
        nfr = min(n, nfr)
    good = None
    event_masks = None
    if mask_key and mask_key in f:
        m = f[mask_key]
        if stack and m.ndim == 4:     # (event, slab, ss, fs)
            good = np.asarray(m) == int(str(glob.get("mask_good", "0")), 0)
            if good.shape[0] not in (1, data.shape[0]):
                raise ValueError(
                    f"{cxi_path}:{mask_key} mask event axis {good.shape[0]} does not match "
                    f"the {data.shape[0]}-event data stack")
            if good.shape[1] not in (1, nslab):
                raise ValueError(
                    f"{cxi_path}:{mask_key} mask shape {good.shape} does not match the {nslab}-slab data stack")
            event_masks = {k: good[:, k if good.shape[1] > 1 else 0] for k in groups}
            good = None
        elif stack:   # per-slab (slab, ss, fs) or one (ss, fs) for every slab
            m = np.asarray(m[0] if m.ndim >= 4 else m)
            good = (m == int(str(glob.get("mask_good", "0")), 0))  # True = good pixel
        else:
            m = np.asarray(m[0] if m.ndim >= 3 else m)
            good = (m == int(str(glob.get("mask_good", "0")), 0))  # True = good pixel
    if stack and good is not None and good.ndim == 3 and good.shape[0] not in (1, nslab):
        raise ValueError(
            f"{cxi_path}:{mask_key} mask shape {good.shape} does not match the {nslab}-slab data stack")
    masks = event_masks if event_masks is not None else {
        k: (None if good is None else
            good[k] if (stack and good.ndim == 3 and good.shape[0] > 1) else
            good[0] if (stack and good.ndim == 3) else good) for k in groups}
    if ring_focus is not None:                                     # KNOWN-CELL: search only the powder-ring annuli
        cell6, qlow = ring_focus
        e0 = _meta(en_spec, f, 0, None); wl0 = wavelength_A or (lambda_from_eV(e0) if e0 else None)
        from glint.ring_mask import ring_qmask
    rings = []                                                     # [(clen, {slab: ring mask})], newest last

    def _mask(k, i, clen):                                         # the search mask of slab k for event i
        m = masks[k]
        if m is not None and m.ndim == 3:                          # (event, ss, fs)
            m = m[i if m.shape[0] > 1 else 0]
        if ring_focus is None or clen is None:                     # no distance, no rings: search the whole frame, so
            return m                                               # that a hit is not taken for a blank and _q raises
        # The rings sit at this event's distance. A mask is reused while the distance stays within RING_CLEN_TOL
        # of the one it was built at, so encoder noise does not rebuild it on every event.
        near = min((abs(clen + p["coffset"]) for p in panels), default=0.0)
        hit = next((r for c, r in rings if abs(c - clen) <= RING_CLEN_TOL * near), None)
        if hit is None:
            hit = {s: ring_qmask(grp, clen, wl0, cell6, (H, W), qlow=qlow)   # panels carry the coffset
                   for s, grp in groups.items()}                   # one canvas per slab: windows overlap across slabs
            rings[:] = rings[-7:] + [(clen, hit)]                  # a distance scan keeps the last eight
        return hit[k] if m is None else (m & hit[k])
    finder = _get_finder(peakfinder)
    # per_panel on a multi-panel slab: one finder per panel rectangle, so no background ring, local-max
    # window or component reaches across a panel seam (peakfinder_v4.PerPanelFinder). One panel: unchanged.
    rects = slab_rects(panels, (H, W)) if per_panel and not stack else None
    if rects is not None:
        from glint.peakfinder_v4 import merge_panel_peaks
    for i in range(nfr):
        clen = _event(i)
        if not stack:
            img = np.asarray(data[i] if data.ndim >= 3 else data, np.float32)
            m = _mask(None, i, clen)
            if rects is None:
                pk = finder(img, mask=m, **pf_kw)
            else:
                pk = merge_panel_peaks([finder(img[a:b, c:d], mask=None if m is None else m[a:b, c:d],
                                               **pf_kw) for (a, b, c, d) in rects], rects)
            x, y = np.asarray(pk["x"]), np.asarray(pk["y"])
            if top_n and len(x) > top_n:                           # keep the strongest (guards over-finding)
                s = np.asarray(pk.get("intensity", pk.get("snr", np.zeros(len(x)))))
                keep = np.argsort(s)[::-1][:top_n]; x, y = x[keep], y[keep]
            q = _q(x, y, i, clen) if len(x) and len(x) >= min_peaks else np.empty((0, 3))
            frames.append(q if len(q) >= min_peaks else np.empty((0, 3)))     # min_peaks counts usable rows
            continue
        # PANEL STACK: peak-find each slab on its own, map its peaks through ITS panels only, and join
        # the slabs into one frame for this event.
        stk = data[i] if data.ndim >= 4 else data
        xs, ys, ws, ks = [], [], [], []
        for k, grp in groups.items():
            pk = finder(np.asarray(stk[k], np.float32), mask=_mask(k, i, clen), **pf_kw)
            xk = np.asarray(pk["x"], float)
            xs.append(xk); ys.append(np.asarray(pk["y"], float))
            ws.append(np.asarray(pk.get("intensity", pk.get("snr", np.zeros(len(xk)))), float))
            ks.append(np.full(len(xk), k))
        x, y, w, kk = (np.concatenate(a) for a in (xs, ys, ws, ks))
        if top_n and len(x) > top_n:                               # strongest over the whole event, not per slab
            keep = np.argsort(w)[::-1][:top_n]; x, y, kk = x[keep], y[keep], kk[keep]
        if len(x) < min_peaks:
            frames.append(np.empty((0, 3)))
            continue
        q = np.empty((len(x), 3))
        for k, grp in groups.items():
            r = kk == k
            if r.any():
                q[r] = _q(x[r], y[r], i, clen, grp, clean=False)   # raw, so rows stay aligned with x, y
        q = _clean(q)                                       # then drop unusable rows once per event
        frames.append(q if len(q) >= min_peaks else np.empty((0, 3)))
    _report_dropped(); _report_unread()
    return frames, images
