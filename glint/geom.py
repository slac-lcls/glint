"""CrystFEL .geom parsing + peak(fs,ss) -> reciprocal q bridge, so GLINT ingests exactly what
a LUTE/CrystFEL peakfinder8 run produces (a .geom + per-frame peak lists in data-array fs/ss).

  from glint.geom import parse_geom, peaks_to_q
  geom = parse_geom("detector.geom")
  q = peaks_to_q(peaks_fs_ss, geom)        # peaks: (N,2) [fs, ss] in data-array coords -> (N,3) 1/A

Convention (CrystFEL): a pixel at data-array (fs, ss) lies on the panel whose [min_fs..max_fs] x
[min_ss..max_ss] contains it; panel-local (lfs,lss)=(fs-min_fs, ss-min_ss) map to lab pixel
coords  X = corner_x + lfs*fsx + lss*ssx ,  Y = corner_y + lfs*fsy + lss*ssy ; metres via /res;
z = clen + coffset. Scattered unit s_hat = R/|R|; incident beam +z (s0=(0,0,1)); q=(s_hat-s0)/lambda.
"""
import re
import warnings

import numpy as np

_HC_eV_A = 12398.419843320026          # h*c in eV.A  ->  lambda_A = _HC_eV_A / E_eV
# `data` is the HDF5 dataset path of the frame images -- a string, consumed by
# glint.predict.integrate_frames. It was missing from this tuple until glint#143, so a .geom's
# `data = /some/path` line was silently dropped and integration always fell back to /data/data.
_GLOBAL = ("photon_energy", "wavelength", "clen", "res", "coffset", "adu_per_eV", "data")
_PANEL_INHERIT = ("res", "clen", "coffset")


# One term of a CrystFEL direction (geometry(5) fs/ss): optional sign, optional coefficient, axis.
_DIR_TERM = re.compile(r"\s*([+-]?)\s*((?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)?\s*([xyz])")


def _vec(s):
    """Parse a CrystFEL direction string -> np.array([x, y, z]).

    The ONE fs/ss parser: glint.lute_bridge imports it, so the --peaks and --images routes cannot
    read the same .geom differently. Each term is an optional sign, an optional coefficient and an
    axis: 'x' and '+x' are +1, '-y' is -1, and '+1.0x -0.0y', '-0.5x +0.866y +0.0z', '1e-3x' read
    as written. Anything else raises a ValueError naming the string. The old parsers skipped any
    term they could not read, so a bare 'x' (GLINT's own stream header writes `fs = x`) came back
    as the zero vector and every peak on that panel collapsed onto its corner, with no warning."""
    text = str(s)
    v = [0.0, 0.0, 0.0]
    seen = []
    pos = 0
    while text[pos:].strip():
        m = _DIR_TERM.match(text, pos)
        if m is None:
            raise ValueError(f"cannot read CrystFEL direction {s!r} at {text[pos:].strip()!r} "
                             f"(expected terms like 'x', '-y', '+1.0x -0.0y')")
        sign, num, axis = m.groups()
        if axis in seen:
            raise ValueError(f"CrystFEL direction {s!r} gives axis {axis!r} twice")
        seen.append(axis)
        c = float(num) if num else 1.0
        v["xyz".index(axis)] += -c if sign == "-" else c
        pos = m.end()
    if not seen:
        raise ValueError(f"empty CrystFEL direction {s!r}")
    return np.array(v, float)


def _check_basis(name, fsx, fsy, ssx, ssy):
    """Refuse a panel whose fs/ss span no area in the detector plane.

    Every peak on such a panel maps to one point, and integration later fails with a bare
    'Singular matrix'. With _vec strict this needs explicit zeros or fs parallel to ss, but it is
    the one check that names the panel whatever the cause."""
    if abs(fsx * ssy - fsy * ssx) < 1e-12:
        raise ValueError(f"panel {name}: fs = ({fsx:g}, {fsy:g}) and ss = ({ssx:g}, {ssy:g}) are "
                         f"parallel or zero in x/y, so the panel has no area")


def _wavelength_A(d):
    """Resolve wavelength in Angstrom from photon_energy (eV) or wavelength (m or A).

    Returns None when the geometry does not carry a LITERAL value -- either the key is absent, or
    it is an HDF5 path (`photon_energy = /LCLS/photon_energy_eV`), which is the NORMAL form in an
    LCLS .geom because the energy is per-shot. There is nothing to resolve it against on the
    `--peaks` route, so the caller supplies `--wavelength`; this used to raise on the path form
    instead, which made every stock LCLS .geom unparseable before that override was ever read."""
    if "photon_energy" in d:
        try:
            return _HC_eV_A / float(d["photon_energy"])
        except (TypeError, ValueError):
            return None
    if "wavelength" in d:
        try:
            w = float(d["wavelength"])
        except (TypeError, ValueError):
            return None
        return w * 1e10 if w < 1e-6 else w     # metres -> A, else already A
    return None


def is_bad_region(name):
    """True if a `name/key` block in a .geom is a CrystFEL BAD REGION rather than a panel.

    geometry(5) requires bad-region names to begin with "bad" (`badregionA/min_fs`,
    `bad_beamstop/min_x`, ...), so the prefix is what tells the two kinds of block apart. Every
    parser here that splits `name/key` must skip these: a bad region has no corner_x/fs/ss, and
    treating one as a panel crashed the --peaks route with a bare KeyError 'corner_x'."""
    return name.startswith("bad")


def warn_bad_regions(path, names):
    """Warn that a .geom's bad regions were read but are NOT applied by GLINT.

    Peaks are used as given. A CrystFEL peak search run with this .geom leaves the bad regions out
    already, but GLINT's own peak finders (--images) and --integrate do not mask the pixels inside
    them, so the user should know."""
    if names:
        warnings.warn(f"{path}: {len(names)} CrystFEL bad region(s) ({', '.join(sorted(names))}) are "
                      f"read but not applied; GLINT does not mask peaks or pixels inside them",
                      stacklevel=3)


def parse_geom(path):
    """Parse a CrystFEL .geom into {'panels': {name: {...}}, 'wavelength_A': float, 'global': {...},
    'bad_regions': {name: {...}}}.
    Panel fields: min_fs,max_fs,min_ss,max_ss,corner_x,corner_y,fsx,fsy,ssx,ssy,res,clen,coffset.
    Bad regions (blocks whose name starts with "bad", see `is_bad_region`) are kept apart from the
    panels with their raw keys (min_fs/max_fs/min_ss/max_ss/panel or min_x/max_x/min_y/max_y);
    nothing in GLINT applies them yet."""
    g = {}
    panels = {}
    bad = {}
    for raw in open(path):
        line = raw.split(";", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, val = (s.strip() for s in line.split("=", 1))
        if "/" in key:
            pname, sub = key.split("/", 1)
            if is_bad_region(pname):
                try:
                    bad.setdefault(pname, {})[sub] = float(val)
                except ValueError:
                    bad.setdefault(pname, {})[sub] = val          # e.g. `badregionA/panel = q0a0`
                continue
            p = panels.setdefault(pname, {})
            if sub in ("fs", "ss"):
                v = _vec(val)
                p[sub + "x"], p[sub + "y"], p[sub + "z"] = v
            else:
                try:
                    p[sub] = float(val)
                except ValueError:
                    p[sub] = val
        elif key == "data":
            g[key] = val                   # an HDF5 dataset PATH: '123' is a legal dataset name,
        elif key in _GLOBAL:               # so it must never ride the float() fallback below
            try:
                g[key] = float(val)
            except ValueError:
                g[key] = val
    # apply global defaults to panels
    for p in panels.values():
        for k in _PANEL_INHERIT:
            if k not in p and k in g:
                p[k] = g[k]
        p.setdefault("coffset", 0.0)
        p.setdefault("fsx", 1.0); p.setdefault("fsy", 0.0)
        p.setdefault("ssx", 0.0); p.setdefault("ssy", 1.0)
    for name, p in panels.items():
        _check_basis(name, p["fsx"], p["fsy"], p["ssx"], p["ssy"])
    warn_bad_regions(path, list(bad))
    return {"panels": panels, "wavelength_A": _wavelength_A(g), "global": g, "bad_regions": bad}


def read_crystfel_peaks(path):
    """Read a CrystFEL stream's 'Peaks from peak search' blocks (what peakfinder8/LUTE emits).
    Returns [{'image':str, 'event':int|str, 'peaks':(N,2) fs,ss}, ...] -- one per chunk."""
    chunks = []
    image = None; event = 0; peaks = []; inpk = False; open_chunk = False
    for line in open(path):
        s = line.strip()
        if s.startswith("----- Begin chunk"):
            image = None; event = 0; peaks = []; inpk = False; open_chunk = True
        elif s.startswith("Image filename:"):
            image = s.split(":", 1)[1].strip()
        elif s.startswith("Event:"):
            ev = s.split(":", 1)[1].strip().lstrip("/")
            try:
                event = int(ev)
            except ValueError:
                event = ev
        elif s.startswith("Peaks from peak search"):
            inpk = True
        elif s.startswith("End of peak list"):
            inpk = False
        elif s.startswith("----- End chunk"):
            # One frame per Begin/End PAIR. Without the latch a stream carrying a stray second
            # 'End chunk' emits the frame again -- same image, same event, same peaks, because
            # nothing is reset until the next 'Begin chunk'. Silent duplicates do not change a
            # percentage but they double every count and every consensus pool, which reads as more
            # evidence than there is. Measured: a 3000-chunk stream parsed as N=6000.
            if not open_chunk:
                continue
            open_chunk = False
            chunks.append({"image": image, "event": event,
                           "peaks": np.array(peaks, float).reshape(-1, 2)})
        elif inpk:
            p = s.split()
            try:
                peaks.append((float(p[0]), float(p[1])))   # header 'fs/px ss/px ...' -> ValueError, skipped
            except (ValueError, IndexError):
                continue
    return chunks


def _find_panel(fs, ss, panels):
    """First panel containing the PIXEL that (fs,ss) lands in. CrystFEL's min_fs/max_fs are integer
    pixel indices, so the test floors first: fs=511.7 lies in pixel 511, i.e. on a max_fs=511 panel.
    Kept for callers that want the panel name; peaks_to_q uses the vectorised _q_from_panels."""
    fi, si = np.floor(fs), np.floor(ss)
    for name, p in panels.items():
        if (p.get("min_fs", -np.inf) <= fi <= p.get("max_fs", np.inf) and
                p.get("min_ss", -np.inf) <= si <= p.get("max_ss", np.inf)):
            return name, p
    return None, None


def _q_from_panels(fs_arr, ss_arr, specs, wavelength_A):
    """Shared core behind BOTH public peaks_to_q entry points (this module's and lute_bridge's).

    They exist because there are two panel schemas -- this module's dict-of-dicts from a .geom, and
    lute_bridge's list-of-dicts with per-event clen -- not because the geometry differs. Keeping the
    maths in one place is the point: the two used to carry independent copies and silently drifted
    apart (geom's membership test omitted the floor, so it dropped every peak in the last fractional
    pixel of each panel).

    specs: list of dicts, one per panel, in priority order (first match wins), with
      lo_fs/hi_fs/lo_ss/hi_ss  inclusive PIXEL bounds for the membership test (may be +-inf)
      off_fs/off_ss            panel-local origin subtracted from (fs,ss)  -- NOT always the bound:
                               a .geom panel may omit min_fs, in which case the bound is -inf but
                               the offset is 0
      fsx/fsy/ssx/ssy          panel basis vectors in lab pixel coords
      cx/cy                    panel corner in lab pixel coords
      res                      pixels per metre
      z                        lab z of the panel [m] (clen + coffset)

    Returns (n,3) q [1/A] with a NaN row wherever a peak matched no panel; callers choose whether to
    keep those rows (positional correspondence) or drop them.
    """
    fs_arr = np.asarray(fs_arr, float)
    ss_arr = np.asarray(ss_arr, float)
    n = len(fs_arr)
    r = np.full((n, 3), np.nan)
    fi = np.floor(fs_arr); si = np.floor(ss_arr)      # fractional peak -> the pixel it lands in
    free = np.ones(n, bool)                            # reproduces "first panel that catches it"
    for p in specs:
        m = (free & (fi >= p["lo_fs"]) & (fi <= p["hi_fs"])
             & (si >= p["lo_ss"]) & (si <= p["hi_ss"]))
        if not m.any():
            continue
        lf = fs_arr[m] - p["off_fs"]; ls = ss_arr[m] - p["off_ss"]
        r[m, 0] = (p["cx"] + lf * p["fsx"] + ls * p["ssx"]) / p["res"]
        r[m, 1] = (p["cy"] + lf * p["fsy"] + ls * p["ssy"]) / p["res"]
        r[m, 2] = p["z"]
        free &= ~m
    s_hat = r / np.linalg.norm(r, axis=1, keepdims=True)
    return (s_hat - np.array([0.0, 0.0, 1.0])) / wavelength_A


# The one rule for which q rows an indexer may see. Two kinds of row reach the indexers today and each
# loses the WHOLE frame, not just the row:
#   * non-finite (NaN/inf): a peak on no panel comes back from lute_bridge.peaks_to_q as a NaN row, and
#     the --images route kept it (glint review s7-05); the known-cell and blind searches then return
#     nothing for that frame.
#   * zero length: a peak exactly on the beam centre maps to q = [0, 0, 0] (the geometry above returns
#     that exactly when r_x = r_y = 0). The blind weight 1/|q| is then inf, every M3 start goes NaN, and
#     the frame indexes to None / [] (glint review s4-05). Such a row carries no lattice information.
# Q_FLOOR is in 1/A and sits far below anything physical: a peak one pixel from the beam is ~5.8e-4,
# and the smallest |q| among the 172,624 real peaks in this repo's data sets is 0.0248.
Q_FLOOR = 1e-6
_Q_FLOOR2 = Q_FLOOR * Q_FLOOR


def _q2(a):
    """|q|^2 of each row of a 2-D array, in float64 on C-order rows (a copy only when `a` is not already
    C-order float64). q_rows_ok, clean_q and clean_frames all decide from this one function, so a row gets
    the same verdict whatever the frame's dtype or memory layout and whether it is checked alone or
    stacked in a batch. einsum adds the three squares in a different order for a Fortran-order array, and
    np.concatenate of mixed frames is C-order: without the C-order rows, a row within a few ulps of Q_FLOOR^2
    could pass in the batch and be dropped from its own frame."""
    b = np.ascontiguousarray(a, dtype=float)
    return np.einsum("ij,ij->i", b, b)


def q_rows_ok(q):
    """Boolean mask over the rows of an (n, 3) q array: True where |q|^2, computed in float64, is finite
    and above Q_FLOOR^2. A NaN or inf component makes it non-finite, and so does a finite row too large to
    square in float64 (|q| > ~1.3e154), which no indexer could use either. Frames of every dtype are judged
    in float64. Everything that feeds q to an indexer filters with this, so the rule lives here once
    instead of in each engine. One |q|^2 pass: this runs per frame at the StreamDriver doors."""
    s = _q2(q)
    return (s > _Q_FLOOR2) & (s < np.inf)


def clean_q(q):
    """`q` without the rows `q_rows_ok` rejects. When every row passes, `q` itself is returned (the same
    object, unconverted), so a clean frame goes through every caller exactly as before; a filtered frame
    keeps its own dtype. That common case costs one |q|^2 pass and copies nothing for a C-order float64
    frame."""
    a = np.asarray(q)
    if a.ndim != 2 or len(a) == 0:
        return q
    ok = q_rows_ok(a)
    return q if ok.all() else a[ok]


def clean_frames(frames):
    """[clean_q(f) for f in frames], checked once over the whole batch. When no row of any frame is
    rejected (the common case) the frames come back as the same objects, for one |q|^2 pass over the
    stacked rows instead of one per frame: per-frame clean_q costs ~9 us/frame on an S3DF host, 7 % of a
    B=120 index_fused frame. A batch with a rejected row, or whose frames do not stack or convert, is
    cleaned frame by frame. The batch check and clean_q both go through q_rows_ok, so every row gets the
    same float64 |q|^2 (_q2) either way, and the result is that of clean_q for every numeric input,
    whatever the frames' dtypes and layouts."""
    frames = list(frames)
    try:
        A = np.concatenate(frames)
        if A.ndim == 2 and len(A) and q_rows_ok(A).all():
            return frames
    except (ValueError, TypeError, OverflowError):           # do not stack, or do not convert to float
        pass
    return [clean_q(f) for f in frames]


Z_FLOOR = 1e-6                                            # m; a panel nearer than this has no distance


def check_panel_z(name, z):
    """z [m] of a panel, or a ValueError when it is not above 0 or not finite: the .geom or the encoder gave no distance.

    At z = 0 every |q| is sqrt(2)/lambda and every predicted spot falls on the beam centre, so indexing finds
    nothing and integration reads one pixel for all reflections, both without a message. A negative z puts the
    panel behind the sample, so every q points backwards; no detector of this pipeline is there. LCLS CXI files
    write EncoderValue = -1 when the detector PV was not recorded (120 mfxx49820 CXI files on S3DF do), and with
    coffset -0.1376 m that read as z = -0.139 m and was indexed without a message."""
    if not (np.isfinite(z) and z > Z_FLOOR):
        why = (" puts the panel behind the sample (an encoder that reads -1 often means its PV was not recorded)"
               if np.isfinite(z) and z < -Z_FLOOR else ", so the detector distance is unknown")
        raise ValueError(f"panel {name}: clen + coffset = {z:g} m{why}. "
                         f"Write the distance in the .geom, e.g. `clen = 0.12`.")
    return z


# ---- clen, read as CrystFEL reads it ---------------------------------------------------------------
# libcrystfel datatemplate.c, im_get_length() and create_detgeom(): a number with no unit is METRES;
# an HDF5 path with no unit is read from the file and taken as MILLIMETRES (default_scale 1e-3); a
# unit of `m` or `mm` after either is honoured; any other unit is an error. This is the ONE reader:
# glint.lute_bridge (--images) and the --peaks route both call it, so they cannot read one .geom at
# two distances (adversarial review of #291: --images read a bare number above 10 as mm and a bare
# HDF5 value of 10 or less as metres, per event, while --peaks read every bare number as metres).
CLEN_UNIT_M = {"m": 1.0, "mm": 1e-3}
CLEN_PATH_DEFAULT_M = 1e-3            # metres per unit of an HDF5 clen value written without a unit
# A bare number is metres in CrystFEL, so `clen = 120` is a detector 120 m away. No serial
# crystallography detector is, and GLINT used to read that line as 120 mm on --images. Rather than
# pick one of the two readings without a message, such a clen is refused and the message says how to
# write it. A value with a unit is taken as written.
BARE_CLEN_MAX_M = 10.0
# An HDF5 clen with no unit is mm (above), so a dataset that holds METRES reads 1000x short with no
# other sign. An encoder value can be small or negative when coffset carries the rest, so the test is
# on the panel distance clen + coffset: under 10 mm no detector is that close, and the value read as
# metres is the likely intent. Only the default mm reading is tested; a stated unit or clen_scale= is
# taken as written.
PATH_CLEN_MIN_Z_M = 0.01


def split_clen(spec):
    """A .geom clen -> (number or HDF5 path as text, metres per unit or None when no unit is written).

    CrystFEL separates the unit at the first space (separate_value_and_units), so `0.12 m`, `120 mm`
    and `/LCLS/enc mm` have one; a unit other than m or mm is a ValueError, as in CrystFEL."""
    text = str(spec).strip()
    if len(text.split(None, 1)) < 2:                 # any whitespace separates the unit (a tab too)
        return text, None
    value, unit = text.split(None, 1)
    unit = unit.strip()
    if unit not in CLEN_UNIT_M:
        raise ValueError(f"`clen = {text}`: invalid length unit {unit!r} (CrystFEL accepts m or mm)")
    return value, CLEN_UNIT_M[unit]


def clen_literal_m(spec, clen_scale=None):
    """The distance [m] a .geom clen states as a number, or None when it is an HDF5 path or absent.

    `clen_scale` (metres per unit) is the caller's explicit override and wins over the .geom. A bare
    number above BARE_CLEN_MAX_M is refused (see there). Non-finite values are returned as they are;
    check_panel_z refuses them where a distance is used."""
    if spec is None:
        return None
    if isinstance(spec, (int, float, np.floating)):
        value, unit = float(spec), None              # full precision: `:g` kept 6 digits
        text = f"{value:.15g}"                       # for messages only
    else:
        text, unit = split_clen(spec)
        try:
            value = float(text)
        except ValueError:
            return None
    if clen_scale is not None:
        return value * clen_scale
    if unit is None and np.isfinite(value) and abs(value) > BARE_CLEN_MAX_M:
        raise ValueError(
            f"`clen = {text}` has no unit, and CrystFEL reads a number without a unit as metres, so "
            f"this is a detector {value:g} m away. Write the unit: `clen = {text} mm` or "
            f"`clen = {value * 1e-3:g} m`.")
    return value * (1.0 if unit is None else unit)


def clen_path_scale(unit, clen_scale=None):
    """Metres per unit of a clen read from an HDF5 path: the override, else the stated unit, else mm."""
    if clen_scale is not None:
        return clen_scale
    return CLEN_PATH_DEFAULT_M if unit is None else unit


def _panel_z(name, p):
    """clen + coffset [m], insisting BOTH are literals.

    `clen` is frequently an HDF5 path in an LCLS .geom (`clen = /LCLS/detector_1/EncoderValue`)
    because the distance is per-run. This route has no file to resolve it against, and adding a str
    to a float raises `can only concatenate str` -- which names the language, not the geometry.
    A clen with a unit (`0.12 m`, `120 mm`) is a literal and is read here as CrystFEL reads it."""
    try:
        clen = clen_literal_m(p.get("clen", 0.0))
    except ValueError as e:
        raise ValueError(f"panel {name}: {e}") from None
    if clen is None:
        raise ValueError(
            f"panel {name}: 'clen = {p.get('clen')}' is an HDF5 path, not a distance. The --peaks route "
            f"has no file to read it from -- edit the .geom to a literal (e.g. `clen = 0.12 m`), or "
            f"use a route that supplies the distance per event.")
    v = p.get("coffset", 0.0)
    if isinstance(v, str):
        raise ValueError(f"panel {name}: 'coffset = {v}' is not a number of metres.")
    return check_panel_z(name, clen + float(v))


def panel_corner(name, p):
    """(corner_x, corner_y) of a parsed panel, or a ValueError NAMING the block that lacks them.

    Anything that reaches a panel consumer without a corner is not a usable panel, and the bare
    KeyError 'corner_x' this used to raise named neither the block nor the file line to fix."""
    missing = [k for k in ("corner_x", "corner_y") if k not in p]
    if missing:
        raise ValueError(f".geom block '{name}/...' has no {' or '.join(missing)}, so it is not a "
                         f"usable panel (keys present: {sorted(p)})")
    return p["corner_x"], p["corner_y"]


def _specs_from_geom_panels(panels):
    """.geom dict-of-dicts -> _q_from_panels specs. Bounds default to +-inf (a single-panel .geom
    need not declare min_fs) while the panel-local origin defaults to 0 -- they are different
    defaults for the same missing key, which is why the core takes them separately."""
    return [dict(lo_fs=p.get("min_fs", -np.inf), hi_fs=p.get("max_fs", np.inf),
                 lo_ss=p.get("min_ss", -np.inf), hi_ss=p.get("max_ss", np.inf),
                 off_fs=p.get("min_fs", 0.0), off_ss=p.get("min_ss", 0.0),
                 fsx=p["fsx"], fsy=p["fsy"], ssx=p["ssx"], ssy=p["ssy"],
                 cx=cx, cy=cy, res=p["res"],
                 z=_panel_z(name, p))
            for name, p in panels.items()
            for cx, cy in (panel_corner(name, p),)]


def peaks_to_q(peaks, geom, wavelength_A=None):
    """peaks: (N,2) [fs, ss] in data-array coords (single panel ok). Returns (M,3) q in 1/A.

    Peaks outside every panel are DROPPED, and so is a peak on the beam centre (|q| <= Q_FLOOR, see
    q_rows_ok), so M <= N and rows do not correspond positionally to the input. That is this entry
    point's contract; `lute_bridge.peaks_to_q` shares the same geometry (via `_q_from_panels`) but
    keeps NaN rows instead, because its streaming caller needs the correspondence. Pick by which
    contract you want, not by which import is closer to hand.
    """
    peaks = np.asarray(peaks, float).reshape(-1, 2)
    panels = geom["panels"] if isinstance(geom, dict) and "panels" in geom else geom
    lam = wavelength_A or (geom.get("wavelength_A") if isinstance(geom, dict) else None)
    if lam is None:
        raise ValueError("no wavelength: pass wavelength_A or set photon_energy/wavelength in .geom")
    if len(peaks) == 0:
        return np.empty((0, 3))
    q = _q_from_panels(peaks[:, 0], peaks[:, 1], _specs_from_geom_panels(panels), lam)
    return q[q_rows_ok(q)]
