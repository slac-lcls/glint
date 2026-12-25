"""Per-pixel lab coords from a CrystFEL `.geom`, as a drop-in for psana's `det.coords_x/y/z`.

WHY THIS EXISTS. psana's deployed geometry is often the UNREFINED starting calibration, while the
refinement that downstream processing actually trusts (btx / BayFAI / a CrystFEL refine) lives only
in a `.geom` and is never written back into psana's `*-end.data`. `--zdist` cannot paper over the
difference: it replaces Z, while X and Y still come from psana.

Measured on mfxx49820 r0016 -- pushing btx's OWN peak pixels through psana's `0-end.data` and
comparing to the `1/d` btx recorded for them:

    median |rel| 3.16 %,  max 22.6 %,  but mean rel +0.003 %

i.e. NOT a scale error (refitting one global ratio moved the median only 3.161 -> 3.138 %), and
signed per QUADRANT of the Epix10ka2M -- segments 0-3 and 12-15 one way, 4-11 the other, +-3-5 % --
which is exactly the per-quadrant term a detector refinement fits. That is enough to stop blind
indexing converging on the true cell.

CONVENTIONS, chosen so this is a true drop-in:
  * returns MICROMETRES (psana's unit), so `prep_geometry`'s 1e-6 still applies;
  * returns Z with psana's sign (negative, i.e. detector downstream), so `prep_geometry`'s
    `sign(nanmean(Zf))` and the `kin` it derives are unchanged. The `.geom`'s own z is per-panel
    `clen + coffset`, and `clen` is usually a DAQ path rather than a number -- `--zdist` remains the
    single source of truth for the distance, as it is on the psana path;
  * pixel (fs, ss) of a panel sits at `(corner + fs*fs_vec + ss*ss_vec) / res`, with corner in
    PIXELS and res in pixels/m (CrystFEL's convention);
  * panels are written into the flat data array through their `min_fs/min_ss`, which is the same
    (rows, cols) order psana's `calib` reshapes to -- so the result indexes identically.

X and Y are CrystFEL's lab frame, NOT psana's cframe=0, but Z has psana's sign, so pass 1's q is
CrystFEL's with z negated: q_pass1 = diag(1,1,-1) q_CrystFEL. For BLIND indexing that is harmless:
cell lengths and angles are invariant under it, and the mirror only swaps the enantiomorph. An
orientation indexed from that q is NOT a CrystFEL orientation, though: `orientation_to_crystfel`
converts it. glint_xtc --integrate does so before predicting (review finding s7-01: unconverted,
every predicted box landed on the observed pattern inverted through the beam centre). The
orientation-only stream is still written in the pass-1 frame, so do NOT feed its orientations to
`indexamajig --indexing=file` unconverted.
"""
from __future__ import annotations


import numpy as np

import sys
from pathlib import Path

try:                                                    # glint_xtc puts the repo root on sys.path; a bare import may not
    from glint.geom import _check_basis, _vec as _glint_vec
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from glint.geom import _check_basis, _vec as _glint_vec

# Sign of the detector Z that coords_from_geom returns: psana's (detector at NEGATIVE z), so that
# xtc_core.prep_geometry derives kin = [0, 0, sign(Z)] = -z from it. CrystFEL puts the detector at
# +z with the beam along +z; orientation_to_crystfel undoes the difference, and reads this constant
# so the two cannot disagree.
Z_SIGN = -1.0


def _vec(s):
    """'-0.999882x -0.000169y -0.015358z' -> (x, y, z); missing components are 0.

    glint.geom._vec, the parser pass 2 (lute_bridge) and the --peaks route use. This module had its own
    regex, which needed a coefficient: bare 'x' (the form GLINT's own stream header writes, `fs = x`)
    did not match and '-x' captured '-', so both came back as (0, 0, 0) and every pixel of the panel
    sat on its corner, with no error. An unreadable direction now raises a ValueError naming it."""
    return tuple(float(c) for c in _glint_vec(s))


def parse_geom(path):
    """-> {panel_name: {min_fs,max_fs,min_ss,max_ss,corner_x,corner_y,res,fs,ss,coffset}}."""
    panels, defaults = {}, {}
    for raw in open(path, errors="ignore"):
        line = raw.split(";")[0].strip()                 # ';' starts a comment
        if not line or "=" not in line:
            continue
        key, val = (x.strip() for x in line.split("=", 1))
        if "/" not in key:
            defaults[key] = val                          # file-level default (e.g. a global res)
            continue
        name, prop = key.rsplit("/", 1)
        p = panels.setdefault(name, {})
        if prop in ("fs", "ss"):
            p[prop] = _vec(val)
        else:
            try:
                p[prop] = float(val)
            except ValueError:
                p[prop] = val                            # e.g. clen = /LCLS/detector_1/EncoderValue
    for p in panels.values():                            # inherit file-level numeric defaults
        for k, v in defaults.items():
            if k not in p:
                try:
                    p[k] = float(v)
                except ValueError:
                    pass
    out = {k: v for k, v in panels.items() if "min_fs" in v and "corner_x" in v}
    for name, p in out.items():                          # a zero or parallel fs/ss basis has no pixels to place
        fsv, ssv = p.get("fs", (1.0, 0.0, 0.0)), p.get("ss", (0.0, 1.0, 0.0))
        _check_basis(name, fsv[0], fsv[1], ssv[0], ssv[1])
    return out


def coords_from_geom(path, shape, zdist):
    """CrystFEL `.geom` -> (Xf, Yf, Zf) flat arrays in MICROMETRES, sized for `shape` (nseg,H,W).

    Z is a constant -zdist (psana sign convention); see the module docstring for why the .geom's own
    clen/coffset is deliberately not used. Raises if the panel map does not tile `shape` exactly --
    a silent size or ordering mismatch is the failure mode this whole module exists to avoid."""
    panels = parse_geom(path)
    if not panels:
        raise ValueError(f"no panels with min_fs/corner_x parsed from {path}")
    nseg, H, W = shape
    n_rows = max(int(p["max_ss"]) for p in panels.values()) + 1
    n_cols = max(int(p["max_fs"]) for p in panels.values()) + 1
    if n_rows * n_cols != nseg * H * W:
        raise ValueError(
            f"{path} tiles {n_rows}x{n_cols} = {n_rows*n_cols} px, but the detector array is "
            f"{nseg}x{H}x{W} = {nseg*H*W}. The .geom does not describe this detector.")
    if n_cols != W:
        raise ValueError(f"{path} is {n_cols} px wide but the calib array is {W}; the panel map "
                         f"would be transposed against psana's row-major reshape.")

    X = np.full((n_rows, n_cols), np.nan)
    Y = np.full((n_rows, n_cols), np.nan)
    for name, p in panels.items():
        try:
            f0, f1 = int(p["min_fs"]), int(p["max_fs"])
            s0, s1 = int(p["min_ss"]), int(p["max_ss"])
            res = float(p["res"])
            fsv, ssv = p["fs"], p["ss"]
        except (KeyError, ValueError) as e:
            raise ValueError(f"panel {name} in {path} is missing a required key: {e}")
        ss, fs = np.meshgrid(np.arange(s1 - s0 + 1), np.arange(f1 - f0 + 1), indexing="ij")
        # corner is in PIXELS; divide the whole lot by res (px/m) -> metres, then 1e6 -> um
        X[s0:s1 + 1, f0:f1 + 1] = (p["corner_x"] + fs * fsv[0] + ss * ssv[0]) / res * 1e6
        Y[s0:s1 + 1, f0:f1 + 1] = (p["corner_y"] + fs * fsv[1] + ss * ssv[1]) / res * 1e6

    if np.isnan(X).any():
        raise ValueError(f"{path} leaves {int(np.isnan(X).sum())} pixels uncovered -- the panels do "
                         f"not tile the array")
    Zf = np.full(X.size, Z_SIGN * abs(zdist) * 1e6)      # psana sign convention, um
    return X.ravel(), Y.ravel(), Zf


def orientation_to_crystfel(M):
    """An orientation indexed from pass-1 q on the `--geom` route -> the same crystal in CrystFEL's
    lab frame, as a RIGHT-HANDED basis (columns = real-space axes, A).

    Pass 1 puts the detector at Z_SIGN*zdist and the beam along Z_SIGN, so its q is CrystFEL's with
    z multiplied by Z_SIGN: q_pass1 = S q_CrystFEL, S = diag(1, 1, Z_SIGN). A basis M fitted to it
    (q_pass1 . M[:, i] integer) therefore maps to S @ M in CrystFEL's frame. That map is a mirror
    when Z_SIGN = -1, so it flips the determinant; the result is negated when it comes out
    left-handed. -M spans the same lattice and predicts the same spot positions, so only the hkl
    labels change, to the right-handed setting -- whichever of M and -M the indexer returned."""
    M = np.asarray(M, float)
    Mc = np.diag([1.0, 1.0, Z_SIGN]) @ M
    return -Mc if np.linalg.det(Mc) < 0 else Mc
