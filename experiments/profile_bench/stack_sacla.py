"""SACLA Cheetah multi-event HDF5 (one /tag-N group per hit) -> a stacked (event, ss, fs) copy that
GLINT's --images route reads.

The copy is int16, one chunk per event, lzf-compressed: ~6.8 GB a run, ~265 GB for CXIDB 33
Dataset A. The pixels stay in ADU; CXIDB 33 is 10 ADU per photon, and
``glint --integrate --adu-per-photon 10`` converts them before integration.

    python stack_sacla.py RAW.h5 OUT.h5 [--geom RAW.geom]

Writes /entry_1/data_1/data (n, ss, fs) int16, /LCLS/photon_energy_eV (n,), /LCLS/tag (n,).

With --geom, a bad-pixel mask the geometry names (``mask`` read from ``mask_file``, or from RAW.h5
when there is no ``mask_file``) is copied into the stack at the same ``mask`` path, since GLINT's
peak finder reads the mask from the image file only. CrystFEL's rule decides which pixels are good
(every ``mask_good`` bit set, no ``mask_bad`` bit set); the copy stores ``mask_good`` on good pixels
and another value on bad ones, the equality GLINT applies, so it reads right under the deposit
geometry's own mask_good. The Snakefile's ``A.geom`` drops ``mask_file``, so peak finding and the
profile fit both read this copy. A mask the geometry names but that cannot
be read, or whose shape is not the frame's, is an error.

Why not a zero-copy virtual dataset (the first version of this script): read through h5py's
default chunk cache, HDF5 keeps every source frame it has touched open with its decompressed
chunk, ~14 MB per frame, ~17 GB for a 1217-frame run. Eight peak-finding jobs reached 82 GB.
"""
import argparse
import os

import h5py
import numpy as np


def geom_mask(geom, raw, shape):
    """(mask path, the array to store there, bad-pixel count) for the mask `geom` names, or None."""
    kv = {}
    with open(geom) as f:
        for ln in f:
            ln = ln.split(";", 1)[0].strip()
            if "=" in ln:
                k, v = (s.strip() for s in ln.split("=", 1))
                kv[k] = v
    panel = sorted(k for k in kv if "/" in k and k.split("/", 1)[1] in ("mask", "mask_file", "mask0_data", "mask0_file"))
    if panel or any(k.startswith("mask0_") or k.startswith("mask1_") for k in kv):
        raise SystemExit(f"{geom}: per-panel or numbered masks ({(panel or ['mask0_*'])[0]}) are not supported; "
                         "give one global mask / mask_file")
    if "mask" not in kv:
        if "mask_file" in kv:
            raise SystemExit(f"{geom}: mask_file without a mask path")
        return None
    path = kv["mask"]
    if "%" in path:
        raise SystemExit(f"{geom}: per-event mask path {path} is not supported")
    mfile = raw
    if "mask_file" in kv:
        cands = [kv["mask_file"], os.path.join(os.path.dirname(os.path.abspath(geom)), kv["mask_file"])]
        mfile = next((c for c in cands if os.path.exists(c)), None)
        if mfile is None:
            raise SystemExit(f"{geom}: mask_file {kv['mask_file']} not found (tried {', '.join(cands)})")
    with h5py.File(mfile, "r") as f:
        if path not in f:
            raise SystemExit(f"{geom}: mask {path} not in {mfile}")
        m = f[path][()]
    m = np.squeeze(m)
    if m.shape != tuple(shape):
        raise SystemExit(f"{geom}: mask {mfile}:{path} has shape {m.shape}, the frames {tuple(shape)}")
    mg, mb = (int(kv.get(k, "0"), 0) for k in ("mask_good", "mask_bad"))
    m = m.astype(np.int64)
    good = ((m & mg) == mg) & ((m & mb) == 0)
    bad_value = 0 if mg else 1
    return path, np.where(good, mg, bad_value).astype(np.uint8 if mg < 256 else np.int64), int((~good).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--geom", default=None, help="copy the bad-pixel mask this geometry names into the stack")
    a = ap.parse_args()
    src = os.path.abspath(a.raw)
    with h5py.File(src, "r") as f:
        tags = sorted((k for k in f if k.startswith("tag-")), key=lambda k: int(k[4:]))
        d0 = f[tags[0]]["data"]
        shape, dtype = d0.shape, d0.dtype
        mask = geom_mask(a.geom, src, shape) if a.geom else None
        eV = np.array([f[t]["photon_energy_ev"][()] for t in tags])
        g = h5py.File(a.out + ".part", "w")
        d = g.create_dataset("/entry_1/data_1/data", shape=(len(tags),) + shape, dtype=dtype,
                             chunks=(1,) + shape, compression="lzf")
        for i, t in enumerate(tags):
            d[i] = f[t]["data"][()]
        g["/LCLS/photon_energy_eV"] = eV
        g["/LCLS/tag"] = np.array([int(t[4:]) for t in tags])
        g.attrs["source"] = src
        if mask is not None:
            g[mask[0]] = mask[1]
        g.close()
    os.replace(a.out + ".part", a.out)
    print(f"{a.out}: {len(tags)} events from {src}, {eV.mean():.1f} eV mean"
          + (f", mask {mask[0]} with {mask[2]} bad pixels" if mask is not None else ""))


if __name__ == "__main__":
    main()
