"""GLINT from xtc, single command -- reads LCLS-I (xtc1/psana1) OR LCLS-II (xtc2/psana2).

    source /sdf/group/lcls/ds/ana/sw/conda1/manage/bin/psconda.sh
    conda activate ana-4.0.58-py3-minipytorch
    python glint_xtc.py --exp <exp> --run <run> --det jungfrau --zdist 0.246 -o out.stream   # xtc1
    python glint_xtc.py --exp <exp> --run <run> --zdist 0.246 --psana 2 -o out.stream         # xtc2

The two data eras are NOT symmetric, and the driver hides the difference:

  --psana 1 (LCLS-I, default): psana1 lives in the GLINT env alongside torch, so the reader runs
    IN-PROCESS -- one interpreter, no bridge. This is the bulk of existing data (MFX/CXI).
  --psana 2 (LCLS-II): psana2 needs numpy 2.3 and cannot co-import with torch, so the reader runs in
    conda2 via envbridge and only the q-vectors cross the pickle-free wire.

Both paths share the same peak-find + q core (xtc_core) and end at the same GLINT blind hybrid_index
-> CrystFEL .stream. The psana2 path uses envbridge, vendored in ./envbridge (from
slac-lcls/drp-benchmarks), so nothing extra needs installing.

The read and index halves are factored into read_qframes() / index_and_write() so glint_xtc_mpi.py can
run this same body sharded across MPI ranks; main() is just the single-process (rank 0 of 1) case.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # xtc_core sits beside this file
# ...and the repo root, so `import glint` works however this file is invoked. `python
# experiments/xtc_bridge/glint_xtc.py` puts THIS file's directory on sys.path, not the working
# directory, so glint_launch.sh's `cd` to the repo root does NOT make the package importable:
# the read and peak-find stages run fine (they only need xtc_core, which sits here) and the run
# then dies at the first `import glint` inside index_and_write, after all the expensive work.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import xtc_core


def build_parser():
    ap = argparse.ArgumentParser(description="GLINT from xtc (LCLS-I in-process / LCLS-II over envbridge)")
    ap.add_argument("--exp", default=os.environ.get("GLINT_EXP"), help="experiment id (default $GLINT_EXP)")
    ap.add_argument("--run", type=int, default=int(os.environ.get("GLINT_RUN", "0")))
    ap.add_argument("--det", default="jungfrau", help="psana detector name")
    ap.add_argument("--zdist", type=float, required=True,
                    help="sample-detector distance in m (REQUIRED: psana per-pixel Z is nominal)")
    ap.add_argument("--wavelength", type=float, default=0.0,
                    help="A; else per-event photon energy, which --integrate also predicts with")
    ap.add_argument("--energy-det", default="ebeamh")
    ap.add_argument("--min-peaks", type=int, default=6)
    ap.add_argument("--max-events", type=int, default=0, help="0 = all (global cap across ranks)")
    ap.add_argument("--psana", choices=("1", "2"), default="1",
                    help="1 = LCLS-I xtc1, read in-process (psana1 is in this env); "
                         "2 = LCLS-II xtc2, read in conda2 over envbridge. Default 1.")
    ap.add_argument("--reader-env", default="xpp_drp_gpu_311",
                    help="--psana 2 only: conda2 env with psana2 + cupy that does the peak-finding")
    ap.add_argument("--bridge-timeout", type=float, default=0.0,
                    help="--psana 2 only: seconds to wait for the reader to return, 0 = no limit "
                         "(default). The reader reads the whole run in one call, which can take "
                         "hours; a reader that crashes still ends the run with an error.")
    ap.add_argument("--gpu-calib", action="store_true",
                    help="calibrate on the GPU instead of det.calib (psana1 + Epix10ka only). "
                         "det.calib is 97.7%% of an event on this route; the device path reproduces "
                         "it exactly (0.000 ADU residual, identical hit set on mfxx49820 r0016) at "
                         "0.73-3.8 ms against 141 ms, and in pass 1 the frame never leaves the GPU. "
                         "Raises rather than falling back if the detector is not supported, so a "
                         "silent return to the slow path cannot be mistaken for a speedup.")
    ap.add_argument("--calib-dir", default=None,
                    help="psana calib-dir override (psana1 only). Use when psana would resolve a "
                         "different geometry than the one a trusted refinement was built on; --zdist "
                         "only replaces Z, so X/Y still come from whatever psana picks.")
    ap.add_argument("--geom", default=None,
                    help="CrystFEL .geom to take per-pixel X/Y from INSTEAD of psana (psana1 and psana2). "
                         "Use when the trusted geometry is a refinement that was never written back "
                         "into psana: on mfxx49820 r0016 psana's deployed 0-end.data is the "
                         "unrefined 2021 start, and against btx's refined r0016.geom it is off by a "
                         "median 3.16%% in |q|, signed per detector quadrant -- which no --zdist can "
                         "absorb, and which is enough to stop blind indexing finding the true cell. "
                         "On psana2 the alternative is calibconst's geometry, which is a placeholder "
                         "(\"EXPERIMENT any\", no module offsets or tilts) wherever no refinement was "
                         "deployed.")
    pf = ap.add_argument_group(
        "peak finder (PeakFinderV4)",
        "Defaults are calibrated on Epix10ka2M at MFX to match CrystFEL peakfinder8's hit rate; "
        "tune per detector. Too loose and blank frames become 'hits' -- PeakFinderV4's own library "
        "defaults (min-pix 1, no noise floor) pass 100% of frames.")
    pf.add_argument("--peakfinder", choices=("v4", "pf8", "pf8-panel"), default="v4",
                    help="v4 = local-annulus finder (default; needs no geometry). pf8 = the vendored "
                         "peakfinder8 over the WHOLE detector, seams masked -- radial-shell background, "
                         "the closer match to what PeakFinderSFX/CrystFEL run upstream, and the one to "
                         "use OFF-LINE when the xtc hit set must line up with a peakfinder8 reference. "
                         "pf8-panel = the same finder per panel: ~1/nseg the statistics per radial "
                         "shell, but panels are independent, which is what a latency-bound STREAMING "
                         "consumer wants. Both need a wavelength before the first frame (per-pixel q "
                         "is q(lambda)), so pass --wavelength when per-event photon energy is "
                         "unreliable.")
    pf.add_argument("--min-pix", type=int, default=xtc_core.PF_MIN_PIX,
                    help=f"min connected pixels per peak (default {xtc_core.PF_MIN_PIX})")
    pf.add_argument("--son-min", type=float, default=xtc_core.PF_SON_MIN,
                    help=f"min integrated peak SNR, V4 ONLY -- pf8 has no integrated-SNR cut "
                         f"(default {xtc_core.PF_SON_MIN})")
    pf.add_argument("--thr-high", type=float, default=xtc_core.PF_THR_HIGH,
                    help=f"seed SNR, V4 ONLY -- pf8's brightness cut is --pf8-min-snr "
                         f"(default {xtc_core.PF_THR_HIGH})")
    pf.add_argument("--thr-low", type=float, default=xtc_core.PF_THR_LOW,
                    help=f"component-extent SNR: v4 grow threshold, pf8 thr_snr "
                         f"(default {xtc_core.PF_THR_LOW})")
    pf.add_argument("--pf8-min-snr", type=float, default=xtc_core.PF8_MIN_SNR,
                    help=f"pf8 ONLY: min per-peak max-pixel SNR. Not tied to --thr-high; it stands "
                         f"in for the integrated-SNR cut pf8 lacks, and is sharp -- 10 turns this "
                         f"into a pass-through (default {xtc_core.PF8_MIN_SNR})")
    pf.add_argument("--pf8-thr-adu", type=float, default=xtc_core.PF8_THR_ADU,
                    help="pf8 ONLY: absolute ADU floor a pixel must clear to join a peak, on top of "
                         "the SNR test -- CrystFEL peakfinder8's --threshold (LUTE's FindPeaksSFX "
                         "amax_thr). Default off, as every shipped number was measured. Compare with "
                         "practitioner settings only with both set: their (floor, SNR) pair is one "
                         "gate.")
    ig = ap.add_argument_group(
        "integration (xtc route, psana1)",
        "Off by default, in which case the stream is ORIENTATION-ONLY: every reflection row carries "
        "I=0/sigma=0 and a merge of it produces zeros. --integrate adds a SECOND PASS that re-reads "
        "the indexed events, predicts their reflections from the recovered orientation and "
        "box-integrates, giving a stream partialator can merge. Needs --geom for the panel model. "
        "Each event is predicted at the wavelength pass 1 indexed it at (--wavelength, else that "
        "event's photon energy), and each chunk's photon_energy_eV records it. "
        "Costs roughly n_events*0.9ms + n_indexed*146ms, since only wanted events are calibrated.")
    ig.add_argument("--integrate", action="store_true",
                    help="second pass: predict + box-integrate, writing real I/sigma")
    ig.add_argument("--int-dmin", type=float, default=2.0,
                    help="resolution limit for prediction, A (default 2.0)")
    ig.add_argument("--int-tol", type=float, default=0.006,
                    help="Ewald excitation-error half-width, 1/A (default 0.006)")
    ig.add_argument("--bg-mode", choices=("clipmean", "median", "mean"), default="clipmean",
                    help="annulus background estimator: clipmean (default), median (pre-glint#131 "
                         "behaviour, for reproducing older intensities), mean (diagnostic)")
    ap.add_argument("--cell", nargs="+", metavar="V",
                    help='known cell "a b c al be ga" (skip consensus); omit for fully-blind')
    ap.add_argument("--nbest", type=int, default=3)
    ap.add_argument("-o", "--out", default="glint_xtc.stream")
    return ap


def read_qframes(args, rank=0, nranks=1, verbose=True):
    """Read + peak-find one event shard (rank of nranks; default the whole run) -> the reader's dict
    {qframes, events, n_events, n_sent, n_skipped_wl}, plus the per-frame wavelengths `lams` on the
    psana1 route. Dispatches xtc1 in-process vs xtc2 over the bridge; identical q-core either way."""
    pf_kw = dict(min_pix=args.min_pix, son_min=args.son_min, pf8_min_snr=args.pf8_min_snr,
                 pf8_thr_adu=args.pf8_thr_adu,
                 thr_high=args.thr_high, thr_low=args.thr_low, peakfinder=args.peakfinder)
    if args.psana == "1":
        # LCLS-I: psana1 is in THIS env with torch -- read in-process, no bridge.
        import xtc_qreader_psana1
        if verbose:
            print(f"peak-finding {args.exp} run {args.run} in-process (psana1)"
                  f"{' with GPU calibration' if args.gpu_calib else ''} ...", flush=True)
        return xtc_qreader_psana1.run_to_qframes_psana1(
            args.exp, args.run, args.det, args.zdist, args.wavelength,
            args.min_peaks, args.max_events, rank, nranks, args.calib_dir, args.geom,
            gpu_calib=args.gpu_calib, **pf_kw)
    # LCLS-II: psana2 cannot co-import with torch -- read in conda2 over the bridge.
    if args.gpu_calib:
        # The psana2 reader runs in a conda2 env over envbridge, and only the peak COORDINATES cross
        # back. Device calibration there would have to live on the far side of the bridge, in that
        # env's cupy, which is a different piece of work than this flag.
        sys.exit("--gpu-calib is psana1-only so far (the psana2 reader runs over envbridge in conda2)")
    import envbridge          # vendored next to this script (./envbridge)
    # the conda2 worker must import xtc_qreader (this dir); it loads peakfinder_v4 by file path,
    # so the glint package need not be importable there.
    bridge_dir = str(Path(__file__).resolve().parent)
    reader_env = envbridge.Env.conda(args.reader_env, stack="conda2", pythonpath=[bridge_dir])
    if verbose:
        print(f"peak-finding {args.exp} run {args.run} in conda2 env {args.reader_env} (psana2) ...", flush=True)
    if args.calib_dir:
        sys.exit("--calib-dir is psana1-only (psana2 takes its calibration from calibconst; use "
                 "--geom to override the geometry)")
    geom = str(Path(args.geom).resolve()) if args.geom else None   # the worker's cwd is not ours
    # The activation keeps envbridge's 120 s limit; the call itself is bounded only by
    # --bridge-timeout, because one call reads the whole run (a 120 s cap ended any longer run).
    call_timeout = args.bridge_timeout if args.bridge_timeout > 0 else None
    with envbridge.Worker(reader_env, call_timeout=call_timeout) as w:
        return w.call(
            "xtc_qreader:run_to_qframes",
            args.exp, args.run, args.det, args.zdist, args.wavelength, args.energy_det,
            args.min_peaks, args.max_events, rank, nranks, args.peakfinder,
            args.min_pix, args.son_min, args.thr_high, args.thr_low, args.pf8_min_snr,
            geom, args.pf8_thr_adu)


def stream_geometry(geom_text, zdist):
    """Return the stream geometry with every panel on the plane used to build pass-1 q.

    Pass 1 replaces each pixel's Z with --zdist, so the exported geometry must not retain per-panel
    coffsets, z components in panel vectors, or a path-valued camera length from the source .geom.
    """
    if geom_text is None:
        return None
    lines = []
    has_clen = False
    for raw in geom_text.splitlines():
        line, sep, comment = raw.partition(";")
        if "=" in line:
            key, _ = line.split("=", 1)
            prop = key.strip().rsplit("/", 1)[-1]
            if prop == "clen":
                line = f"{key}= {float(zdist):.12g}"
                has_clen |= key.strip() == "clen"
            elif prop == "coffset":
                line = f"{key}= 0"
            elif prop in ("fs", "ss"):
                prefix, direction = line.split("=", 1)
                direction = re.sub(
                    r"[+-]?\s*(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)?\s*z",
                    " +0z", direction)
                line = prefix + "=" + direction
        lines.append(line + (sep + comment if sep else ""))
    if not has_clen:
        lines.append(f"clen = {float(zdist):.12g}")
    return "\n".join(lines) + "\n"


def stream_records(results, out, geom_text, zdist=None, wavelength=0.0):
    """hybrid_index results -> write_stream records that a strict score can be computed from.

    Two things the plain records lacked:
      * the OBSERVED peaks: the reader's per-frame `peaks` ([fs, ss, intensity] in the .geom's slab
        coordinates, row for row with its q), matched to each result by event, plus |q|. Without them
        every chunk said num_peaks = 0 and only same_lattice could be checked;
      * on the --geom route, the orientation in CrystFEL's frame. Pass 1 builds q with the detector
        at Z_SIGN*zdist (geom_coords), so M fits q_pass1 = S q_CrystFEL and the crystal is
        orientation_to_crystfel(M) in the frame a reader of these peaks and this .geom uses -- the
        conversion the --integrate route already makes. When that flips M's sign the hkl labels
        flip with it, so q_CrystFEL . M_written = hkl still holds row for row;
      * per-event photon energy and the run distance, so a reader reconstructs q at the same
        wavelength and plane pass 1 used.
    A reader without `peaks` (an older bridge worker) still gets a valid stream, without peak lists."""
    peaks = out.get("peaks")
    lams = out.get("lams")
    if lams is not None and len(lams) != len(out["qframes"]):
        raise ValueError(f"reader returned {len(lams)} wavelengths for {len(out['qframes'])} q-frames")
    if peaks is not None and len(peaks) != len(out["qframes"]):
        raise ValueError(f"reader returned {len(peaks)} peak lists for {len(out['qframes'])} q-frames")
    by_event = {}
    for i, (e, q) in enumerate(zip(out["events"], out["qframes"])):
        by_event[int(e)] = {
            "peaks": np.asarray(peaks[i], float) if peaks is not None else None,
            "invd": np.linalg.norm(np.asarray(q, float), axis=1),
            "lam": float(lams[i]) if lams is not None else float(wavelength or 0.0),
        }
    recs = []
    for r in results:
        r = dict(r)
        hit = by_event.get(int(r.get("event", -1)))
        if hit is not None:
            if geom_text and hit["peaks"] is not None and len(hit["peaks"]) == len(hit["invd"]):
                r["peaks"], r["peaks_invd"] = hit["peaks"], hit["invd"]
            if zdist is not None:
                r["clen_m"] = float(zdist)
            if hit["lam"] > 0:
                r["photon_eV"] = xtc_core.HC_EV_A / hit["lam"]
        if geom_text and r.get("M") is not None:
            import geom_coords
            M = np.asarray(r["M"], float)
            Mc = geom_coords.orientation_to_crystfel(M)
            # orientation_to_crystfel returns S@M or -(S@M); the second relabels every hkl to -hkl
            flipped = np.allclose(Mc, -np.diag([1.0, 1.0, geom_coords.Z_SIGN]) @ M)
            r["M"] = Mc
            if flipped and r.get("hkl") is not None:
                r["hkl"] = -np.asarray(r["hkl"])
        recs.append(r)
    return recs


def index_and_write(out, args, out_path, report=True, vote=None):
    """Index the reader's q-frames (blind, or --cell known) in conda1/torch and write a CrystFEL
    .stream. Always writes a valid (possibly header-only) stream so an empty shard still produces a
    mergeable part. Returns (results, stats, n_indexed).

    `vote` is hybrid_index's: the MPI wrapper passes it so that a blind run takes one vote over all ranks. It is
    a collective call there, so a blind shard with no frames calls it too, with no hypotheses and 0 frames."""
    from glint.stream import write_stream
    # The .geom is optional on this route (psana's own pixel coords are the fallback), but when one
    # was given it must reach the writer -- without a geometry block CrystFEL cannot open the file.
    geom_text = open(args.geom).read() if getattr(args, "geom", None) else None
    frames = [np.asarray(q, float) for q in out["qframes"]]
    if not frames:
        if vote is not None and not args.cell:
            vote([], 0)
        # Both passes put the detector on one plane at --zdist (integrate_and_write, DISTANCE), so the
        # header says so on either route: the raw .geom's clen/coffset describe a different plane.
        geom_text = stream_geometry(geom_text, args.zdist)
        n_idx = write_stream([], out_path, geom_text=geom_text)   # header-only, valid empty stream
        return None, None, n_idx
    from glint.hybrid_stream import hybrid_index, _report
    Mc_known = None
    if args.cell:
        from glint.lattice import cell_to_Ar
        Mc_known = cell_to_Ar(*[float(x) for x in " ".join(args.cell).split()])
    images = [{"image": f"xtc://{args.exp}_r{args.run}", "event": e} for e in out["events"]]
    results, stats = hybrid_index(frames, images, Mc_known=Mc_known, nbest=args.nbest, vote=vote)
    if getattr(args, "integrate", False):
        # Pass 2 must predict each event at the wavelength pass 1 built its q with. The psana1 reader
        # returns those as `lams`, aligned with `events`; a reader without them leaves the map empty
        # and integrate_and_write then needs --wavelength (it refuses rather than predict at 0).
        lams = out.get("lams")
        if lams is not None and len(lams) != len(out["events"]):
            raise ValueError(f"reader returned {len(lams)} wavelengths for {len(out['events'])} events")
        lam_by_event = dict(zip((int(e) for e in out["events"]), lams or ()))
        n_idx = integrate_and_write(results, args, out_path, report=report, lam_by_event=lam_by_event)
    else:
        export_geom = stream_geometry(geom_text, args.zdist)
        n_idx = write_stream(stream_records(results, out, export_geom, args.zdist, args.wavelength),
                             out_path, geom_text=export_geom)
    if report:
        _report(stats, out_path)
    return results, stats, n_idx


def integrate_and_write(results, args, out_path, report=True, lam_by_event=None):
    """PASS 2: re-read the indexed events, predict their reflections and box-integrate, then write a
    stream with REAL I/sigma that partialator can merge.

    Without this the stream is orientation-only: `glint/stream.py` writes every reflection row as
    `h k l 0.00 0.00 ...`, so only the Miller indices are real and a merge of it produces zeros.

    REQUIRES --geom. Prediction projects q onto named CrystFEL panels (corner, fs/ss basis, res),
    and psana's per-pixel coordinates do not carry that panel model -- they are positions, not a
    tiling. The frame is handed over reshaped to the (nseg*H, W) slab a .geom addresses.

    DISTANCE: --zdist is the WHOLE sample-detector distance, and both passes put the detector on
    one plane at --zdist; the .geom's clen/coffset enters neither. Pass 1
    (geom_coords.coords_from_geom) stamps -zdist on every pixel. project_q puts each panel at
    clen_m + coffset, so pass 2 zeroes the parsed panels' coffset before handing it --zdist. It used
    to keep it, which counted the offset twice: on mfxx49820 r0016 (r0016.geom coffset -0.1376 m,
    --zdist 0.102973 m) the plane sat at z = -0.0346 m and every box landed at -0.336x its true lab
    position, so 3% of btx's observed peaks had a box within 3 px, 20% with the offset dropped
    (main's unconverted orientation: 4%). The panel corners and fs/ss vectors still come from two
    different parsers: geom_coords.parse_geom in pass 1, glint.lute_bridge.parse_geom here. They
    agree on r0016.geom, but lute_bridge._vec misreads exponent notation ('+1.2e-05y' -> -5.0),
    so a .geom written that way gets different panel vectors in the two passes.

    WAVELENGTH: each event is predicted at the one pass 1 indexed it at -- `--wavelength` when given,
    else `lam_by_event[event]`, the per-event photon energy the reader returns. This used to be
    `args.wavelength` alone, whose default is 0.0: predict_spots then gated on a plane instead of
    the Ewald sphere and projected every reflection onto the beam centre, so a central-hole detector
    got a header-only stream and a beam-covering one got every row on the direct beam, both with
    exit 0 (review finding s7-03). An indexed event with no wavelength now stops the run before the
    re-read. Each chunk's photon_energy_eV is that event's own value.

    FRAME: pass 1 indexed q built with psana's Z sign (detector and beam along -z), which is
    CrystFEL's frame mirrored in z; predict_spots works in CrystFEL's (+z). Each orientation goes
    through geom_coords.orientation_to_crystfel first, and that converted basis is also what the
    chunk's cell lines carry, so they agree with its fs/ss. Unconverted, every box landed on the
    observed pattern inverted through the beam centre and integrated background (review s7-01).
    """
    from glint.lute_bridge import parse_geom
    from glint.predict import predict_spots, integrate_spots, write_stream_integrated
    import geom_coords
    import xtc_qreader_psana1 as rd

    if not args.geom:
        sys.exit("--integrate on the xtc route needs --geom: prediction projects onto CrystFEL "
                 "panels, which psana per-pixel coords do not define. Either pass the .geom the "
                 "reference geometry lives in, or drop --integrate for an orientation-only stream.")
    if args.psana != "1":
        sys.exit("--integrate is wired on the psana1 (xtc1) route only so far")

    panels, _glob = parse_geom(args.geom)
    panels = [dict(p, coffset=0.0) for p in panels]    # one plane at --zdist, as pass 1 (DISTANCE)
    by_event = {int(r["event"]): r for r in results if r.get("M") is not None}
    if not by_event:
        return write_stream_integrated([], out_path, geom_text=stream_geometry(open(args.geom).read(), args.zdist))

    # The same precedence pass 1 used (xtc_qreader_psana1: `wavelength or per-event`), checked for
    # every indexed event BEFORE the re-read, so a missing one costs nothing and is never a 0.0.
    lam_by_event = lam_by_event or {}
    lams = {}
    for ev in by_event:
        lam = args.wavelength or lam_by_event.get(ev)
        lams[ev] = float(lam) if lam is not None and np.isfinite(lam) and lam > 0 else None
    missing = sorted(ev for ev, lam in lams.items() if lam is None)
    if missing:
        sys.exit(f"--integrate: no wavelength for {len(missing)} of {len(by_event)} indexed events "
                 f"(first: {missing[:5]}). Pass 2 predicts each event at the wavelength pass 1 "
                 f"indexed it at -- --wavelength, else that event's photon energy -- and none reached "
                 f"pass 2 for these. Pass --wavelength, or use a reader that returns per-event 'lams'.")

    if report:
        print(f"  integrating {len(by_event)} indexed frames (pass 2: re-read + predict + box-sum)",
              flush=True)
    out = []
    for ev, frame in rd.frames_for_events(args.exp, args.run, args.det, by_event,
                                          calib_dir=args.calib_dir, max_events=args.max_events,
                                          gpu_calib=args.gpu_calib):
        r = by_event[ev]
        lam = lams[ev]
        M = geom_coords.orientation_to_crystfel(r["M"])     # pass-1 frame -> CrystFEL's (s7-01)
        pred = predict_spots(M, panels, args.zdist, lam,
                             dmin=args.int_dmin, tol=args.int_tol)
        if not len(pred):
            continue
        I, sig, peak, bg = integrate_spots(frame, pred, bg_mode=args.bg_mode)
        out.append({"image": r["image"], "event": ev, "M": M,
                    "pred": pred, "I": I, "sigma": sig, "peak": peak, "bg": bg,
                    "photon_eV": xtc_core.HC_EV_A / lam})

    # Every chunk carries its own photon_eV; this run-level value is only the writer's fallback.
    lam_run = args.wavelength or float(np.median(list(lams.values())))
    # predict_spots tags each reflection with its index into `panels`; the writer names the row by it
    # (partialator keys per-panel geometry off that column). Without the map every row says 'p0'.
    # The header is the plane pass 2 predicted on: clen = --zdist, coffset 0, no z in fs/ss. The raw .geom
    # (r0016.geom: coffset -0.1376 m) put a reader's detector at clen + coffset, not where the rows were
    # predicted and integrated; the orientation-only route already exported stream_geometry.
    n = write_stream_integrated(out, out_path, geom_text=stream_geometry(open(args.geom).read(), args.zdist),
                                clen_m=args.zdist, photon_eV=xtc_core.HC_EV_A / lam_run,
                                panel_names=[p["name"] for p in panels])
    if report:
        print(f"  wrote {n} integrated chunks -> {out_path}", flush=True)
    return n


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.exp:
        sys.exit("set --exp or GLINT_EXP (the beamtime id is not committed -- see README_beamtime.md)")

    out = read_qframes(args)
    print(f"  {out['n_sent']} frames with >= {args.min_peaks} peaks "
          f"({out['n_events']} events, {out['n_skipped_wl']} skipped no-wavelength)", flush=True)
    if not out["qframes"]:
        sys.exit("no frames with enough peaks -- nothing to index")
    index_and_write(out, args, args.out)


if __name__ == "__main__":
    main()
