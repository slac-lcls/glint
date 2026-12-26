"""GLINT command-line indexer -- the productized LUTE/LCLS entry point.

Fully-blind GPU SFX indexing: peaks (+ geometry) -> consensus cell -> CrystFEL .stream, a
drop-in for the existing CrystFEL/partialator flow. Two input modes:

  # what LUTE/peakfinder8 emits: a CrystFEL peak-search stream + a .geom
  python glint_cli.py --peaks peaks.stream --geom detector.geom -o indexed.stream

  # pre-bridged reciprocal q-vectors (FRAME blocks, 3 cols, 1/A)
  python glint_cli.py --qframes frames.txt -o indexed.stream

Options: --cell "a b c al be ga" (skip consensus, rescue against this cell) ; -N limit ;
--min-peaks (default 6) ; --device cpu|auto (cpu forces CUDA off for the fallback path).
"""
import os, sys, argparse
import numpy as np


def _lattice_type_from_lattice_code(lattice_code):
    """Bravais code -> lattice_type, or None when the code asserts no symmetry.

    ``aP`` is CrystFEL's placeholder for "unconstrained", which is also what --tofile writes when
    the flag is absent -- so it must NOT be read back as a claim that the crystal is triclinic.
    Doing so set laue="-1" on every integrated frame, and "-1" is one of the classes
    ``standardize_axes`` leaves exactly as handed in: the per-frame setting the merge depends on
    was silently switched off, and it was off by default (glint#185). No code and ``aP`` both mean
    "no class", which takes the length rule instead."""
    c = str(lattice_code or "").strip().lower()
    if c in ("", "ap"):
        return None
    if c.startswith("hr"):
        return "rhombohedral"
    return {"a": "triclinic", "m": "monoclinic", "o": "orthorhombic",
            "t": "tetragonal", "h": "hexagonal", "c": "cubic"}.get(c[:1])


_EVENT_AXIS = {"auto": None, "event": True, "panel": False}     # the CLI choice -> event_axis=


def _sparse_only_flags(args, ap):
    """The options this run set that only the sparse front end (hybrid_index) reads. dense_index takes
    none of them -- no cell, no N-best list, no cascade, no escalation -- so a run that goes dense must
    say so rather than look as though it honoured them (review s8-04). --nbest and --select count only
    when moved off their defaults, so a wrapper that always passes the default (LUTE) is not flagged."""
    used = []
    if args.cell:
        used.append("--cell")
    if args.nbest != ap.get_default("nbest"):
        used.append(f"--nbest {args.nbest}")
    if args.select != ap.get_default("select"):
        used.append(f"--select {args.select}")
    if args.rescue != ap.get_default("rescue"):
        used.append(f"--rescue {args.rescue}")
    if args.escalate:
        used.append("--escalate")
    if args.cascade:
        used.append("--cascade")
    return used


def _num(v, default):
    """float(v), or ``default`` when v is absent or not a number. An HDF5 path such as
    ``/LCLS/photon_energy_eV`` is the per-shot form of a .geom energy or distance."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _stream_photon_eV(wavelength_A, geom_energy, geom_wavelength_A=None):
    """The run-level ``photon_energy_eV`` an integrated stream is stamped with: the energy its spots
    were PREDICTED at. --wavelength overrides the .geom for indexing and for prediction, so it does
    here too. Without it: a literal .geom photon_energy (as before), then the .geom's literal
    wavelength, and only then the 9392.7 placeholder."""
    from glint.lute_bridge import HC_EV_A
    if wavelength_A:
        return HC_EV_A / wavelength_A
    e = _num(geom_energy, None)
    if e is not None:
        return e
    if geom_wavelength_A:
        return HC_EV_A / geom_wavelength_A
    return 9392.7


def _load_frames(args):
    """Return (frames [list of (N,3) q in 1/A], images [list of {image,event}, and clen_m [m] with --images or --peaks])."""
    from glint.geom import clean_frames, parse_geom, read_crystfel_peaks, peaks_to_q
    if args.qframes:
        from glint.glint_fast import load
        frames = [np.asarray(q, float) for q in load(args.qframes)]
        images = [{"image": os.path.basename(args.qframes), "event": i} for i in range(len(frames))]
    elif args.images:
        from glint.lute_bridge import frames_from_cxi
        rf = None
        if getattr(args, "ring_focus", False):
            cv = " ".join(args.cell).split() if args.cell else []
            if len(cv) < 6:
                sys.exit("error: --ring-focus needs --cell \"a b c al be ga\"")
            rf = ([float(v) for v in cv[:6]], args.ring_qlow)
        # The event-axis override reaches the peak finder too: the layout decision that picks what one event is
        # must be the one --integrate makes on the same file (glint#148)
        frames, images = frames_from_cxi(args.images, args.geom, wavelength_A=args.wavelength,
                                         n=args.N, min_peaks=args.min_peaks, data_key=args.data_path,
                                         peakfinder=args.peakfinder, top_n=args.top_peaks, ring_focus=rf,
                                         per_panel=getattr(args, "per_panel_finder", False),
                                         event_axis=_EVENT_AXIS[getattr(args, "event_axis", "auto")])
    else:
        geom = parse_geom(args.geom)
        if geom["wavelength_A"] is None and args.wavelength is None:
            sys.exit("error: no wavelength in .geom; pass --wavelength <A>")
        chunks = read_crystfel_peaks(args.peaks)
        frames, images = [], []
        for ch in chunks:
            frames.append(peaks_to_q(ch["peaks"], geom, wavelength_A=args.wavelength))
            images.append({"image": ch["image"] or "glint.cxi", "event": ch["event"]})
        if images:                                               # the distance every frame was indexed at
            from glint.geom import _panel_z
            from glint.predict import _common_clen_m
            clen = _common_clen_m(geom["panels"], geom.get("global", {}))
            for name, p in geom["panels"].items():               # blank frames too. Not panels_from_geom: it needs min_fs etc.
                _panel_z(name, p)
            images = [{**im, "clen_m": clen} for im in images]
    # Every route, --qframes included: drop NaN/inf and zero-length rows before --min-peaks counts them
    # (glint.geom.q_rows_ok). --images and --peaks already did; a clean frame is the same object.
    frames = clean_frames(frames)
    keep = [(q, im) for q, im in zip(frames, images) if len(q) >= args.min_peaks]
    if args.N:
        keep = keep[:args.N]
    return [q for q, _ in keep], [im for _, im in keep]


def main():
    ap = argparse.ArgumentParser(prog="glint", description="Blind GPU SFX indexer -> CrystFEL .stream")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--peaks", help="CrystFEL peak-search stream (needs --geom)")
    src.add_argument("--images", help="raw detector .cxi; GLINT peak-finds it (see --peakfinder) then indexes "
                                      "-- no separate peak-finding step (needs --geom). On this route v4/pf9 "
                                      "peak-finding and --integrate run on the host (numpy/scipy), not the GPU")
    src.add_argument("--qframes", help="pre-bridged q-vector FRAME blocks (1/A)")
    ap.add_argument("--geom", help="CrystFEL .geom (with --peaks or --images)")
    ap.add_argument("--wavelength", type=float,
                    help="wavelength in A (overrides .geom): used for indexing, for --integrate's spot "
                         "prediction and for the integrated stream's photon_energy_eV")
    ap.add_argument("--cell", nargs="+", metavar="V",
                    help='known cell (skip consensus): one quoted string "a b c al be ga" OR six '
                         'space-separated values a b c al be ga (both accepted, e.g. for LUTE which '
                         'splits the field into separate argv tokens). Sparse front end only: --mode '
                         'dense refuses it, and --mode auto takes the sparse front end when it is given')
    ap.add_argument("-N", type=int, default=0, help="limit to first N frames")
    ap.add_argument("--min-peaks", type=int, default=6, help="skip frames with fewer peaks")
    ap.add_argument("--peakfinder", choices=("v4", "pf9", "pf8", "stored"), default="v4",
                    help="with --images: 'v4'/'pf9' self peak-find the images; 'stored' reuses the .cxi's own "
                         "peakfinder8/Cheetah peaks (/entry_1/result_1, no redundant peak-find); 'pf8' TBD")
    ap.add_argument("--top-peaks", type=int, default=0,
                    help="with --images: keep only the N strongest peaks/frame (0=all; guards over-finding)")
    ap.add_argument("--per-panel-finder", action="store_true",
                    help="with --images on a multi-panel slab: one peak finder per panel rectangle, so no "
                         "background ring or local-max window reaches across a panel seam (slower: a fixed "
                         "cost per panel)")
    ap.add_argument("--ring-focus", action="store_true",
                    help="with --images + --cell: search only the cell's powder-ring annuli (low-order shells, "
                         "|q|<=--ring-qlow) -- a known-cell scan / blank-veto throughput lever")
    ap.add_argument("--ring-qlow", type=float, default=0.15,
                    help="--ring-focus low-order shell cutoff in 1/A (default 0.15 ~ d>6.7 A)")
    ap.add_argument("--device", choices=("auto", "cpu"), default="auto")
    ap.add_argument("--nbest", type=int, default=3,
                    help="sparse mode: keep N-best cell hypotheses/frame for consensus (1 = top-1 only)")
    ap.add_argument("--mode", choices=("auto", "sparse", "dense"), default="auto",
                    help="front end: sparse=nbest+consensus (SFX stills); dense=local-cluster FFT "
                         "(rotation clouds, self-indexing); auto=pick by median rlp count (default). dense "
                         "reads none of --cell, --nbest, --select, --escalate, --cascade: an explicit "
                         "--mode dense refuses them; auto goes sparse when --cell is given and warns on "
                         "stderr about the others when it picks dense")
    ap.add_argument("--cascade", metavar="DRIVER",
                    help="sparse mode: optional external cell-given indexer binary (e.g. ffbidx/xgandalf driver) to "
                         "fall back on for frames left unindexed; must use the FRAME-in / basis-out protocol")
    ap.add_argument("--escalate", action="store_true",
                    help="sparse mode: give frames that still fail the observable gate a deeper known-cell search, "
                         "accepted only if the fit beats all 32 of its own azimuth-scrambled copies (sequential "
                         "null, ~8 searches per missed frame). Off by default")
    ap.add_argument("--rescue", choices=("frame", "batch"), default="frame",
                    help="sparse mode: how the frames the blind search missed get their known-cell search. frame = "
                         "one frame at a time (default); batch = all of them in GPU batches, faster on a run with "
                         "many missed frames. The two index about the same number of frames, not exactly the same "
                         "ones. Not with --select matched")
    ap.add_argument("--select", choices=("first", "matched"), default="first",
                    help="sparse mode: which consensus-consistent candidate a frame keeps. first = the first N-best "
                         "cell, the known-cell search only if there is none (default); matched = the known-cell search "
                         "on every frame, keep whichever candidate matches the most peaks")
    ap.add_argument("--gate", choices=("none", "strict", "floor"), default="none",
                    help="what a frame must satisfy to be WRITTEN as a crystal. none (default): every registration, "
                         "as before -- with --cell that is nearly every frame, since a known-cell search always "
                         "returns the asked-for cell. strict: >= 10 peaks and >= 25%% of the frame's peaks matched "
                         "(the paper's scoring bar); a failing frame is written as unindexed and is skipped by "
                         "--integrate and --tofile. Not null-calibrated: on cxidb-17 it writes about 1 in 4 lattice-free "
                         "frames below 60 peaks. "
                         "floor: strict plus a per-peak-count chance floor (needs --floor)")
    ap.add_argument("--floor", metavar="NAME|a,b[,c]",
                    help="with --gate floor: keep a frame of n peaks only if its matched count is >= a*n + b + "
                         "c*sqrt(n). NAME picks a calibration fitted on one dataset -- 'cxidb17' (cxidb-17 lysozyme, "
                         "pf8 peaks, --cell 79 79 38 90 90 90) -- and is only valid for data like it; on other data "
                         "re-fit with experiments/cli_gate_null.py and pass the numbers")
    ap.add_argument("--integrate", action="store_true",
                    help="native predict+integrate -> a stream with REAL I/sigma, self-contained (no CrystFEL). "
                         "With --images the frames are read straight from the stacked .cxi by event; with --peaks "
                         "supply the per-frame image files via --image-dir. For the best (refined) merge use --tofile")
    ap.add_argument("--image-dir", default=".", help="base directory for per-file frame images (--integrate with --peaks)")
    ap.add_argument("--data-path", help="HDF5 dataset path of the frame images (overrides the .geom "
                    "'data =' key; default: the .geom key, else /data/data with --peaks, "
                    "/entry_1/data_1/data with --images)")
    ap.add_argument("--int-dmin", type=float, default=2.0, help="--integrate resolution limit in A (default 2.0)")
    ap.add_argument("--int-tol", type=float, default=0.006,
                    help="--integrate Ewald excitation-error gate in 1/A (stills partiality window; default 0.006)")
    # Every route that reads image pixels faces the layout question: --peaks --integrate through
    # integrate_frames/_load_image, --images --integrate through integrate_cxi, and the --images peak
    # finder (frames_from_cxi), all through the same decision (predict._leading_axis_is_events, glint#148).
    ap.add_argument("--event-axis", choices=("auto", "event", "panel"), default="auto",
                    help="what the leading axis of a 3-D image dataset means. "
                         "auto (default) asks the file's per-event metadata and refuses to guess "
                         "when a multi-panel geometry makes it ambiguous; event|panel say so "
                         "outright (glint#136). Applies to --images peak finding and to --integrate "
                         "on both the --peaks and the --images route")
    # The escape hatch for glint#131. Without it "median" is reachable only from Python, which makes
    # every intensity GLINT produced before that change irreproducible through the shipped routes.
    ap.add_argument("--bg-mode", choices=("clipmean", "median", "mean"), default="clipmean",
                    help="--integrate annulus background estimator: clipmean (default, MAD-clipped "
                         "mean), median (what shipped before glint#131 -- use it to reproduce "
                         "pre-#131 intensities), mean (unbiased but not robust; diagnostic)")
    ap.add_argument("--integrator", choices=("box", "profile"), default="box",
                    help="--integrate method: box (default; box sum minus annulus background) or profile "
                         "(the laue-dials Poisson profile fit: elliptical Gaussian profiles pooled from each "
                         "spot's k nearest strong neighbours, batched on the GPU; glint.profile_integrate)")
    ap.add_argument("--adu-per-photon", type=float, default=None,
                    help="--integrate: detector gain; frames are divided by it before integration so I and "
                         "sigma are in photons (both integrators assume Poisson counts). Default: none")
    ap.add_argument("--profile-radius", type=int, default=None,
                    help="--integrator profile: window radius in px (default: per frame, half the 20th "
                         "percentile of nearest-neighbour prediction spacing, as laue-dials)")
    ap.add_argument("--profile-knn", type=int, default=5,
                    help="--integrator profile: strong neighbours pooled per profile (default 5)")
    ap.add_argument("--profile-maxiter", type=int, default=2,
                    help="--integrator profile: fit iterations (default 2)")
    ap.add_argument("--profile-batch", type=int, default=1,
                    help="--integrator profile: frames per device batch (default 1; ~8 is faster on a "
                         "large GPU, at ~0.27 GB a frame)")
    ap.add_argument("--tofile", metavar="SOL",
                    help="WRITE a CrystFEL --indexing=file solution file (the refined-merge handoff): "
                         "run 'indexamajig --indexing=file --fromfile-input-file=SOL --tolerance=10,10,10,3' "
                         "so CrystFEL refines+integrates the GLINT orientations (best merge)")
    # Was --fromfile, which named the flag after CrystFEL's READER (--fromfile-input-file) even though
    # GLINT is the WRITER -- so it read backwards from this side. Kept working, hidden from --help.
    ap.add_argument("--fromfile", metavar="SOL", help=argparse.SUPPRESS)
    ap.add_argument("--lattice",
                    help="Bravais lattice code (e.g. tPc tetragonal, oP orthorhombic). Labels the "
                         "--tofile solution file, and with --images --integrate also names the Laue "
                         "class the per-frame axis setting is standardized under. Default and 'aP' "
                         "both mean unconstrained: the file is labelled aP. The solution file's axis "
                         "setting: tetragonal/orthorhombic/hexagonal codes get the standard setting "
                         "(unique axis c); every other code (aP, monoclinic, hR) gets the setting of "
                         "--cell when it is given, else the one decided by axis lengths alone")
    ap.add_argument("-o", "--out", default="glint.stream")
    args = ap.parse_args()
    if args.rescue == "batch" and args.select == "matched":
        ap.error("--rescue batch cannot be combined with --select matched, which runs its own known-cell search "
                 "on every frame")
    if (args.peaks or args.images) and not args.geom:
        ap.error("--peaks/--images requires --geom")
    if args.floor is not None and args.gate != "floor":
        ap.error("--floor is used only with --gate floor")
    if args.gate == "floor" and args.floor is None:
        ap.error("--gate floor needs --floor NAME|a,b[,c] (the floor is dataset-specific; see --help)")
    unread = _sparse_only_flags(args, ap)
    if args.mode == "dense" and unread:
        them = "them" if len(unread) > 1 else "it"
        ap.error(f"--mode dense self-indexes every frame and does not read {', '.join(unread)}; "
                 f"use --mode sparse to apply {them}, or drop {them} to self-index")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    frames, images = _load_frames(args)
    if not frames:
        sys.exit("error: no frames with >= %d peaks" % args.min_peaks)

    Mc_known = None
    if args.cell:
        from glint.lattice import cell_to_Ar
        vals = [float(x) for x in " ".join(args.cell).split()]   # accepts one quoted string OR 6 tokens
        Mc_known = cell_to_Ar(*vals)

    from glint.hybrid_stream import hybrid_index, dense_index, _report   # torch import deferred to here
    from glint.stream import write_stream
    gate_floor = None
    if args.gate == "floor":                                     # checked before any frame is searched
        from glint.hybrid_stream import resolve_floor
        spec = args.floor.strip()
        try:
            gate_floor = resolve_floor(spec.split(",") if "," in spec else spec)
        except ValueError as e:
            ap.error(f"--floor: {e}")
    from glint.glint_fast import CLUSTER_MIN
    mode = args.mode
    if mode == "auto":
        med = int(np.median([len(q) for q in frames]))
        mode = "dense" if med >= CLUSTER_MIN else "sparse"
        if mode == "dense" and Mc_known is not None:
            # A given cell outranks a peak-count heuristic: the dense front end has no cell parameter
            # and would write its own blind lattices as if they were --cell's (review s8-04).
            print(f"note: --mode auto: median {med} peaks/frame >= CLUSTER_MIN={CLUSTER_MIN} would pick the "
                  f"dense front end, which cannot use --cell; indexing against --cell with the sparse "
                  f"(known-cell) front end instead. Pass --mode dense without --cell to self-index.",
                  file=sys.stderr)
            mode = "sparse"
        elif mode == "dense" and unread:
            print(f"WARNING: --mode auto picked the dense front end (median {med} peaks/frame >= "
                  f"CLUSTER_MIN={CLUSTER_MIN}), which does not read {', '.join(unread)}: IGNORED for "
                  f"this run. Pass --mode sparse to apply {'them' if len(unread) > 1 else 'it'}.",
                  file=sys.stderr)
    if mode == "dense":
        results, stats = dense_index(frames, images)
    else:
        casc = None
        if args.cascade:
            from glint.cascade import external_cascade
            casc = external_cascade(args.cascade)
        results, stats = hybrid_index(frames, images, Mc_known=Mc_known, nbest=args.nbest, cascade=casc,
                                      escalate=args.escalate or None, select=args.select,
                                      **({"rescue": args.rescue} if args.rescue != "frame" else {}))
    if args.gate != "none":                                      # before --integrate / --tofile / the stream
        from glint.hybrid_stream import gate_results
        stats["n_gated"] = gate_results(results, frames, args.gate, floor=gate_floor)
        stats["gate"] = args.gate
        if gate_floor is not None:
            stats["gate_floor"] = gate_floor
        stats["n_idx"] -= stats["n_gated"]
    if args.integrate:
        if not args.geom:
            ap.error("--integrate requires --geom (and --image-dir for the frame images)")
        from glint.predict import write_stream_integrated
        _ev_axis = _EVENT_AXIS[args.event_axis]
        _ikw = dict(integrator=args.integrator, adu_per_photon=args.adu_per_photon,
                    profile_kw=dict(radius=args.profile_radius, k=args.profile_knn,
                                    maxiter=args.profile_maxiter, batch=args.profile_batch))
        if args.images:                                          # stacked .cxi: read data[event] directly (self-contained)
            from glint.predict import integrate_cxi
            from glint.lute_bridge import clen_spec_of, literal_clen_m, parse_geom as _pg
            code = str(args.lattice or "").strip()
            lt = _lattice_type_from_lattice_code(code)
            if lt is not None:
                centering = code[1:2].upper()
                for r in results:
                    r.setdefault("lattice_type", lt)
                    if centering:
                        r.setdefault("centering", centering)
            nint, tot = integrate_cxi(results, args.geom, wavelength_A=args.wavelength,
                                      dmin=args.int_dmin, tol=args.int_tol, bg_mode=args.bg_mode,
                                      data_key=args.data_path, event_axis=_ev_axis, **_ikw)
            _panels, _g = _pg(args.geom)
            _pnames = [p["name"] for p in _panels]
            _clen = literal_clen_m(clen_spec_of(_panels, _g, args.geom))     # None for an HDF5 path
            # integrate_cxi gives each integrated frame its own photon_eV / clen_m, and its chunk header
            # uses those; a frame with no crystal brings its clen_m from _load_frames. The run-level energy
            # reaches only the chunks with no integrated crystal, and the run-level clen_m is a fallback.
            # --wavelength wins over the .geom there too, as it does in integration (#241).
            stats["n_written"] = write_stream_integrated(
                results, args.out, geom_text=open(args.geom).read(),
                photon_eV=_stream_photon_eV(args.wavelength, _g.get("photon_energy")),
                clen_m=0.15 if _clen is None else _clen, panel_names=_pnames)
        else:                                                    # per-file images (legacy detectors)
            from glint.predict import integrate_frames, panels_from_geom
            from glint.geom import parse_geom
            geomd = parse_geom(args.geom); gg = geomd.get("global", {})
            # Predict at the wavelength the frames were INDEXED at: _load_frames handed --wavelength to
            # peaks_to_q, and integrate_frames resolves it against the .geom the same way. Leaving it out
            # crashed on an HDF5-path .geom photon_energy and silently integrated at the .geom energy
            # when --wavelength overrode a literal one.
            nint, tot = integrate_frames(results, geomd, image_dir=args.image_dir,
                                         data_path=args.data_path,          # None -> the .geom 'data =' key (glint#143)
                                         dmin=args.int_dmin, tol=args.int_tol, bg_mode=args.bg_mode,
                                         event_axis=_ev_axis, wavelength_A=args.wavelength, **_ikw)
            _pnames = list(geomd.get("panels", {}).keys())
            stats["n_written"] = write_stream_integrated(
                results, args.out, geom_text=open(args.geom).read(),
                photon_eV=_stream_photon_eV(args.wavelength, gg.get("photon_energy"), geomd["wavelength_A"]),
                clen_m=panels_from_geom(geomd)[1], panel_names=_pnames or None)
    else:
        # the .geom is what makes the stream readable at all -- see stream.write_stream
        stats["n_written"] = write_stream(results, args.out,
                                          geom_text=open(args.geom).read() if args.geom else None)
    _report(stats, args.out)
    if args.integrate:
        print(f"  integrated         : {nint} frames / {tot} reflections (real I/sigma) -> {args.out}")
    sol_path = args.tofile or args.fromfile
    if sol_path:
        if args.fromfile and not args.tofile:
            print("  note: --fromfile is deprecated, use --tofile (GLINT WRITES this file; "
                  "'fromfile' was named for CrystFEL, which reads it)", file=sys.stderr)
        from glint.predict import write_solution_file
        lattice_code = args.lattice or "aP"
        nsol = write_solution_file(results, sol_path, lattice_code, ref_cell=Mc_known)
        print(f"  solution file      : {nsol} ({lattice_code}) -> {sol_path}"
              f"  [indexamajig --indexing=file --fromfile-input-file={sol_path} --tolerance=10,10,10,3]")


if __name__ == "__main__":
    main()
