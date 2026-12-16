# GLINT in LUTE — the evidence behind the integration

**What this file is.** The measurement record for GLINT-in-LUTE: every number with the job that
produced it, the negative results, the corrections (including corrections of earlier entries in
this file), and the assumptions nobody has tested. It exists because the state of this integration
should live next to the code rather than in a chat log or one person's head. The two READMEs say
what the pipeline does; this says *how we know*, and it is the right place to look before trusting
any number in them.

**How to read it.** Started 2026-08-05 around seven things that then stood between this integration
and production; all seven are now closed, and each section below is the evidence that closed one —
kept in the order the work happened, corrections included, because several conclusions here were
reached twice and the first version was wrong in a way worth being able to see. Where a later
measurement replaced an earlier operating point (item 6 twice over), both are kept and the
superseding one says so. Anything without a named source is marked as an assumption.

**Bottom line: all seven are closed** (item 6 as a measurement with a reframing — see its section).
The raw-xtc route runs on real data and produces a correct cell; with `--integrate` it emits a
stream partialator can merge; with `--gpu-calib` it calibrates on the device for 4.1x end-to-end
wall and a byte-identical stream; it runs under an ana release that can see Jungfrau; it checks its
own geometry provenance at startup instead of failing silently; and CI now runs the CPU-only test
layer on every push (glint#107). Item 6's answer, measured on raw Jungfrau **16M** images
(`mfx101555026` r0013) against the beamline's own event-mapped hit list: **the calibrated object is
the pair (`threshold`, `min_snr`), not `min_snr` alone** — the floor-less Epix10ka2M ladder below is
not comparable to any practitioner setting. The 16M ladder itself ran with the detector's interior
ASIC seams live, and the 2026-08-25 re-measurement (glint#139) found the seams carrying its low
rungs (**94.6% of returned peaks on a seam at `min_snr` 3–6**; 18.7% at the shipped 15): masked,
precision saturates at `min_snr` 10 and the corrected pair is (110, 8). `PF8_MIN_SNR` stays
at 15 until `asic_seam_mask` is wired, because the two knobs only move together — see item 6.

---

## The three frame sources

`IndexGLINTParameters` (`lute/glint_index.py`) takes exactly one of:

| source | field | destination | status |
|---|---|---|---|
| PeakFinderSFX peaks | `peaks` | `glint.glint_cli` | unchanged, pre-existing |
| CXI images | `images` | `glint.glint_cli` | unchanged, pre-existing |
| **raw xtc** | `exp` + `run` | `experiments/xtc_bridge/glint_xtc.py` | **new, this branch** |

`glint_launch.sh` routes on `--exp` and *whitelists* flags per destination rather than forwarding
them, because `glint_xtc.py`'s argparse rejects unknown flags and several `glint_cli` options carry
non-empty defaults that LUTE emits on every run. Dropped flags are reported on stderr.

---

## Measured on real data

All on `mfxx49820` r0016 (Epix10ka2M, 16x352x384), btx's refined `r0016.geom`, scored against btx's
own peakfinder8 hit list. Jobs 34218485 / 34220944 / 34223329, S3DF ampere.

**Peakfinder agreement**, 6000 events, "of btx-idx" = share of the 1490 frames btx went on to index:

| finder | frames | vs btx hits | of btx-idx | pickup on non-hits | pk/frame |
|---|---|---|---|---|---|
| v4 (default) | 2228 | 96.3% | 99.9% | 1.7% | 35 |
| pf8 whole-detector | 2237 | 96.2% | **100.0%** | 2.0% | 31 |
| pf8 per-panel | 2281 | 96.8% | 99.9% | 2.7% | 31 |

The full-image row reproduced byte-identically across two jobs on two nodes. pf8 and pf8-panel
differ by about one frame, so the seam-masked whole-detector finder is real but earns little on this
detector — recorded as a negative result.

**Per-event time budget**, 120 events, job 34235469:

| stage | median ms | share |
|---|---|---|
| read (`ds.events()` + smd decode) | 0.94 | 0.6% |
| `det.raw` (uint16, 4.33 MB) | 0.86 | 0.6% |
| **`det.calib`** (float32, 8.65 MB) | **145.82** | **97.7%** |
| host->device upload | 1.41 | 0.9% |
| GPU peakfind-equivalent | 0.17 | 0.1% |
| total | 149.21 | |

---

## What has actually been EXECUTED, as opposed to read

This distinction is the reason this file exists. Until 2026-08-05 every measurement on this route
called `run_to_qframes_psana1` directly, from a process whose `PYTHONPATH` already carried the repo
root — i.e. the *reader* was exercised and the *entry point* never was. Running
`glint_launch.sh` for the first time found two defects that reading had missed (a fatal
`ModuleNotFoundError` at the first `import glint`, and every peak-finder threshold being unreachable
from `IndexGLINTParameters`). Both are fixed; both are the kind of defect only execution finds.

| component | status |
|---|---|
| `glint_launch.sh` xtc routing + flag whitelist | **run** — S3DF job 34240308 |
| `glint_xtc.py` read + peak-find + index + write | **run** — same job |
| `IndexGLINTParameters` validators (`_one_source`, per-source `peakfinder`) | **tested** — `lute/test_glint_index.py`, 47 pass, run in CI on every push (glint#107) |
| the `peaks` and `images` routes | untouched by this branch; not re-run |
| psana2 / `--psana 2` over envbridge | **never run on this branch** |
| MPI sharding (`glint_xtc_mpi.py`) | **never run on this branch** |

**The one end-to-end run, job 34240308** — `glint_launch.sh --exp mfxx49820 --run 16 --det
MfxEndstation.0:Epix10ka2M.0 --zdist 0.102973 --wavelength 1.290757 --max-events 200 --min-peaks 6
--peakfinder v4 --geom <btx r0016.geom> --calib-dir <private> --top-peaks 100 -o lute_e2e.stream`:

- `--top-peaks` correctly reported as dropped on stderr (it is a `glint_cli`-only flag)
- 200 events -> 54 frames with >= 6 peaks -> **50 indexed (92%)**: blind, +5 N-best recovered,
  +30 rescued
- cell `38.3 / 79.2 / 79.9 A`, angles 89.2 / 89.7 / 90.0, against a truth of `38.4 / 79.3 / 79.5`
- stream has 54 chunks and 50 indexed crystals

**Correction, 2026-08-06.** This bullet used to read "stream is valid CrystFEL 2.3 ... and 50
`indexed_by = glint`". It was neither: CrystFEL 0.10.2 could not open that file at all, and
`indexed_by = glint` was one of the three reasons. Nobody had run a CrystFEL binary against the
orientation-only writer — a round trip through GLINT's own reader passes either way. Fixed in
`ba54639`; `experiments/test_stream_crystfel.py` now runs `process_hkl` itself. Measured before and
after on the same 3000-frame stream: **0 -> 14,514 hkl lines**. The `--integrate` writer
(`predict.write_stream_integrated`, item 3) was always correct and is unaffected.

Two things that run also shows. The stream reports `lattice_type = triclinic, centering = P`
because GLINT imposes no symmetry — the true lysozyme is tetragonal *P*4<sub>3</sub>2<sub>1</sub>2,
so symmetry has to be supplied downstream. And the reflection rows carry the placeholder
`I`/`sigma(I)`/`fs`/`ss` described in #3 below; this is what a merge would have to be built on.

---

## The seven things that stood between this and production

**All seven are closed.** Each item below carries the commit that closed it and how it was
verified; the struck-through heading is the problem as it was originally stated. Item 1's CI half landed after its tests did (glint#107). Item 6 took three passes:
2026-08-06 against an indexing reference on a run the beamline kept, 2026-08-13 on raw Jungfrau 16M
images with the ADU floor (the pass that closed it), and a 2026-08-25 re-measurement (glint#139) that
leaves the item closed but **replaces the operating point it recommended** — read its section to the
end before taking a number out of it.

(This paragraph previously said "6 of 7 ... item 6 is the one still open", contradicting both the
header and the "What is left" footer, which have said all seven since 2026-08-13.)

**1. ~~The LUTE task model has no test.~~ DONE** — tests in `bdbe67b`, CI in glint#107.
`lute/test_glint_index.py` covers all eight validators and the launcher's per-destination flag
filter: 47 tests, no GPU, no psana, no data. The launcher tests **run** `glint_launch.sh` with a fake
`python` on `PATH` that records argv, rather than reimplementing its filter — the two defects found
by hand were a shell-level import failure and a missing whitelist entry, neither of which a
Python-only test would see.

Verified by mutation rather than by passing: removing `--pf8-min-snr` from the whitelist fails
exactly the regression test written for it, and disabling the two-source check fails three.

Two things the exercise exposed. The model is **pydantic V1 only** — `_xtc_requires` and `_xtc_only`
take the `field` argument, which v2's shim refuses outright, so the class cannot be constructed under
v2 at all; LUTE pins v1, and on a v2 box the tests point `pydantic` at the bundled `pydantic.v1`.
And the first draft passed 23 of 41 **vacuously**: a stand-in base from the wrong pydantic attached
no validators, so every negative test failed loudly and every positive one passed for no reason.

**Closed by glint#107.** A GitHub runner has no GPU, so the workflow covers exactly this
pure-Python layer — the one that until then had no tests — and it has grown with the repo since.

**2. ~~`--pf8-min-snr` cannot reach the program.~~ DONE (`7867d88`).** It exists in `glint_xtc.py`'s argparse and is a real
tuning knob (see #6), but it is missing from `XTC_FLAGS` in `glint_launch.sh` and has no field in
`IndexGLINTParameters`. A user who sets it gets it reported as dropped. Fixed by adding all five threshold
fields to `IndexGLINTParameters` and completing the launcher whitelist, so the whole peak-finder
group is now settable from LUTE rather than just this one flag. It was exactly the class of gap
that only running the entry point reveals.

**3. ~~The emitted `.stream` is not mergeable.~~ DONE (`bfb8a0e`), verified on real data.** `glint/stream.py:51` writes every reflection row as
`h k l 0.00 0.00 0.00 0.00 0.0 0.0 p0` — only the Miller indices are real; `I`, `sigma(I)`, `peak`,
`background` and the `fs/ss` detector positions are placeholders. What the stream genuinely carries
is the cell and the per-frame orientation. `partialator`/`process_hkl` need real intensities, so
downstream must re-predict and integrate from the orientation.

`--integrate` now adds a SECOND PASS: `frames_for_events()` re-reads the run and calls
`det.calib` **only on the events pass 1 indexed**, then predicts each frame's reflections from
its recovered orientation and box-integrates. Cost is about `n_events*0.94ms +
n_indexed*145.8ms` rather than a second full pass, because calibration is the entire cost of an
event and skipped events cost only the stream walk.

Verified on real data, S3DF job 34274599 (mfxx49820 r0016, 200 events, `--int-dmin 2.5`):
50 integrated chunks with real `I`, `sigma(I)`, `peak`, `background` and real `fs/ss` — every
one of which was `0.00` before.
That run counted non-zero values; it did not check that the boxes sit on peaks. By the code
path they could not have: pass 2 predicted the pass-1 orientation unconverted, in a frame mirrored
in z, so every box landed on the observed pattern inverted through the beam centre (review s7-01,
reproduced on synthetic data). Without `--wavelength` pass 2 also predicted at a wavelength of 0
(s7-03; not this run, which cannot index without `--wavelength` because its EBeam energy is
non-finite on every event). Both are fixed and covered by
`experiments/test_xtc_integrate_wavelength.py` on synthetic data. Real-data placement was checked
afterwards on this run's 50 integrated events (streams from review-r2 GPU job 39742471, scored offline
against btx CrystFEL's observed peaks for 43 of the events): 35.1% of those peaks have a box within
3 px on the same panel, against 3.3% with the boxes of other events (main: 2.6% against 3.0%, i.e.
at chance). The streams carry no pass-1 peak list, so the overlay is on btx's peaks, not pass 1's.

**Requires `--geom`, and says so rather than guessing.** Prediction projects q onto named
CrystFEL panels (corner, fs/ss basis, res, coffset); psana per-pixel coordinates are positions,
not a tiling, and do not define that model. `glint.lute_bridge.parse_geom` already emits the
panel dicts `predict.project_q` wants, and the `(nseg,H,W)` frame reshapes to the `(nseg*H, W)`
slab a `.geom` addresses, so no new geometry code was needed.

Two things to expect in the output. **Negative `I` is normal** — `I = signal - nbox*bg`, so a
predicted reflection with nothing there integrates to noise about zero; partialator handles it.
And GLINT imposes no symmetry, so the stream says `lattice_type = triclinic`: the sample's
symmetry still has to be supplied downstream.

**~~4. ~150 ms/event, 98% of it CPU calibration.~~ DONE, and it is exact.** `experiments/xtc_bridge/gpu_calib.py`
reproduces `det.calib` on the device **bit for bit** on mfxx49820 r0016 (Epix10ka2M, 40 events, job
34277115): 0.000 ADU residual, and the same PeakFinderV4 run on both images returns **the identical
445 peaks — 0 only-CPU, 0 only-GPU, Jaccard 100.0%**.

| path | median ms | speedup |
|---|---|---|
| `det.calib` (CPU) | 141.32 | |
| GPU, full (ped + common mode + gain + mask) | 3.82 | **37x** |
| GPU, no common mode (ped + gain + mask) | 0.73 | **193x** |

Getting there took correcting the plan above, which was written from `Reader.cu` and was wrong in
two places. Both were found by reading psana's own `Detector/UtilsEpix10ka.py` and
`Detector/UtilsCommonMode.py`, after SLAC's Confluence notes on
[det.calib algorithms](https://confluence.slac.stanford.edu/spaces/PSDM/pages/349284620/Method+det.calib+algorithms)
and [common mode algorithms](https://confluence.slac.stanford.edu/spaces/PSDM/pages/165089547/Common+mode+correction+algorithms)
pointed at them:

- **`* gains[i]` is wrong for this detector family.** `det.gain()` holds gain in **ADU/keV** for
  epix10ka and Jungfrau, and psana builds `gfac = divide_protected(ones, gain)` and multiplies by
  *that* — it DIVIDES. Only CSPAD and epix100a hold a keV/ADU factor that is multiplied, which is
  what `Reader.cu` does. Multiplying here is wrong by gain squared.
- **`det.calib` ends with `* det.mask_total`.** Not in `Reader.cu`, not previously here.

The **gain-range decode** warning above stands and was already handled: the mode is not the raw high
bits, it is per-pixel detector configuration OR'd with data bit 14, so it collapses to two
precomputed plane sets from psana's own `gain_maps_epix10ka_any`.

The **common mode** warning does NOT stand as written, on two counts. It is not per-ASIC: groups are
bounded by the **bank** — panel (352,384) splits at row 176 into two ASIC rows, each into 8 banks of
(176,48) — and it is a masked median over H/M-gain pixels only, applied banks→rows→cols per the
`mode` bitmask. It is implemented and verified against psana's own routines over modes 2/1/4/3/7
(`experiments/xtc_bridge/test_gpu_calib_cm.py`, numpy-only, no GPU needed) — to a tolerance of
2e-3, against the live library where psana is importable and against checked-in golden outputs
generated from it otherwise.

And on this run it does **nothing at all** — for psana as much as for us (job 34277169). The run's
`common_mode` constants are the default `(7,2,10,10)`, so `cormax` = 10 ADU, while the actual
pedestal-subtracted column medians are **290 ADU (p90 485, max 1051)**. Every one of the 12,288
column groups fails the guard, so psana applies zero correction: `det.calib(evt)` and
`det.calib(evt, cmpars=(7,0,0,0))` differ by **0 pixels**. Two consequences:

- This is the only reason the 193x row is safe. It is a property of this run's calib constants, not
  of the detector, so **it must not be hardcoded** — `cmpars` is read from `det.common_mode(run)`.
  The 3.1 ms the correction costs is the segmented sort, and on a run whose `cormax` is set
  appropriately that cost buys real changes to the image.
- The experiment's common-mode parameters are ineffective. Confluence says `par[2]` "needs to be
  adjusted by users per experiment"; here it was left at the default and there is an uncorrected
  ~290 ADU per-column baseline. Worth raising with the beamline — it does not hurt GLINT (the
  peak-finder's annulus is local, hence the 100% Jaccard) but it will hurt anything integrating
  absolute intensities.

**Wired into the psana1 reader behind `--gpu-calib`**, and verified end to end (job 34277504,
mfxx49820 r0016, 1500 events, A100). The two runs differ only in that flag:

| | `det.calib` | `--gpu-calib` |
|---|---|---|
| wall | **4m38s** | **1m08s** (4.1x) |
| frames with >=6 peaks | 629 | 629 |
| blind indexed | 612/629 (97%) | 612/629 (97%) |
| consensus cell | [38.3 79.1 80.3] A, support 239 | identical |
| final indexed | 589/629 (93%) | 589/629 (93%) |
| stream sha256 | `728ce3c5bd6572a4` | `728ce3c5bd6572a4` |

The streams are **byte-identical** — not equal within a tolerance, the same file. 4.1x rather than
193x is the honest end-to-end figure and is the one to quote: calibration was 98% of the event and
is now ~0, so what remains is GLINT itself, and indexing plus consensus is most of the 68 s.

In pass 1 the frame never leaves the device — the peak-finders take cupy arrays — so the host upload
of every frame goes too, and only peak coordinates come back. Pass 2 must copy back, since
`integrate_spots` is numpy and its `np.asarray` refuses a cupy array.

The flag **raises rather than falling back** on an unsupported detector. A silent fallback would let
a caller believe it got the speedup, or worse believe the two paths agreed because both quietly ran
`det.calib`. The guard cannot key on 4-D pedestals: Jungfrau's are 4-D too, and epix10ka's decode
would have produced garbage there **without raising**. It demands 7 gain modes and a (352,384)
panel. Jungfrau and epixHR need their own decode before they can use this.

**~~5. The launcher's env cannot satisfy both psana and torch.~~ DONE -- GLINT now runs on torch 1.11,
so BOTH envs work.** (Marked done once before in `5d6c9e0` on a false premise; this time it is
measured. See the correction below, which is kept deliberately.)

4.0.58 silently drops a detector whose `ConfigV` it cannot parse: the configStore has no entry and
`psana.Detector()` raises `KeyError: Source string not found in configStore`, which reads exactly
like a mistyped detector name. The reader turns that into a message naming the real cause.

| env | torch | `Jungfrau.ConfigV4` |
|---|---|---|
| `ana-4.0.58-py3-minipytorch` | **2.1.0** | **cannot parse** |
| `ana-4.0.59-py3-minipytorch` | 1.11.0 | parses |

These are the only two ana envs carrying torch at all, so the fix had to be to make GLINT run on
1.11 rather than to find a better env. **Every torch API the `glint` package uses was probed against
both envs** (jobs 34277932, 34278651) rather than inferred from the changelog, which mattered: the
grep that found "files importing torch" missed those written `import numpy as np, torch`, so the
package has EIGHT torch files, not three. Exactly two APIs were missing on 1.11:

- `Tensor.scatter_reduce_(reduce="amin")` (torch 1.12+), at `glint_index.py` 431 and 456. Every
  fallback is also dead on 1.11, measured: `torch.scatter_reduce` has a different signature taking
  no `src`; `Tensor.scatter_(reduce=)` offers only add/multiply and multiply is unimplemented for
  Long on CUDA; `Tensor.index_reduce_` does not exist. Replaced by
  `glint_index.py::_first_index_per_group`.
- `torch.backends.mps` -- the submodule does not exist at all before 1.12, and it was evaluated at
  MODULE scope in `glint_index.py:31` **and `replica_gpu.py:16`**, which is on the rescue path.
  Masked on a GPU node because `torch.cuda.is_available()` short-circuits ahead of it, so it would
  have fired only on a CPU-only node. Both now `getattr`.

Nothing else is missing: CUDA graph capture/replay, `torch.fft.*`, `linalg.pinv`/`det`,
`meshgrid(indexing=)`, `combinations` and the whole nn/functional surface all work on 1.11.

Verified three ways in one job (34278559):

| run | env | result |
|---|---|---|
| **regression** mfxx49820 r0016 | 4.0.58 / torch 2.1 | stream sha **`728ce3c5bd6572a4`** -- byte-identical to its own pre-shim output |
| **cxilu8823 r0226 Jungfrau** | 4.0.58 / torch 2.1 | refuses at `Detector()`, message names the ConfigV cause |
| **cxilu8823 r0226 Jungfrau** | 4.0.59 / **torch 1.11** | **933 frames, 887/933 (95%) indexed, 933 chunks, 8m38s** |

That last row is the whole point: it previously died with `AttributeError` before writing anything
(job 34274283). The shim is exact rather than approximate, which the byte-identical regression is
there to prove -- it sits under lattice-candidate dedup, where a wrong answer would not crash but
would silently change which candidates survive.

**What this does NOT establish.** The Jungfrau run's **consensus REFUSED** -- best cluster 5 vectors
= 0.2% of 2659 pooled, under the `CONSENSUS_MIN_FRAC`/`MIN_LEAD` gate -- so the 95% is per-frame
top-1 with no cross-frame validation and no rescue. That is the gate working as designed: this run
was given `--zdist` from psana's `coords_z` and no `--geom`, and psana's deployed geometry is the
unrefined starting geometry (see item 7). So item 5 proves the ENV and torch half. It does not yet
show Jungfrau indexing is scientifically good, which needs a refined geometry and item 6's
thresholds.

Default stays 4.0.58 (newer torch, covers every detector whose ConfigV it can parse); for one it
cannot see, set `GLINT_ANA_ENV=ana-4.0.59-py3-minipytorch`.

The earlier failure is worth keeping visible: `5d6c9e0` asserted the two envs carried the same torch
1.11.0 after measuring only 4.0.59 and assuming the other matched. The reader's own error message
repeated that claim ("4.0.59 can, with the same torch+cupy") until this round.

Still carrying the same latent `torch.backends.mps` line, but NOT on the LUTE path and so left
alone: `experiments/paper_xg_gpu.py`, `experiments/bench_h2h.py`, `experiments/powder_ml/train.py`.

**~~6. `PF8_MIN_SNR = 15` is detector-specific, and that is measured.~~ MEASURED — AND THE NUMBER
THEN MOVED (glint#139); read to the end of this item.** Same ladder on Jungfrau4M
(`cxilu8823` r0226, 8x512x1024, 75 um), job 34224833, `thr_snr=5`/`min_pix=3`:

| min_snr | Epix10ka2M | Jungfrau4M |
|---|---|---|
| 10 | 84% of events (pass-through) | 97.7% |
| 15 | **37%**, 100% of btx-idx | **95.9%** |
| 20 | — | 85.7% |
| 30 | — | 50.9% |

Both detectors show the same shape — a flat region then a knee — but Jungfrau's knee sits roughly 2x
higher. The shipped 15 selects 37% of events on one detector and 96% on the other. Calibrate per
detector before using pf8 on new hardware; v4 (the default) is unaffected.

**REDONE ON A GOOD RUN, 2026-08-06 (job 34379248).** `cxilu8823` **r0207** — a run the beamline kept
and indexed, **1623/3000 = 54.1%** with xgandalf and the cell supplied. Its images are gone (xtc on
tape), but its peak lists survive in the beamline's stream, and a peak-finder's SNR cut keeps the
strong peaks and drops the weak, so cutting those lists by intensity walks the same axis. Every rung
is scored by the thing that matters — how many of the **3000 offered frames** still index, the same
denominator as the reference:

| keep | median pk/frame | frames with >=10 pk | known-cell | blind |
|---|---|---|---|---|
| 100% | 43.9 | 3000 | **72.3%** | 70.7% |
| 75% | 32.9 | 2983 | **72.6%** | 71.0% |
| 50% | 21.9 | 2693 | 64.3% | 62.0% |
| 35% | 15.3 | 1916 | 50.0% | 48.0% |
| 25% | 11.0 | 1251 | 35.1% | 41.6% |
| 15% | 6.6 | 508 | 14.8% | 14.3% |

Three things this says that a pass-rate ladder could not.

**The safe band is wide.** Discarding the weakest QUARTER of every frame's peaks costs nothing at
all (72.3 -> 72.6%). Even at half, GLINT still beats the reference. At 35% — two thirds of the peaks
thrown away — it is level with what xgandalf achieved using all of them.

**What collapses the yield is `min_peaks`, not indexing.** The per-frame success rate RISES as the
cut tightens (72% -> 87%), because the frames that survive are the strong ones. The 3000-frame yield
falls only because frames drop below `--min-peaks 10` and are never offered. So the risk in a
mis-set `PF8_MIN_SNR` is not degraded solutions, it is **silent frame loss through a coupled
parameter** — and `min_peaks` is where a per-detector adjustment has to be made too.

**The lattice is robust.** The blind consensus cell moves from `[49.7 56.5 68.5]` to
`[49.2 56.9 68.6]` across the whole ladder — stable after losing 85% of the peaks.

One row to read carefully: blind at keep=25% reports 1247/1251 (99%), but its consensus **REFUSED**
(best cluster 19.3% of the pool) and it fell back to per-frame top-1 with no cross-frame validation.
That 99% is the pattern item 7 exists to make visible, not a result.

**What this is NOT.** An intensity cut is a PROXY for an SNR cut, not the same knob: peakfinder8's
SNR is relative to a local background, so a weak peak on a quiet background can outrank a stronger
one in a noisy region. This measures selectivity-by-strength.

**THE REAL `min_snr` LADDER, 2026-08-06 (job 34387880).** Run on raw Jungfrau images from a run its
experiment KEPT: `cxilw5019` r0019 (A2A receptor, `CxiDs1.0:Jungfrau.0`, staged xtc + covered by the
beamline's own CrystFEL stream — 1081 Cheetah hits over the run, 80 indexed). Screening candidates
by hardware is what led to two dead datasets first: an earlier draft of this section pointed at
`cxil1005322` (57 TB staged, refined geometry) as "the place to do it" — probing it found reborn
radial-profile configs, a photon-counting histogram and an AgBeh geometry fit, i.e. **solution
scattering, not crystallography**, and GLINT on 2000 of its events duly "indexed" 100% with
consensus at 0.2%. Screen on `.cell`/`.stream` evidence, never on the detector.

pf8 over 3000 events, `thr_snr=5`/`min_pix=3`, geometry from the beamline's stream header:

| min_snr | frames >= 10 pk | pass | blind top-1 | consensus |
|---|---|---|---|---|
| 3 | 1953 | 65% | 94% | refused, 0.3% |
| 6 | 1861 | 62% | 94% | refused, 0.3% |
| 10 | 762 | 25% | 88% | refused, 0.7% |
| 15 | 444 | 15% | 80% | refused, 0.8% |
| 20 | 332 | 11% | 79% | refused, 0.9% |
| 30 | 207 | 7% | 87% | refused, 0.6% |

Three findings. **The pass-rate knee on this run sits between 6 and 10** (62% -> 25%), so the
shipped 15 is past the knee, not before it. **Practitioners run this detector far below 15**: this
experiment's Cheetah used `t100-s6-rad5` (min_snr ~6), cxilu8823's indexamajig used `--min-snr=3.5`
— the shipped value is 2.5–4x above both, which INVERTS the original conclusion that Jungfrau
"tolerates" a high cut; that tolerance was the discarded run passing everything. And **no rung
locks consensus** (best 0.9%): 3000 events of a run whose own hit yield was 1081 over its full
length simply carries too few true hits, so this dataset cannot produce a scored ladder either.
A known-cell score was tried and is recorded as a NEGATIVE: 77% of snr-3 frames "index" to the
40.4 x 180.7 x 142.8 A C-centred cell against the beamline's 7.4% — a cell that large has a dense
enough reciprocal lattice that ten noise peaks fit it, so "indexes to the known cell" is not a
noise-proof anchor.

What item 6 still needs, precisely: a Jungfrau run with raw images on disk AND an event-mapped
reference hit list (btx-style). None of the staged datasets provides both; everything above brackets
the answer without closing it.

**Caveat on the ORIGINAL Jungfrau column above.** It is measured on `cxilu8823` **r0226**, and
r0226 is a run the experiment's own processing DISCARDED — their CrystFEL stream
(`results/prabin/rhodopsin/100us/100us204-232.stream`) covers 20 runs in 204–232 and skips
226/227/228. r0226 is also the only run of that experiment with raw xtc still on disk, which is why
it was used. A pass-rate ladder on a run whose frames are noise-dominated will show a high
pass-rate at every threshold, so "Jungfrau's knee is 2x higher" may be a property of THAT RUN rather
than of the detector. The re-measurement does not need xtc: the beamline stream carries the peak
lists for the good runs (r0207: 3000 frames extracted, 54.1% indexed by xgandalf), and
`glint_cli --peaks --geom` consumes them directly. **Until that is redone, treat the Jungfrau row as
provisional.**

**RESOLVED 2026-08-13 — measured on the detector SFX actually uses.** The ladder ran on raw images
of `mfx101555026` r0013 (**Jungfrau 16M**, LCLS-II xtc2, MFX; ClCRY4, 54.15/87.29/141.33 A), 3000
events, all eight rungs peak-found from ONE calibration per event, against an event-mapped reference:
the experiment's own Cheetah `frames.txt` covers every event, hits AND misses, and psana2
`evt.timestamp` equals Cheetah's `event_id` exactly and in order (verified 3000/3000). Jobs
34783529/34786015; outputs in `~/glint_16m/` (`ladder_r0013.json`, and `r0013_pf8snr5.cxi` — a
btx-shape event-mapped peak list over all 3000 events, the reference that previously existed nowhere
on disk for any Jungfrau run).

Two findings, and the first reframes the item:

1. **The calibrated object is the PAIR (`threshold`, `min_snr`), not `min_snr` alone.** CrystFEL's
   peakfinder8 applies an absolute ADU floor (`--threshold`) on top of the relative snr test, and
   every practitioner value ever held against our 15 was paired with one (this beamline:
   `--threshold=110 --min-snr=5`). Our finder had no such floor until `thr_adu` (glint#108, default
   `None` = bit-identical to before). Without it, snr 3–10 called 92% of events hits against the
   beamline's own 30% — so the Epix10ka2M ladder above, measured floor-less, is not comparable to
   any quoted practitioner setting.

2. **With the beamline's floor (110 ADU), the shipped 15 sits near the knee on Jungfrau 16M.**
   Scored against Cheetah's per-event hit flag (1301 hits / 3000): min_snr 10 = 99.9% recall at
   48.3% precision (over-calls 2x; median 51 peaks/frame), **15 = 64.3% recall at 90.7% precision**
   (922 offered, median 22 peaks), 20 = 45.1% recall at 100.0% precision (587 offered, zero pickup
   on non-hits). The knee is between 10 and 15 — the opposite of the floor-less Epix10ka2M picture,
   and the low rungs still carried a median of 478 peaks/frame WITH the floor, which is why a bare
   snr number was never the knob anyone else was quoting.
   **SUPERSEDED — this ladder ran with the detector's interior ASIC seams live; see the 2026-08-25
   re-measurement below. The knee described here is the seams', not the sample's.**

Method caveats, stated: the reference is Cheetah's hit definition (t100-s6), so precision/recall are
consistency against the beamline's validated processing, not absolute truth; 250/3000 events had no
finite `ebeamPhotonEnergy` and used the run-median wavelength rather than being dropped (the reader's
default skip would have silently shrunk the denominator). Indexing yield could NOT serve as the
score here: blind consensus REFUSED at every rung (support 0.3–2.7%), because ClCRY4's ~667,000 A^3
cell is blind-spurious-limited — which independently replicates the paper's cxidb-62 large-cell
finding on a different detector, protein and facility, and is the acceptance gate doing its job.
(The first attempt crashed the consensus on degenerate N-best hypotheses; fixed in glint#109.)

Reproduction recipe (the environment split is real): stage 1 (read + peak-find) needs psana2+cupy —
the default conda2 release has NO cupy; `conda activate xpp_drp_gpu_311` then **`unset PYTHONPATH`**
(psconda.sh pins the release psana ahead of the env, which fails as a circular import). Stage 2
(indexing) needs torch — conda1 `ana-4.0.59-py3-minipytorch`, which cannot read xtc2. The two stages
hand off q-vectors as an npz, which also makes re-scoring free.

**RE-MEASURED 2026-08-25 (glint#139) — the ladder above was calibrating the detector, not the
sample.** The finder on that route is the stacked pf8 of `xtc_core.py`, whose "panel seams masked"
is a synthetic one-row separator between the 32 modules; the **interior** ASIC seams (row 256, cols
256/512/768 within each 512x1024 module) were live, and psana's `_mask_edges()` masks perimeters
only. The screen was re-run on the same 3000 events of `mfx101555026` r0013, from the same frozen
checkout, in three arms differing ONLY by the mask handed to `prep_geometry(..., good=)`: none,
`asic_seam_mask(width=1)`, `asic_seam_mask(width=2)` (glint#127). Jobs 35797915/16/17, indexing
35800179; outputs `~/glint_16m/seams_{nomask,seam1,seam2}.json`. The no-mask arm reproduces
`ladder_r0013.json` exactly at all eight rungs, so this is an A/B and not a re-derivation.

**a. The peaks were the seams.** Fraction of returned peaks sitting on a seam pixel, against the
0.97% expected if they were spread over the live area: **94.6% at min_snr 3-6 (97x)**, 78.5% at 10,
**18.7% at the shipped 15 (19x)**, 6.2% at 20. Masking removes 92.6% of all returned peaks at the
low rungs (1,460,404 -> 108,506). The contamination is a ONE-PIXEL line: the +-1 and +-2 bands add
~0.1 points over d=0, so `width=1` suffices — its surviving d=1 ring is 0.3-0.8% against a 0.98%
by-area expectation, i.e. at or below chance. `width=2` costs a further 1% of the module and moves
no metric by more than 0.5 points.

**b. The knee moves from "between 10 and 15" to between 6 and 8.** Masked (width=2), scored the same
way: snr 6 = 81.2% recall / 55.6% precision / 843 pickup; **snr 8 = 66.8% / 98.1% / 17 pickup**;
snr 10 = 58.2% / **100.0%** / 0; snr 15 = 50.1% / 100.0% / 0; snr 20 = 43.1% / 100.0% / 0. Precision
SATURATES at 10, so the shipped 15 costs 8.1 points of recall for nothing and 20 costs 15.1. The
corrected pair is **(`thr_adu` 110, `min_snr` 8)** for recall, or (110, 10) for zero pickup.

**c. The two knobs are coupled, so DO NOT move the default alone.** (110, 8) is valid only WITH the
mask. Unmasked at snr 8 the finder offers 2720 of 3000 frames at 47.8% precision — a pass-through,
worse than the 15 it would replace. `asic_seam_mask` is still deliberately unwired into every ingest
path (glint#127). And `PF8_MIN_SNR` (`xtc_core.py:59`) is ONE constant shared by both `pf8`
(stacked) and `pf8-panel`, whose finders build separate masks — so the wiring must land where both
inherit it, the shared `good` mask handed to `prep_geometry` (which is exactly how this
re-measurement applied it), not inside `_StackedFinder` alone; wiring only the stacked path and then
lowering the shared default would leave `pf8-panel` in the unmasked-at-8 configuration this section
warns against (the alternative is splitting the default per path). `PF8_MIN_SNR` stays at 15 until
then; the wiring and the default change belong together, in one change, re-verified against this
table.

**d. Cheetah does not absorb the artifact, so nothing cancelled.** Cheetah reports a median of 64
peaks/frame on hits and a maximum of 30 on non-hits (its hit test is essentially ">30 peaks"), and
its geometry declares every ASIC a panel, which masks the seams for free. The unmasked finder
reported a median of 478 peaks/frame over ALL 3000 events. That is why unmasked recall read 100% at
snr 3-10: it called 91% of events hits against Cheetah's 43% — a pass-through, not sensitivity. The
masked arm's 45-55 peaks/frame is the number that lives in Cheetah's regime.

**e. The consensus refusal is NOT the seams.** Blind consensus still REFUSES at every rung with the
mask on. Masking roughly doubles the support fraction (0.3-2.7% -> 1.1-3.4%, and 0.30% -> 2.89% at
snr 8) without clearing the gate, which leaves the large-cell explanation above intact: the limit is
ClCRY4's ~667,000 A^3 cell, not the detector. One baseline number should be retired, though —
unmasked known-cell indexing "succeeded" on 99.9% of frames at snr 3-6 while 94.6% of the peaks
being indexed were seam pixels. A 500-peak list laid out along four straight lines fits almost
anything; that row was never evidence of indexing quality.

**~~7. Geometry provenance is load-bearing and silent when wrong.~~ NO LONGER SILENT.** On
`mfxx49820` psana's deployed geometry is the unrefined 2021 starting calibration; blind indexing
locked a wrong doubled-*c* cell at support 23/6294 and reported success. Supplying btx's refined
`.geom` took support to 832 and the recovered cell to `[38.3 79.1 80.3]` against a truth of
`[38.4 79.3 79.5]`. `--geom` and `--calib-dir` are not optional conveniences on this route. The
consensus gate from glint#83 (pool share 2%, runner-up margin 1.5x) refuses that 23/6294 lock —
load-bearing, not tunable.

`experiments/xtc_bridge/geom_provenance.py` now runs at reader startup and reports one of three
states. It **warns, never raises** — but it never says nothing:

| state | meaning |
|---|---|
| `CORROBORATED` | a `.geom` was supplied and agrees with psana |
| `DISAGREE` | a `.geom` was supplied and does not — with the disagreement characterised |
| `UNVERIFIED` | no `.geom`; nothing corroborates psana. **Says so.** This was previously indistinguishable from success |

**The discriminator, and the one that had to be discarded.** Two geometries differ in two ways and
only one matters: a global scale/distance term (benign — `--zdist` sets the distance) or a per-panel
shape term (tilts/offsets, which `--zdist` cannot touch, and which stops blind indexing converging).
The obvious test — "does one global scale explain it?" — **does not work**, and the test suite pins
that: on a synthetic per-quadrant error a global scale still explains 54%, so keying on it would
wave the real failure through as a distance problem. What separates them is **inter-panel
dispersion** relative to the error, measured on geometries where the answer is known:

| synthetic case | scale explains | dispersion/median |
|---|---|---|
| pure distance +3% | 91.6% | **0.07** |
| per-quadrant ±2% | 54.2% | **1.01** |
| per-panel shifts | 18.1% | **0.91** |

An order of magnitude apart, so the 0.3 cut is the middle of a gap rather than a tuned number.

Verified on the real known-bad case (job 34280747, 1,946,419 pixels, psana `0-end.data` vs btx
`r0016.geom`): median 1.586%, **inter-panel dispersion 1.811%, ratio 1.14, signs 8 positive / 8
negative**, and a global scale would explain **0.0%** — `DISAGREE`, naming SHAPE. The same run with
no `.geom` returns `UNVERIFIED`, and psana-against-itself returns `CORROBORATED` at exactly 0.000%,
so the check does not cry wolf on a good geometry.

It also names the path failures psana accepts **silently**, each of which makes `--calib-dir` a
no-op while looking fine: a nonexistent path (psana falls back to the default), a path with no
geometry files for that detector source, no deployed range covering the run, and a relative path the
launcher's `cd` will re-resolve. And it flags when `--zdist` matches psana's own nominal `coords_z`
to within 1%, because then nothing independent constrains the scale and a global |q| error rides
along invisibly — which is exactly the `cxilu8823` r0226 situation.

`test_geom_provenance.py` covers all of it on synthetic coordinates: no psana, no cupy, no GPU.

---

## Jungfrau common mode on the psana2 route (2026-09-30, for glint#219)

Measured because glint#219 flags that psana2-gpu's `JungfrauCalibration` example has no
common-mode correction. **For parity it does not need one: the reader GLINT runs today applies
none either.**

**What `det.raw.calib(evt)` does in the env the reader actually uses.** Read from the installed
source in `xpp_drp_gpu_311` (Python 3.11.14; `psana` from the env's own `site-packages`, after
`unset PYTHONPATH` — see item 2 under *What is left*), not from lcls2 `master`, which differs:
`jungfrau.calib` calls the pure-Python `UtilsJungfrau.calib_jungfrau` (`cversion` defaults to 0
here; on `master` and on psana2-gpu `9b32dda` it defaults to the C++ `cversion=3` kernel, which
takes no common-mode parameters at all), and the only assignment of the common-mode parameters is
`self.cmps = self.kwa.get('cmpars', None)`. `xtc_qreader.py` passes no `cmpars`, so **no common-mode
correction is applied**. Nor is there an experiment setting to pick up: `mfx101555026` r0013's
`calibconst` holds `geometry, pedestals, pixel_gain, pixel_max, pixel_min, pixel_offset, pixel_rms,
pixel_status` and **no `common_mode`**.

**What it would change if it were on.** First 200 events of `mfx101555026` r0013 (Jungfrau 16M,
`(32, 512, 1024)`), arm A `det.raw.calib(evt)` against arm C `det.raw.calib(evt,
cmpars=(7,3,200,10))` — psana's documented opt-in parameters (rows + columns per 256x64 bank,
`cormax` 200 ADU). They are not a default: on this path the effective default is no common mode, and
the experiment supplies no parameters of its own. Peaks from GLINT's `peakfinder_v4.py` (main
`b91ce63`) on its **numpy** path, per panel, at the production settings from `xtc_core` (`min_pix`
3, `son_min` 15, `thr_high` 10, `thr_low` 5) and the reader's `pixel_status == 0` mask. The same
finder runs on both arms, so a difference is attributable to common mode; absolute counts will not
equal the GPU fp32 kernel's. Peaks matched greedily within 1.5 px on the same panel.

- **The data does carry common-mode offsets.** Per event, a median **4.6%** of live pixels change
  (p10 3.5%, p90 22.4%), typically by **0.92 keV** (per-event median; p90 2.86 keV). The largest
  per-pixel change is ~10 keV in a typical event (median per-event max 10.0 keV) and 12.9 keV over
  the run, where the row and column corrections stack.
- **V4 absorbs them in aggregate, not peak for peak.** 3098 peaks without, 3085 with; **2938
  matched, Jaccard 0.905**. Hits (>= 6 peaks) **134 vs 135**: 7 events lost hit status and 8 gained
  it, every one with 4 to 7 peaks in both arms (lost: 6->5 x4, 6->4, 7->5 x2; gained: 5->6 x3,
  5->7 x2, 4->6 x2, 4->7). Events with >= 20 peaks: median
  per-event Jaccard 0.948 (n=38, min 0.762); over all hits 0.879 (n=142, p10 0.667, min 0.375).
- **The peaks that differ are marginal.** Median integrated SNR 16.2 (only without) and 15.7 (only
  with) against `son_min` 15; matched peaks 25.2. Below SNR 30: 90.0% and 96.6%, against 61.0%.
- **Peaks lost when common mode is turned on cluster at bank edges**: 38.8% within 4 px of a
  256x64 bank edge, against 22.5% of matched peaks (24.5% of peaks gained). Consistent with V4's
  local background ring straddling an uncorrected offset step between banks, which is what common
  mode removes — an interpretation, not separately tested.
- **Cost:** 1.34 s/event for calib with common mode against 0.11 s without (CPU, `sdfiana027`,
  `OMP_NUM_THREADS=8`).

**What this does NOT establish:** which arm is scientifically better. That needs an indexing and
merging comparison, not a peak comparison. Nor does it cover pf8: its background is estimated in
radial shells over the whole detector, not in a local ring, so a per-bank offset is not expected to
cancel there the way it largely does for V4. Not measured.

**Consequences.** For glint#219 the parity baseline is *no common mode*, which the psana2-gpu
example matches; enabling it in one arm only would confound an ingest comparison with a
calibration change. A Jungfrau GPU decode (*What is left*, item 1) needs no common mode to match
today's reader. If common mode is ever wanted, it goes into both arms and is costed separately:
it is 12x the CPU calib time here, and the example does not implement it.

**Common mode is not the whole of calibration parity**
([@monarin's review of PR #220](https://github.com/slac-lcls/glint/pull/220#pullrequestreview-5397712380)).
r0013's `calibconst` has `pixel_offset`, and the psana2-gpu example defaults to `use_offset=False`.
Offsets, masks and physical panel order have to be matched and checked against this CPU baseline
too, before a timing comparison means anything. The no-common-mode conclusion above does not change.
The CPU `det.raw.calib(evt)` measured here is glint#219's baseline arm and a correctness
diagnostic. It must not stay inside the GPU route that #219 builds and times against it. That route
uses psana2-gpu's public `GpuTask` path, with calibration feeding peak finding inside one callback
and only the peak lists published
([@monarin's scoping comment](https://github.com/slac-lcls/glint/pull/220#issuecomment-5963194556)).

**A trap that nearly made this a null gauge.** Repeated detector lookup returns distinct wrappers
sharing the same raw interface; the A/B test therefore keeps a separate calibration cache for each
arm. In detail:
- psana keeps one detector interface per detector and interface name in a process-wide registry
  (`DetectorImpl.__new__`). Two `run.Detector("jungfrau")` calls share one `raw`: `a.raw is b.raw`.
  That much was measured here, in `xpp_drp_gpu_311` (the same `id`). @monarin read the source of
  lcls2's `features/psana2-gpu` branch (`9b32dda`). It does the same, and the outer wrappers are
  distinct (`a is b` is false).
- `calib_jungfrau` builds its calibration cache, `raw._odc`, at the first call. Later calls with
  different kwargs **keep the first call's settings**, with only a logged `IGNORED ATTEMPT` warning.
  Per the same source reading, a further lookup re-runs Jungfrau's initializer on the shared
  interface. That resets `_odc` to `None`; it does not create an independent cache.
- So a naive A/B (two lookups, or one detector called with and without `cmpars`) compares the first
  call's settings against themselves.

The first version of the script built one Detector per arm and asserted that their `raw` objects
differed. The assertion failed: both arms had the same `raw`. The version that ran uses one
detector, keeps one `_odc` per arm, swaps it in before each call, and asserts that each cache holds
the expected `cmps` and kwargs. Upstream: [lcls2#161](https://github.com/slac-lcls/lcls2/issues/161)
(@monarin, 2026-10-02) asks `calib()` to honour changed options. Until it is fixed, any A/B through
`det.raw.calib` needs per-arm caches. On lcls2 `master` and psana2-gpu `9b32dda` that is not enough
either. There `det.raw.calib` defaults to the C++ kernel (`cversion=3`), which takes no common-mode
parameters, so `cmpars` is stored in the cache but never applied. The script's `cmps` assertion would
still pass. On those builds, pass `cversion=0` in both arms, as the lcls2#161 reproducer does.
`common_mode_ab.py` passes no `cversion`, so it reproduces the measurement only in an env like
`xpp_drp_gpu_311`, where `det.raw.calib` calls the Python `calib_jungfrau`.

Provenance, all in `experiments/xtc_bridge/`:
[`common_mode_ab.py`](../experiments/xtc_bridge/common_mode_ab.py) is the script that made the
measurement, committed verbatim (md5 `baa3c89e`), run interactively on `sdfiana027` in
`xpp_drp_gpu_311`; it imported a copy of `glint/peakfinder_v4.py` that is byte-identical to the one
in this repo. **Correction to its text:** the docstring's "separate Detector objects" is left over
from the first version described above. The comment that psana returns "the SAME cached Detector"
was written for the version that ran, as a reading of that failure, and is half right: it is the
`raw` interface that is shared, not the Detector wrapper. The code that ran uses one detector, one
shared `raw` and a separate `_odc` per arm. The file is kept byte for byte as run, so the correction
is here and in `common_mode_ab_summary.py`'s docstring.
[`common_mode_ab_run200.log`](../experiments/xtc_bridge/common_mode_ab_run200.log) is its complete
output (one JSON line per event plus the SUMMARY block). Every number above is regenerated from that
log alone, with no psana or data, by
[`common_mode_ab_summary.py`](../experiments/xtc_bridge/common_mode_ab_summary.py), whose output is
[`common_mode_ab_result.json`](../experiments/xtc_bridge/common_mode_ab_result.json) (`--check`
verifies the committed JSON is current). The SNR and bank-edge figures are copied from the log's
SUMMARY block, because the per-peak values were not logged. Re-running the measurement itself needs
the psana2 env: `PYTHONPATH=../../glint python common_mode_ab.py 200`.

### Before glint#219 uses native psana MPI (2026-10-02, revised 2026-10-03, measured 2026-10-04)

Device assignment and psana's MPI peer count do not affect the first experiment. An explicitly
serial reader (`PS_PARALLEL=none`) does not enter psana's GPU-assignment path, however many readers
or GPUs GLINT runs. The path matters once the psana2-gpu route runs under psana's native MPI. Within
native MPI, one node with several GPUs or several EB groups is enough; it does not take several
nodes. The *Memory* point below applies to the first experiment too. The boundary, read from lcls2
`9b32dda` (`psexp/tools.py`, `datasource.py`, `psexp/mpi_ds.py`):
- `PS_PARALLEL` defaults to `mpi`. `DataSource(exp=...)` then returns `MPIDataSource` only when MPI
  reports more than one rank.
- `MPIDataSource` calls `init_gpu_rank()` on GPU BD ranks (the reviewed branch; lcls2#187 removes that
  export and selects the device during `RunParallel` setup instead, see below).
- `PS_PARALLEL=none` makes `DataSource(exp=...)` return `SerialDataSource` without asking MPI for
  the world size. It did not keep MPI from starting: at `9b32dda`, `import psana` reaches
  `detector/UtilsJungfrau.py`, which ran `from mpi4py import MPI` at module level.
  [lcls2#163](https://github.com/slac-lcls/lcls2/pull/163) removed that import (merged into lcls2
  `master` 2026-10-04).

GLINT's own MPI wrapper, `glint_xtc_mpi.py`, uses MPI for its own sharding in the conda1 process.
Each rank spawns its own conda2 reader process for its shard, and that child imports psana.

**Measured (S3DF job 39876333, `sdfampere033`, 2026-10-04).** The setup:
- `srun --mpi=pmix`, 2 ranks with one GPU each;
- each rank spawns a serial child with `PS_PARALLEL=none`, which imports psana and calibrates 3
  r0013 events;
- the release `lcls2_091526` runs as-is, then with lcls2#163's 5-line deletion overlaid on a copy
  of its `psana/`.

| step | child loads `mpi4py.MPI` | child | parent `MPI.Finalize()` |
|---|---|---|---|
| no child (control) | — | — | 0.08 s |
| release as-is | yes | rc 0, correct calib | **hangs** (killed at 300 s) |
| release + lcls2#163 | no | rc 0, identical calib sums | 0.09 s |

`CUDA_VISIBLE_DEVICES` was preserved in every case. Without `--mpi=pmix` the ranks come up as
singletons and nothing hangs, so the hang shows only under a real multi-rank launch.

What this means for which env runs the reader. Checked with a serial `import psana` and
`PS_PARALLEL=none` on `sdfiana027` (2026-10-04; release lines re-checked 2026-10-08):
- **`lcls2_091526`, still the psconda default, loads MPI.** Do not use it as the reader env under
  `srun --mpi=pmix`.
- **`lcls2_100726` does not load MPI.** It is a `master` build from 2026-10-07 at
  `/sdf/group/lcls/ds/ana/sw/conda2/rel/ana/lcls2_100726`, and it includes lcls2#163. Checked by
  putting its `install/` first on `PATH`, `PYTHONPATH` and `LD_LIBRARY_PATH` over the psconda env.
  psana then resolved from that release, and `mpi4py.MPI` was not in `sys.modules`. It is not the
  default yet.
- **`xpp_drp_gpu_311`, the env today's reader uses, does not load MPI.** Its `UtilsJungfrau.py` has no
  `mpi4py` import.
- **`features/psana2-gpu` does not have the fix.** That is the branch the `GpuTask` code lives on
  (lcls2#135, head `9b32dda`). It has diverged from `master`, 162 commits ahead and 20 behind, and its
  `UtilsJungfrau.py` still runs `from mpi4py import MPI` at module level (lines 40-41). So the
  combined env glint#219 needs, if built from that branch, has to carry lcls2#163, by merging
  `master` or cherry-picking `0e630c88a`. Without it the reader child carries the same import that
  hung the `srun --mpi=pmix` parent at `MPI.Finalize()` above. That was measured with `lcls2_091526`,
  not with a psana2-gpu build.

Not run yet: GLINT's actual reader, `xtc_qreader` under `glint_xtc_mpi.py`, on a full build of
lcls2 `master`. That waits for the combined env glint#219 needs. The psana2-gpu reader should still
set `PS_PARALLEL=none` explicitly, and the first launch should check that each reader comes up
serial.

**What psana does in that path today.** The source is @monarin's
[comment on glint#219](https://github.com/slac-lcls/glint/issues/219#issuecomment-5943789718) and
[review of PR #220](https://github.com/slac-lcls/glint/pull/220#pullrequestreview-5397712380). It is
tracked upstream as P1 in [lcls2#155](https://github.com/slac-lcls/lcls2/issues/155), which includes
[the GLINT case](https://github.com/slac-lcls/lcls2/issues/155#issuecomment-5963591248). It comes
from reading the source and has not yet been validated in a launch.
- **Memory budget.** psana2-gpu sizes each worker's GPU memory budget by the peers in its
  event-builder (EB) group, not by the workers that actually share a physical GPU. Depending on the
  topology it can overcount or undercount them:
  - one EB group spanning several nodes overcounts, which shrinks every budget;
  - several EB groups on one GPU undercount, which overcommits it.
- **Device assignment.** The assignment **overwrites `CUDA_VISIBLE_DEVICES`** in GPU BD workers.
  Separately, our own reading of `mpi_ds.py` at `9b32dda` is that it sets the variable to empty
  for the CPU-role ranks (smd0, EB) of a GPU run.

**Coming upstream, not in the reviewed branch.** lcls2#155 plans to:
- preserve the launcher's or application's GPU visibility;
- honour an inherited single-GPU assignment;
- select only within each rank's allowed devices;
- discover the actual GPU-sharing peers across EB groups for the budget.

[lcls2#175](https://github.com/slac-lcls/lcls2/pull/175) implemented this first; it was closed without
merging. Its design notes measured CUDA already initialized after `import psana` (whose CUDA-aware MPI
calls `cuInit` when mpi4py loads), so a later write to the mask is ignored; that measurement stands.
The replacement is [lcls2#187](https://github.com/slac-lcls/lcls2/pull/187), an open draft against
`features/psana2-gpu` (head `4b068a8` on 19 Oct; @monarin's update on glint#256). What it changes:
- selection and discovery happen together during `RunParallel` setup: `discover_peers()` selects the
  BD's device and makes it current with CuPy `Device.use()`. The `PinnedDevice` handoff from
  DataSource to Run is gone, so the P1 that #175's review had open (the selected device not reaching
  the run) does not apply to #187;
- assignment is by physical identity across the node's BD workers: their visible PCI ids are gathered
  and each worker gets a deterministic least-loaded device within its allowed set, so reordered or
  differing visibility lists work without ordinal arithmetic. Sharing groups are keyed by hostname and
  driver-reported PCI id across EB groups. The launcher's mask is not changed;
- shared constants are established once per Run and released at teardown (no BeginStep refresh);
  different selector declarations disable sharing for that device group and use budgeted private
  copies; an IPC failure aborts instead of falling back silently;
- the `init_gpu_rank` export is removed. Integration code follows psana's selected device after Run
  setup rather than calling a helper before `DataSource`.
Not a readiness sign-off: @monarin's review of #187 found an early-close cleanup-order problem (a
closing BD can enter the collective constant release before draining its outstanding EB traffic;
draining through transport termination before the collective release completed a CPU-only real-MPI
reproducer). That fix and the native GPU validation are still open, and GLINT's bridge smoke test
does not exercise that path.

The serial GLINT integration does not have to wait for it.

@monarin's suggested starting configuration for a native-MPI run:
- one EB group: `PS_EB_NODES=1`, `PS_EB_NODE_LOCAL=0`;
- an explicit per-worker `gpu_memory_budget_gb` in `DataSource`. It should be at most the GPU's
  usable capacity, minus the external allocations of every process on that GPU (see *Memory* below),
  divided by the number of psana workers sharing it;
- `n_gpu_streams=1` and a small batch at first;
- a log of hostname, rank and GPU UUID, to check placement before scaling up.

**Where this collides with GLINT.**
- **Device placement.** Each `glint_xtc_mpi.py` rank is meant to see exactly one GPU through
  `CUDA_VISIBLE_DEVICES`:
  - The launcher sets it (the documented launch is `srun --gpus-per-task=1`). `glint_xtc_mpi.py`
    never writes it (glint#256). A write after `import mpi4py` moves the rank only if MPI has not
    already initialized CUDA. In GLINT's conda1 envs it had not (S3DF job 40623083), but lcls2#175
    measured that it had after `import psana` in the psana2-gpu env.
  - Before reading, every rank identifies the GPU it will use physically: CuPy's PCI bus id, or
    torch's UUID (torch >= 2.5; the S3DF envs have 2.1 and 1.11) if CuPy is missing. The wrapper
    stops with the launch fix if a rank sees no GPU, or if two ranks on a node resolve to the same
    GPU, unless `--share-gpu` says they share it on purpose. If neither library can identify the
    device, two or more such ranks on a node also stop the run unless `--share-gpu`: different mask
    strings can name the same GPU, so masks are not compared. Rank 0 logs hostname, rank, mask and
    GPU for every rank. `--gpus-per-node` is removed.
  - **Checked on hardware.** S3DF job 40623083 ran on 2× A100 in both conda1 envs
    (`experiments/xtc_bridge/placement_validation/`):
    - one GPU per task runs, and two tasks on one GPU, or both seeing both GPUs, stop;
    - `--share-gpu` runs;
    - each rank's **conda1 child** lands on the rank's GPU. That probe spawns `sys.executable`
      (`placement_validation/probe_placement.py:33-35`), so it is a child in the *parent's*
      environment and says nothing about the conda2 reader — @monarin's caveat on glint#256.
  - **Checked through the conda2 worker** (S3DF jobs 43534733 and 43534839, 6 Nov 2026, `d7fce31`,
    `srun --mpi=pmix`; scripts and logs for all four jobs below are in
    `experiments/xtc_bridge/placement_validation/conda2/`). No data was opened. The worker is started
    the way `glint_xtc.py` starts the reader — `envbridge.Env.conda(stack="conda2")` +
    `envbridge.Worker` — and is asked what device it holds:
    - 1 rank, `--gpus-per-task=1`: the worker is genuinely conda2 (`xpp_drp_gpu_311`, python 3.11.14,
      CuPy 13.6.0, psana importable) and **resolves to the rank's GPU**;
    - 2 ranks, `--gpus-per-task=1` on 2× A100: both ranks report the identical mask `'0'` while on
      **different** physical GPUs, and each rank's conda2 worker resolves to its own rank's GPU — the
      case that makes identity, not the mask string, the only workable check;
    - 2 ranks on one GPU without `--share-gpu` stop; with `--share-gpu` they run;
    - behind a shifted mask the worker still selects local device zero, and that device
      resolves to a **non-zero physical** GPU. `gpu_identity()` queries
      `cupy.cuda.Device(0)` under the inherited mask, so the local ordinal is always zero
      and only the physical identity behind it moves.

    GLINT left `CUDA_VISIBLE_DEVICES` unchanged in every case.

    **Checked by the driver** (S3DF job 49822313, 14 Dec 2026, `5a21ce4`, 2× A100,
    `srun --mpi=pmix`). The runs above identified the device with `cupy.cuda.Device(0).pci_bus_id`,
    which queries it without creating a context, so `nvidia-smi --query-compute-apps` reported no
    process on any GPU and the driver never corroborated CuPy. Here the conda2 worker allocates
    64 MB and holds it. A context outlives the call that made it, so the driver can still be asked
    which GPU holds that PID:
    - 2 ranks, `--gpus-per-task=1`: rank 0 on `0000:41:00.0` and rank 1 on `0000:81:00.0`, both
      behind the identical mask `'0'`, and `nvidia-smi` names each rank's conda2 worker PID on that
      rank's own GPU. Asked once by the worker and once by the parent, which agree.
    - So the conda2 worker **allocates** on the rank's GPU, and not only resolves to it.

    **The both-GPUs-visible case, through the conda2 worker.** Forcing `CUDA_VISIBLE_DEVICES=0,1`
    inside the task, after Slurm has set its own, gives the mask `'0,1'` on both ranks. Within a
    run both ranks are on one host, where they resolve to the same `0000:41:00.0` and the run
    stops with the launch fix. That is the refusal being tested: `decide_placement` compares
    identities only within a hostname, and the same key on *different* hosts is deliberately
    allowed (`experiments/test_gpu_binding.py`, "same key on different hosts"). Two runs show
    it, job 49822198 with both ranks on `sdfampere003` and job 49822313 with both on
    `sdfampere012`, so the node is reproduced and never the comparison. The 6 Nov
    attempt used `--gpu-bind=none`, saw the mask `'1'`, and so tested the one-GPU collision twice.
    Setting the mask inside the task is deterministic.

    **The `PS_PARALLEL` override is observed** (job 49822313). With the launcher exporting `PS_PARALLEL=mpi` the
    conda2 worker inherits `mpi`, and a call into the real `xtc_qreader.run_to_qframes` leaves
    `PS_PARALLEL=none` behind, which is that override running before psana is imported. It is no
    longer source-verified only.

    **What this does not establish.** The real reader has not processed an event through this path.
    `run_to_qframes` imported psana and overrode `PS_PARALLEL`, then stopped while fetching
    calibration from `psdmint.sdf.slac.stanford.edu` with
    `CERTIFICATE_VERIFY_FAILED: certificate has expired`; that certificate expired 1 Nov 2026. The
    allocation recorded above is therefore a 64 MB probe allocation and not a peak-find under load.
    Closing it needs the certificate renewed or a local calib directory, not a disabled TLS check.

    Under `--gpus-per-task=1` both tasks see the mask `'0'` on different GPUs, so the check has to
    use identity, not the string.

  The conda2 reader inherits that mask, so the torch indexer and the reader's peak-find share one
  device. The reader must stay serial (`PS_PARALLEL=none`) whether or not lcls2#187 lands: this
  serial bridge takes no part in #187's MPI placement. `xtc_qreader.py` sets `PS_PARALLEL=none` before
  it imports psana, overriding any inherited value, so the reader comes up serial whatever the
  launcher exported. Coordinated psana MPI input (SMD0/EB/BD) is tracked in glint#273.
- **Native psana2-gpu (follow-up adapter, glint#219; not started).** It replaces the bridge rather
  than nesting under `glint_xtc_mpi.py`'s sharding. Per @monarin's review of glint#256, GLINT then:
  - keeps the launcher's mask and skips `glint_xtc_mpi.py`'s placement check; psana assigns each BD
    within that mask;
  - initializes torch and CuPy on the device psana selected, never assuming `cuda:0` or recomputing
    the rank-to-device map. With a mask `3,4` and a BD on physical GPU 4, that is local device 1;
  - verifies the physical GPU identity, not the environment string, including a run where the
    assigned local device is 1;
  - budgets memory for every worker's GLINT allocations (see *Memory*), since psana's quota does
    not cover them;
  - makes no CUDA allocation at import, before psana's device is current. `glint/replica_gpu_batch.py`
    and `glint/replica_gpu.py` create tensors at module scope today;
  - orders its CuPy and PyTorch streams, and finishes with a batch before psana reuses its buffers.
    CuPy loads a kernel module once per process, so a kernel's `__device__` globals (a peak counter,
    say) are shared by every GpuTask instance there; a stage that uses them has to serialize across
    streams, as a GpuTask-contract prototype of the peak stage found;
  - submits calibration and peak finding through `GpuTask(function(batch, stream))`, publishing
    compact results first; full indexing inside the BDs can follow, as in glint#219.

  This waits for lcls2#187 (which supersedes #175 and its P1) and its own open cleanup-order fix.
- **Memory.** psana's per-worker quota does not cap GLINT's own allocations: the torch indexer, cupy
  peak-finder scratch and the ring. Neither psana's current EB-group count nor the peer discovery
  planned in lcls2#155 can see GLINT's indexer processes or independent serial readers. This applies
  to one serial reader too. With no `gpu_memory_budget_gb`, a serial reader's automatic budget is
  the whole GPU (`9b32dda`, `gpu/gpu_events.py`, `gpu/gpu_budget.py`). The budget therefore has to
  leave room for the **aggregate** external allocations of every process sharing each physical GPU,
  measured for GLINT at the batch size in use, not guessed. A quota cannot repair a wrong placement.

**So the first native-MPI or multi-GPU run should:**
1. Log hostname, MPI rank and GPU UUID from **both** processes: the GLINT rank (torch) and the psana
   worker (cupy). Treat any mismatch between them, or against the Slurm allocation, as a failure.
2. Measure GLINT's peak device memory on one GPU before choosing `gpu_memory_budget_gb`.
3. Size the budget per physical GPU. First reserve the measured memory of every non-psana process
   on it (GLINT indexers, any independent serial readers). Then divide the rest by the measured
   number of psana workers there.

Not yet tested here. `PS_EB_NODE_LOCAL=1` (one EB group per node) brings psana's peer count closer
to right. That layout has not been validated for GPU runs, though, and @monarin does not recommend
it as the starting point.

---

## What is left

All seven items are closed. Item 6 closed 2026-08-13 as a measurement on Jungfrau 16M (see its
section: the calibrated object is the (`threshold`, `min_snr`) pair; `thr_adu` landed in glint#108),
and was re-measured 2026-08-25 (glint#139) with the interior ASIC seams masked, which replaces the
operating point that measurement recommended without reopening the item.
CI closed via glint#107 and extended since: `.github/workflows/ci.yml` runs the whole CPU-only
layer on every push and pull request — the LUTE model tests, the `experiments/` regression suite
and the `xtc_bridge` script tests — with the GPU (`test_core.py`) and MPI (`test_mpi_smoke.py`)
tests excluded as unhostable. Read the workflow for the current list rather than a count here. What remains is beyond the seven, not blocking them:

1. **`gpu_calib.py` is Epix10ka-family only** and refuses loudly on anything else (item 4).
   Jungfrau and epixHR need their own decode (`UtilsJungfrau` / `UtilsEpixHR`) before they get the
   4.1x — and this now matters more than when it was written: current SFX at MFX runs Jungfrau 16M
   on LCLS-II xtc2, where the psana1 route (and with it `gpu_calib`) does not apply at all.
   A Jungfrau decode needs no common-mode step to match today's psana2 reader, which applies none.
   It does need the pixel offsets, masks and panel order matched (see *Jungfrau common mode on the
   psana2 route*, above; glint#219).
2. **The psana2 route has no GPU-capable default environment**: the conda2 release lacks cupy, the
   one env with psana2+cupy (`xpp_drp_gpu_311`) lacks torch, and activating it under psconda.sh
   requires `unset PYTHONPATH` (the release psana is pinned ahead of the env). The item-6 ladder ran
   as two stages with an npz handoff for exactly this reason; anything productized for current MFX
   data inherits the same split until an env carries all three.
3. **`asic_seam_mask` is not wired into any ingest path** (glint#127, glint#139). On Jungfrau 16M
   the offline stacked pf8 therefore returns seam-dominated peak lists at low rungs (94.6% of
   peaks on an interior ASIC seam at `min_snr` 3–6; 18.7% at the shipped default of 15).
   Wiring it is what unblocks the corrected `(110, 8)` operating point in item 6 — at the shared
   `good` mask in `prep_geometry`, so both `pf8` and `pf8-panel` inherit it (`PF8_MIN_SNR` is one
   constant for both paths) — and it must land WITH that default change, never before or after it,
   because neither knob is safe on its own.
   `width=1` is the measured-sufficient setting.
