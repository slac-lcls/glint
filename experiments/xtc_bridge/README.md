# GLINT ← xtc, one command (LCLS-I *and* LCLS-II)

GLINT can already peak-find and index its own frames from a `.cxi` (`--images`). This reads **`xtc`
directly**, GPU peak-finds, and indexes — for data that never becomes a `.cxi` — as a **single
command**, for both data eras.

## The two eras are not symmetric

| data | framework | where the reader runs | bridge? |
|---|---|---|---|
| **xtc1** (LCLS-I: MFX/CXI, the bulk of existing data) | psana1 | **in the GLINT env** — psana1 + torch coexist | **no** — in-process |
| **xtc2** (LCLS-II) | psana2 | conda2 — numpy 2.3, no torch | **yes** — [envbridge](envbridge/), vendored here |

psana1 lives in the GLINT env (`ana-4.0.58`) alongside torch, so xtc1 is read **in one interpreter, no
bridge** — the simpler path, and where most data is. xtc2's psana2 needs numpy 2.3 and cannot co-import
with torch, so its reader runs in conda2 and only the q-vectors cross the pickle-free wire. Both paths
share the same peak-find + q core and end at the same GLINT blind `hybrid_index` → CrystFEL `.stream`.

## Run

```bash
source /sdf/group/lcls/ds/ana/sw/conda1/manage/bin/psconda.sh
conda activate ana-4.0.58-py3-minipytorch

# xtc1 (LCLS-I) — in-process, the default
python glint_xtc.py --exp <exp> --run <run> --det jungfrau --zdist 0.246 -o out.stream

# xtc2 (LCLS-II) — over the bridge (envbridge ships in ./envbridge)
python glint_xtc.py --exp <exp> --run <run> --zdist 0.246 --psana 2 -o out.stream
```

`--psana 2` needs nothing extra installed: envbridge is vendored in [`envbridge/`](envbridge/).
The reader reads the whole run in one call, so it has no time limit by default; `--bridge-timeout
SECONDS` sets one.
Add `--cell "a b c al be ga"` for known-cell; `--reader-env` picks the conda2 env (default `xpp_drp_gpu_311`).

## Scale out (MPI) — how a LUTE/slurm task runs it

`glint_xtc_mpi.py` is the same body sharded across ranks: each rank owns event `i` where `i % nranks
== rank` (round-robin, so indexable frames that cluster in time still spread evenly), reads + indexes
its shard into a partial `.stream`, and rank 0 concatenates. Same flags as `glint_xtc.py`, both eras.
Without `--cell` the ranks take one consensus vote: rank 0 pools the blind hypotheses of every rank, votes
once, logs the cell (or the refusal) and broadcasts it, so the cell does not depend on the number of ranks.
The vote runs on rank 0 alone and its cost grows as the square of the number of hypotheses, as in a 1-rank
run; on a large run the other ranks wait for it (on one Mac CPU core, 1 s for 1,000 frames and 50 s for 8,000
at three hypotheses per frame), so pass `--cell` when the cell is known.
If one rank raises, the wrapper aborts the whole job so the others do not wait for it:

```bash
# -n = ranks = event shards. Give each rank ONE GPU so its peak-find + index (and, for xtc2, the
# conda2 bridge worker it spawns and shares an env with) land on a distinct device.
srun -n 8 --gpus-per-task=1 python glint_xtc_mpi.py --exp <exp> --run <run> --zdist 0.246 -o out.stream            # xtc1
srun -n 8 --gpus-per-task=1 python glint_xtc_mpi.py --exp <exp> --run <run> --zdist 0.246 --psana 2 -o out.stream  # xtc2
```

The global event index is written into each chunk, so per-rank chunks never collide and the merge is a
plain header-once concatenation. GPU placement: the launcher gives each rank its GPU
(`--gpus-per-task=1` / `--gpu-bind`), and the wrapper **never writes `CUDA_VISIBLE_DEVICES`**. The rank's
indexer and its reader inherit the same mask and both use its first device. Before reading, every rank
identifies that device physically (CuPy's PCI bus id; torch's UUID, torch >= 2.5, if CuPy is missing),
and the wrapper stops with the launch fix if a rank sees no GPU, or if two ranks on a node would use the
same GPU, unless `--share-gpu` says they share it on purpose. If neither can identify the device, two
or more such ranks on a node also stop the run unless `--share-gpu`: different mask strings can name the
same GPU (a UUID and its prefix, an ordinal and a UUID), so masks are not compared. Rank 0 logs every rank's hostname, mask
and GPU. The reader's own device is inferred from the inherited mask, not checked separately. `--gpus-per-node` / `GLINT_GPUS_PER_NODE`, which
used to rewrite the mask, are removed and now exit with that fix. A rewrite after `import mpi4py` moves the
rank only if MPI has not already initialized CUDA; that held in GLINT's conda1 envs but not in psana2-gpu's
(lcls2#175, now superseded by lcls2#187, which keeps the same contract). Hardware check: `placement_validation/` (S3DF job 40623083). For xtc2 the MPI is only at the conda1
level — each rank calls its own conda2 bridge worker with its shard, so there is no MPI inside conda2.

### Related: the online/streaming counterpart (LCLStreamer)

This wrapper is the **file/batch** scale-out. The **online** counterpart is
[LCLStreamer](https://github.com/lclstream/lclstreamer) (V. Mariani *et al.*, SLAC): a **producer**
(MPI on CPU nodes) reads raw `xtc`, serialises batches with `HDF5BinarySerializer`, and **pushes them
over the network** (ZeroMQ `PUSH`/`PULL`) to a **GPU consumer**. Note it covers **both eras** —
`Psana1EventSource` and `Psana2EventSource` are first-class — so it is *not* a psana2-only tool. A
[Jungfrau GPU writeup](https://confluence.slac.stanford.edu/spaces/~ajshack/pages/672473679/Jungfrau+GPU+Computing+with+LCLStreamer)
(A. Shackelford) records ~1.4 GB/s for Jungfrau.

**The difference from envbridge is the node boundary.** LCLStreamer decouples the reader from the GPU
env *across nodes*; envbridge decouples them *within a single node*, in-process. Complementary, not
competing: envbridge sends tiny **q** after an in-reader peak-find (low bandwidth, but the reader itself
needs a GPU); LCLStreamer streams **raw frames** and the consumer does the compute. A streaming GLINT is
the natural LCLStreamer **consumer** — raw frame → peak-find → index on one GPU — reusing its
`Psana1DetectorInterface`/`Psana2DetectorInterface` producer instead of our conda2 reader; that is the
device-resident streaming driver at network scale.

## Pieces

| file | runs in | does |
|---|---|---|
| `glint_xtc.py` | conda1 (torch) | driver: `build_parser`/`read_qframes`/`index_and_write`, `--psana 1\|2` dispatch → `hybrid_index` → `.stream` |
| `glint_xtc_mpi.py` | conda1 (torch) | MPI wrapper: shard events over ranks, one partial stream each, rank 0 concatenates |
| `xtc_core.py` | conda1 or conda2 | shared peak-find + q core + `event_in_shard` (identical for both eras) |
| `xtc_qreader_psana1.py` | conda1 (in-process) | psana1 reader — `DataSource("exp=X:run=N")`, `det.calib`, `det.coords_*` |
| `xtc_qreader.py` | conda2 (via bridge) | psana2 reader — `DataSource(exp=,run=)`, `det.raw.calib`, `GeometryAccess` |
| `test_core.py` | GPU | shared core on synthetic frames with peaks at known positions (no psana) |
| `test_shard.py` | CPU (CI-able) | sharding partition (disjoint/complete/balanced) + stream merge, no psana/MPI/GPU |
| `end_to_end_test.py` + `_sim_qreader.py` | torch env | the bridge call + driver indexing on synthetic q (no psana) |

## Verified (S3DF, A100)

- **Shared core** `test_core.py`: peaks planted at known pixels → the exact expected q is reproduced,
  covering the arithmetic both eras use.
- **psana1 reader** imports in the GLINT env (its psana1 API resolves).
- **End-to-end** `end_to_end_test.py`: the bridge call + `hybrid_index` recover a planted lysozyme cell
  30/30, psana-free.
- **Sharding + merge** `test_shard.py`: round-robin ownership is a disjoint + complete + balanced
  partition (nranks 1–64); the stream merge keeps one header + every chunk, tolerates empty shards, and
  preserves global event ids — all psana/MPI/GPU-free.
- **One cell per run** `../test_mpi_one_cell.py`: a blind run on 8 ranks writes the same chunks as 1 rank, and a
  rank that raises aborts the job. The ranks are threads with a stand-in communicator; the pooled vote has not
  been run under real MPI.
- **envbridge** `test_envbridge_local.py`: codec, transport, worker, error propagation, the PYTHONPATH
  regression and the call timeout, in one env. Cross-env (checked in drp-benchmarks): conda1 numpy
  1.26 ↔ conda2 numpy 2.3, float64 bit-exact.

## The real-data gate — xtc2 VALIDATED, xtc1 pending

The synthetic tests don't exercise the psana **geometry**, the one real risk. Status:

**xtc2 / psana2 — validated on real data.** On a real psana2 Jungfrau16M run whose deployed psana
geometry is a LUTE/BayFAI-refined fit, the reader's per-pixel coord→`|q|` reproduces the full trusted
geometry to **max 0.025 %, median 0.011 %**: the deployed `calibconst` geometry *is* the refined fit (so
no geometry override is needed), the constant-`--zdist` override is an excellent approximation (per-pixel
Z spread ~0.1 mm), and real frames peak-find to sane ring `|q|`. The reader is **self-consistent** —
coords (`get_pixel_coords`) and data (`raw.calib`) are both psana-native order, so there is no internal
segment permutation.

That holds only where a refinement was deployed into psana. On another Jungfrau16M experiment the
calibconst geometry is a placeholder (`EXPERIMENT any`, "Manually created as an example", no per-module
offsets or tilts) while the refinement exists only as a CrystFEL `.geom`. `--geom` now works on psana2
as on psana1. Measured on one of its runs (one A100, October 2026) with the same `coords_from_geom` substitution
before this flag existed, over the 438 frames indexed both ways: median max cell-length error 0.0170 ->
0.0094, median max angle error 1.56 -> 0.79 deg, crystals within 2 % and 2 deg 43 % -> 84 %. Check
the calibconst geometry's header before trusting it.

**xtc1 / psana1 — VALIDATED, and the lesson is that psana's geometry may be the UNREFINED one.**
On `mfx/mfxx49820` r0016 (Epix10ka2M, 6000 events, 2228 frames with peaks), fully **blind** — no
`--cell`:

| geometry | blind consensus cell (Å) | support |
|---|---|---|
| psana `0-end.data` | 76.3 / 80.3 / 89.2 — **wrong**, doubled *c* | 23 |
| **`--geom` btx `r0016.geom`** | **38.3 / 79.1 / 80.3 — correct** | **832** |
| truth (`sample2.cell`) | 38.4 / 79.3 / 79.5 | |

−0.26 / −0.25 / +1.01 % per axis, +0.49 % volume, `same_lattice` true. Nothing in the indexer changed
between those runs — only where X and Y came from. psana's deployed `0-end.data` is the unrefined
2021 starting calibration; btx's refinement exists **only** as a CrystFEL `.geom`, and against it
psana is off by a median 3.16 % in |q|, signed per detector quadrant (±3–5 %), which no `--zdist` can
absorb. **So on any experiment whose geometry was refined downstream, pass `--geom`.**

<details><summary>superseded: the same run before <code>--geom</code> existed</summary>

A suitable
run does exist (the old "raw data is on tape" note was wrong): `mfx/mfxx49820` (Epix10ka2M,
r0016–r0033 staged, ~2.7 TB) carries a btx-refined `results/btx/geom/r0016.geom`, 148 CrystFEL
streams and `sample2.cell` (79.327 / 79.461 / 38.406 Å). Measured on r0016, first 6000 psana events,
fully **blind** (no `--cell`):

| | GLINT | btx |
|---|---|---|
| frames passing peak-find | 2228 | 2249 |
| of the frames btx indexed, peak-found | 97.9% | — |
| on frames btx never called a hit, "indexed" | **1.5%** | — |
| **blind consensus cell (Å)** | **76.4 / 80.3 / 89.3** | **38.4 / 79.3 / 79.5** |

So **hit-finding now agrees with peakfinder8** (2228 vs 2249; spurious down from 100% to 1.5% once
the thresholds below were passed), **but blind indexing picks the wrong lattice.** The short axis
comes out at 76.4 Å ≈ 2 × 38.406 — a doubled *c* — while *b* is right to 1.3%, so the overall scale
(hence `--zdist`) is close and this is not a gross distance error. The consensus locked with support
of only **23 of 2228** frames, and the general-rescue path then propagated that wrong cell to 2098
frames, reporting a meaningless "95% indexed". **Do not quote a rate from this reader until the blind
cell is right** — a high rate against a wrong cell is the failure mode, not a result.

Known-cell mode (`--cell`) does index this data, but that is circular for validating geometry and
cannot stand in for the blind check.

</details>

The per-pixel |q| comparison the xtc2 leg reports is separately **not** reproducible here, because
psana's deployed geometry is not the one the reference was built on (see `--calib-dir` below).

Two things that run needed, both now flags: `--calib-dir` (psana resolves the later, ~16°-tilted
`8-end.data`, while btx refined against `0-end.data` — a 7–15 mm transverse shift that `--zdist`
cannot correct, since it only replaces Z), and `--wavelength` (`ebeamPhotonEnergy()` is ±inf on 100%
of that run's events).

**Residuals (both eras):**

* psana per-pixel **Z is nominal** — `--zdist` overrides it; a wrong value scales every `|q|`. Source it
  from the geometry's refined distance (e.g. a `.poni` `Distance:`).
* coords are the **PSANA frame** (cframe=0), correctly handed for GLINT's blind indexing but **not**
  CrystFEL's lab frame — don't feed these orientations to `indexamajig --indexing=file` unfixed.
  With `--geom`, X/Y are CrystFEL's but Z keeps psana's sign, so pass 1's q is CrystFEL's mirrored in
  z. `--integrate` converts each orientation (`geom_coords.orientation_to_crystfel`) before it
  predicts, and its stream's cell lines are the converted ones; before that fix (review s7-01) every
  box landed on the observed pattern inverted through the beam centre. The orientation-only stream
  is still in the pass-1 frame.
* **handedness/chirality** is mirror-invariant in both `|q|` and cell params, so a powder/geometry check
  cannot catch a global mirror — confirm chirality once on a real crystal (for blind indexing it is just
  the enantiomorph, resolvable downstream).
* if you ever reconcile with an *external* `.geom` (different segment order), the size assert catches a
  size mismatch, not a **permutation** — verify against `det.raw.image()`.

## Known simplifications (correctness-first)

* Within one rank, the reader returns that shard's whole q at once (consensus wants the pooled set
  anyway). Scale-out is by event sharding across ranks (`glint_xtc_mpi.py`); a *streaming* reader that
  overlaps read with index inside a rank is still future work.
* Per-panel peak-find, one `PeakFinderV4` each. Peak centroids rounded to the nearest pixel for the
  coord lookup.

## Tuning the peak finder (do not skip this on a new detector)

`PeakFinderV4`'s **library** defaults are `min_pix=1, min_sig=0.0` — a single pixel over SNR 8 with no
noise floor. On a real multi-panel detector that fires on blank frames, so *every* frame clears
`--min-peaks` and the indexer is fed noise. Measured on mfxx49820 r0016 (300 events): library defaults
pass **100%** of frames where CrystFEL's peakfinder8 calls **28.3%** hits.

So this reader passes thresholds explicitly. Defaults (`xtc_core.PF_*`, overridable per run):

| flag | default | |
|---|---|---|
| `--min-pix` | 3 | min connected pixels per peak |
| `--son-min` | 15.0 | min integrated peak SNR |
| `--thr-high` | 10.0 | seed SNR |
| `--thr-low` | 5.0 | grow SNR |

Those were calibrated on Epix10ka2M at MFX to reproduce peakfinder8: same hit count (85/85 of 300),
94.1% frame-level overlap, and **all 55** of the frames peakfinder8 went on to index. Measured sweep:

```
default(min_pix=1)  300 (100.0%)   min_pix=2  202 (67.3%)   min_pix=3  95 (31.7%)
min_pix=3,son_min=15,thr_high=10  85 (28.3%)  <-- peakfinder8 reference: 85 (28.3%)
```

They are a starting point, not a universal truth — one detector, one run. On a new detector, sweep
against a known hit rate before trusting a rate that comes out of this reader.
