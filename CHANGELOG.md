# Changelog

Pull-request numbers refer to `slac-lcls/glint`. Measured figures live in `experiments/check_numbers.py --facts` and
in the pages it guards; this file names what changed, not how much.

## Unreleased

### Known-cell rescue in batches
- `--rescue batch`, `hybrid_index(rescue="batch")`: the frames the blind search missed get their known-cell search
  in GPU batches of 120 (`index_fused`) where the default searches them one at a time. A run with many missed
  frames gets faster. The two engines index about the same number of frames and not exactly the same ones, so the
  default is unchanged. Not with `--select matched`.

### Detector distance
- `--images`: a `.geom` `clen` with a unit (`120 mm`, `0.12 m`, also after an HDF5 path) or written per panel is now
  read. A `clen` that is missing, unreadable, or an HDF5 path absent from the `.cxi` stops the run and names the
  line. All of these were read as 0.1 m without a message, in peak finding and in `--integrate`. Panels with
  different `clen` are refused on this route.
- `--peaks --integrate`: a `.geom` with `clen` only per panel was indexed at that distance and integrated at 0.1 m.
  Both now use the panel's own value, and the stream header states it.
  A panel with no `clen` of its own and no global one is integrated at 0 plus its `coffset`, where it was indexed.
- `--images` and `--peaks`: every chunk of the stream states the `clen` its frame was read at. Without `--integrate`
  it said 0.15 m, and with it, frames without a crystal did when `clen` is an HDF5 path.
- `--images` names a `clen` that cannot be read when all frames have too few peaks to index. The run used to end in
  "no frames". A bad reading on a blank frame of a run that has others to index is counted on stderr.
- `--images`: a `clen` or `photon_energy` dataset that holds one value as an array is read with any NumPy. NumPy 2.5
  refuses the conversion that was used, and the run stopped. The same for one value per event stored as a column.
- `--images --ring-focus` follows a distance that changes from event to event. The mask was made at the first event's.
- `frames_from_cxi` and `integrate_cxi` compare panels under `clen_scale` when it is given.
- `--images` and `--peaks` refuse a panel whose `clen` + `coffset` is 0 or not finite, e.g. a `.geom` with neither, or
  an encoder that reads 0. Every predicted spot then fell on the beam center.
- `--images --min-peaks 0`: the chunk of a blank frame whose distance could not be read has no
  `average_camera_length` line. It said 0.15 m.

### Streaming driver
- `StreamDriver(recurrence_alpha=...)`: an opt-in second lock rule for low-hit-rate runs, where the vote's
  pool-share gate cannot be met. A cell locks when it recurs as a frame's top blind candidate more often than
  its own lattice recurs on azimuth-scrambled copies of the same frames, four per frame (`glint.recurrence`). Off by default.
- The same rule checks a passing cell's finer lattices (index 2-4) before locking, so a supercell does not
  lock in place of the cell it contains (`recurrence_kw`).
- With `alias_gate` set, the frames kept for gating a recurrence decision are bounded
  (`glint.recurrence.RecurrenceEvidence`): the last 1024 frames with a candidate, plus the first 64 voters of
  each lattice seen on two or more frames, at most 4096 in all, least-supported lattice dropped first.

### Fixed
- `same_lattice` called two copies of one lattice different when its shortest vectors tie in length (face-centered
  cubic, rhombohedral with c/a above about 2.45, some body-centered orthorhombic cells), so the known-cell path
  dropped correctly indexed frames and the consensus split its votes. It now looks for an integer change of basis
  between the two cells. It also stops matching different lattices that share only their sorted `|cos|`, so a cell
  with 84 degrees between a and b no longer matches one with 84 degrees between b and c. The same
  rule is used by the consensus, the streaming lock, the recurrence rule, the alias gate and the fused engine.
  The known-cell engines run this check on a whole batch at once, with the reference cell reduced once, and the
  fused engine tries other bases only for the frames that need them. The verdicts are those of `same_lattice`.
  The consensus vote compares each group with all remaining cells in one step, with the same groups as before.
- The known-cell engines' setting repair missed frames of a monoclinic cell whose unique axis is the longest, and
  did not run on such a cell when no Laue class was given. The metric deviation is now relative to each pair of
  axes, and `KC_SETTING_TOL` (default now 0.005) is on that scale.
- Peak finding (`peakfinder_v4` default fp64 kernel, `peakfinder9` kernel): the local background variance
  squared the ring mean after rounding it to float, so on a high background with low noise the variance, the
  SNR and the peak flags changed with a constant pedestal, and some rings clamped to zero variance. It now uses
  the accumulator-precision mean. The opt-in shifted fp32 kernel (`PFV4_FP32=1`) was not affected.
- Both finders write `sub = 0` at pixels that are not valid, so an infinite pixel no longer leaves an infinite
  `sub`. No peak list changes: `sub` was only summed over valid pixels.
- `glint_xtc_mpi.py` without `--cell`: each rank voted on its own shard, so ranks could lock different cells or
  refuse, and the merged stream and the log did not say so. The run now takes one consensus vote over every
  rank's hypotheses (`hybrid_index(vote=...)`), and rank 0 logs the cell or the refusal. With `--cell` the output
  is unchanged.
- A `glint_xtc_mpi.py` rank that raises now aborts the job. Before, the other ranks waited for it.
- An envbridge worker (the psana 2 reader) now stops when its caller dies during a call. Before, it kept reading, and
  held its GPU, until the call returned.

## v0.1.1 (2026-10-21)

This is the version cited in the revised manuscript of *Real-time blind indexing by cross-frame consensus*
(arXiv:2609.07722). The tag points at commit `8143f8d`. The paper names the one result that was made at a
different commit.

To cite GLINT, use the paper and the software record, DOE CODE doi:10.11578/dc.20261006.1.
[`CITATION.cff`](https://github.com/slac-lcls/glint/blob/main/CITATION.cff) carries both. The DOE CODE record was
registered for v0.1.0.

### Blind search
- A basis that the anneal flattened onto a plane is scored out (#268).
- `has_cell` also skips a basis whose axes nearly lie in a plane (#267).

### Solution files
- `write_solution_file` skips a frame with no usable cell. Before, one such frame lost the whole file (#263).
- With no `--cell` given, every frame of a run is written in one axis setting for triclinic, primitive monoclinic
  and rhombohedral lattice codes. A base-centered code still needs `--cell` (#265).

### psana2 bridge (`glint_xtc.py`)
- `--geom` works on psana2, and there is a `--pf8-thr-adu` flag (#271).
- The stream carries each frame's observed peaks, and the orientation is written in CrystFEL's frame (#272).
- `--help` exited with an error on a bare `%` in the help text of `--geom`. It is fixed and tested in CI (#257).

### Peak finding and geometry
- A non-finite q is treated as a masked pixel, so one NaN in the q-map no longer breaks peakfinder8 (#259).
- The `--images` route applied a global `coffset` from the `.geom` file twice. It now applies it once (#255).
- The `peakfinder_v4` docstring no longer says it agrees with psalgos `peaks_droplet`. That agreement is not
  verified (#258).
- The peak-finder docstrings no longer point at material outside this repository (#261).

### Number guard and CI
- `check_numbers` computes an exact McNemar p that does not overflow past 1,023 pairs (#270), and it guards the
  revised manuscript (#262).
- The PyTorch 1.11 job pins `numpy<2` (#269).

### Documentation
- README, `CITATION.cff` and the changelog carry the DOE CODE DOI, the authors and an ORCID (#252, #253, #254).
- `STATUS` records which lcls2 release has lcls2#163 (#260).

### Known at this tag
- `pyproject.toml` and `CITATION.cff` at this commit still say 0.1.0.
- The CI run on the tag fails in the PyTorch 1.11 job. The cause is the runner image, and `main` has the fix.

## v0.1.0 — 2026-10-06

The state of the code behind *Real-time blind indexing by cross-frame consensus* (arXiv:2609.07722) and the first
public release under the licence in `LICENSE.md`. Registered with DOE CODE as record 193615, DOI
[10.11578/dc.20261006.1](https://doi.org/10.11578/dc.20261006.1) (approved 7 Oct 2026).

### Blind indexing and consensus
- Gridless multi-start front end (M1–M6) with the fused M3 kernel on by default (#30, #39); the M3 peak cap and a
  degenerate-intensity guard (#37); step-count and peak-weight effects measured and bounded (#125, #126).
- Cross-frame consensus: order-independent voting by default (#102), a degenerate cell no longer aborts the vote
  (#109), merged groups recounted against the locked representative (#187), the lock keyed on pool share,
  runner-up margin and alias tightness (#83, #87, #122).
- Alias gate scores frames rather than the pooled cloud and guards the primary lock as well as relocks (#111,
  #112); HNF sublattice enumeration corrected (#179).
- Opt-in escalation: a deeper known-cell search on frames that still fail the gate, accepted only against the
  frame's own azimuth-scrambled copies, batched (#208, #211); opt-in best-matching candidate selection (#215).
- `same_lattice` made symmetric (#197); `misorientation_deg` compares lattices, not bases (#207); one Bravais-aware
  axis standardizer for frames and the reference cell (#185); the Miller-index box bounds each index by qmax·|a_i|,
  so oblique cells are enumerated whole in every |q| ≤ qmax search, the alias gate's included (#240).

### Known-cell engine
- CUDA-graphed, then fully fused known-cell registration (`index_fused`) with on-device staging (#14, #16);
  candidate axis split across blocks (#167); fp32 working precision by default with `KC_FP=64` to restore fp64
  (#15, #209).
- Full azimuth turn on oblique cells (#22); both handednesses seeded on oblique cells and the reference setting
  recovered (#225).
- The coarse anchor-direction grid used only where it resolves the cell (L0·qmax ≤ 25), the full grid elsewhere
  (#227); cached fp32 CUDA graphs keep the cell parameters they were captured against (#229).

### Streaming driver (`glint.stream_driver.StreamDriver`)
- Device-resident ring: peak finding, batched indexing, integration against the still-resident pixels and a
  running merge (#19), with the merge scatter-add on the GPU (#52) and a fused prediction gate (#50).
- Blind warm-up with a sequential-stop consensus and adaptive re-lock (#54); peak-triaged, fanned-out warm-up and
  double-hit detection (#56, #99, #100); warm-up rescue and the watchdog's individual rescue; miss-buffer rescue;
  a dead fan-out degrades instead of crashing (#156).
- Opt-in retry cascade on gate-failing frames (#145); merge under a chosen Laue class (#186); named cell registry,
  per-frame event trace and peaks-in ingest (#199); best-fit cell assignment (#204); per-lattice scoring of
  double hits (#206); ring slots for hits only and pixels kept for the retroactive rescues (#212); adaptive effort
  (`effort=`), the known-cell depth following the hit rate with a chance-controlled deep search on the misses
  (#213); an opt-in chance floor on the live gate fitted on a lattice-free null (#214); alias-gate refusals reported
  in `stats()` (#164).
- Live detector-geometry refinement as a running accumulator, diagnostic only (#55); CrystFEL stream output with
  per-frame drift and provenance, observed peaks on request, per-frame completeness flag.
- The committed recorder and two recorded replays with provenance (#199, #200, #201, #202, #203, #205); an empty
  CrystFEL event id (`Event: //`) names no frame rather than a bad one (#228); `flush()` empties the ring even when
  a batch raises (#242); a frame the ring's dtype cannot hold losslessly is refused rather than cast (#245); merging
  under a Laue class derived from the header reads the centering, so hexagonal + H/R is -3m1 (#248).

### Front ends, command line and pipelines
- `glint` command: peaks + geometry, pre-bridged q, or raw images through GLINT's own peak finder; `--integrate`,
  `--tofile` (#43), `--escalate` (#208), `--gate` with an optional chance floor (#216, #224), `--select` (#215);
  solution files in the reference cell's setting (#221).
- Non-finite and zero-length q rows dropped wherever q enters an indexer (#226). `import glint` loads its public
  names on first use, so NumPy-only submodules import without SciPy (#234); `h5py` declared as a dependency
  (#169); `import fftindex` no longer exits the interpreter (#239).
- `--integrate` predicts at `--wavelength` and stamps that energy in the stream (#241); with `--images`, each stream
  chunk states its own photon energy and camera length (#246). `--mode dense` refuses `--cell` and the other
  sparse-only options instead of dropping them silently, and `--mode auto` with `--cell` stays sparse (#249).
- CrystFEL geometry bridge with one geometry core behind both entry points (#20, #25); the `data =` key forwarded
  to integration (#155); un-assembled multi-panel stacks integrated slab-locally (#157), and read as one event per
  stack by the `--images` peak finder too (#244); `.geom` bad-region blocks are bad regions, not panels, and bare
  `x`/`-y` direction terms mean ±1 (#243).
- Peak finders: peakfinder8 with the absolute ADU floor and interior ASIC seams masked (#108, #127), peakfinder9,
  and the adaptive dual-threshold finder with a fused one-pass reduction and sync-free labelling (#41, #51, #174);
  masked and non-finite pixels take no part in the v4, pf9 and pf8 finders' arithmetic, and an opt-in per-panel
  finder searches a multi-panel slab one panel at a time (#231, #232); the LUTE task exposes `--gate` (#239).
- LUTE task `GLINTIndexer` with integration and a self-contained front end (#23), raw xtc as a third frame source
  (#88), the activate-installation trap fixed (#141), no default `executable` outside an installed copy
  (#235), and a measured status record (`lute/STATUS.md`, #220).
- xtc ingestion for LCLS-I and LCLS-II in one command, MPI-sharded, with a start-up geometry manifest (#47, #48,
  #104, #105); its `--integrate` predicts each event at its own wavelength, in CrystFEL's frame, on one detector
  plane (#233).

### Integration and merge
- Fused GPU box integration, bit-exact on detector dtypes (#17, #18); robust-mean background and event-aware
  integration (#142); non-positive intensities kept (#132).
- The live merge refuses frames with no measured mean intensity and keeps I ≤ 0 (#230).
- Symmetry-constrained refinement and a partiality merge model (#53, synthetic); `refine_bravais` puts any start
  basis in the conventional setting before refining (#247).

### Validation, numbers and reproducibility
- CPU test suites on GitHub Actions, mirrored locally by `experiments/run_ci_locally.py` (#107, #124, #165).
- `experiments/check_numbers.py`: the FACTS table and the guard over the README, the docs, the manuscript and the
  decks (#24 and many follow-ups); `REPRODUCING.md` maps every table and figure to what regenerates it (#161).
- The strict gate canonicalised in one place (#170, #172); goldens with a shared cases module (#135).
- Docs: onboarding with the blind-vs-known-cell walkthrough and the streaming driver as a fourth path, the
  driver's option reference checked against the constructor by CI (#21, #217, #223).

### Licensing and release
- BSD-3-Clause licence with the SLAC/DOE enhancements grant-back, SLAC copyright notice, third-party notices with
  verified upstream terms and data provenance (#114, #133, #150, #166, #193); funding acknowledgment in TT&SP's
  wording (#194, #195).
- Release preparation: `CITATION.cff` and this changelog (#236); internal message drafts out of the tree (#237); the
  CBXD material moved to `slac-lcls/glint-cbxd` (#238); the docs brought up to date for the release, including the
  merge-route measurement on mfx100848724 r51 (#250).

### Research scripts (not shipped in the wheel)
- Powder auto-indexing package and pipeline (#177); FPGA-grade peak emission study (#189). The convergent-beam
  (CBXD) scripts, data and results (#10, #13, #149) moved to `slac-lcls/glint-cbxd` before this release (#238),
  until the companion paper is out.
