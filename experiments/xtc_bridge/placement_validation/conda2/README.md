# The conda2 worker on real hardware (glint#256, follow-up)

Scripts and logs behind the conda2 bullets in `lute/STATUS.md`. Unlike `../probe_placement.py`, which asks a child
in the parent's conda1 env, these start the worker the way `glint_xtc.py` starts the reader
(`envbridge.Env.conda(stack="conda2")` + `envbridge.Worker`) and ask that worker which GPU it holds.

| job | date | node | glint | scripts | log |
|---|---|---|---|---|---|
| 43534733 | 6 Nov 2026 | sdfampere026, 1 A100 | `d7fce31` | `j256_ac.sbatch`, `probe_real_reader.py`, `j256_worker.py` | `j256_ac_43534733.out` |
| 43534839 | 6 Nov 2026 | sdfampere020, 2 A100 | `d7fce31` | `j256_bd.sbatch`, same probe and worker | `j256_bd_43534839.out` |
| 49822198 | 14 Dec 2026 | sdfampere003, 2 A100 | `5a21ce4` | `gap.sbatch`, `probe_gap.py`, `g256_worker.py` | `gap_49822198.out` |
| 49822313 | 14 Dec 2026 | sdfampere012, 2 A100 | `5a21ce4` | same | `gap_49822313.out` |

The logs are verbatim. Their PMIx `munge` and `openib` banners are site noise. The scripts are not exactly as run: a few
internal comment lines were removed from the two `j256_*.sbatch` files, and three flaws listed at the end were fixed
after these jobs. The fixed scripts have not been rerun on a GPU.

How to read them:
- **49822198 ran only step C.** Steps A, B and D stopped with "Invalid GRES specification" before starting. The
  allocation, `PS_PARALLEL` and real-reader results are all from 49822313. `gap.sbatch` is the version 49822313 ran.
- **The 6 Nov jobs opened no data.** The probe passes `--exp mfx101343025 --run 194` to the wrapper's parser and asks
  the worker for its device.
- **`b-stop` in 43534839 did not test what its title says.** Both ranks saw the mask `'1'`, so it repeats the
  one-GPU collision. Step C of `gap.sbatch` is the both-GPUs-visible case.
- **Step D did not allocate.** The reader stopped on an expired calibration-server certificate, and `nvidia-smi` lists
  no process. Its `worker_allocates_on_parent: true` only means the device resolved.

Fixed in the scripts after these jobs ran:
- **`worker_allocates_on_parent` was written on every step.** Only `STEP=alloc` tests it, so `probe_gap.py` now writes it
  only there. In `gap_49822313.out`, ignore the `true` on step D and the `false` on both ranks of step B.
- **PIDs were matched by prefix.** `g256_worker.py`, `probe_gap.py` and `probe_real_reader.py` took the first
  `nvidia-smi` row that started with the worker's PID, so 123 would also match 12345. They now compare the whole PID.
  Every PID matched in these logs is exact: 12 of 12 in the two `gap_*.out` files, and none was matched in the 6 Nov logs.
- **`peaks_total` would have read 0.** `g256_worker.py` summed a `counts` field that `run_to_qframes` does not return.
  It now counts the rows of the per-frame `peaks` arrays. No run here got that far, so the number is in none of the logs.
