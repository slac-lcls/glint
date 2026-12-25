#!/usr/bin/env python3
"""glint#256: does the REAL conda2 reader land on the rank's GPU?

The difference from placement_validation/probe_placement.py, which is the whole point of this job:
that probe spawned `sys.executable -c "import cupy..."` -- the PARENT's conda1 interpreter, in the
parent's env. Mona's caveat is that this says nothing about the actual reader. Here the worker comes
up through `envbridge.Env.conda(..., stack="conda2")` + `envbridge.Worker`, exactly as
glint_xtc.py:168-182 starts it, and we ask the WORKER what GPU it holds.

Identity is cupy's pci_bus_id (conda2 has cupy 13.6.0 and NO torch; conda1 has torch 2.1, whose
get_device_properties has no .uuid -- that needs >= 2.5). Plus nvidia-smi compute-apps matched by the
worker's PID, as a witness that depends on neither library. NEVER the CUDA_VISIBLE_DEVICES string:
under --gpus-per-task=1 both ranks see '0' on different GPUs.
"""
import json, os, socket, subprocess, sys

from mpi4py import MPI                      # FIRST, as glint_xtc_mpi.main() does

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
ROOT = os.environ["GLINT_ROOT"]
BRIDGE = os.path.join(ROOT, "experiments", "xtc_bridge")
sys.path.insert(0, BRIDGE)

import glint_xtc_mpi as W                   # noqa: E402
import envbridge                            # noqa: E402

cvd_parent = os.environ.get("CUDA_VISIBLE_DEVICES")
env_before = dict(os.environ)
args = W.build_parser().parse_args(
    ["--exp", "mfx101343025", "--run", "194", "--zdist", "0.124285"] + sys.argv[1:])
problems, records = W.agree_on_placement(comm, args, os.environ)
mine = next(r for r in records if r["rank"] == rank)
env_unchanged = dict(os.environ) == env_before


reader_env = envbridge.Env.conda(os.environ.get("J256_READER_ENV", "xpp_drp_gpu_311"),
                                 stack="conda2", pythonpath=[BRIDGE, "/sdf/home/s/smarches/jac_r1_jobs_20261015/pr256"])
worker = {}
try:
    with envbridge.Worker(reader_env, call_timeout=600) as w:
        worker = w.call("j256_worker:whoami")   # module:qualname, NOT a function object
        # independent witness: what does the DRIVER say this PID holds?
        smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,gpu_bus_id",
                              "--format=csv,noheader"], capture_output=True, text=True)
        worker["smi_compute_apps"] = smi.stdout.strip() or "(none)"
        worker["smi_for_my_pid"] = next(
            (l for l in smi.stdout.splitlines() if l.split(",")[0].strip() == str(worker.get("pid"))), "none")
except Exception as e:
    worker = {"worker_error": f"{type(e).__name__}: {e}"[:400]}

info = {"rank": rank, "host": socket.gethostname(),
        "parent_cvd": cvd_parent, "parent_key": mine["key"], "parent_status": mine["status"],
        "parent_detail": mine["detail"], "glint_left_mask_unchanged": env_unchanged,
        "worker": worker,
        "worker_matches_parent": bool(worker.get("pci")) and worker.get("pci") == mine["key"]}
allinfo = comm.gather(info, root=0)
if rank == 0:
    print("ARGV", sys.argv[1:], flush=True)
    print("\n".join(W.placement_summary(records)), flush=True)
    for p in problems:
        print("PROBLEM", p, flush=True)
    print("VERDICT", "STOP" if problems else "RUN", flush=True)
    for i in allinfo:
        print("RANK", json.dumps(i), flush=True)
