#!/usr/bin/env python3
"""glint#256: close the three gaps the 6 Nov conda2 probe left open.

Same shape as placement_validation/probe_real_reader.py: mpi4py first, as
glint_xtc_mpi.main() does, the wrapper's own agree_on_placement on every rank,
and the reader worker brought up the way glint_xtc.py brings it up
(envbridge.Env.conda(stack="conda2") + envbridge.Worker). What is new is what
the worker is asked to DO: create a context and hold it, or run the real
reader, so the driver can corroborate cupy instead of only resolving a device.

STEP=alloc  worker allocates and holds; parent and worker both ask the driver
STEP=psp    worker reports the inherited PS_PARALLEL
STEP=real   worker runs xtc_qreader.run_to_qframes on real data
"""
import json
import os
import socket
import subprocess
import sys

from mpi4py import MPI                      # FIRST, as glint_xtc_mpi.main() does

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
STEP = os.environ.get("G256_STEP", "alloc")
ROOT = os.environ["GLINT_ROOT"]
BRIDGE = os.path.join(ROOT, "experiments", "xtc_bridge")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BRIDGE)

import glint_xtc_mpi as W                   # noqa: E402
import envbridge                            # noqa: E402

EXP = os.environ.get("G256_EXP", "mfx101343025")
RUN = os.environ.get("G256_RUN", "194")
ZDIST = os.environ.get("G256_ZDIST", "0.124285")

cvd_parent = os.environ.get("CUDA_VISIBLE_DEVICES")
env_before = dict(os.environ)
args = W.build_parser().parse_args(
    ["--exp", EXP, "--run", RUN, "--zdist", ZDIST] + sys.argv[1:])
problems, records = W.agree_on_placement(comm, args, os.environ)
mine = next(r for r in records if r["rank"] == rank)
env_unchanged = dict(os.environ) == env_before


def smi_for(pid):
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id",
                            "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        return {"all": r.stdout.strip() or "(none)",
                "mine": next((ln for ln in r.stdout.splitlines()
                              if ln.split(",")[0].strip() == str(pid)), "none")}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}


reader_env = envbridge.Env.conda(os.environ.get("G256_READER_ENV", "xpp_drp_gpu_311"),
                                 stack="conda2", pythonpath=[BRIDGE, HERE])
worker = {}
try:
    with envbridge.Worker(reader_env, call_timeout=1800) as w:
        worker["whoami"] = w.call("g256_worker:whoami")
        pid = worker["whoami"].get("pid")
        if STEP == "alloc":
            worker["alloc"] = w.call("g256_worker:allocate_and_hold", 64)
            # asked while the worker is still alive and still holding it
            worker["smi_from_parent"] = smi_for(pid)
        elif STEP == "real":
            worker["real"] = w.call("g256_worker:real_reader_call", EXP, RUN, ZDIST,
                                    int(os.environ.get("G256_MAXEV", "4")), rank, size)
            worker["smi_from_parent"] = smi_for(pid)
except Exception as e:
    worker["worker_error"] = f"{type(e).__name__}: {e}"[:400]

wk = worker.get("whoami", {})
info = {"rank": rank, "step": STEP, "host": socket.gethostname(),
        "parent_cvd": cvd_parent, "parent_key": mine["key"],
        "parent_status": mine["status"], "parent_detail": mine["detail"],
        "glint_left_mask_unchanged": env_unchanged,
        "worker": worker,
        "worker_resolves_to_parent": bool(wk.get("pci")) and wk.get("pci") == mine["key"]}
# Allocation is only established by STEP=alloc, where the worker still holds the
# buffer while the driver is queried by PID. STEP=real reports the device the
# reader resolved to, which is a context-free query and says nothing about
# allocation, so no allocation field is emitted for it. Read smi_from_parent
# instead: that is the driver's own answer for that PID. Logs from 14 Dec 2026
# predate this gate and carry the field on every step.
if STEP == "alloc":
    alloc_pci = (worker.get("alloc") or {}).get("pci")
    info["worker_allocates_on_parent"] = (bool(alloc_pci)
                                          and alloc_pci == mine["key"])
allinfo = comm.gather(info, root=0)
if rank == 0:
    print("ARGV", sys.argv[1:], "| STEP", STEP,
          "| exported PS_PARALLEL", os.environ.get("PS_PARALLEL"), flush=True)
    print("\n".join(W.placement_summary(records)), flush=True)
    for p in problems:
        print("PROBLEM", p, flush=True)
    print("VERDICT", "STOP" if problems else "RUN", flush=True)
    for i in allinfo:
        print("RANK", json.dumps(i), flush=True)
