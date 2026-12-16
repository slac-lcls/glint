"""Runs INSIDE the conda2 reader env; envbridge resolves "module:qualname".

Closes the three gaps the 6 Nov probe (jobs 43534733/43534839) left open:
  1. that probe only RESOLVED a device. pci_bus_id queries without creating a
     context, so nvidia-smi reported no process and the driver never
     corroborated cupy. Here the worker creates a real context, and once a
     context exists it outlives the call, so the parent can still ask the
     driver which GPU holds this PID.
  2. PS_PARALLEL=mpi was never inherited, so the override was source-verified
     only. real_reader_call runs xtc_qreader's own code path.
  3. the both-GPUs-visible case never reached the conda2 worker.

Plain JSON types only: envbridge's wire takes numpy arrays + JSON.
"""
import os
import socket
import subprocess
import sys

_HELD = {}          # the allocation has to outlive the call that made it


def _smi_for(pid):
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id",
                            "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        rows = r.stdout.strip() or "(none)"
        mine = next((ln for ln in r.stdout.splitlines()
                     if ln.strip().startswith(str(pid))), "none")
        return {"all": rows, "mine": mine}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}


def whoami():
    out = {"pid": os.getpid(), "host": socket.gethostname(),
           "cvd": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "ps_parallel_inherited": os.environ.get("PS_PARALLEL"),
           "python": sys.version.split()[0], "prefix": sys.prefix}
    try:
        import cupy
        out["cupy"] = cupy.__version__
        n = int(cupy.cuda.runtime.getDeviceCount())
        out["n_dev"] = n
        out["pci"] = ("PCI " + cupy.cuda.Device(0).pci_bus_id.upper()) if n else None
    except Exception as e:                  # a CPU reader is an OUTCOME, not a pass
        out["n_dev"] = 0
        out["pci"] = None
        out["cupy_error"] = f"{type(e).__name__}: {e}"[:200]
    try:
        import importlib.util as iu
        out["has_psana"] = iu.find_spec("psana") is not None
    except Exception as e:
        out["has_psana"] = f"error: {type(e).__name__}"
    return out


def allocate_and_hold(mb=64):
    """Gap 1, cheap form: make a context and keep it, so the driver names this PID."""
    try:
        import cupy
        a = cupy.zeros((mb * 1024 * 1024 // 4,), dtype=cupy.float32)
        a += 1.0
        cupy.cuda.Device().synchronize()
        _HELD["a"] = a
        return {"pid": os.getpid(), "held_mb": mb, "checksum": float(a.sum().get()),
                "pci": "PCI " + cupy.cuda.Device().pci_bus_id.upper(),
                "smi_self": _smi_for(os.getpid())}
    except Exception as e:
        return {"pid": os.getpid(), "alloc_error": f"{type(e).__name__}: {e}"[:300]}


def real_reader_call(exp, run, zdist, max_events=4, rank=0, nranks=1, det="jungfrau"):
    """Gaps 1 and 2 at full strength: the ACTUAL reader on real data.

    run_to_qframes sets PS_PARALLEL='none' itself, immediately before importing
    psana, and peak-finds on the GPU, so this exercises the override against an
    inherited value and allocates for real instead of only resolving a device.
    """
    before = os.environ.get("PS_PARALLEL")
    out = {"pid": os.getpid(), "ps_parallel_inherited": before}
    try:
        import xtc_qreader
        res = xtc_qreader.run_to_qframes(exp, int(run), det=det, zdist=float(zdist),
                                         max_events=int(max_events),
                                         rank=int(rank), nranks=int(nranks))
        out["ok"] = True
        out["events"] = int(len(res.get("events", []) or []))
        out["n_qframes"] = int(len(res.get("qframes", []) or []))
        try:
            out["peaks_total"] = int(sum(int(p) for p in (res.get("counts") or [])))
        except Exception:
            out["peaks_total"] = None
    except Exception as e:
        out["ok"] = False
        out["reader_error"] = f"{type(e).__name__}: {e}"[:500]
    out["ps_parallel_after"] = os.environ.get("PS_PARALLEL")
    try:
        import cupy
        out["pci"] = "PCI " + cupy.cuda.Device().pci_bus_id.upper()
    except Exception as e:
        out["pci"] = None
        out["cupy_error"] = f"{type(e).__name__}: {e}"[:200]
    out["smi_self"] = _smi_for(os.getpid())
    return out
