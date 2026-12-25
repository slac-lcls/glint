"""Runs INSIDE the conda2 reader env, resolved by envbridge as `j256_worker:whoami`.

Must be an importable MODULE, not a closure or a __main__ def: envbridge resolves
"module:qualname" in the worker and its wire takes only numpy arrays + JSON types
(envbridge/__init__.py:230, _codec). My first probe passed the function object and got
"cannot send a 'builtins.function' across the env boundary" -- correctly refused.

Returns plain JSON types only.
"""
import os
import socket


def whoami():
    """What GPU does the REAL conda2 reader process actually hold?"""
    out = {"pid": os.getpid(), "host": socket.gethostname(),
           "cvd": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "ps_parallel_before_psana": os.environ.get("PS_PARALLEL"),
           "python": os.sys.version.split()[0] if hasattr(os, "sys") else None}
    try:
        import sys
        out["python"] = sys.version.split()[0]
        out["prefix"] = sys.prefix
    except Exception:
        pass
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
    # does the reader really force serial psana? xtc_qreader.py:50 sets this BEFORE importing psana.
    try:
        import importlib.util as iu
        out["has_psana"] = iu.find_spec("psana") is not None
    except Exception as e:
        out["has_psana"] = f"error: {type(e).__name__}"
    return out
