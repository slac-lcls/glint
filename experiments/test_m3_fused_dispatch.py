"""M3 dispatch: the fused kernel only runs the default objective, so a non-default OBJFORM must
take the torch loop (which honours it). Runs on CPU by stubbing fused_m3.available / the kernel.

Fails on the pre-fix _refine, which sent every fp32 CUDA frame to the kernel whatever OBJFORM said.

SKIPS, exit 0, without torch (glint.glint_fast imports it; the CPU CI job installs none), like test_cli_gate.py."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try:
    import torch
except ImportError:
    print(f"SKIP {os.path.basename(__file__)} -- no torch: glint.glint_fast cannot import here")
    sys.exit(0)
import glint.glint_fast as gf
import glint.glint_index as gi
from glint import fused_m3

calls = []
fused_m3.available = lambda Q: True
fused_m3.refine_vec_fused = lambda *a, **k: calls.append("fused") or "fused"
gf.refine_vec = lambda *a, **k: calls.append("torch") or "torch"
gf.M3_FUSED = True
gf.REFINER = "grad"

S0 = torch.zeros(4, 3, 3); Q = torch.randn(20, 3); w = torch.ones(20)
fails = 0
for form, want in [("", "fused"), ("gauss", "torch"), ("vonmises", "torch"), ("softcos", "torch"), ("tent", "torch")]:
    gi.OBJFORM = form; calls.clear()
    gf._refine(S0, Q, w, 1.0)
    ok = calls == [want]
    fails += not ok
    print(f"OBJFORM={form!r:12s} -> {calls}  {'PASS' if ok else 'FAIL (want ' + want + ')'}")
gi.OBJFORM = ""
print("ALL PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
