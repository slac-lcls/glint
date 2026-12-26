#!/usr/bin/env python3
"""What KC_SOLVE_FP buys under KC_FP=32: the 3x3 normal-equation solve on near-coplanar frames.

anneal_b forms A = sum q q^T and rhs = sum q h^T at the working precision, then solve3x3 casts them to
_SOLVE_FP. This script measures the relative error of that solve on synthetic 12-peak frames whose third
q component is shrunk by `flat` (smaller flat = more nearly coplanar = larger cond(A)), twice: "aligned" keeps the
thin direction on the lab z axis, "rotated" turns each frame by a random rotation. The aligned case is the easy
one for fp32: the small eigenvalue of A sits in A[2,2], summed from small numbers. In a tilted frame it appears
only after cancellation among large entries, which is where an fp32 formation loses digits. Real frames are tilted.

The reference is the engine's own system solved exactly: A = q^T q + 1e-9 I (anneal_b adds that ridge,
`eyes`), rhs = q^T h, in fp64. "formation+solve" builds it from the q each setting actually holds (fp32-rounded
under KC_FP=32, unrounded under KC_FP=64), so it is the error the formation and the solve add. "+ input
rounding" builds it from the unrounded q for every setting, adding the rounding of q to fp32, which no solve
precision recovers. "ridge bias" is the ridged exact solve against the unridged one: the same in every setting.

Each setting runs in its own interpreter because replica_gpu_batch reads KC_FP / KC_SOLVE_FP at import.
CPU, torch only. Usage: python experiments/kc_solve_fp_measure.py [n_frames_per_row]
"""
import json
import os

import numpy as np
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLATS = (3e-2, 3e-3, 1e-3, 3e-4)

_CHILD = r"""
import json, sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
import glint.replica_gpu_batch as rgb
n = int(sys.argv[2]); out = []
for rot, flat in json.loads(sys.argv[3]):
    rng = np.random.default_rng(0); e_in, e_ex, e_rb, conds = [], [], [], []
    for _ in range(n):
        P = 12
        q = rng.normal(size=(P, 3)) * 0.3; q[:, 2] *= flat
        if rot:                                                   # a random proper rotation of the whole frame
            R, T = np.linalg.qr(rng.normal(size=(3, 3))); R = R * np.sign(np.diag(T))
            q = q @ R.T
        h = np.round(rng.normal(size=(P, 3)) * 5)
        q32 = q.astype(np.float32).astype(np.float64)
        ridge = 1e-9 * np.eye(3)
        ref_in = np.linalg.solve(q32.T @ q32 + ridge, q32.T @ h)
        ref_ex = np.linalg.solve(q.T @ q + ridge, q.T @ h)
        ref_nr = np.linalg.solve(q.T @ q, q.T @ h)
        e_rb.append(np.abs(ref_ex - ref_nr).max() / np.abs(ref_nr).max())
        conds.append(np.linalg.cond(q.T @ q))
        Q = torch.tensor(q, dtype=rgb.FP); H = torch.tensor(h, dtype=rgb.FP)
        A = (Q.T @ Q)[None] + 1e-9 * torch.eye(3, dtype=rgb.FP); r = (Q.T @ H)[None]
        X = rgb.solve3x3(A, r)[0].double().numpy()
        own = ref_in if rgb.FP == torch.float32 else ref_ex     # the system this setting actually formed
        e_in.append(np.abs(X - own).max() / np.abs(own).max())   # NaN when the solve divides by a det of 0
        e_ex.append(np.abs(X - ref_ex).max() / np.abs(ref_ex).max())
    nan = int(np.sum(~np.isfinite(e_in)))
    out.append(dict(rot=rot, flat=flat, nonfinite=nan, cond=float(np.median(conds)),
                    vs_fp32_inputs=[float(np.nanmedian(e_in)), float(np.nanpercentile(e_in, 90))],
                    vs_exact_inputs=[float(np.nanmedian(e_ex)), float(np.nanpercentile(e_ex, 90))],
                    ridge_bias=[float(np.median(e_rb)), float(np.percentile(e_rb, 90))]))
print(json.dumps(out))
"""


def run(env_over, n):
    env = {k: v for k, v in os.environ.items() if k not in ("KC_FP", "KC_SOLVE_FP")}
    env.update(env_over)
    rows = [(rot, f) for rot in (False, True) for f in FLATS]
    p = subprocess.run([sys.executable, "-c", _CHILD, ROOT, str(n), json.dumps(rows)],
                       env=env, capture_output=True, text=True, check=True)
    return json.loads(p.stdout)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    arms = [("KC_FP=32 SOLVE=64 (default)", {"KC_FP": "32", "KC_SOLVE_FP": "64"}),
            ("KC_FP=32 SOLVE=32", {"KC_FP": "32", "KC_SOLVE_FP": "32"}),
            ("KC_FP=64", {"KC_FP": "64"})]
    res = {name: run(env, n) for name, env in arms}
    print(f"{n} frames per row, 12 peaks; median / 90th percentile relative error of the solve")
    labels = {"vs_fp32_inputs": "formation+solve (vs the exact ridged solve of the q this setting holds)",
              "vs_exact_inputs": "+ input rounding (vs the exact ridged solve of the unrounded q)",
              "ridge_bias": "ridge bias (exact ridged vs exact unridged; independent of precision)"}
    for ref in labels:
        print(f"\n{labels[ref]}")
        print(f"{'':8s}{'cond(A)':>9s}  " + "  ".join(f"{name:>28s}" for name, _ in arms))
        for i, row in enumerate(res[arms[0][0]]):
            cells = []
            for name, _ in arms:
                m, p90 = res[name][i][ref]
                bad = res[name][i]["nonfinite"]
                cells.append(f"{m:12.2e} / {p90:9.2e}" + (f" nan{bad:<3d}" if bad and ref != "ridge_bias" else "       "))
            print(f"{'rotated' if row['rot'] else 'aligned':8s}{row['cond']:9.1e}  " + "  ".join(f"{c:>28s}" for c in cells))
    d, s = res[arms[0][0]], res[arms[1][0]]
    f = res[arms[2][0]]
    print("\nformation+solve, median: SOLVE=32 / SOLVE=64, SOLVE=64 / ridge bias, SOLVE=64 / KC_FP=64 "
          "(medians over the finite frames; `nanN` = N of the frames solved to NaN)")
    for a, b, c in zip(d, s, f):
        r32 = f"{b['vs_fp32_inputs'][0] / a['vs_fp32_inputs'][0]:.2f}x"
        print(f"  {'rotated' if a['rot'] else 'aligned'} cond {a['cond']:.1e}: {r32}, "
              f"{a['vs_fp32_inputs'][0] / a['ridge_bias'][0]:.2g}x, {a['vs_fp32_inputs'][0] / c['vs_fp32_inputs'][0]:.1e}x")


if __name__ == "__main__":
    main()
