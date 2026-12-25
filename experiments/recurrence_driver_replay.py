#!/usr/bin/env python3
"""Measure the opt-in recurrence lock (StreamDriver(recurrence_alpha=...)) end to end: real peak lists pushed
through the real driver (push_q) with the real blind search, against the shipped vote. GPU (cupy + torch).

Per run, per arrival order (natural + N shuffles, fixed seeds, the same orders for every arm), per arm:
    shipped      StreamDriver defaults (the vote; recurrence off)
    recurrence   + recurrence_alpha (default 1e-3), with RecurrenceTest's defaults (supercell check ON)
    recurrence_nosub     recurrence with the supercell check off (sub_alpha=None): the rule P8 measured
    recurrence_sub1      recurrence deferring on a single real frame of a finer lattice (sub_min_alive=1)
    recurrence_null1     recurrence with one scrambled copy per frame (n_null=1) instead of four
    recurrence_gate      + alias_gate=AliasGate() as well (max_index 2; the gate checks every lock)
    recurrence_gate3     supercell check off, + AliasGate(max_index=3): the gate as the supercell guard
Stops at the lock or after --max-warmup frames. Records frames to the lock (locked_after), blind searches,
wall time to the lock (cuda-synced), which rule locked (lock_rule), the locked cell against the reference
(true / index2 / other), and the recurrence block of stats().

--scramble: NULL. Every frame replaced by its azimuth-scrambled copy (per-frame seed, independent of the
driver's own scrambles); any lock is false.

    python experiments/recurrence_driver_replay.py --tag r51 --npz r51_q2000.npz \\
        --ref 79.17,79.17,37.96,90,90,90 --orders 20 --max-warmup 2000 --out OUT/
"""
import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from glint.alias_gate import hnf_matrices                                  # noqa: E402
from glint.lattice import cell_to_Ar, cell_params                          # noqa: E402
from glint.multilattice import scramble_azimuth                            # noqa: E402
from glint.multishot import same_lattice                                   # noqa: E402
import glint.stream_driver as sd                                           # noqa: E402

N_PX, PIX_MM, DIST_MM, WAVE_A = 400, 0.1, 100.0, 1.0                       # record_stream_replay's flat panel
PANELS = [dict(name="p0", fs=np.array([1.0, 0, 0]), ss=np.array([0, 1.0, 0]), res=1.0 / (PIX_MM / 1000.0),
               cx=-(N_PX / 2.0 - 0.5), cy=-(N_PX / 2.0 - 0.5), coffset=0.0,
               min_fs=0, max_fs=N_PX - 1, min_ss=0, max_ss=N_PX - 1)]


def sync():
    for f in ("torch", "cupy"):
        try:
            if f == "torch":
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            else:
                import cupy as cp
                cp.cuda.Device().synchronize()
        except Exception:
            pass


def _jdefault(o):
    """json default for numpy values: a supercell switch puts 3x3 matrices in the decision dict."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def load_frames(a):
    if a.qtxt:
        from glint.glint_fast import load
        return [np.asarray(q, float) for q in load(os.path.expanduser(a.qtxt))]
    d = np.load(os.path.expanduser(a.npz), allow_pickle=True)
    if "n" in d.files:
        return [np.asarray(d[f"q_{i}"], float) for i in range(int(d["n"]))]
    keys = sorted((k for k in d.files if k.startswith("q_")), key=lambda k: int(k[2:]))
    return [np.asarray(d[k], float) for k in keys]


def relation(M, ref):
    """true / superN (M is an index-N supercell of ref) / subN (ref is one of M) for N = 2..4 / other.
    Read on real-space cells; either input may be a reciprocal basis (|det| < 1 A^3)."""
    if M is None:
        return None
    real = lambda X: np.linalg.inv(np.asarray(X, float)).T if abs(np.linalg.det(X)) < 1.0 else np.asarray(X, float)
    Mr, Rr = real(M), real(ref)
    if same_lattice(Mr, Rr):
        return "true"
    for d in (2, 3, 4):
        for H in hnf_matrices(d):
            for X in (H, H.T):
                if same_lattice(Mr, Rr @ X):
                    return f"super{d}"
                if same_lattice(Mr @ X, Rr):
                    return f"sub{d}"
    return "other"


def run_order(frames, order, arm, a, ref):
    kw = {} if arm == "shipped" else {"recurrence_alpha": a.alpha, "recurrence_seed": a.seed}
    rkw = {"recurrence_nosub": {"sub_alpha": None}, "recurrence_sub1": {"sub_min_alive": 1},
           "recurrence_null1": {"n_null": 1}, "recurrence_gate3": {"sub_alpha": None}}.get(arm)
    if rkw is not None:
        kw["recurrence_kw"] = rkw
    if arm in ("recurrence_gate", "recurrence_gate3"):
        from glint.alias_gate import AliasGate
        kw["alias_gate"] = AliasGate(max_index=3 if arm == "recurrence_gate3" else 2)
    d = sd.StreamDriver(None, PANELS, DIST_MM / 1000.0, WAVE_A, (N_PX, N_PX), dtype=np.uint16,
                        use_gpu=not a.cpu, **kw)
    sync()
    t0 = time.perf_counter()
    t_lock = None
    for i in order[:a.max_warmup]:
        d.push_q(frames[i])
        if not d._blind:
            sync()
            t_lock = time.perf_counter() - t0
            break
    s = d.stats()
    rec = dict(arm=arm, locked=not d._blind, frames_to_lock=d.locked_after, blind_searches=d.n_warmup + (d._rec.n * d._rec.n_null if d._rec is not None else 0),   # + the scrambled copies
               wall_to_lock_s=t_lock, wall_s=time.perf_counter() - t0 if t_lock is None else t_lock,
               lock_rule=d.lock_rule, support=s.get("consensus_support"), lead=s.get("consensus_lead"),
               gate_refused=s.get("gate_refused"), recurrence=s.get("recurrence"))
    if not d._blind:
        rec.update(cell=[round(float(v), 2) for v in cell_params(np.asarray(d.Mc, float))],
                   relation=relation(d.Mc, ref))
    return rec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tag", required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--qtxt")
    src.add_argument("--npz")
    p.add_argument("--ref", required=True, help="a,b,c,al,be,ga of the reference cell (scoring only)")
    p.add_argument("--orders", type=int, default=20, help="shuffled orders beside the natural one")
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--alpha", type=float, default=1e-3)
    p.add_argument("--arms", default="shipped,recurrence")
    p.add_argument("--max-warmup", type=int, default=2000, help="frames pushed blind before giving up")
    p.add_argument("--scramble", action="store_true", help="NULL: every frame azimuth-scrambled")
    p.add_argument("--cpu", action="store_true", help="smoke test only: the driver on CPU (slow, not timed)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    ref = cell_to_Ar(*[float(x) for x in a.ref.split(",")])
    frames = load_frames(a)
    if a.scramble:
        frames = [scramble_azimuth(q, np.random.default_rng([a.seed, 99, i])) for i, q in enumerate(frames)]
    os.makedirs(a.out, exist_ok=True)
    git = lambda *c: subprocess.run(["git", "-C", os.path.dirname(HERE), *c], capture_output=True, text=True).stdout.strip()
    head = dict(tag=a.tag, scramble=a.scramble, n_frames=len(frames), ref=a.ref, alpha=a.alpha, argv=sys.argv,
                host=socket.gethostname(), python=platform.python_version(), git=git("rev-parse", "--short", "HEAD"),
                dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
                slurm_job=os.environ.get("SLURM_JOB_ID"))
    try:
        import torch
        head["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        head["gpu"] = None
    print(json.dumps(head, default=_jdefault), flush=True)
    n = len(frames)
    orders = [("natural", np.arange(n))] + [(f"shuffle_s{s}", np.random.default_rng([a.seed, s]).permutation(n))
                                            for s in range(1, a.orders + 1)]
    rows = []
    for name, order in orders:
        for arm in a.arms.split(","):
            r = dict(order=name, **run_order(frames, order, arm, a, ref))
            rows.append(r)
            print(json.dumps(r, default=_jdefault), flush=True)
    summ = {}
    for arm in a.arms.split(","):
        R = [r for r in rows if r["arm"] == arm]
        dec = [r for r in R if r["locked"]]
        rel = {}
        for r in dec:
            rel[r["relation"]] = rel.get(r["relation"], 0) + 1
        fr = sorted(r["frames_to_lock"] for r in dec)
        wt = sorted(r["wall_to_lock_s"] for r in dec)
        summ[arm] = dict(orders=len(R), locked=len(dec), relation=rel,
                         by_rule={k: sum(r["lock_rule"] == k for r in dec) for k in ("vote", "recurrence")},
                         frames_median=fr[len(fr) // 2] if fr else None, frames_range=[fr[0], fr[-1]] if fr else None,
                         wall_median_s=wt[len(wt) // 2] if wt else None)
    print(json.dumps(dict(summary=summ), default=_jdefault), flush=True)
    path = os.path.join(a.out, f"rec_{a.tag}{'_scramble' if a.scramble else ''}.json")
    json.dump(dict(head=head, rows=rows, summary=summ), open(path, "w"), indent=1, default=_jdefault)
    print("wrote", path)


if __name__ == "__main__":
    main()
