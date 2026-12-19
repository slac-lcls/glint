"""CPU tests for hybrid_index(rescue=...): how the frames the blind search missed get their known-cell search.

rescue="frame" (the default) is the shipped rule: index_known_gpu_cell on each missed frame. rescue="batch" sends
all missed frames through replica_gpu_batch.index_fused in one call. The indexers are scripted fakes, the same way
experiments/test_select_matched.py does it, so this tests the wiring. The last part runs the two real engines on
synthetic frames when torch is installed.

Convention: a cell matrix M has COLUMNS = real-space axes in Angstrom and q @ M = hkl.

  PYTHONPATH=. python experiments/test_batch_rescue.py      # exit 0 = all pass
"""
import importlib
import os
import subprocess
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from glint.lattice import cell_to_Ar                                    # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}{'' if ok else '  <- ' + str(detail)}")
    if not ok:
        FAILS.append(name)


def rot(a, b, c):
    def R(t, ax):
        s, k = np.sin(t), np.cos(t)
        m = np.eye(3); i, j = [x for x in range(3) if x != ax]
        m[i, i] = m[j, j] = k; m[i, j] = -s; m[j, i] = s
        return m
    return R(a, 0) @ R(b, 1) @ R(c, 2)


def frame_on(M, rng, n=40):
    hkl = rng.integers(-5, 6, size=(4 * n, 3)).astype(float)
    hkl = hkl[np.abs(hkl).sum(1) > 0][:n]
    return hkl @ np.linalg.inv(M)


CELL = cell_to_Ar(79.02, 79.02, 37.98, 90, 90, 90)
JUNK = rot(2.71, 1.34, 0.19) @ cell_to_Ar(53.7, 61.3, 71.9, 90, 90, 90)      # not the consensus lattice
rng = np.random.default_rng(7)
N = 12
TRUE = [rot(*rng.uniform(0, 3, 3)) @ CELL for _ in range(N)]
FRAMES = [frame_on(Mt, rng) for Mt in TRUE]
BLIND = set(range(7))           # the blind search finds these
MISSED = [7, 8, 9, 10, 11]      # no blind cell: step (4) has to find them
WRONG = 10                      # both engines return another lattice here: refused
NOTHING = 11                    # both engines return None here


class World:
    def __init__(self):
        self.frame_calls = []; self.batch_calls = []

    def idx(self, q):
        return next(j for j, f in enumerate(FRAMES) if f is q)

    def nbest(self, q, k):
        i = self.idx(q)
        return [(TRUE[i], 1.0)] if i in BLIND else []

    def answer(self, i):
        return JUNK if i == WRONG else None if i == NOTHING else TRUE[i]

    def known(self, q, Mc, **kw):
        i = self.idx(q)
        self.frame_calls.append((i, kw))
        return self.answer(i)

    def fused(self, frames, Mc, B=32, **kw):
        ids = [self.idx(q) for q in frames]
        self.batch_calls.append((ids, B, kw))
        return [self.answer(i) for i in ids]


def load_hybrid(world):
    names = ("glint.glint_fast", "glint.replica_gpu", "glint.replica_gpu_batch", "glint.hybrid_stream")
    saved = {k: sys.modules.get(k) for k in names}
    gf = types.ModuleType("glint.glint_fast")
    gf.GATE_FRAC, gf.GATE_MIN = 0.25, 10
    gf.index_blind_fast = lambda q: None
    gf.index_blind_nbest = world.nbest
    gf.load = lambda p: []
    gf.matched_strict = lambda M, q: 0
    rg = types.ModuleType("glint.replica_gpu")
    rg.index_known_gpu_cell = world.known
    rb = types.ModuleType("glint.replica_gpu_batch")
    rb.index_fused = world.fused
    sys.modules.update({"glint.glint_fast": gf, "glint.replica_gpu": rg, "glint.replica_gpu_batch": rb})
    sys.modules.pop("glint.hybrid_stream", None)
    hs = importlib.import_module("glint.hybrid_stream")

    def restore():
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return hs, restore


def run(w, **kw):
    hs, restore = load_hybrid(w)
    try:
        return hs.hybrid_index(FRAMES, warmup=False, **kw) + (hs,)
    finally:
        restore()


def same_M(a, b):
    return (a is None and b is None) or (a is not None and b is not None and np.array_equal(a, b))


def refused(**kw):
    try:
        run(World(), **kw)
    except ValueError as e:
        return str(e)
    return None


print("hybrid_index(rescue=...): the default is the shipped rule")
w0 = World(); r0, s0, _ = run(w0)
w1 = World(); r1, s1, _ = run(w1, rescue="frame")
check("a consensus cell formed", s0["Mc"] is not None, s0.get("support"))
check("rescue='frame' is the default: same matrices, same calls",
      all(same_M(a["M"], b["M"]) for a, b in zip(r0, r1)) and w0.frame_calls == w1.frame_calls
      and s0["rescue"] == s1["rescue"] == "frame")
check("frame: one per-frame search for each missed frame, the batch engine is not called",
      [i for i, _ in w1.frame_calls] == MISSED and w1.batch_calls == [], (w1.frame_calls, w1.batch_calls))

print("\nrescue='batch': the missed frames go to index_fused in one call")
w2 = World(); r2, s2, hs2 = run(w2, rescue="batch")
check("the per-frame engine is never called", w2.frame_calls == [], w2.frame_calls)
check("index_fused is called once, with exactly the missed frames in frame order",
      [c[0] for c in w2.batch_calls] == [MISSED], w2.batch_calls)
check("it gets the batch size RESCUE_BATCH", w2.batch_calls[0][1] == hs2.RESCUE_BATCH == 120, w2.batch_calls)
check("each result lands on its own frame", all(same_M(r2[i]["M"], TRUE[i]) for i in (7, 8, 9)))
check("a fit on another lattice is refused, and a frame without a fit stays unindexed",
      r2[WRONG]["M"] is None and r2[NOTHING]["M"] is None)
check("an indexed frame has its Miller indices", all(r2[i]["hkl"] is not None for i in (7, 8, 9))
      and r2[WRONG]["hkl"] is None)
check("with engines that agree, both rules give the same matrices and the same counts",
      all(same_M(a["M"], b["M"]) for a, b in zip(r1, r2))
      and all(s1[k] == s2[k] for k in ("n_idx", "n_resc", "n_kc_searches", "n_nbest", "n_blind")), (s1, s2))
check("the stats name the rule and count the searches", s2["rescue"] == "batch" and s2["n_kc_searches"] == 5
      and s2["n_resc"] == 3 and s2["n_idx"] == 10, s2)
w3 = World(); run(w3, rescue="batch", laue="4/mmm")
check("laue= reaches the batch engine", w3.batch_calls[0][2] == {"laue": "4/mmm"}, w3.batch_calls)
w4 = World(); r4, s4, _ = run(w4, rescue="batch", Mc_known=CELL)
check("with a supplied cell the missed frames are batched too", [c[0] for c in w4.batch_calls] == [MISSED]
      and w4.frame_calls == [])


class NoMiss(World):
    def nbest(self, q, k):
        return [(TRUE[self.idx(q)], 1.0)]


w5 = NoMiss(); run(w5, rescue="batch")
check("no missed frame: the batch engine is not called", w5.batch_calls == [] and w5.frame_calls == [])


class NoCell(World):
    def nbest(self, q, k):
        return []


w6 = NoCell(); r6, s6, _ = run(w6, rescue="batch")
check("no consensus cell: nothing is rescued and nothing is called",
      s6["Mc"] is None and w6.batch_calls == [] and all(r["M"] is None for r in r6))

print("\nwhat is refused")
check("an unknown rule", "rescue" in (refused(rescue="fused") or ""), refused(rescue="fused"))
check("rescue='batch' with select='matched'", "matched" in (refused(rescue="batch", select="matched") or ""))

print("\nthe CLI")
cli = [sys.executable, "-m", "glint.glint_cli"]
env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
p = subprocess.run(cli + ["--help"], capture_output=True, text=True, env=env)
check("--help starts without torch and lists --rescue",                 # the parser runs before torch is imported
      p.returncode == 0 and "--rescue {frame,batch}" in p.stdout, (p.stdout + p.stderr)[-300:])
p = subprocess.run(cli + ["--peaks", "x.txt", "--rescue", "batch", "--select", "matched"],
                   capture_output=True, text=True, env=env)
check("--rescue batch with --select matched is refused before any file is read",
      p.returncode == 2 and "--rescue batch" in p.stderr, p.stderr[-300:])

print("\nthe two real engines on synthetic frames")
try:
    import torch                                                        # noqa: F401
except ImportError as e:                                                # torch is not in every CI image
    torch = None
    print(f"  skip  torch is not installed here ({e})")
if torch is not None:                                                   # an engine that fails to import fails the test
    from glint.replica_gpu import index_known_gpu_cell
    from glint.replica_gpu_batch import index_fused
    from glint.multishot import same_lattice

    def fits(M, q, tol=0.1, frac=0.9):                                  # same_lattice ignores the orientation
        if M is None:
            return False
        h = q @ M
        return float(np.mean(np.abs(h - np.round(h)).max(1) < tol)) >= frac

    g = np.random.default_rng(3)
    Ms = [rot(*g.uniform(0, 3, 3)) @ CELL for _ in range(6)]
    fr = [frame_on(M, g, n=60) + g.normal(0, 2e-4, (60, 3)) for M in Ms]
    one = [index_known_gpu_cell(q, CELL) for q in fr]
    many = index_fused(fr, CELL, B=120)
    check("each engine finds the lattice on all 6 frames",
          all(M is not None and same_lattice(M, CELL) for M in one)
          and all(M is not None and same_lattice(M, CELL) for M in many))
    check("each engine's fit indexes its own frame's peaks",
          all(fits(M, q) for M, q in zip(one, fr)) and all(fits(M, q) for M, q in zip(many, fr)))
    check("the unrotated cell would fail that check", not any(fits(CELL, q) for q in fr))
    split = index_fused(fr[:2], CELL, B=120) + index_fused(fr[2:], CELL, B=120)
    check("a frame's fit does not depend on the frames it is batched with",
          all(np.allclose(a, b, atol=1e-6) for a, b in zip(many, split)))

print("\nFAILED: " + ", ".join(FAILS) if FAILS else "\nALL PASS")
sys.exit(1 if FAILS else 0)
