#!/usr/bin/env python3
"""Where does a recurrence lock's cell sit inside its own cluster? (P11)

The recurrence lock reports its cluster's FIRST member: one frame's blind cell (glint.recurrence keeps the
first member as the representative, and the supercell check divides that representative). On r0016 with
unrefined geometry two orders locked a cell of the reference's volume that is sheared by ~4 deg and
stretched by ~3 %. This asks whether that is the cluster (a systematic distortion every frame shares) or
the first member's own noise (the cluster centred on the reference, the first member at its edge).

Part A, per order: the recurrence arm is replayed to its lock exactly as recurrence_driver_replay.py does
(same driver settings, same orders and seeds); every voting frame's top-1 real blind cell is captured at
the RecurrenceTest.update seam. Then, among the captured cells:
  super     cells in the switched-from supercell's cluster (same matching rule the test uses);
  locked    cells the locked cell's support counted;
  true      cells same_lattice with the reference.
Part B, all frames: the top-1 blind cell of every frame (index_blind_nbest, N=1), independent of order.
Every reference-family cell (true, or an index-2..4 supercell of it) is mapped to index 1 by dividing it
by whichever finer lattice is closest to the reference.
For each group: the three reduced lengths and the largest angle deviation from 90 deg (median, IQR,
range); the first member's values; the group medoid's. Part C: the frames of each group refitted with the
known-cell engine against the reference, the locked (first-member) cell and the medoid, compared by
peaks indexed.

  python experiments/recurrence_cluster_dump.py --qtxt FILE --ref a,b,c,al,be,ga \
      --orders shuffle_s1,shuffle_s3 --out DIR
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from recurrence_driver_replay import (PANELS, DIST_MM, WAVE_A, N_PX, load_frames, relation,   # noqa: E402
                                      _jdefault)
import glint.stream_driver as sd                                          # noqa: E402
from glint.lattice import cell_to_Ar, reduced_params                      # noqa: E402
from glint.multishot import same_lattice                                  # noqa: E402
from glint.recurrence import finer_lattices, fingerprint, matches         # noqa: E402


def real(M):
    M = np.asarray(M, float)
    return np.linalg.inv(M).T if abs(np.linalg.det(M)) < 1.0 else M


def params(M):
    """sorted reduced lengths (A) and the largest angle deviation from 90 deg."""
    lens, cs = reduced_params(real(M))
    return [float(x) for x in lens], float(np.degrees(np.arcsin(np.clip(cs.max(), 0, 1))))


def to_index1(M, ref):
    """M mapped onto the reference's lattice class: M itself if same volume, else the finer lattice of M
    (index = round(V/Vref)) whose reduced parameters are closest to the reference. None if unrelated."""
    M = real(M)
    k = int(round(abs(np.linalg.det(M)) / abs(np.linalg.det(ref))))
    if k == 1:
        return M
    if not 2 <= k <= 4:
        return None
    lr, cr = reduced_params(ref)
    best, bd = None, np.inf
    for d, F in finer_lattices(M, k):
        if d != k:
            continue
        lf, cf = reduced_params(F)
        dd = float(np.max(np.abs(lf - lr) / lr) + np.max(np.abs(cf - cr)))
        if dd < bd:
            best, bd = F, dd
    return best


def summary(cells, ref):
    """lengths / max-angle stats over a list of index-1 cells, plus first member and medoid."""
    if not cells:
        return {"n": 0}
    P = [params(M) for M in cells]
    L = np.array([p[0] for p in P]); A = np.array([p[1] for p in P])
    fp = np.array([fingerprint(M) for M in cells])
    fp[:, 4:] = np.sort(np.abs(fp[:, 4:]), axis=1)              # signs and axis pairing depend on the basis
    scale = np.r_[fp[:, 0].mean(), fp[:, 1:4].mean(0), 1, 1, 1]
    D = np.abs(fp[:, None, :] - fp[None, :, :]) / scale
    med = int(np.argmin(D.max(2).sum(1)))

    def st(x):
        q = np.percentile(x, [0, 25, 50, 75, 100])
        return [round(float(v), 3) for v in q]
    return {"n": len(cells), "len_a": st(L[:, 0]), "len_b": st(L[:, 1]), "len_c": st(L[:, 2]),
            "max_angle_dev_deg": st(A), "first": {"lens": P[0][0], "dev": P[0][1]},
            "medoid": {"lens": P[med][0], "dev": P[med][1], "index": med},
            "true_share": float(np.mean([same_lattice(M, ref) for M in cells])),
            "_medoid_cell": cells[med], "_first_cell": cells[0]}


def refit(frames, idx, cells, label_cells):
    """peaks indexed per frame by each named cell's known-cell fit, on frames idx."""
    from glint.replica_gpu_batch import index_known_gpu_cell_batch
    out = {}
    sub = [frames[i] for i in idx]
    for name, M in label_cells.items():
        M = real(M)
        fits = []
        for s in range(0, len(sub), 32):
            fits += index_known_gpu_cell_batch(sub[s:s + 32], M)
        n = []
        for q, X in zip(sub, fits):
            if X is None:
                n.append(0)
                continue
            h = np.asarray(q) @ np.asarray(X)
            n.append(int((np.abs(h - np.round(h)).max(1) < 0.15).sum()))
        out[name] = {"median": float(np.median(n)) if n else 0.0, "sum": int(sum(n)),
                     "fitted": int(sum(X is not None for X in fits))}
    return out


def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--qtxt")
    src.add_argument("--npz")
    p.add_argument("--ref", required=True)
    p.add_argument("--orders", default="shuffle_s1,shuffle_s3")
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--alpha", type=float, default=1e-3)
    p.add_argument("--max-warmup", type=int, default=2000)
    p.add_argument("--skip-census", action="store_true", help="part A only")
    p.add_argument("--cpu", action="store_true", help="smoke only")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    ref = real(cell_to_Ar(*[float(x) for x in a.ref.split(",")]))
    frames = load_frames(a)
    n = len(frames)
    print(f"{n} frames, ref {params(ref)}", flush=True)
    res = {"ref": a.ref, "n_frames": n, "orders": {}}

    # ---------------- part A: replay each order to its lock, capture top-1 cells ----------------
    for name in a.orders.split(","):
        s = int(name.split("_s")[1]) if name.startswith("shuffle_s") else None
        order = np.arange(n) if s is None else np.random.default_rng([a.seed, s]).permutation(n)
        d = sd.StreamDriver(None, PANELS, DIST_MM / 1000.0, WAVE_A, (N_PX, N_PX), dtype=np.uint16,
                            use_gpu=not a.cpu, recurrence_alpha=a.alpha, recurrence_seed=a.seed)
        cap, cur = [], [None]
        orig = d._rec.update

        def hook(real_cells, null_cells, _orig=orig):
            if real_cells:
                cap.append((cur[0], np.asarray(real_cells[0], float)))
            return _orig(real_cells, null_cells)
        d._rec.update = hook
        t0 = time.time()
        for k, i in enumerate(order[:a.max_warmup]):
            cur[0] = int(i)
            d.push_q(frames[i])
            if not d._blind:
                break
        dec = d._rec.decision
        rec = {"frames_pushed": k + 1, "captured": len(cap), "wall_s": time.time() - t0,
               "lock_rule": getattr(d, "lock_rule", None), "decision": dec}
        print(f"[{name}] pushed {k + 1}, captured {len(cap)}, lock_rule {rec['lock_rule']}", flush=True)
        if dec is None:
            res["orders"][name] = rec
            continue
        Lc = real(dec["cell"])
        rec["locked_relation"] = relation(Lc, ref)
        groups = {"true": [], "locked": [], "super": []}
        gidx = {"true": [], "locked": [], "super": []}
        fpL = fingerprint(Lc)
        fpS = fingerprint(real(dec["sub_from"])) if "sub_from" in dec else None
        for i, M in cap:
            M = real(M)
            fpM = fingerprint(M)[None, :]
            if same_lattice(M, ref):
                groups["true"].append(M); gidx["true"].append(i)
            if matches(fpL, fpM)[0]:
                groups["locked"].append(M); gidx["locked"].append(i)
            if fpS is not None and matches(fpS, fpM)[0]:
                F = to_index1(M, ref)
                if F is not None:
                    groups["super"].append(F); gidx["super"].append(i)
        rec["groups"] = {g: summary(c, ref) for g, c in groups.items()}
        rec["frames"] = gidx
        named = {"ref": ref, "locked": Lc}
        sm = rec["groups"]["super"]
        if sm.get("n"):
            named["super_medoid_div3"] = sm["_medoid_cell"]
        allidx = sorted(set(gidx["super"]) | set(gidx["locked"]))
        if allidx and not a.cpu:
            rec["refit"] = refit(frames, allidx, None, named)
        rec["groups"] = {g: strip(v) for g, v in rec["groups"].items()}
        res["orders"][name] = rec
        print(json.dumps({g: {k: v for k, v in s_.items() if k != "medoid"} for g, s_ in rec["groups"].items()},
                         default=_jdefault), flush=True)
        if "refit" in rec:
            print(f"  refit: {json.dumps(rec['refit'])}", flush=True)

    # ---------------- part B: top-1 of every frame, mapped to index 1 ----------------
    if not a.skip_census:
        from glint.glint_fast import index_blind_nbest
        fam, rel_count = [], {}
        t0 = time.time()
        for i, q in enumerate(frames):
            nb = index_blind_nbest(q, 1)
            M = nb[0][0] if nb and nb[0][0] is not None else None
            r = relation(M, ref) if M is not None else None
            rel_count[str(r)] = rel_count.get(str(r), 0) + 1
            if r == "true" or (r or "").startswith("super"):
                F = to_index1(M, ref)
                if F is not None:
                    fam.append((i, r, F))
        census = {"relations": rel_count, "wall_s": time.time() - t0}
        for lab in ("true", "super2", "super3", "super4", "all_family"):
            cells = [F for _, r, F in fam if lab == "all_family" or r == lab]
            census[lab] = strip(summary(cells, ref))
        res["census"] = census
        print("census", json.dumps(census, default=_jdefault), flush=True)
        np.savez(os.path.join(a.out, "census_family.npz"), idx=np.array([i for i, _, _ in fam]),
                 rel=np.array([r for _, r, _ in fam]), cells=np.array([F for _, _, F in fam]))

    path = os.path.join(a.out, "cluster_dump.json")
    json.dump(res, open(path, "w"), indent=1, default=_jdefault)
    print("->", path)


if __name__ == "__main__":
    main()
