"""Replay the recurrence test over recorded blind candidates (census v2 jsonl: per frame, top-N reduced cells
for the real frame and two independent azimuth scrambles scrA, scrB).

Arms, each over natural order + --shuffles random orders:
  real    data = real frames,  null = scrA   (does it lock, on what, how fast)
  real2   data = real frames,  null = scrA and scrB, two scrambled copies per frame
  chance  data = scrB frames,  null = scrA   (false-lock rate: any lock here is wrong by construction)
The census holds two scrambles per frame, so StreamDriver's default of four copies cannot be replayed from it.
"""
import argparse, json, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from glint.recurrence import RecurrenceTest
from glint.alias_gate import hnf_matrices
from glint.lattice import buerger_reduce
from glint.multishot import same_lattice


def cellmat(a, b, c, al, be, ga):
    al, be, ga = np.radians([al, be, ga])
    cx = c * np.cos(be); cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    return np.column_stack([[a, 0, 0], [b * np.cos(ga), b * np.sin(ga), 0],
                            [cx, cy, np.sqrt(max(c * c - cx * cx - cy * cy, 1e-9))]])


def family(ref):
    fam = [("true", ref)]
    for d in (2, 3, 4):
        for H in hnf_matrices(d):
            fam += [(f"super{d}", ref @ H), (f"super{d}", ref @ H.T),
                    (f"sub{d}", ref @ np.linalg.inv(H)), (f"sub{d}", ref @ np.linalg.inv(H.T))]
    return fam


def classify(M, fam):
    for k, F in fam:
        if same_lattice(M, F):
            return k
    return "other"


ap = argparse.ArgumentParser()
ap.add_argument("jsonl", nargs="+")
ap.add_argument("--ref", required=True)
ap.add_argument("--shuffles", type=int, default=20)
ap.add_argument("--alpha", type=float, default=1e-3)
ap.add_argument("--top-k", type=int, default=1)
ap.add_argument("--min-support", type=int, default=3)
ap.add_argument("--out")
a = ap.parse_args()
recs = sorted((json.loads(l) for f in a.jsonl for l in open(f)), key=lambda r: r["i"])
fam = family(cellmat(*map(float, a.ref.split(","))))
cells = {t: [[cellmat(*p) for p, _ in r[t]] for r in recs] for t in ("real", "scrA", "scrB")}
n = len(recs)
orders = [("natural", np.arange(n))] + [(f"shuffle_s{s}", np.random.default_rng(s).permutation(n))
                                         for s in range(1, a.shuffles + 1)]
rows = []
for arm, data, nulls in (("real", "real", ("scrA",)), ("real2", "real", ("scrA", "scrB")), ("chance", "scrB", ("scrA",))):
    for name, order in orders:
        T = RecurrenceTest(alpha=a.alpha, min_support=a.min_support, top_k=a.top_k, n_null=len(nulls))
        d = None
        for i in order:
            d = T.update(cells[data][i], [cells[t][i] for t in nulls])
            if d is not None:
                break
        row = dict(arm=arm, order=name, frames=T.n, decided=d is not None, looks=T.looks,
                   ambiguous_looks=T.ambiguous_looks, clusters=len(T.support))
        if d is not None:
            row.update(cls=classify(d["cell"], fam), support=d["support"], null=d["null"], p=d["p"], m=d["m"])
        rows.append(row)
        print(json.dumps(row), flush=True)
print(f"\n{n} frames, alpha {a.alpha}, top_k {a.top_k}, min_support {a.min_support}")
for arm in ("real", "real2", "chance"):
    R = [r for r in rows if r["arm"] == arm]
    dec = [r for r in R if r["decided"]]
    cls = {}
    for r in dec:
        cls[r["cls"]] = cls.get(r["cls"], 0) + 1
    fr = sorted(r["frames"] for r in dec)
    print(f"{arm:7s} decided {len(dec)}/{len(R)}  classes {cls}  frames to lock "
          f"median {fr[len(fr)//2] if fr else '-'} range {fr[0] if fr else '-'}-{fr[-1] if fr else '-'}")
if a.out:
    json.dump(rows, open(a.out, "w"), indent=1)
