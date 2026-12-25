"""glint_xtc_mpi: a blind run on N ranks takes one consensus vote, so it decides the cell one rank decides.

Each rank used to vote on its own shard. Ranks could lock different cells or refuse, the parts were merged
into one stream, and the log did not say so. Now every rank's blind hypotheses go to rank 0, which votes once
and broadcasts (glint_xtc_mpi.run_vote). A vote is a collective call, so this also checks that no rank is left
waiting: a shard with no frames, and a rank that raises before, in or after the vote.

NOT real MPI. The ranks are threads of this process, and the communicator is a stand-in that pickles every
message as mpi4py's lowercase calls do. The real code here is glint_xtc_mpi.main(), glint_xtc.read_qframes and
index_and_write, hybrid_index, the vote and the merge. The psana reader and the two indexers are scripted, so
no torch is needed.

  PYTHONPATH=. python experiments/test_mpi_one_cell.py     # exit 0 = all pass
"""
import contextlib
import io
import os
import pathlib
import pickle
import re
import sys
import tempfile
import threading
import types

import numpy as np

ROOT = pathlib.Path(os.environ.get("GLINT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "xtc_bridge")]

# The indexers import torch, so they are replaced before anything imports them.
gf, rg = types.ModuleType("glint.glint_fast"), types.ModuleType("glint.replica_gpu")
gf.GATE_FRAC, gf.GATE_MIN, gf.GATE_TOL = 0.25, 10, 0.15
gf.index_blind_fast, gf.load = (lambda q: None), (lambda p: [])
gf.matched_strict = lambda M, q: int((np.abs(q @ M - np.rint(q @ M)).max(1) < 0.15).sum())
gf.index_blind_nbest = lambda q, k: WORLD.nbest(q)
rg.index_known_gpu_cell = lambda q, Mc, **kw: WORLD.known(q, Mc)
sys.modules.update({"glint.glint_fast": gf, "glint.replica_gpu": rg})

import glint.multishot as multishot                                      # noqa: E402
import glint.hybrid_stream as hs                                         # noqa: E402
from glint.lattice import cell_to_Ar                                     # noqa: E402
import glint_xtc                                                         # noqa: E402
import glint_xtc_mpi as W                                                # noqa: E402
import xtc_core                                                          # noqa: E402

FAILS = []
HANG_S = 10.0          # a rank still running after this long is waiting for a call that will not come
CELL_A = (79.0, 79.0, 38.0, 90, 90, 90)
CELL_B = (54.0, 61.0, 72.0, 90, 90, 90)


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{'' if ok else '  <- ' + str(detail)}", flush=True)
    if not ok:
        FAILS.append(name)


def turned(cell, rng):
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return Q * np.sign(np.linalg.det(Q)) @ cell_to_Ar(*cell)


class World:
    """One synthetic run. votes[i] says what frame i's blind search finds: "A", "B" or "-" (neither).
    Each frame also gets two junk cells of its own, so it always has three hypotheses."""

    def __init__(self, votes):
        rng = np.random.default_rng(7)
        self.n, self.by_q, self.frames, self.fail = len(votes), {}, [], lambda where, i: None
        for i, v in enumerate(votes):
            true = turned(CELL_A, rng)
            hkl = rng.permutation(np.argwhere(np.ones((9, 9, 9))) - 4)[:40].astype(float)
            q = hkl[np.abs(hkl).sum(1) > 0] @ np.linalg.inv(true)
            junk = [turned((*rng.uniform(40, 140, 3), 90, 90, 90), rng) for _ in range(2)]
            found = {"A": [true], "B": [turned(CELL_B, rng)], "-": [turned((*rng.uniform(40, 140, 3), 90, 90, 90), rng)]}
            self.by_q[q.tobytes()] = (i, true, [(M, 1.0) for M in found[v] + junk])
            self.frames.append(q)

    def nbest(self, q):
        i, _, nb = self.by_q[q.tobytes()]
        self.fail("blind", i)
        return nb

    def known(self, q, Mc):
        i, true, _ = self.by_q[q.tobytes()]
        self.fail("known", i)
        return true if multishot.same_lattice(true, Mc) else None

    def read(self, exp, run, det, zdist, wl, minp, maxev, rank=0, nranks=1, *a, **k):
        ev = [i for i in range(self.n) if xtc_core.event_in_shard(i, rank, nranks)]
        for i in ev:
            self.fail("read", i)
        return dict(qframes=[self.frames[i] for i in ev], events=ev, lams=[1.3] * len(ev), n_events=len(ev),
                    n_sent=len(ev), n_skipped_wl=0)


class Aborted(BaseException):
    pass


class Comm:
    """Threads as ranks. Every collective is a full exchange that also compares the name of the call, so ranks
    that reach different calls are an error here. (On MPI they would hang or exchange garbage.)"""

    def __init__(self, n):
        self.n, self.b, self.me, self.box = n, threading.Barrier(n), threading.local(), [None] * n
        self.calls, self.aborts = [[] for _ in range(n)], []

    def Get_rank(self):
        return self.me.rank

    def Get_size(self):
        return self.n

    def _swap(self, name, x):
        self.calls[self.me.rank].append(name)
        self.box[self.me.rank] = pickle.dumps((name, x))
        self.b.wait()
        got = [pickle.loads(m) for m in self.box]
        self.b.wait()
        assert {n for n, _ in got} == {name}, f"ranks are in different calls: {[n for n, _ in got]}"
        return [v for _, v in got]

    def allgather(self, x):
        return self._swap("allgather", x)

    def gather(self, x, root=0):
        got = self._swap("gather", x)
        return got if self.me.rank == root else None

    def bcast(self, x, root=0):
        return self._swap("bcast", x)[root]

    def Barrier(self):
        self._swap("Barrier", None)

    def Abort(self, errorcode=0):
        self.aborts.append((self.me.rank, errorcode))
        self.b.abort()
        raise Aborted


reader = types.ModuleType("xtc_qreader_psana1")
reader.run_to_qframes_psana1 = lambda *a, **k: WORLD.read(*a, **k)
sys.modules["xtc_qreader_psana1"] = reader
W.gpu_identity = lambda: ("ok", "PCI stub", "stub")
TMP = tempfile.TemporaryDirectory()


def run(world, nranks, argv=()):
    """main() on every rank -> (stream text or None, stdout, stderr, comm, ranks that never came back)."""
    global WORLD
    WORLD = world
    comm = Comm(nranks)
    mpi = types.ModuleType("mpi4py")
    mpi.MPI = types.SimpleNamespace(COMM_WORLD=comm)
    sys.modules["mpi4py"] = mpi
    path = os.path.join(TMP.name, "out.stream")
    if os.path.exists(path):
        os.remove(path)
    comm.rc = {}

    def rank_main(r):
        comm.me.rank = r
        try:
            comm.rc[r] = W.main(["--exp", "sim", "--run", "1", "--zdist", "0.1", "--share-gpu", "-o", path, *argv])
        except BaseException as e:
            comm.rc[r] = type(e).__name__

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        threads = [threading.Thread(target=rank_main, args=(r,), daemon=True) for r in range(nranks)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(HANG_S if t is threads[0] else 1.0)
        stuck = [r for r, t in enumerate(threads) if t.is_alive()]
        comm.b.abort()                                                   # let stuck ranks go
        for t in threads:
            t.join()
    text = open(path).read() if os.path.exists(path) else None
    return text, out.getvalue(), err.getvalue(), comm, stuck


def chunks(text):
    """The stream's chunks in event order, without their serial numbers: the merge writes them rank by rank,
    and each part counts its own from 1."""
    body = re.sub(r"Image serial number: \d+\n", "", text).split(W.CHUNK_START)[1:]
    return sorted(body, key=lambda c: int(re.search(r"Event: //(\d+)", c).group(1)))


def cells(text):
    """(crystals on cell A, crystals on another cell) in a stream."""
    good = bad = 0
    for c in text.split("--- Begin crystal")[1:]:
        R = [[float(v) for v in re.search(k + r" = (\S+) (\S+) (\S+)", c).groups()] for k in ("astar", "bstar", "cstar")]
        ok = multishot.same_lattice(np.linalg.inv(np.array(R) / 10), cell_to_Ar(*CELL_A))
        good, bad = good + ok, bad + (not ok)
    return good, bad


def vote_lines(log):
    return [ln for ln in log.splitlines() if "consensus" in ln]


def same_run(name, votes, nranks, want, argv=()):
    """N ranks against 1 rank on the same frames. Returns both outputs."""
    one, n = run(World(votes), 1, argv), run(World(votes), nranks, argv)
    ok = all(r[0] is not None and not r[4] and set(r[3].rc.values()) == {0} for r in (one, n))
    check(f"{name}: 1 and {nranks} ranks finish", ok, (one[2:], n[2:]))
    if not ok:
        return one, n
    check(f"{name}: 1 rank writes {want} (cell A, other) crystals", cells(one[0]) == want, cells(one[0]))
    check(f"{name}: {nranks} ranks write the same chunks as 1 rank", chunks(n[0]) == chunks(one[0]),
          f"1 rank {cells(one[0])}, {nranks} ranks {cells(n[0])}")
    return one, n


# ---- 1. shards that would lock a wrong cell or refuse, pooled frames that lock A --------------------
# 8 ranks, 24 events. Events 1, 9 and 17 are rank 1's whole shard and all show B, so alone it locks B. Every
# other rank sees A twice, below min_support = 3, so alone it refuses.
MIXED = ["B" if i % 8 == 1 else "-" if i >= 16 else "A" for i in range(24)]
one, n = same_run("mixed shards", MIXED, 8, (24, 0))
for r, res in ((1, one), (8, n)):
    lines = vote_lines(res[1])
    check(f"mixed shards: {r} rank(s) log one vote with the cell and its support",
          len(lines) == 1 and "38.0 79.0 79.0 A, support 14 of 72" in lines[0], lines)

WORLD = World(MIXED)
args = W.build_parser().parse_args(["--exp", "sim", "--run", "1", "--zdist", "0.1", "-o", "unused"])
plain = os.path.join(TMP.name, "plain.stream")
glint_xtc.index_and_write(glint_xtc.read_qframes(args, verbose=False), args, plain, report=False)
check("1 rank writes the same bytes as glint_xtc without MPI", one[0] == open(plain).read())

# ---- 2. a vote the pooled frames refuse ------------------------------------------------------------
# Even ranks see only A and odd ranks only B: a tie over the run, while every shard alone would lock its own.
one, n = same_run("tied cells", ["B" if i % 2 else "A" for i in range(24)], 8, (12, 12))
for r, res in ((1, one), (8, n)):
    lines = vote_lines(res[1])
    check(f"tied cells: {r} rank(s) log the refusal and why",
          len(lines) == 1 and "REFUSED" in lines[0] and "min_lead" in lines[0], lines)

# ---- 3. the vote sees the hypotheses in the order one rank pools them ------------------------------
pools, real_vote = [], multishot.consensus_cell
multishot.consensus_cell = lambda Ms, **kw: (pools.append(np.array(Ms)), real_vote(Ms, **kw))[1]
run(World(MIXED), 1), run(World(MIXED), 8)
multishot.consensus_cell = real_vote
check("one vote per run, on the same hypotheses in the same order",
      len(pools) == 2 and np.array_equal(pools[0], pools[1]), [p.shape for p in pools])

# ---- 3b. the stats describe the run's vote, not the shard -------------------------------------------
seen, real_hybrid = [], hs.hybrid_index


def keep_stats(*a, **k):
    res = real_hybrid(*a, **k)
    seen.append(res[1])
    return res


hs.hybrid_index = keep_stats
run(World(MIXED), 8)
run(World(["A"] * 5), 8)                                                  # ranks 5-7 have no frames
hs.hybrid_index = real_hybrid
check("every rank's stats count the whole run's voters and pool",
      [(s["n_voters"], s["n_pool"]) for s in seen] == [(24, 72)] * 8 + [(5, 15)] * 5,
      [(s["n_voters"], s["n_pool"]) for s in seen])

# ---- 3c. options that depend on one shard's frames are refused with a vote --------------------------
for opt in (dict(triage_topk=2), dict(alias_gate=object()), dict(escalate=True)):
    WORLD, calls = World(["A"] * 4), []
    WORLD.fail = lambda where, i: calls.append(where)
    try:
        hs.hybrid_index(WORLD.frames, vote=lambda *a: calls.append("vote"), **opt)
        got = "no error"
    except ValueError as e:
        got = str(e)
    check(f"vote with {next(iter(opt))}: ValueError before any search or vote",
          "vote=" in got and next(iter(opt)) in got and not calls, (got, calls))

# ---- 4. ranks with no frames, and a run with none --------------------------------------------------
same_run("5 events", ["A"] * 5, 8, (5, 0))
text, log, err, comm, stuck = run(World([]), 4)
check("no events at all: every rank returns 0 and the log says there is no cell",
      not stuck and set(comm.rc.values()) == {0} and text.count(W.CHUNK_START) == 0
      and "no valid cell in the pool" in log, (stuck, comm.rc, log, err))

# ---- 5. --cell: no vote and no extra collective ----------------------------------------------------
one, n = same_run("--cell", MIXED, 8, (24, 0), argv=["--cell", " ".join(map(str, CELL_A))])
check("--cell: no vote, and only the placement check and the final gather are collective",
      not vote_lines(n[1]) and all(c == ["allgather", "gather", "Barrier"] for c in n[3].calls), n[3].calls)


# ---- 6. a rank that raises -------------------------------------------------------------------------
def failing(where, event, exc):
    def fail(w, i):
        if (w, i) == (where, event):
            raise exc
    return fail


def raises(name, rank, where, event, exc, says, argv=(), votes=MIXED):
    world = World(votes)
    world.fail = failing(where, event, exc)
    _, _, err, comm, stuck = run(world, 8, argv)
    check(f"{name}: no rank is left waiting, and the job aborts",
          not stuck and (rank, 1) in comm.aborts and says in err, f"stuck {stuck}, aborts {comm.aborts}")


raises("rank 3 raises in the reader", 3, "read", 3, OSError("bad xtc"), "OSError: bad xtc")
raises("rank 0 raises in the blind search", 0, "blind", 8, RuntimeError("out of memory"), "out of memory")
raises("rank 5 exits before the vote", 5, "blind", 5, SystemExit("no geometry"), "no geometry")
raises("rank 2 raises after the vote", 2, "known", 18, RuntimeError("late"), "RuntimeError: late",
       votes=["-" if i == 18 else "A" for i in range(40)])
raises("--cell, rank 4 raises", 4, "blind", 4, RuntimeError("known run"), "known run",
       argv=["--cell", " ".join(map(str, CELL_A))])


def broken_vote(Ms, **kw):
    raise ValueError("vote failed")


multishot.consensus_cell = broken_vote
_, _, err, comm, stuck = run(World(MIXED), 8)
multishot.consensus_cell = real_vote
check("the vote raises on rank 0: no rank is left waiting, and the job aborts",
      not stuck and (0, 1) in comm.aborts and "vote failed" in err, f"stuck {stuck}, aborts {comm.aborts}")

real_parser = W.build_parser


def broken_import():
    if sys.modules["mpi4py"].MPI.COMM_WORLD.Get_rank() == 3:
        raise ImportError("no glint_xtc on this node")
    return real_parser()


W.build_parser = broken_import
_, _, err, comm, stuck = run(World(MIXED), 8)
W.build_parser = real_parser
check("rank 3 raises while it builds the parser: no rank is left waiting, and the job aborts",
      not stuck and (3, 1) in comm.aborts and "no glint_xtc" in err, f"stuck {stuck}, aborts {comm.aborts}")
_, _, _, comm, stuck = run(World(MIXED), 8, ["--no-such-flag"])
check("a bad flag exits every rank without an abort", not stuck and not comm.aborts, f"stuck {stuck}, aborts {comm.aborts}")

world = World(MIXED)
world.fail = failing("read", 0, OSError("bad xtc"))
_, _, _, comm, _ = run(world, 1)
check("1 rank that raises: the exception goes to the caller", comm.rc == {0: "OSError"} and not comm.aborts,
      (comm.rc, comm.aborts))

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED")
sys.exit(1 if FAILS else 0)
