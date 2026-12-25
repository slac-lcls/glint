"""CPU test that StreamDriver's opt-in recurrence lock is WIRED: on a stream where the true cell is the top
blind candidate on 1 frame in 60 -- below the vote's lock_frac of 2 %, so the vote can never lock -- the
driver locks the true cell when recurrence_alpha is set, and stays blind when it is not.

The blind indexer is stubbed (as in test_lock_gate_wiring.py), keyed on the q array it is handed: a pushed
real frame returns its scheduled cell, anything else (the scrambled copy) a fresh random cell.

Run: `python experiments/test_recurrence_lock_wiring.py` or `pytest`.
"""
import contextlib
import sys
import types

import numpy as np

from glint.multishot import same_lattice
from glint.stream_driver import StreamDriver

N = 32
PANELS = [dict(name="p0", fs=np.array([1.0, 0, 0]), ss=np.array([0, 1.0, 0]), res=1e4,
               cx=-(N / 2.0 - 0.5), cy=-(N / 2.0 - 0.5), coffset=0.0,
               min_fs=0, max_fs=N - 1, min_ss=0, max_ss=N - 1)]
TRUE = np.diag([79.0, 79.0, 38.0])                  # real-space basis (A), as the blind indexer returns


def rand_real(rng):
    a, b, c = rng.uniform(20, 120, 3)
    return np.diag([a, b, c]) @ (np.eye(3) + rng.uniform(-0.15, 0.15, (3, 3)))


class Stub:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.real = {}                                   # bytes of a pushed real q -> its top-1 cell

    def __call__(self, q, k):
        q = np.asarray(q, float)
        cell = self.real.get(q.tobytes())
        if cell is None:
            cell = rand_real(self.rng)
        return [(cell, 1.0)]


@contextlib.contextmanager
def stubbed(stub):
    mod = types.ModuleType("glint.glint_fast")
    mod.index_blind_nbest = stub
    prev = sys.modules.get("glint.glint_fast")
    sys.modules["glint.glint_fast"] = mod
    try:
        yield
    finally:
        if prev is None:
            sys.modules.pop("glint.glint_fast", None)
        else:
            sys.modules["glint.glint_fast"] = prev


def run(n_frames, every=60, **kw):
    stub = Stub(1)
    rng = np.random.default_rng(2)
    with stubbed(stub):
        d = StreamDriver(None, PANELS, 0.1, 1.3, (N, N), dtype=np.uint16, B=8, dmin=3.0, use_gpu=False, **kw)
        for i in range(n_frames):
            q = rng.normal(0, 0.05, (20, 3))
            stub.real[q.tobytes()] = TRUE if i % every == every - 1 else rand_real(stub.rng)
            d.push_q(q)
            if not d._blind:
                break
    return d


def test_vote_alone_never_locks_a_low_rate_cell():
    d = run(1800)
    assert d._blind and d.lock_rule is None, d.stats()


def test_recurrence_locks_the_true_cell():
    d = run(1800, recurrence_alpha=1e-3)
    assert not d._blind, d.stats()
    assert d.lock_rule == "recurrence", d.lock_rule
    assert same_lattice(d.Mc, TRUE), d.Mc
    assert d.n_theoretical > 100 and len(d.grid.g) > 100, "the locked cell must carry a real reflection grid"
    st = d.stats()
    assert st["lock_rule"] == "recurrence" and st["recurrence"]["decided"], st.get("recurrence")
    assert st["consensus_support"] == st["recurrence"]["decision"]["support"] >= 3


def test_off_by_default_and_validated():
    d = run(5)
    assert d._rec is None and "recurrence" not in d.stats()
    for bad in (0.0, 1.0, -1e-3):
        try:
            run(1, recurrence_alpha=bad)
        except ValueError:
            continue
        raise AssertionError(f"recurrence_alpha={bad} accepted")


class FakeGate:
    """Alias gate double: counts calls, accepts or refuses every proposal."""
    def __init__(self, accept):
        self.accept, self.calls = accept, 0

    def confirm_frames(self, Mc, voters):
        self.calls += 1
        return Mc if self.accept else None


def test_refused_recurrence_decision_is_gated_once_and_leaves_the_vote_cache_alone():
    g = FakeGate(accept=False)
    d = run(1800, recurrence_alpha=1e-3, alias_gate=g)
    assert d._blind and d._rec.decision is not None, d.stats()
    assert d._rec_gate_refused and g.calls == 1, (g.calls, d.stats())
    assert d._gate_last_support == -1, "a recurrence refusal must not touch the vote's re-gate cache"


def test_recurrence_decision_is_gated_even_when_its_support_equals_the_votes_refusal():
    # the vote refused at support 7; the recurrence decision also has support 7. The shared cache used to
    # skip it as "already refused on exactly these votes" without ever asking the gate.
    stub = Stub(1)
    rng = np.random.default_rng(2)
    g = FakeGate(accept=True)
    with stubbed(stub):
        d = StreamDriver(None, PANELS, 0.1, 1.3, (N, N), dtype=np.uint16, B=8, dmin=3.0, use_gpu=False,
                         recurrence_alpha=1e-3, alias_gate=g)
        for i in range(61):
            q = rng.normal(0, 0.05, (20, 3))
            stub.real[q.tobytes()] = TRUE if i % 60 == 59 else rand_real(stub.rng)
            d.push_q(q)
        assert d._blind
        d._gate_last_support = 7
        d._rec.decision = dict(cell=TRUE, support=7, null=0, p=1e-9, m=1, looks=1, frames=61)
        q = rng.normal(0, 0.05, (20, 3))
        stub.real[q.tobytes()] = rand_real(stub.rng)
        d.push_q(q)
    assert not d._blind and d.lock_rule == "recurrence" and g.calls == 1, (g.calls, d.stats())


def test_gate_is_asked_even_when_the_voters_left_its_buffer():
    # _gate_buf keeps 256 frames. A cell seen on one frame in 150 decides long after its first voters are
    # gone; empty the buffer before the decision to make that certain. A gate that refuses must still refuse.
    g = FakeGate(accept=False)
    stub = Stub(1)
    rng = np.random.default_rng(2)
    with stubbed(stub):
        d = StreamDriver(None, PANELS, 0.1, 1.3, (N, N), dtype=np.uint16, B=8, dmin=3.0, use_gpu=False,
                         recurrence_alpha=1e-3, alias_gate=g)
        for i in range(120):
            q = rng.normal(0, 0.05, (20, 3))
            stub.real[q.tobytes()] = TRUE if i % 60 == 59 else rand_real(stub.rng)
            d.push_q(q)
        d._gate_buf.clear()
        d._rec.decision = dict(cell=TRUE, support=2, null=0, p=1e-9, m=1, looks=1, frames=120)
        q = rng.normal(0, 0.05, (20, 3))
        stub.real[q.tobytes()] = rand_real(stub.rng)
        d.push_q(q)
        assert d._blind and g.calls == 1 and d._rec_gate_refused, (g.calls, d.stats())
        # ... and with no voter anywhere, the gate cannot be skipped either
        d._rec_gate_refused, d._rec_gate_buf = False, []
        d.push_q(q)
    assert d._blind and d._rec_gate_refused, d.stats()


class RecordingGate:
    def __init__(self):
        self.voters = None

    def confirm_frames(self, Mc, voters):
        self.voters = list(voters)
        return Mc


def test_recurrence_voters_use_the_recurrence_tolerances():
    # with relaxed recurrence_kw["same_kw"], recurrence counts frames whose cell is 8 % off the decision; the gate
    # must see them as voters too. With same_lattice's defaults it saw none, abstained, and let the cell through
    # unexamined (Copilot on #285). The vote path keeps the defaults.
    g = RecordingGate()
    with stubbed(Stub(1)):
        d = StreamDriver(None, PANELS, 0.1, 1.3, (N, N), dtype=np.uint16, B=8, dmin=3.0, use_gpu=False,
                         recurrence_alpha=1e-3, alias_gate=g,
                         recurrence_kw=dict(same_kw=dict(rtol=0.15, ctol=0.06, vtol=0.40)))
    q = np.random.default_rng(3).normal(0, 0.05, (20, 3))
    off = np.asarray(TRUE, float) * 1.08
    assert d._gate_lock(TRUE, None, buf=[(q, [off])]) is not None
    assert g.voters is not None and len(g.voters) == 1, g.voters
    g.voters = None
    d._gate_buf = [(q, [off])]
    d._gate_lock(TRUE, 3)                                # the vote: defaults, so the 8 % cell is no voter
    assert g.voters is None, "the vote path must keep same_lattice's default tolerances"


def test_no_scrambled_search_after_the_recurrence_decision():
    g = FakeGate(accept=False)
    stub = Stub(1)
    calls = []
    with stubbed(lambda q, k: (calls.append(k), stub(q, k))[1]):
        d = StreamDriver(None, PANELS, 0.1, 1.3, (N, N), dtype=np.uint16, B=8, dmin=3.0, use_gpu=False,
                         recurrence_alpha=1e-3, alias_gate=g)
        rng = np.random.default_rng(2)
        d.push_q(rng.normal(0, 0.05, (20, 3)))
        assert len(calls) == 5, calls                     # the frame and its four scrambled copies
        d._rec.decision = dict(cell=TRUE, support=2, null=0, p=1e-9, m=1, looks=1, frames=1)
        n = d._rec.n
        for _ in range(10):
            d.push_q(rng.normal(0, 0.05, (20, 3)))
    assert d._blind and len(calls) == 15 and d._rec.n == n, (len(calls), d._rec.n, n)



def test_recurrence_gate_evidence_is_bounded_on_a_stream_that_never_decides():
    g = FakeGate(accept=True)
    stub = Stub(3)
    rng = np.random.default_rng(3)
    with stubbed(stub):
        d = StreamDriver(None, PANELS, 0.1, 1.3, (N, N), dtype=np.uint16, B=8, dmin=3.0, use_gpu=False,
                         recurrence_alpha=1e-3, alias_gate=g)
        from glint.recurrence import RecurrenceEvidence
        ev = d._rec_gate_buf
        assert isinstance(ev, RecurrenceEvidence) and ev.recent.maxlen == 1024 and ev.max_kept == 4096
        d._rec_gate_buf = ev = RecurrenceEvidence(recent=100, per_cluster=8, max_kept=100)   # small, to see the cap
        for _ in range(1500):
            d.push_q(rng.normal(0, 0.05, (20, 3)))
        assert d._blind and d._rec.decision is None, d.stats()
        assert len(ev) <= 100 + 100 + 8, (len(ev), len(ev.kept), ev.n_evicted)

if __name__ == "__main__":
    fails = 0
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f(); print("ok  ", name)
            except AssertionError as e:
                fails += 1; print("FAIL", name, e)
    print("ALL PASS" if not fails else f"FAILURES: {fails}")
    sys.exit(1 if fails else 0)
