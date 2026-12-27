#!/usr/bin/env python3
"""Idle-GPU pool (glint/gpu_pool.py): the reference-validation and rescue bookkeeping.

Each test pins a defect found in an adversarial review of #63/#64:

  * the spurious meter scored the reference frame against the UNORIENTED reference cell, so a
    perfect reference frame read as a wall and `all_agree` could never be True;
  * collect_results(), documented as a non-blocking poll, raised TimeoutError whenever a task
    was still running (the harness polls it every 10 frames with timeout=0.01);
  * activate_on_new_cell() silently returned [] on any host without cupy+torch, although its
    work is done by the caller's callbacks;
  * a blind_indexer returning something other than a 3x3 basis or None per frame (the N-best
    list `index_blind_nbest` returns, as the doc example did) counted every frame as rescued.

CPU-only, numpy + glint.spurious_meter; no GPU, torch or cupy needed.
"""
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from glint.gpu_pool import GPUPool  # noqa: E402
from glint.spurious_meter import null_margin  # noqa: E402


def _rotation(rng):
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def _reference_frame(seed=0, n=60):
    """Exact lysozyme-like lattice peaks in a random orientation: q @ M_true is integral."""
    rng = np.random.default_rng(seed)
    Mc = np.diag([79.0, 79.0, 38.0])            # the reference cell as GPUPool is given it
    M_true = _rotation(rng) @ Mc                # the frame's actual orientation
    H = rng.integers(-12, 13, size=(400, 3)).astype(float)
    H = H[np.abs(H).sum(1) > 0]
    q = H @ np.linalg.inv(M_true)
    q = q[np.linalg.norm(q, axis=1) < 0.5][:n]
    return q, Mc, M_true


def _meter(seen, seed=1):
    rng = np.random.default_rng(seed)

    def meter(q, M):
        seen.append(np.asarray(M, float).copy())
        return null_margin(q, M, n_null=128, K=70400, rng=rng)
    return meter


def test_spurious_meter_scores_the_found_orientation():
    """The meter must see the basis the known-cell path found, not the bare reference cell."""
    q, Mc, M_true = _reference_frame()
    seen = []
    pool = GPUPool(n_gpus=1, use_threading=False, reference_cell=Mc)
    r = pool.validate_reference(q, known_indexer=lambda qs, M: [M_true for _ in qs],
                                blind_indexer=lambda qs: [M_true for _ in qs],
                                same_lattice_fn=lambda A, B: True, spurious_meter=_meter(seen))
    assert len(seen) == 1 and np.allclose(seen[0], M_true), "meter was not given the oriented basis"
    assert r['spurious']['z'] > 3.0 and r['spurious']['wall'] is False, r['spurious']
    assert r['validation']['all_agree'] is True, (r['spurious'], r['known_cell'])


def test_spurious_meter_falls_back_to_a_matching_blind_basis():
    q, Mc, M_true = _reference_frame(seed=2)
    seen = []
    pool = GPUPool(n_gpus=1, use_threading=False, reference_cell=Mc)
    r = pool.validate_reference(q, known_indexer=lambda qs, M: [None for _ in qs],
                                blind_indexer=lambda qs: [M_true for _ in qs],
                                same_lattice_fn=lambda A, B: True, spurious_meter=_meter(seen))
    assert len(seen) == 1 and np.allclose(seen[0], M_true), "meter was not given the blind basis"
    assert r['spurious']['basis'] == 'blind', r['spurious']
    assert r['validation']['all_agree'] is False      # the known-cell path missed


def test_spurious_meter_not_run_without_an_orientation():
    """Both paths missed: there is no orientation to score, so the test is NOT RUN -- it must
    not invent a z from the unoriented cell, and validation must fail."""
    q, Mc, _ = _reference_frame(seed=3)
    seen = []
    pool = GPUPool(n_gpus=1, use_threading=False, reference_cell=Mc)
    r = pool.validate_reference(q, known_indexer=lambda qs, M: [None for _ in qs],
                                blind_indexer=lambda qs: [None for _ in qs],
                                same_lattice_fn=lambda A, B: True, spurious_meter=_meter(seen))
    assert seen == [], "meter ran with no oriented basis"
    assert r['spurious'].get('run') is False and 'z' not in r['spurious'], r['spurious']
    assert r['validation']['all_agree'] is False


def test_collect_results_does_not_raise_on_a_running_task():
    pool = GPUPool(n_gpus=3, use_threading=True)
    try:
        slow = pool.executor.submit(lambda: (time.sleep(0.4), {'done': True})[1])
        fast = pool.executor.submit(lambda: {'done': True})
        pool.active_tasks += [slow, fast]
        fast.result()
        out = pool.collect_results(timeout=0.01)      # must return, not raise TimeoutError
        assert out['tasks_completed'] == 1 and out['tasks_pending'] == 1, out
        slow.result()
        out = pool.collect_results(timeout=0.01)
        assert out['tasks_completed'] == 1 and out['tasks_pending'] == 0, out
    finally:
        pool.shutdown()


def test_activate_on_new_cell_runs_without_cupy():
    """The work is the caller's callbacks; a CPU host must not get a silent []."""
    pool = GPUPool(n_gpus=2, use_threading=False)
    qs = [np.ones((8, 3)) * k for k in range(4)]
    out = pool.activate_on_new_cell(7, [(q, i) for i, q in enumerate(qs)], np.eye(3),
                                    blind_indexer=lambda chunk: [np.eye(3) if i % 2 else None
                                                                 for i in range(len(chunk))])
    assert len(out) == 1 and out[0] is not None, out
    assert out[0]['qs_count'] == 4, out


def test_rescue_counts_only_real_bases():
    pool = GPUPool(n_gpus=2, use_threading=False)
    seq = iter([np.eye(3), None, np.eye(3), None, None])
    r = pool._spawn_blind_rescue(1, [np.zeros((8, 3))] * 5, np.eye(3),
                                 lambda chunk: [next(seq) for _ in chunk])
    assert r == {'qs_count': 5, 'rescued': 2, 'rescue_rate': 0.4}, r


def test_rescue_refuses_an_nbest_list():
    """index_blind_nbest returns [(cell, score), ...] or []. Passing it straight through (as the
    doc example did) counted an empty [] as a rescue -> rescue_rate 1.0 with nothing indexed.
    It must be an error, not a silent success."""
    pool = GPUPool(n_gpus=2, use_threading=False)
    r = pool._spawn_blind_rescue(1, [np.zeros((8, 3))] * 5, np.eye(3),
                                 lambda chunk: [[] for _ in chunk])
    assert r is None, f"an N-best list was accepted as a basis: {r}"
    err = pool.diag.drain()[-1]['result']
    assert 'error' in err and '3x3' in err['error'], err



class _DeviceBasis:
    """Stands in for a cupy array: .get() gives the host copy, and np.asarray on it raises
    TypeError, as cupy refuses an implicit device-to-host conversion."""

    def __init__(self, a):
        self.a = np.asarray(a, float)

    def get(self):
        return self.a

    def __array__(self, *args, **kwargs):
        raise TypeError("Implicit conversion to a NumPy array is not allowed")


def test_rescue_accepts_a_device_basis():
    """A blind_indexer on the GPU returns cupy bases; they come to the host before the shape
    check, instead of failing np.asarray and reading as a contract error."""
    pool = GPUPool(n_gpus=2, use_threading=False)
    seq = iter([_DeviceBasis(np.eye(3)), None])
    r = pool._spawn_blind_rescue(1, [np.zeros((8, 3))] * 2, np.eye(3),
                                 lambda chunk: [next(seq) for _ in chunk])
    assert r == {'qs_count': 2, 'rescued': 1, 'rescue_rate': 0.5}, (r, pool.diag.drain())


def test_spurious_sweep_scores_each_frame_on_its_own_orientation():
    """Each missed frame is scored against its own blind basis, not against Mn in one setting, which
    reads every frame in another orientation as noise. A frame with no blind basis on Mn's lattice
    is counted, not scored."""
    frames = [_reference_frame(seed=s) for s in range(10, 14)]
    Mc = frames[0][1]
    oriented = {id(q): M for q, _, M in frames}
    miss = [(q, k) for k, (q, _, _) in enumerate(frames)] + [(np.zeros((8, 3)), 99)]
    pool = GPUPool(n_gpus=3, use_threading=False)
    seen = []
    out = pool.activate_on_new_cell(7, miss, Mc,
                                    blind_indexer=lambda qs: [oriented.get(id(q)) for q in qs],
                                    spurious_meter=_meter(seen))
    sweep = [r for r in out if r is not None and 'z_median' in r]
    assert len(sweep) == 1, out
    r = sweep[0]
    assert r['n_scored'] == 4 and r['n_not_scored'] == 1, r
    assert r['z_min'] > 3.0 and r['wall_fraction'] == 0.0, r
    assert all(not np.allclose(M, Mc) for M in seen), "a frame was scored against the bare cell"

def test_sweep_reuses_the_rescue_bases():
    """With n_gpus > 2 the rescue and the sweep both ran blind_indexer on every buffered frame, so each
    frame was indexed twice. The sweep now scores on the rescue's bases: one call per frame, threaded
    or not."""
    frames = [_reference_frame(seed=s) for s in range(20, 24)]
    Mc = frames[0][1]
    oriented = {id(q): M for q, _, M in frames}
    miss = [(q, k) for k, (q, _, _) in enumerate(frames)]
    for threading_on in (False, True):
        calls = []

        def blind(qs):
            calls.extend(qs)
            return [oriented.get(id(q)) for q in qs]
        pool = GPUPool(n_gpus=3, use_threading=threading_on)
        out = pool.activate_on_new_cell(7, miss, Mc, blind_indexer=blind, spurious_meter=_meter([]))
        if threading_on:
            out = [f.result(timeout=30) for f in out]
        sweep = [r for r in out if r is not None and 'z_median' in r]
        assert len(sweep) == 1 and sweep[0]['n_scored'] == 4, out
        assert len(calls) == len(miss), (threading_on, len(calls))


def test_sweep_indexes_itself_when_the_rescue_fails():
    """If the rescue raises, the sweep does not wait forever and indexes the frames itself."""
    frames = [_reference_frame(seed=s) for s in range(30, 33)]
    Mc = frames[0][1]
    oriented = {id(q): M for q, _, M in frames}
    miss = [(q, k) for k, (q, _, _) in enumerate(frames)]
    state = {'n': 0}

    def blind(qs):
        state['n'] += 1
        if state['n'] == 1:
            raise RuntimeError("rescue chunk failed")
        return [oriented.get(id(q)) for q in qs]
    pool = GPUPool(n_gpus=3, use_threading=False)
    out = pool.activate_on_new_cell(7, miss, Mc, blind_indexer=blind, spurious_meter=_meter([]))
    sweep = [r for r in out if r is not None and 'z_median' in r]
    assert len(sweep) == 1 and sweep[0]['n_scored'] == 3, out


def test_a_cancelled_rescue_does_not_hang_the_sweep():
    """The sweep waited on an event the rescue set in its `finally`. A rescue cancelled while still queued
    never runs, so the sweep waited forever and shutdown(wait=True) hung. The sweep now starts when the
    rescue's future is done, cancelled included, and indexes the frames itself."""
    frames = [_reference_frame(seed=s) for s in range(40, 43)]
    Mc = frames[0][1]
    oriented = {id(q): M for q, _, M in frames}
    miss = [(q, k) for k, (q, _, _) in enumerate(frames)]
    pool = GPUPool(n_gpus=3, use_threading=True)
    gate = threading.Event()
    busy = [pool.executor.submit(gate.wait) for _ in range(2)]     # both workers taken: the rescue queues
    out = pool.activate_on_new_cell(7, miss, Mc, blind_indexer=lambda qs: [oriented.get(id(q)) for q in qs],
                                    spurious_meter=_meter([]))
    assert len(out) == 2 and out[0].cancel(), "the rescue should still be queued"
    gate.set()
    r = out[1].result(timeout=10)
    assert r is not None and r['n_scored'] == 3, r
    t = threading.Thread(target=pool.shutdown, daemon=True)
    t.start(); t.join(10)
    assert not t.is_alive(), "shutdown hung"
    del busy


def test_the_sweep_does_not_hold_a_worker_while_the_rescue_runs():
    """With n_gpus=3 the pool has two workers. The sweep used to take the second one and block on the
    rescue, so other work (reference validation) queued behind the whole rescue."""
    frames = [_reference_frame(seed=s) for s in range(50, 52)]
    Mc = frames[0][1]
    oriented = {id(q): M for q, _, M in frames}
    miss = [(q, k) for k, (q, _, _) in enumerate(frames)]
    pool = GPUPool(n_gpus=3, use_threading=True)
    release = threading.Event()

    def blind(qs):
        release.wait(20)                                            # the rescue runs until released
        return [oriented.get(id(q)) for q in qs]
    out = pool.activate_on_new_cell(7, miss, Mc, blind_indexer=blind, spurious_meter=_meter([]))
    try:
        probe = pool.executor.submit(lambda: "ran")
        assert probe.result(timeout=5) == "ran", "no worker free while the rescue runs"
    finally:
        release.set()
    r = out[1].result(timeout=20)
    assert r is not None and r['n_scored'] == 2, r
    pool.shutdown()


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:                                  # noqa: BLE001
            fails += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print("all gpu_pool reference tests passed" if not fails else f"{fails} test(s) FAILED", flush=True)
    # os._exit, not sys.exit: a regression of the two threading tests leaves a worker blocked forever, and
    # sys.exit would then hang joining it instead of reporting the failure
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1 if fails else 0)
