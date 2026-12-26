"""Time `replica_gpu_batch.pad` against the per-frame loop it replaces, and check they agree bit for bit.

`pad` stacks a batch of frames into (F, Pmax, 3) plus a validity mask. It used to do that with a Python
loop over frames, each iteration issuing one host-to-device copy and two indexed device writes; it now
builds the block on the host and copies once. The two are required to be numerically IDENTICAL -- the
same float64 peak rows are rounded to the working precision once each either way -- so this script
asserts that first and only then reports the time.

Self-contained: the old implementation lives here as `pad_per_frame`, and the frames are synthesised, so
the script runs anywhere GLINT imports. No experiment data and no GPU are required; on a GPU it reports
the device timing, on CPU it still checks identity.

    python experiments/bench_pad.py                 # default: 960 frames, ragged peak counts
    python experiments/bench_pad.py --frames 2228 --pmax 2048 --repeats 7
    python experiments/bench_pad.py --pmax 2048 --fill 1.0     # every frame at Pmax: no padding at all

The timing depends on the fill fraction sum(k) / (F * Pmax) as well as on Pmax, and the script prints
it. The default ragged batch draws k uniformly from 6..Pmax, so it is about half full at every Pmax.
How full a real batch is depends on the path that reaches pad. index_fused, index_all_graph on a GPU,
index_known_deep_batch and _unfused off the shipped depth sort frames by peak count before chunking, so
their chunks are close to uniform. index_all_graph on CPU (which is also index_fused's CPU fallback at the
shipped depth), fused_kernels.run_fused and hybrid_stream.index_known_fast chunk frames in the order
given, so their batches are as ragged as the input. --fill gives every frame the same count, so a sweep
over --pmax at fixed --fill, or over --fill at fixed --pmax, separates the two.
"""
import argparse
import time

import numpy as np
import torch

import glint.replica_gpu_batch as rgb


def pad_per_frame(frames, Pmax):
    """The implementation `pad` replaces: one H2D copy and two indexed device writes per frame."""
    F = len(frames)
    Q = torch.zeros(F, Pmax, 3, dtype=rgb.FP, device=rgb.DEV)
    m = torch.zeros(F, Pmax, dtype=torch.bool, device=rgb.DEV)
    for i, f in enumerate(frames):
        k = len(f)
        Q[i, :k] = torch.as_tensor(np.asarray(f, float), dtype=rgb.FP, device=rgb.DEV)
        m[i, :k] = True
    return Q, m


def make_frames(F, pmax, seed=0, fill=None):
    """Synthetic frames for a batch padded to `pmax`.

    fill=None: ragged, k uniform on 6..pmax, so the batch is about half full whatever pmax is. A real
    chunk is close to uniform on the paths that sort by peak count, and ragged on those that do not (see
    the top of this file).
    fill=f (0 < f <= 1): every frame carries round(f * pmax) peaks, so the fill fraction is f up to
    rounding, independent of pmax. A fill that rounds to zero peaks is rejected, not bumped to one."""
    rng = np.random.default_rng(seed)
    if fill is None:
        counts = rng.integers(6, pmax + 1, size=F)
    else:
        k = int(round(fill * pmax))
        if k < 1:
            raise ValueError("fill %g at pmax %d rounds to %d peaks per frame" % (fill, pmax, k))
        counts = np.full(F, k)
    return [rng.normal(size=(int(c), 3)) for c in counts]


def timed(fn, frames, pmax, repeats):
    sync = torch.cuda.synchronize if rgb.DEV == "cuda" else (lambda: None)
    fn(frames[: min(8, len(frames))], pmax)                      # warm-up, outside the timing
    sync()
    ts = []
    for _ in range(repeats):
        sync(); t0 = time.perf_counter(); fn(frames, pmax); sync()
        ts.append((time.perf_counter() - t0) / len(frames) * 1e3)
    return float(np.median(ts)), ts


def bits(t):
    """The tensor's raw bits as same-width integers: equal only if every bit is equal (unlike
    torch.equal, which takes -0.0 == +0.0 and nan != nan)."""
    return t.cpu().contiguous().view({torch.float16: torch.int16, torch.float32: torch.int32,
                                      torch.float64: torch.int64}[t.dtype])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=960)
    ap.add_argument("--pmax", type=int, default=554)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--fill", type=float, default=None,
                    help="give every frame round(FILL*pmax) peaks (0 < FILL <= 1) instead of ragged counts")
    a = ap.parse_args()
    if a.fill is not None and not 0 < a.fill <= 1:
        ap.error("--fill must be in (0, 1]")
    if a.fill is not None and round(a.fill * a.pmax) < 1:
        ap.error("--fill %g at --pmax %d rounds to zero peaks per frame" % (a.fill, a.pmax))

    print("device %s   working precision %s   (KC_FP)" % (rgb.DEV, rgb.FP))

    # 1. identity, on the shapes that have historically broken padding code
    print("\nidentity against the per-frame loop:")
    cases = {
        "ragged": make_frames(40, 300, 1),
        "single frame": [np.random.default_rng(2).normal(size=(17, 3))],
        "all equal length": [np.random.default_rng(3).normal(size=(40, 3)) for _ in range(8)],
        "zero-length mixed in": [np.random.default_rng(4).normal(size=(5, 3)), np.zeros((0, 3)),
                                 np.random.default_rng(5).normal(size=(9, 3))],
        "empty batch": [],
        # torch.equal would call -0.0 == +0.0 and nan != nan; the bit comparison below must see both
        "signed zero and nan": [np.array([[-0.0, 0.0, 1.0], [np.nan, -0.0, 2.0]]), np.zeros((1, 3))],
    }
    ok = True
    for lab, fr in cases.items():
        pm = max((len(f) for f in fr), default=0)
        Qa, ma = pad_per_frame(fr, pm)
        Qb, mb = rgb.pad(fr, pm)
        same = Qa.dtype == Qb.dtype and torch.equal(bits(Qa), bits(Qb)) and torch.equal(ma, mb)
        ok &= same
        print("  %-22s F=%-3d Pmax=%-5d bit-identical %s" % (lab, len(fr), pm, same))
    assert ok, "pad is not bit-identical to the per-frame loop"
    print("  -> identical in every case")

    # shapes pad must refuse: a slice copy would broadcast each of these silently
    rng = np.random.default_rng(6)
    bad = {
        "two 1-D (3,) frames": [rng.normal(size=3), rng.normal(size=3)],
        "one 1-D (3,) frame": [rng.normal(size=3)],
        "a (k, 1) column": [rng.normal(size=(4, 3)), rng.normal(size=(5, 1))],
        # main's scatter also accepted this, as it did one 1-D frame: a concatenate-based staging would pass the
        # mixed case above and still let this one through
        "a lone (k, 1) column": [rng.normal(size=(5, 1))],
        # a 0-d frame has no len(); main raised TypeError here, not ValueError
        "a scalar frame": [np.array(1.0)],
    }
    for lab, fr in bad.items():
        try:
            rgb.pad(fr, max(np.shape(f)[0] if np.ndim(f) else 1 for f in fr))
        except ValueError:
            print("  %-22s refused (ValueError)" % lab)
        else:
            raise AssertionError("pad accepted %s" % lab)

    # 2. time. The fill fraction is printed with the result because the ratio depends on it (see the top).
    frames = make_frames(a.frames, a.pmax, 7, a.fill)
    fill = sum(len(f) for f in frames) / (len(frames) * a.pmax) if frames else 0.0
    t_old, _ = timed(pad_per_frame, frames, a.pmax, a.repeats)
    t_new, _ = timed(rgb.pad, frames, a.pmax, a.repeats)
    print("\ntime over %d frames, Pmax %d, fill %.3f (%s), median of %d:"
          % (a.frames, a.pmax, fill, "ragged" if a.fill is None else "--fill", a.repeats))
    print("  per-frame loop   %8.4f ms/frame" % t_old)
    print("  host-side build  %8.4f ms/frame" % t_new)
    if t_new > 0:
        print("  speedup          %8.2fx" % (t_old / t_new))


if __name__ == "__main__":
    main()
