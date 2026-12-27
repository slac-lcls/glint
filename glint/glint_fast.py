"""③ GLINT-FAST: GPU-batched blind indexer. Same M1-M3 front-end (refine_vec) as
glint_index, but the M4 triplet assembly (the ~0.3 s/frame numpy bottleneck: ~1200
independent 3x3 OLS-with-masking 'anneal' solves run in a Python loop) is replaced by
ONE batched anneal on the GPU. Bit-identical to the scalar anneal (validated). Plus a
batched scorer. Goal: turn ~1.8 s/frame into tens of ms -> a GPU blind indexer that is
both FAST and accurate (xgandalf-class rate at >100x the throughput on sparse SFX).

  python glint_fast.py [frames.txt] [N] [--scalar]
"""
import os, sys, time, itertools
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, torch
from glint.glint_index import (objective, refine_vec, refine_vec_newton, refine_vec_cg, refine_vec_bb,
                         refine_vec_lm, refine_vec_ls, refine_vec_raar, refine_vec_so2d, refine_vec_admm,
                         distinct_maxima, distinct_maxima_gpu, distinct_cells_gpu, anneal, score_defect,
                         invq_weight, qpow_weight, buerger_reduce, primitivize, STARTS, DEV, index_blind)

from glint.glint_index import refine_vec_adapt
from glint import glint_index as _gi
from glint.geom import clean_q
_REFINERS = {"adapt": refine_vec_adapt, "cg": refine_vec_cg, "bb": refine_vec_bb, "lm": refine_vec_lm, "ls": refine_vec_ls,
             "raar": refine_vec_raar, "so2d": refine_vec_so2d, "admm": refine_vec_admm}


M3_FUSED = os.environ.get("M3_FUSED", "1") == "1"   # M3: one fused CUDA kernel instead of the torch loop (M3_FUSED=0 restores torch)
M3_CAP = int(os.environ.get("M3_CAP", "0"))         # M3: cap peaks fed to the ASCENT only (0 = all)


def _refine(S0, Q, w, qmax):
    """M3 dispatch: grad (default GD+momentum) | cg | bb (Barzilai-Borwein) | lm (Levenberg-Marquardt)
    | newton (damped 3x3). All flag-gated via REFINER; grad is the validated default.

    M3_CAP=N feeds the ascent at most N peaks while M2/M4/M5/M6 keep the FULL set. M3 is linear in
    peak count, and the ascent only needs enough peaks to FIND a direction -- the scorer needs all of
    them to JUDGE it. Measured on 120 cxidb frames: M3-only cap 100 holds 84/80 against an 85/79
    baseline at ~1.29x, while truncating the frame outright (what `frames_from_cxi(top_n=)` does at
    ingest) collapses to 71/66. Same peak budget, very different cost -- see #36.

    Deliberately NOT wired to `top_peaks`. That flag exists to drop peaks a finder should not have
    emitted (v4/pf9 over-finding on water rings), where removing the junk from scoring too is the
    point. This one keeps every real peak and only cheapens the search. Two different jobs, so two
    names rather than one flag that changes meaning with the peak source.

    Selection is the frame's own order, which measured best: intensity ranking is NOT better
    (82/78 vs 84/80 at cap 100) and lowest-|q| is worst (81/76), since dropping high-resolution
    shells costs the lever-arm the cell determination needs.

    M3_FUSED is ON by default: the grad path runs glint.fused_m3's single kernel, which never
    materialises the ~10 (70400, P) intermediates the torch loop writes per step. 2.43x on the blind
    front end and 1.32x end-to-end through the hybrid, at an unchanged rate (blind same_lattice
    85/120, hybrid gate 93/120). M3_FUSED=0 restores the torch loop.

    It is NOT bit-exact -- the per-start reduction is sequential in the kernel and a matmul in torch,
    so summation order differs. Audited rather than assumed: 3/120 blind cells move (1/120 hybrid),
    and every one is benign -- 2 were already failures under torch and stay failures, 1 is correct
    under both and differs by 0.1 A on one axis. ZERO right->wrong or wrong->right swaps. Two fused
    passes are 120/120 bit-identical, so it is deterministic.

    Consequence of it being the default: runs are no longer bit-comparable against pre-#39 output.
    Set M3_FUSED=0 to reproduce an older result exactly.

    Only the grad path has a fused twin; cg/bb/lm/newton fall through unchanged, as does any frame
    the kernel cannot take (no cupy, non-fp32, P > MAX_P), so CPU boxes and large-P dense clouds
    silently keep the torch path.

    The kernel computes ONLY the default objective (hard mask + cos/cos^2). Any other
    glint_index.OBJFORM (gauss, vonmises, softcos, tent) goes to the torch loop, which honours it;
    otherwise the GPU would ascend a different objective than the one the same settings run on CPU.
    OBJFORM is read at call time, so the experiments that patch `gi.OBJFORM` are covered."""
    if M3_CAP and int(Q.shape[0]) > M3_CAP:
        Q, w = Q[:M3_CAP], w[:M3_CAP]      # ascent only; qmax stays the FULL-frame value, so the
                                           # step schedule (step0 = 0.25/qmax) is unchanged
    if REFINER == "newton":
        return refine_vec_newton(S0, Q, w, qmax, steps=NEWTON_STEPS, tol=TOL)
    if REFINER in _REFINERS:
        return _REFINERS[REFINER](S0, Q, w, qmax, steps=STEPS, tol=TOL)
    if M3_FUSED and _gi.OBJFORM == "":          # the kernel has the default objective only
        from glint import fused_m3
        if fused_m3.available(Q):
            return fused_m3.refine_vec_fused(S0, Q, w, qmax, steps=STEPS, tol=TOL)
    return refine_vec(S0, Q, w, qmax, steps=STEPS, tol=TOL)
from glint.lattice import cell_to_Ar
from glint.multishot import same_lattice

LYSO = cell_to_Ar(79.02, 79.02, 37.98, 90, 90, 90)
NTOP = int(os.environ.get("NTOP", "30"))                    # ② candidate-pool size (M4 width)
KEEP = int(os.environ.get("KEEP", "44"))                    # distinct_maxima retained
# M3 ascent steps. 8 is a THROUGHPUT choice: no arm from 4 to 80 is measurably better, and the
# longer ones cost real time. See below for what that does and does not license as a claim.
#
# RE-MEASURED at n=480 (experiments/steps_sweep.py, 13 arms 2->80, strict bar, exact McNemar
# against this default):
#   STEPS      2     3     4     5     6     8    10    12    16    24    32    48    80
#   blind    257   268   284   276   279   282   280   285   288   290   289   281   293
#   hybrid   342   354   361   360   363   361   355   355   358   359   366   365   362
#
# NO SIGNIFICANT DIFFERENCE IS DETECTED anywhere from 4 to 80, in either channel (blind p >= 0.17,
# hybrid p >= 0.32). The one arm that does differ is STEPS=2, and it is WORSE (blind p = 0.008,
# hybrid p = 0.003).
#
# That is deliberately NOT phrased as "the step count is inert". Failing to reject is not evidence
# of no difference, and 12 arms per channel were compared without correction -- under Bonferroni
# (0.05/12 = 0.0042) even STEPS=2 survives in hybrid only. What the data DO bound is the SIZE of
# any effect that went undetected, and that comes in two flavours which must not be conflated:
#
#   per arm, 95%          blind [-4.0%, +5.4%]   hybrid [-3.7%, +3.4%]
#   ANY arm, 95% jointly  blind [-5.8%, +7.4%]   hybrid [-5.3%, +5.0%]
#
# The second row is the one that licenses a sentence about "any" arm. The first is a set of
# pointwise intervals, and the min/max of twelve of those is not a simultaneous bound however
# natural it looks to read it as one -- the joint row is Bonferroni over the 24 arm x channel
# comparisons this block presents. Widest single interval: blind STEPS=4 (6.3 points), hybrid
# STEPS=6 (5.2). STEPS=80 and 32 have the highest UPPER endpoints, which is a different thing.
#
# Those are Tango (1998) SCORE intervals for the paired difference -- asymptotic, not exact; the
# word "exact" belongs to the McNemar p-values above and not to these. The first version of this
# comment quoted a Clopper-Pearson interval on the conditional discordant share, which ignores the
# randomness in how many discordant pairs there are: coverage 93.6% at one of these splits and
# 59.3% in the sparse regime several hybrid arms sit in. It called itself exact and was neither.
#
# The engineering conclusion does not need equivalence, only the absence of a reason to pay: no
# arm is detectably better than 8, and the joint bound on how much better the best of them could
# secretly be is +7.4% blind (~35 of 480 frames) for 1.62x the front-end cost (6.1 -> 9.8
# ms/frame). Nothing in the data argues for spending that. A positive claim -- that some arm IS
# better, or that they are equivalent -- needs a larger n or a pre-registered margin; neither was
# run, and "inert" would be asserting the null.
#
# This RETIRES three claims the previous comment made from an n=120 sweep, all of them sample noise
# read as structure:
#   "blind saturates >=8"          -- 284 at STEPS=4 vs 282 at 8, p = 0.894.
#   "16-80 flat within +-3 frames" -- that range spans 281-293 at n=480.
#   "STEPS=5 ... drops to 77, not  -- 276 vs 282, p = 0.441. No such cliff.
#    blind-safe"
# It also does NOT bear on the wider claim that M3 rests on under-optimising: that came from
# CG/BB/Newton/LM scoring lower, and a different OPTIMISER is not more steps of the same one.
# Untested here.
STEPS = int(os.environ.get("STEPS", "8"))
QDIST = os.environ.get("QDIST", "0") == "1"                  # D2: reciprocal-distance inlier (sigma-matched)
QDTOL = float(os.environ.get("QDTOL", "0.004"))             # inlier radius in 1/A (q-space)
DETREJ = os.environ.get("DETREJ", "0") == "1"               # D1: reject degenerate cell (OFF: regressed deflate)
# M2/M3 peak weight, w_i = |q_i|^-QPOW (GLINT 1; xgandalf paper 2). Purely GEOMETRIC: peak
# INTENSITY does not enter, so a 110k-count reflection and a 500-count one at the same |q| have
# equal say. Every method in this family binarises this way -- xgandalf, TORO, ffbidx -- and none
# appears to have published a test of it, so: MEASURED, n=480, cxidb-17, pf8 intensities, w scaled
# by f(I) and renormalised so only the SHAPE of the weighting varies (experiments/weight_sweep.py).
#
#   f(I)        n_eff/N   blind   hybrid       n_eff/N = Kish effective sample size, 1.0 = uniform
#   1 (binary)    1.000     282      361       <- the control, and the winner outright
#   (I/med)^.25   0.907     253      351
#   rank          0.754     227      331
#   sqrt(I/med)   0.693     200      327
#   log1p(I/med)  0.631     192      329
#   med/I         0.526     251      356       <- the falsifier arm; see below
#   I/med         0.336     116      319
#
# EVERY soft weighting is significantly worse at blind indexing (exact McNemar vs binary, all
# p <= 0.003; the gentlest, ^0.25, still costs 29 frames). Hybrid is more forgiving -- consensus
# and rescue absorb a bad blind cell -- but never better.
#
# WHY, and this is the part worth keeping: across the arms that up-weight strong peaks the blind
# rate is an almost perfect linear function of the effective sample size (Pearson r = +0.997).
# The weighting is not extracting information, it is discarding peaks. `med/I` was included as a
# falsifier -- if up-weighting strong peaks helped, down-weighting them had to hurt -- and it is
# the one arm off that line, costing 31 frames at n_eff 0.526 where sqrt costs 82 at a HIGHER
# 0.693. So direction matters too, the way geometry suggests: strong peaks are the low-order
# minority, and concentrating a 9-parameter lattice fit on them costs coverage as well as count.
#
# Scope: one dataset, one peak finder, one intensity definition (pf8's integrated count, not a
# background-subtracted I/sigma). It says binarisation is right here, not that no intensity
# estimate could ever help.
QPOW = float(os.environ.get("QPOW", "1.0"))
TOL = float(os.environ.get("TOL", "0.18"))                  # M2/M3 hard inlier window |q.v-round|<TOL (xgandalf eps)
QHI = float(os.environ.get("QHI", "0"))                     # erf^2 high-q apodize: taper edge / qmax (0=off)
QLO = float(os.environ.get("QLO", "0"))                     # erf^2 low-q (beamstop) apodize: edge / qmax (0=off)
QAPSIG = float(os.environ.get("QAPSIG", "0.08"))            # apodization taper width / qmax
FFTSEED_CAP = int(os.environ.get("FFTSEED_CAP", "700"))     # FFT-seeded: cap rlps fed to O(N) objective/M4
REFINER = os.environ.get("REFINER", "grad")                 # M3: grad (default GD+momentum) | newton (damped 3x3)
NEWTON_STEPS = int(os.environ.get("NEWTON_STEPS", "4"))     # damped-Newton iterations
CLUSTER_MIN = int(os.environ.get("CLUSTER_MIN", "3000"))    # cluster-FFT only for genuinely DENSE (rotation) clouds; thin/moderate -> Fibonacci (fast+robust there; SFX <3000 unaffected)
ANNEAL_FP32 = os.environ.get("ANNEAL_FP32", "0") == "1"     # M5 anneal/score dtype: fp64 (default, bit-matched scalar) | fp32 (faster; validate rate)
ADT = torch.float32 if ANNEAL_FP32 else torch.float64
ANNEAL_ITERS = int(os.environ.get("ANNEAL_ITERS", "3"))     # M5 anneal iterations. Default 3: 15->3 holds blind (85 vs 84 same_lattice, 78 gated) AND consensus (117/120), anneal stage 7.8->2.5ms (3.1x); the 15-iter default was over-provisioned. Set 15 for a GPU-native merge wanting a fully-refined cell.
BIGCELL_RLPS = int(os.environ.get("BIGCELL_RLPS", "200000"))  # cluster-FFT: above this rlp count (large-volume/long-axis cell) enlarge the seed grid (adaptive fov)


def qband_apod(qn, qmax):
    """Smooth erf^2 band-pass in |q| (apodize high-q resolution edge + low-q beamstop). The
    square removes the first-order kink: window and slope both ->0 at each edge."""
    a = torch.ones_like(qn); sig = QAPSIG * qmax
    if QHI > 0:
        qhi = QHI * qmax
        a = a * torch.where(qn < qhi, torch.erf((qhi - qn) / sig) ** 2, torch.zeros_like(qn))
    if QLO > 0:
        qlo = QLO * qmax
        a = a * torch.where(qn > qlo, torch.erf((qn - qlo) / sig) ** 2, torch.zeros_like(qn))
    return a


def plausible_t(M):
    """Per basis of ``M`` (B,3,3; columns a, b, c in A), ``glint.stream.has_cell``'s rule on the device: finite,
    |det M| >= MIN_CELL_VOLUME_A3, and |det M| >= MIN_CELL_VOLUME_FRACTION * |a||b||c|.

    The triplets entering the anneal already pass the scaled test. On a frame with few peaks the anneal can still
    pull one onto a plane, and a flat basis fits the peaks as a two-dimensional lattice, so it scores at or above
    the real cell and wins the frame; reduced, one such basis came out with a 1.01 A axis. The blind searches
    score these bases out after the anneal, so the next basis wins and none of them enters the consensus vote."""
    from glint.stream import MIN_CELL_VOLUME_A3, MIN_CELL_VOLUME_FRACTION
    fin = torch.isfinite(M).all(dim=2).all(dim=1)
    Mz = torch.where(fin[:, None, None], M, torch.zeros_like(M))
    d = torch.linalg.det(Mz).abs()
    return fin & (d >= MIN_CELL_VOLUME_A3) & (d >= MIN_CELL_VOLUME_FRACTION * Mz.norm(dim=1).prod(1))


def anneal_batch_t(M0, Q, thr0=0.25, contract=0.85, max_iter=15, min_thr=0.02):
    """Batched residual-threshold anneal on GPU. M0:(B,3,3) real-axis cols, Q:(P,3) torch.
    Masked normal equations  (Q^T W Q) M = Q^T W hkl  solved as B 3x3 systems / iter."""
    B = M0.shape[0]; M = M0.clone(); thr = thr0; thr_q = 0.02
    eyes = 1e-9 * torch.eye(3, device=Q.device, dtype=Q.dtype)[None]
    for _ in range(max_iter):
        H = torch.einsum('pc,bcd->bpd', Q, M)               # (B,P,3)
        hkl = torch.round(H)
        if QDIST:                                           # isotropic reciprocal-distance ball (1/A)
            rq = torch.einsum('bpc,bcd->bpd', H - hkl, torch.linalg.pinv(M))
            inl = (rq.norm(dim=2) < thr_q).to(Q.dtype)      # (B,P)
        else:
            inl = (torch.abs(H - hkl).amax(2) < thr).to(Q.dtype)# (B,P)
        cnt = inl.sum(1)                                     # (B,)
        WQ = inl[:, :, None] * Q[None]                       # (B,P,3)
        A = torch.einsum('bpc,pd->bcd', WQ, Q) + eyes        # (B,3,3)
        rhs = torch.einsum('bpc,bpd->bcd', WQ, hkl)          # (B,3,3)
        Msol = torch.linalg.solve(A, rhs)
        ok = (cnt >= 6)[:, None, None]
        M = torch.where(ok, Msol, M)
        thr = max(thr * contract, min_thr)
        thr_q = max(thr_q * contract, QDTOL)
    return M


SCORER = os.environ.get("SCORER", "cover")                  # cover | count | covcount


def score_batch_t(M, Q, inl_tol=0.15, cover=0.30):
    """Batched cell scorer (② SWAP). Returns rank key (B,) and inlier counts (B,).
      cover    : cover_flag*1e3 - mean_inl_dist        (current; binary gate then tightest)
      count    : n_inliers - mean_inl_dist             (most spots indexed wins; defect tie-break)
      covcount : cover_flag*1e5 + n_inliers - md       (gate <30%, then most spots above it)
    'count'/'covcount' exploit the coverage GRADIENT the binary gate discards -- the lever
    that lets a richer candidate pool help instead of fooling the selector."""
    H = torch.einsum('pc,bcd->bpd', Q, M); r = H - torch.round(H); dd = torch.abs(r)
    P = Q.shape[0]
    if QDIST:
        rq = torch.einsum('bpc,bcd->bpd', r, torch.linalg.pinv(M)); dist = rq.norm(dim=2)
        inl = (dist < QDTOL).to(Q.dtype); ni = inl.sum(1)
        md = (dist * inl).sum(1) / ni.clamp(min=1)
    else:
        dmax = dd.amax(2)                                    # (B,P)
        inl = (dmax < inl_tol).to(Q.dtype); ni = inl.sum(1)  # (B,)
        md = (dd * inl[:, :, None]).sum((1, 2)) / (3 * ni).clamp(min=1)
    cov = (ni >= cover * P).to(Q.dtype)
    if SCORER == "count":
        key = ni - md
    elif SCORER == "covcount":
        key = cov * 1e5 + ni - md
    else:
        key = cov * 1e3 - md
    key = torch.where(ni >= 8, key, torch.full_like(key, -1e9))
    return key, ni


def index_blind_fast(q, acc=None, starts=None):
    q = clean_q(np.asarray(q, float))          # drop NaN/inf and zero-length rows: one would lose the frame (glint.geom.q_rows_ok)
    if len(q) < 6:
        return None
    Q = torch.as_tensor(q, dtype=torch.float32, device=DEV)
    qmax = float(Q.norm(dim=1).max())
    w = qpow_weight(Q, QPOW)                                # 1/|q| at the default QPOW = 1; 0 below Q_FLOOR
    if QHI > 0 or QLO > 0:
        w = w * qband_apod(Q.norm(dim=1), qmax)
    sync = (DEV == "cuda")
    if sync: torch.cuda.synchronize()
    t = time.time()
    # M1 seeds: blind Fibonacci grid (default) OR caller-supplied candidate vectors (e.g. FFT-predicted)
    S0 = STARTS.clone() if starts is None else starts
    T = _refine(S0, Q, w, qmax)                            # M3 (grad | cg | newton via REFINER)
    f, _ = objective(T, Q, w, sharp=True, tol=TOL)
    cands = distinct_maxima_gpu(T, f, keep=KEEP)[:NTOP]     # M2 dedup ON DEVICE (no host round-trip)
    if sync: torch.cuda.synchronize()
    if acc is not None: acc["gpu_front"] += time.time() - t
    if int(cands.shape[0]) < 3:
        return None
    # M4: build all valid triplets ON DEVICE, batched anneal + score on GPU (no numpy/host hop)
    t = time.time()
    Qd = Q.to(ADT); cd = cands.to(ADT)                      # M4/M5 dtype (fp64 default; ANNEAL_FP32 flag)
    tri = torch.combinations(torch.arange(cd.shape[0], device=DEV), 3)  # (B,3) lexicographic
    M0 = cd[tri].permute(0, 2, 1)                           # (B,3,3) cols=axes
    nrm = cd.norm(dim=1); sc = nrm[tri].prod(1)
    det = torch.linalg.det(M0).abs()
    M0 = M0[(sc > 0) & (det >= 0.1 * sc)]
    if int(M0.shape[0]) == 0:
        return None
    Mt = anneal_batch_t(M0, Qd, max_iter=ANNEAL_ITERS)
    key, ni = score_batch_t(Mt, Qd)
    key = torch.where(plausible_t(Mt), key, torch.full_like(key, -1e9))    # a basis the anneal flattened
    b = int(torch.argmax(key).item())
    if sync: torch.cuda.synchronize()
    if acc is not None: acc["m4_gpu"] += time.time() - t; acc["ntri"] += int(M0.shape[0])
    if float(key[b]) <= -1e8:
        return None
    cell = _final_cell(Mt[b].cpu().numpy(), q)
    if cell is not None:
        return cell
    # The best basis came out flat from primitivize. The next DISTINCT cells, best first: tens of them, where
    # stepping through the triplets would refit hundreds that converged onto the same cell.
    for i in distinct_cells_gpu(Mt, key).tolist():
        if i != b:
            cell = _final_cell(Mt[i].cpu().numpy(), q)
            if cell is not None:
                return cell
    return None


def _final_cell(M, q):
    """The blind searches' last step for one annealed basis: Buerger-reduce and primitivize it, and keep the result
    only if ``has_cell`` accepts it. primitivize refits the basis by least squares, so a basis ``plausible_t``
    passed can still come out flat. None when it does."""
    from glint.stream import has_cell
    cell = primitivize(buerger_reduce(M), q)
    if cell is None or not has_cell(cell):
        return None
    if DETREJ and abs(np.linalg.det(np.asarray(cell, float))) < 1.0:
        return None                                         # D1 (off by default); has_cell already includes it
    return cell


def _torch_fft_seeds(q, qmax, n=None, min_len=3.0, max_peaks=300, rel=0.06):
    """GPU FFT seed generator (torch): trilinear-deposit the rlps into an n^3 reciprocal grid,
    cuFFT to real space, local-maxima peak-find -> candidate lattice vectors (Angstrom). All on
    device; only the small (m,3) peak list stays on GPU as seeds. Mirrors transform.fft_volume."""
    from glint.transform import estimate_grid_n
    n = int(estimate_grid_n(q, qmax) if n is None else n)
    dq = 2.0 * qmax / n
    Qt = torch.as_tensor(q, dtype=torch.float32, device=DEV)
    gi = Qt / dq + n / 2.0
    base = torch.floor(gi).long(); frac = gi - base.float()
    rho = torch.zeros(n * n * n, device=DEV)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                idx = base + torch.tensor([dx, dy, dz], device=DEV)
                inb = ((idx >= 0) & (idx < n)).all(1)
                wx = frac[:, 0] if dx else 1 - frac[:, 0]
                wy = frac[:, 1] if dy else 1 - frac[:, 1]
                wz = frac[:, 2] if dz else 1 - frac[:, 2]
                w = (wx * wy * wz)[inb]; ii = idx[inb]
                flat = (ii[:, 0] * n + ii[:, 1]) * n + ii[:, 2]
                rho.scatter_add_(0, flat, w)
    rho = rho.view(n, n, n)
    vol = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(rho))).abs()
    x = torch.fft.fftshift(torch.fft.fftfreq(n, d=dq)).to(DEV)
    mx = torch.nn.functional.max_pool3d(vol[None, None], 3, 1, 1)[0, 0]
    ispk = (vol == mx) & (vol > rel * vol.max())
    ijk = torch.nonzero(ispk)
    vecs = torch.stack([x[ijk[:, 0]], x[ijk[:, 1]], x[ijk[:, 2]]], 1)
    lens = vecs.norm(dim=1); keep = lens >= min_len
    vecs, amps = vecs[keep], vol[ispk][keep]
    order = torch.argsort(amps, descending=True)[:max_peaks]
    return vecs[order].float()


def _cluster_fft_seeds(q, n_clusters=28, cpts=300, n_grid=96, fov=200.0, min_len=3.0, rel=0.12, seed=0):
    """LOCAL-CLUSTER autocorrelation seeds (user idea): instead of one global O(N) FFT (whose peak
    extraction explodes on dense data), FFT several SMALL centered Bragg-peak clusters on a fine local
    grid. |F| is translation-invariant so each cluster can be centered at the origin; its
    autocorrelation peaks at the (short) lattice vectors. O(K*cpts) + K tiny FFTs -> flat in density.
    The cluster extent sets seed resolution (coarse); GLINT's refine then polishes against the data."""
    q = np.asarray(q, float)
    rng = np.random.default_rng(seed)
    dq = 1.0 / (2.0 * fov)                                   # grid spacing -> real-space FOV = fov A
    QT = torch.as_tensor(q, dtype=torch.float32, device=DEV)
    centers = rng.choice(len(q), min(n_clusters, len(q)), replace=False)
    half = n_grid // 2
    out = []
    for ci in centers:
        d = (QT - QT[ci]).norm(dim=1)
        idx = torch.argsort(d)[:cpts]
        c = QT[idx]; c = c - c.mean(0)                      # center the cluster
        gi = torch.round(c / dq).long() + half
        inb = ((gi >= 0) & (gi < n_grid)).all(1); gi = gi[inb]
        if len(gi) < 6:
            continue
        rho = torch.zeros(n_grid ** 3, device=DEV)
        rho.scatter_add_(0, (gi[:, 0] * n_grid + gi[:, 1]) * n_grid + gi[:, 2],
                         torch.ones(len(gi), device=DEV))
        vol = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(rho.view(n_grid, n_grid, n_grid)))).abs()
        x = torch.fft.fftshift(torch.fft.fftfreq(n_grid, d=dq)).to(DEV)
        mx = torch.nn.functional.max_pool3d(vol[None, None], 3, 1, 1)[0, 0]
        ispk = (vol == mx) & (vol > rel * vol.max())
        ijk = torch.nonzero(ispk)
        vecs = torch.stack([x[ijk[:, 0]], x[ijk[:, 1]], x[ijk[:, 2]]], 1)
        L = vecs.norm(dim=1); keep = (L >= min_len) & (L <= 0.9 * fov)
        vecs, amps = vecs[keep], vol[ispk][keep]
        out.append(vecs[torch.argsort(amps, descending=True)[:24]])
    return torch.cat(out, 0) if out else torch.zeros((0, 3), device=DEV)


def _cluster_fft_seeds_coherent(q, n_clusters=28, cpts=300, n_grid=96, fov=200.0, min_len=3.0, rel=0.12, seed=0):
    """COHERENT single-volume variant of _cluster_fft_seeds (the COHERENT_SEEDS option). Instead of peak-
    picking EACH cluster and pooling, phase-back each centered cluster's FFT to the common origin
    (multiply by exp(-2pi i x.q0_c)) and sum the COMPLEX volumes, then do ONE peak-pick of |sum|. The
    matched-filter sqrt(K) background cancellation sharpens the weak/anisotropic-cell vectors, and the
    single peak search (vs K) is the speedup. MEASURED (10 dense cells x15 rot, A100): ~97% vs the pooled
    _cluster_fft_seeds 100%, at ~1.5x faster M1 and ~7x fewer, higher-quality seeds. DEFAULT OFF -- the
    pooled per-cluster peak-pick is uniquely 100% (the K separate searches isolate each cluster's local
    structure a single summed field can't); this is the fast/fewer-seeds trade. See memory glint-dense-coherent-seeds."""
    q = np.asarray(q, float)
    rng = np.random.default_rng(seed)
    dq = 1.0 / (2.0 * fov)
    QT = torch.as_tensor(q, dtype=torch.float32, device=DEV)
    centers = rng.choice(len(q), min(n_clusters, len(q)), replace=False)
    half = n_grid // 2
    x = torch.fft.fftshift(torch.fft.fftfreq(n_grid, d=dq)).to(DEV)
    acc = None
    for ci in centers:
        d = (QT - QT[ci]).norm(dim=1)
        idx = torch.argsort(d)[:cpts]
        cl = QT[idx]; q0 = cl.mean(0); c = cl - q0            # center; keep q0 for the phase-back
        gi = torch.round(c / dq).long() + half
        inb = ((gi >= 0) & (gi < n_grid)).all(1); gi = gi[inb]
        if len(gi) < 6:
            continue
        rho = torch.zeros(n_grid ** 3, device=DEV)
        rho.scatter_add_(0, (gi[:, 0] * n_grid + gi[:, 1]) * n_grid + gi[:, 2],
                         torch.ones(len(gi), device=DEV))
        Fc = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(rho.view(n_grid, n_grid, n_grid))))
        ph = (torch.exp((-2j * np.pi * float(q0[0])) * x)[:, None, None]      # separable exp(-2pi i x.q0)
              * torch.exp((-2j * np.pi * float(q0[1])) * x)[None, :, None]
              * torch.exp((-2j * np.pi * float(q0[2])) * x)[None, None, :])
        Fp = ph * Fc
        acc = Fp if acc is None else acc + Fp
    if acc is None:
        return torch.zeros((0, 3), device=DEV)
    vol = acc.abs()
    mx = torch.nn.functional.max_pool3d(vol[None, None], 3, 1, 1)[0, 0]
    ispk = (vol == mx) & (vol > rel * vol.max())
    ijk = torch.nonzero(ispk)
    if len(ijk) == 0:
        return torch.zeros((0, 3), device=DEV)
    vecs = torch.stack([x[ijk[:, 0]], x[ijk[:, 1]], x[ijk[:, 2]]], 1)
    L = vecs.norm(dim=1); keep = (L >= min_len) & (L <= 0.9 * fov)
    vecs, amps = vecs[keep], vol[ispk][keep]
    return vecs[torch.argsort(amps, descending=True)[:672]]


def index_blind_cluster_seeded(q, acc=None):
    """Index using LOCAL-CLUSTER FFT seeds -> GLINT refine/M4 (scales flat with rlp density). Below
    CLUSTER_MIN rlps the autocorrelation is starved (thin slice) -> fall back to the Fibonacci grid."""
    q = clean_q(np.asarray(q, float))          # drop NaN/inf and zero-length rows before the FFT seeds too (glint.geom.q_rows_ok)
    if len(q) < 6:
        return None
    if len(q) < CLUSTER_MIN:
        return index_blind_fast(q, acc)                     # sparse -> Fibonacci owns this regime
    t = time.time()
    # ADAPTIVE FOV: a very dense cloud (large-volume cell, long axes) under-resolves at the default grid
    # (fov=200/g96); use a larger, finer grid there. rlp count is the size proxy (large_tet 456k vs the
    # rest <=138k). Fires only for genuinely large cells; a false trigger only costs speed, never accuracy.
    big = len(q) > BIGCELL_RLPS
    coh = os.environ.get("COHERENT_SEEDS")                   # optional dense speedup: coherent phased-sum
    #   unset -> pooled per-cluster peak-pick (default, 100%); "1" -> coherent only (~1.5x faster, ~97%);
    #   "fallback" -> coherent first, pooled retry if it fails to index (100% at amortized ~1.45x M1).
    if coh:
        starts = _cluster_fft_seeds_coherent(q, fov=280.0, n_grid=128) if big else _cluster_fft_seeds_coherent(q)
        if int(starts.shape[0]) < 3:                        # coherent starved -> pooled
            starts = _cluster_fft_seeds(q, fov=280.0, n_grid=128) if big else _cluster_fft_seeds(q)
    else:
        starts = _cluster_fft_seeds(q, fov=280.0, n_grid=128) if big else _cluster_fft_seeds(q)
    if acc is not None: acc["fft_seed"] = acc.get("fft_seed", 0.0) + time.time() - t
    if int(starts.shape[0]) < 3:
        return index_blind_fast(q, acc)                     # starved -> Fibonacci fallback
    if len(q) > FFTSEED_CAP:
        q = q[np.argsort(np.linalg.norm(q, axis=1))[:FFTSEED_CAP]]
    res = index_blind_fast(q, acc, starts=starts)
    if res is None and coh == "fallback":                   # coherent failed -> pooled retry (robust default rate)
        pooled = _cluster_fft_seeds(q, fov=280.0, n_grid=128) if big else _cluster_fft_seeds(q)
        if int(pooled.shape[0]) >= 3:
            res = index_blind_fast(q, acc, starts=pooled)
    return res


def index_blind_fft_seeded(q, also_fib=False, acc=None):
    """Hybrid (user idea): use the OLD 3D-FFT method as a SEED GENERATOR for GLINT's GPU pipeline.

    fft_volume(q) -> find_peaks gives the handful of data-driven candidate lattice vectors (sharp on
    dense/rotation data); these replace the ~70k blind Fibonacci starts feeding refine_vec -> M4. On
    dense data this is far fewer, better seeds; when the FFT is starved (sparse single shot) it falls
    back to the Fibonacci grid (also_fib unions both). The seed FFT runs on CPU (one cheap FFT/frame);
    the expensive refine + GPU M4 assembly are unchanged -- so the old method's CPU basis-search blowup
    on dense data is avoided (M4 is the batched-GPU 220x replacement)."""
    q = clean_q(np.asarray(q, float))          # drop NaN/inf and zero-length rows before the FFT seeds too (glint.geom.q_rows_ok)
    if len(q) < 6:
        return None
    qmax = float(np.linalg.norm(q, axis=1).max())
    t = time.time()
    if DEV == "cuda":
        starts = _torch_fft_seeds(q, qmax)                  # GPU cuFFT seeds (fast, scales to dense)
        n_seed = int(starts.shape[0])
    else:
        from glint.transform import fft_volume, estimate_grid_n
        from glint.peakfind import find_peaks_classical
        vol, x = fft_volume(q, qmax, n=estimate_grid_n(q, qmax), gpu=False)
        vecs, _ = find_peaks_classical(vol, x, g=q, qmax=qmax, min_len=3.0)
        starts = torch.as_tensor(np.asarray(vecs, float), dtype=torch.float32, device=DEV)
        n_seed = len(vecs)
    if acc is not None: acc["fft_seed"] = acc.get("fft_seed", 0.0) + time.time() - t
    if n_seed < 3:
        return index_blind_fast(q, acc)                     # FFT starved -> Fibonacci fallback
    if also_fib:
        starts = torch.cat([starts, STARTS], 0)
    # the FFT used ALL rlps; the objective/refine/M4 only need enough points to verify -> cap to the
    # strongest (lowest-|q|) so the O(N) GLINT stages stay fast on dense rotation data (FFTSEED_CAP).
    if len(q) > FFTSEED_CAP:
        q = q[np.argsort(np.linalg.norm(q, axis=1))[:FFTSEED_CAP]]
    return index_blind_fast(q, acc, starts=starts)


def index_blind_nbest(q, N=5):
    """Return up to N DISTINCT candidate cells (primitivized, deduped by same_lattice) ranked by
    the M4 score, as [(cell, score), ...] -- the n-best HYPOTHESES per frame. Sparse single-shot
    indexing is rank-deficient (orientation ambiguous about the unobserved axis), so the true cell
    is often a reachable-but-not-top-1 hypothesis that single-pass discards as wrong_cell/sel_miss.
    Keep them (score-tagged) and let cross-frame consensus arbitrate (aliases don't recur)."""
    q = clean_q(np.asarray(q, float))          # drop NaN/inf and zero-length rows: one would lose the frame (glint.geom.q_rows_ok)
    if len(q) < 6:
        return []
    Q = torch.as_tensor(q, dtype=torch.float32, device=DEV)
    qmax = float(Q.norm(dim=1).max())
    w = qpow_weight(Q, QPOW)                                # 1/|q| at the default QPOW = 1; 0 below Q_FLOOR
    if QHI > 0 or QLO > 0:
        w = w * qband_apod(Q.norm(dim=1), qmax)
    T = _refine(STARTS.clone(), Q, w, qmax)                   # M3 (grad | cg | newton via REFINER)
    f, _ = objective(T, Q, w, sharp=True, tol=TOL)
    cands = distinct_maxima_gpu(T, f, keep=KEEP)[:NTOP]        # M2 dedup ON DEVICE
    if int(cands.shape[0]) < 3:
        return []
    Qd = Q.to(ADT); cd = cands.to(ADT)                        # M4 triplet build ON DEVICE (ANNEAL_FP32 flag)
    tri = torch.combinations(torch.arange(cd.shape[0], device=DEV), 3)
    M0 = cd[tri].permute(0, 2, 1)
    nrm = cd.norm(dim=1); sc = nrm[tri].prod(1); det = torch.linalg.det(M0).abs()
    M0 = M0[(sc > 0) & (det >= 0.1 * sc)]
    if int(M0.shape[0]) == 0:
        return []
    Mt = anneal_batch_t(M0, Qd, max_iter=ANNEAL_ITERS)
    key, ni = score_batch_t(Mt, Qd)
    key = torch.where(plausible_t(Mt), key, torch.full_like(key, -1e9))    # a basis the anneal flattened
    reps = distinct_cells_gpu(Mt, key)                        # GPU metric-dedup: reduce only DISTINCT cells
    if int(reps.numel()) == 0:
        return []
    Mtn = Mt[reps].cpu().numpy(); keyn = key[reps].cpu().numpy()   # only the few reps hit the CPU reduce
    out = []
    for i in range(len(reps)):
        if keyn[i] <= -1e8:
            break
        cell = _final_cell(Mtn[i], q)
        if cell is None or any(same_lattice(cell, c) for c, _ in out):
            continue
        out.append((cell, float(keyn[i])))
        if len(out) >= N:
            break
    return out


def load(p):
    fr = []; L = open(p).read().split("\n"); i = 0
    while i < len(L):
        if not L[i].startswith("FRAME"): i += 1; continue
        _, fid, n = L[i].split(); n = int(n)
        fr.append(np.array([[float(x) for x in L[i + 1 + j].split()] for j in range(n)])); i += 1 + n
    return fr


# The paper's strict gate, in one place: a frame counts as indexed iff same_lattice(M, truth)
# AND matched_strict(M, q)/len(q) >= GATE_FRAC AND matched_strict(M, q) >= GATE_MIN, where
# matched_strict() counts peaks with |q @ M - round(q @ M)| < GATE_TOL componentwise. These
# three values are PUBLISHED (every gated rate in the paper is defined by them) and are tied
# to check_numbers.py FACTS by a source regex, so changing them here fails the guard until the
# deliverables are re-measured. matched_strict() is separated from the configurable matched()
# so that gpass() is never accidentally routed through the QDIST=1 reciprocal-distance scorer,
# which ignores GATE_TOL entirely (Copilot review of glint#170).
# The ~12 experiment scripts that still inline the same triple are historical copies of THIS
# definition; new code should import these names instead of re-declaring them.
GATE_TOL = 0.15                      # near-integer window on q @ M, per component
GATE_FRAC = 0.25                     # minimum matched fraction of the frame's peaks
GATE_MIN = 10                        # minimum matched reflection count


def matched(M, q, tol=GATE_TOL):
    if M is None:
        return 0
    r = q @ M - np.rint(q @ M)
    if QDIST:
        return int((np.linalg.norm(r @ np.linalg.pinv(M), axis=1) < QDTOL).sum())
    return int((np.abs(r).max(1) < tol).sum())


def matched_strict(M, q):
    """THE PUBLISHED GATE's matcher: componentwise |q@M - round(q@M)| < GATE_TOL, ALWAYS.

    Separate from `matched` because that one is deliberately configurable -- with QDIST=1 it
    switches to a reciprocal-distance ball at QDTOL and stops consulting GATE_TOL at all. That is
    a legitimate knob for indexing/scoring experiments, but it must never reach the strict gate:
    routed through `matched`, `gpass` would have applied the published GATE_FRAC/GATE_MIN
    thresholds to counts produced by a different matching rule, and every source tie would still
    have read green (Copilot review of glint#170). Under the shipped default QDIST=0 the two
    functions are identical, so no published number moves.
    """
    if M is None:
        return 0
    r = q @ M - np.rint(q @ M)
    return int((np.abs(r).max(1) < GATE_TOL).sum())


def gpass(M, q):
    if M is None or not same_lattice(M, LYSO): return (0, 0)
    m = matched_strict(M, q); return (int(m / len(q) >= GATE_FRAC), int(m >= GATE_MIN))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    scalar = "--scalar" in sys.argv
    path = args[0] if args else "frames_cxidb_clean.txt"
    frames = [q for q in load(path) if len(q) >= 6]
    N = int(args[1]) if len(args) > 1 else len(frames)
    frames = frames[:N]; n = len(frames)
    fn = index_blind if scalar else index_blind_fast
    name = "SCALAR (numpy M4)" if scalar else "FAST (GPU-batched M4)"
    acc = {"gpu_front": 0.0, "m4_gpu": 0.0, "ntri": 0}
    fn(frames[0], acc if not scalar else None)              # warmup
    acc = {"gpu_front": 0.0, "m4_gpu": 0.0, "ntri": 0}
    g25 = g10 = sl = 0; t0 = time.time()
    for q in frames:
        M = fn(q, acc) if not scalar else fn(q)
        a, b = gpass(M, q); g25 += a; g10 += b
        sl += (M is not None and same_lattice(M, LYSO))
    tot = time.time() - t0
    print(f"=== GLINT {name}  device={DEV}  N={n} ===")
    print(f"  THROUGHPUT  {1e3*tot/n:7.1f} ms/frame   ({n/tot:.1f} frames/s)")
    if not scalar:
        print(f"    GPU front-end (M1-M3) {1e3*acc['gpu_front']/n:7.1f} ms/frame")
        print(f"    GPU M4 batched anneal {1e3*acc['m4_gpu']/n:7.1f} ms/frame  (~{acc['ntri']//n} triplets/frame)")
    print(f"  ACCURACY    same_lattice {sl}/{n} ({round(100*sl/n)}%)  gated frac>=.25 {g25}/{n} ({round(100*g25/n)}%)  >=10refl {g10}/{n} ({round(100*g10/n)}%)")   # ROUND (0f456a0), not floor
