"""Idle GPU pool manager for parallel blind rescue + diagnostics on sample changes.

When a new cell locks in the streaming driver, activate idle GPUs to:
1. Blind re-index the miss-buffer (frames waiting on the old cell) in parallel
2. Gather outcast diagnostics (spurious meter, vote distribution, etc.)
3. (Optional) pre-warm for the next sample

Additionally, periodically inject ground-truth reference frames (e.g., lysozyme) to:
- Validate blind/known-cell indexing paths
- Detect system drift or degradation
- Verify spurious-meter is working correctly
- Monitor detector geometry stability via fast radial integration

Non-blocking: results land asynchronously in a diagnostics queue.

Device placement: GPUPool runs tasks on `n_gpus - 1` worker threads and selects NO CUDA device.
The callbacks (blind_indexer, spurious_meter, ...) run on whatever device they pick themselves --
by default the current device, i.e. the fast path's GPU 0. A blind rescue is one task that runs
its chunks one after another. To use GPUs 2..N, the callbacks must place their own work (e.g.
wrap it in `cupy.cuda.Device(k)` / `torch.cuda.device(k)`); nothing here does it for them.
"""
import threading
from concurrent.futures import Future, ThreadPoolExecutor, as_completed, TimeoutError as _FuturesTimeout
from collections import deque
import numpy as np

try:
    # Import fast radial integrator from drp-benchmarks if available
    import sys
    from pathlib import Path
    _drp_radial = None
    _drp_search_paths = [
        Path.home() / 'git' / 'drp-benchmarks' / 'radial_integration',
        Path('/sdf/group/lcls/ds/tools/drp-benchmarks/radial_integration'),   # a str here raised in .exists()
    ]
    for path in _drp_search_paths:
        if path.exists():
            sys.path.insert(0, str(path.parent))
            try:
                from radial_integration.radial import RadialIntegrator
                _drp_radial = RadialIntegrator
                break
            except ImportError:
                pass
except Exception:
    pass


def _to_host(a):
    """cupy array -> numpy; anything else passes through."""
    return a.get() if hasattr(a, 'get') else a


def _basis(M, who):
    """A callback's per-frame answer as a 3x3 float basis, or None for 'not indexed'.

    Anything else is a contract error, raised rather than guessed at: index_blind_nbest returns
    an N-best list [(cell, score), ...] (or [] on failure), and counting that as a basis made an
    empty [] look like a rescue. Unwrap it in the callback (`nb[0][0] if nb else None`)."""
    if M is None:
        return None
    try:
        A = np.asarray(_to_host(M), dtype=float)  # a cupy basis comes to the host first
    except (TypeError, ValueError):
        A = None                                   # e.g. a list of (cell, score) pairs
    if A is None or A.shape != (3, 3):
        raise TypeError(f"{who} must return a 3x3 basis or None per frame, got {type(M).__name__}"
                        f"{'' if A is None else ' of shape ' + str(A.shape)}")
    return A


def _profile_corr(profile, baseline, q=None, q_base=None):
    """Pearson correlation of two radial profiles over the |q| both resolve.

    With `q` and `q_base` (each profile's own bin centres), `profile` is interpolated onto the
    baseline's |q| before comparing, so a distance or wavelength error, which rescales the pool's q
    map and moves every ring in |q|, shows up. Without them the profiles are compared bin by bin,
    which an auto-ranging integrator makes blind to such a scale error: its bins stretch with the q
    map, and a ring stays in the same bin.

    Empty bins come back NaN from the integrator (zero denominator), so compare only where both
    profiles are finite. A profile with no variance (flat, or too few live bins) carries no geometry
    information -- report 0.0 rather than a NaN that would silently compare as neither stable nor
    drifted. Baseline bins outside the new profile's |q| range count as missing, and if fewer than
    half of the baseline's finite bins are covered the geometry is reported inconsistent (0.0).
    """
    profile = np.asarray(profile, dtype=float).ravel()
    baseline = np.asarray(baseline, dtype=float).ravel()
    if q is not None and q_base is not None:
        q = np.asarray(q, dtype=float).ravel()
        q_base = np.asarray(q_base, dtype=float).ravel()
        if q.shape != profile.shape or q_base.shape != baseline.shape:
            raise ValueError("each profile needs one |q| per bin")
        qok = np.isfinite(q)
        if (qok & np.isfinite(profile)).sum() < 3:
            return 0.0
        order = np.argsort(q[qok])
        qs, ps = q[qok][order], profile[qok][order]
        fin = np.isfinite(ps)
        inside = np.isfinite(q_base) & (q_base >= qs[0]) & (q_base <= qs[-1])
        resampled = np.full_like(baseline, np.nan)
        # A resampled bin is kept only when both source neighbours are finite: interpolating the
        # finite mask gives 1 exactly there. Without it np.interp bridged a NaN gap (an unresolved
        # ring) with a straight line and an unchanged geometry read as drift.
        both = np.interp(q_base[inside], qs, fin.astype(float)) >= 1.0 - 1e-12
        vals = np.interp(q_base[inside], qs, np.where(fin, ps, 0.0))
        resampled[inside] = np.where(both, vals, np.nan)
        # coverage counts resampled bins that are actually finite, not the span between the end points
        if (np.isfinite(resampled) & np.isfinite(baseline)).sum() < 0.5 * np.isfinite(baseline).sum():
            return 0.0
        profile = resampled
    elif profile.shape != baseline.shape:
        raise ValueError(f"profile shape {profile.shape} != baseline {baseline.shape}")
    ok = np.isfinite(profile) & np.isfinite(baseline)
    if ok.sum() < 3:
        return 0.0
    a, b = profile[ok], baseline[ok]
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _as_profile(ref):
    """A supplied baseline as (q, I): the integrator's own (q_centres, I) pair. A bare intensity
    array is refused: without its |q| axis it cannot catch a distance error (see _profile_corr)."""
    try:
        q, I = ref
        q = np.asarray(_to_host(q), float).ravel()
        I = np.asarray(_to_host(I), float).ravel()
    except (TypeError, ValueError):
        q = I = None
    if q is None or q.shape != I.shape or q.size < 3:
        raise ValueError("reference_profile must be the (q, I) pair integrate() returns for a trusted "
                         "calibration: an intensity profile without its |q| axis cannot catch a "
                         "distance or wavelength error")
    return q, I


class GPUPoolDiagnostics:
    """Async results from idle-GPU diagnostic tasks."""

    def __init__(self, max_history=1000):
        self.max_history = max_history
        self.results = deque(maxlen=max_history)
        self.lock = threading.Lock()

    def append(self, frame_id, gpu_id, task_type, result):
        """Thread-safe append of a diagnostic result."""
        with self.lock:
            self.results.append({
                'frame_id': frame_id,
                'gpu_id': gpu_id,
                'task_type': task_type,  # 'blind_rescue' | 'spurious_meter' | 'vote_dist'
                'result': result,
                'timestamp': np.datetime64('now')
            })

    def drain(self):
        """Drain all results and return as list."""
        with self.lock:
            if not self.results:
                return []
            out = list(self.results)
            self.results.clear()
            return out


class GPUPool:
    """Manage idle GPUs for parallel tasks during streaming."""

    def __init__(self, n_gpus=None, use_threading=True, diagnostics_queue=None,
                 reference_cell=None, reference_every=100, detector_geometry=None,
                 integrator=None, reference_profile=None):
        """
        Args:
            n_gpus: GPU count the caller budgets for (None = 1). It sets the worker-thread count
                    (n_gpus - 1) and which tasks run; no CUDA device is selected (module docstring).
            use_threading: if True, spawn tasks in threads; else run synchronously
            diagnostics_queue: optional GPUPoolDiagnostics queue to collect results
            reference_cell: 3x3 matrix of reference cell (e.g., lysozyme) for ground-truth validation
            reference_every: inject reference validation every N frames (default 100)
            detector_geometry: optional detector geometry (q_per_pixel array or geometry object)
                               for fast radial integration validation (needs drp-benchmarks'
                               RadialIntegrator; asked for without it, the check reports 'error')
            integrator: optional prebuilt radial integrator with integrate(image) -> (q, I);
                        overrides detector_geometry
            reference_profile: optional baseline (q, I) radial profile, as integrate() returns
                        it, from a TRUSTED calibration. It is compared in |q|, so injection 1 can
                        already read 'drift' for a wrong beam centre or a wrong distance (a rescaled
                        q map). Without it the first injection becomes the baseline, and the check
                        then measures only change since that injection: a geometry that is wrong
                        from the start reads 'stable'.
        """
        if n_gpus is None:
            n_gpus = 1  # Conservative default
        self.n_gpus = n_gpus
        self.use_threading = use_threading and n_gpus > 1
        self.diag = diagnostics_queue or GPUPoolDiagnostics()
        self.executor = ThreadPoolExecutor(max_workers=self.n_gpus - 1) if self.use_threading else None
        self.active_tasks = []

        # Reference validation
        self.reference_cell = reference_cell
        self.reference_every = reference_every
        self.frame_count = 0
        self.reference_validations = deque(maxlen=1000)

        # Geometry validation (fast radial integration if available)
        self._integrator = integrator
        self._reference_profile = None if reference_profile is None else _as_profile(reference_profile)
        self._baseline = 'supplied' if reference_profile is not None else 'first_injection'
        self._geom_init_error = None
        if integrator is None and detector_geometry is not None and _drp_radial is None:
            self._geom_init_error = ("detector_geometry was given but drp-benchmarks' RadialIntegrator "
                                     "is not importable, so the geometry check cannot run")
        elif integrator is None and detector_geometry is not None:
            try:
                # Assume geometry is either q_per_pixel array or has a q_per_pixel attribute
                q_per_pixel = getattr(detector_geometry, 'q_per_pixel', detector_geometry)
                self._integrator = _drp_radial(q_per_pixel, nbin=100)
            except Exception as e:
                # Record it: a geometry check the caller asked for and did not get is a
                # configuration problem, not something to swallow.
                self._geom_init_error = str(e)

    def should_inject_reference(self):
        """Check if it's time to inject a reference validation frame."""
        self.frame_count += 1
        return (self.reference_cell is not None and
                self.reference_every > 0 and
                self.frame_count % self.reference_every == 0)

    def validate_reference(self, q, blind_indexer=None, known_indexer=None,
                          spurious_meter=None, same_lattice_fn=None, image=None):
        """
        Validate indexing paths against ground-truth reference frame.

        Args:
            q: reciprocal-space peak vectors (N×3)
            image: the reference frame's raw detector image (H×W), for the geometry
                   check. The radial profile is an image quantity -- the peak list
                   alone cannot produce it -- so without this the geometry check is
                   skipped.
            blind_indexer: function(qs) -> list[M or None] for blind search
            known_indexer: function(qs, Mc) -> list[M or None] for known-cell
            spurious_meter: function(q, M) -> dict with z, wall, blank
            same_lattice_fn: function(M1, M2) -> bool for lattice comparison

        Returns:
            dict with validation results or None if not time to validate
        """
        # `is None`, not truthiness: reference_cell is a 3x3 array and `not array` raises.
        # No torch gate here -- each test below is already conditional on its callback, and
        # the geometry check is pure numpy, so it must stay available on a CPU-only host.
        if self.reference_cell is None:
            return None

        def task():
            try:
                result = {
                    'frame_type': 'reference',
                    'reference_cell': 'ref',  # name placeholder
                    'timestamp': np.datetime64('now'),
                    'blind': {},
                    'known_cell': {},
                    'spurious': {}
                }

                # Test 1: Blind indexing
                M_blind = M_known = None
                if blind_indexer:
                    nb = blind_indexer([q])
                    M = _basis(nb[0], 'blind_indexer') if nb else None
                    if M is not None:
                        M_blind = M
                        result['blind']['found'] = True
                        result['blind']['score'] = float(np.mean(np.abs(q @ M - np.round(q @ M))))
                        if same_lattice_fn:
                            result['blind']['matches_ref'] = same_lattice_fn(M, self.reference_cell)
                    else:
                        result['blind']['found'] = False
                        result['blind']['score'] = None

                # Test 2: Known-cell indexing (should hit reference cell)
                if known_indexer:
                    Ms = known_indexer([q], self.reference_cell)
                    M_known = _basis(Ms[0], 'known_indexer') if Ms else None
                    if M_known is not None:
                        result['known_cell']['hit'] = True
                        hf = q @ M_known
                        result['known_cell']['inliers'] = int((np.abs(hf - np.round(hf)).max(1) < 0.15).sum())
                    else:
                        result['known_cell']['hit'] = False
                        result['known_cell']['inliers'] = 0

                # Test 3: Spurious meter (reference should be very clean signal). The meter asks
                # how many peaks sit on M against random orientations of M, so it needs the
                # frame's ORIENTED basis: the bare reference cell is effectively one more random
                # orientation and scores a perfect frame as noise. Use the known-cell hit, else a
                # blind basis that matches the reference; with neither, the test is not run.
                if spurious_meter:
                    if M_known is not None:
                        M_sp, src = M_known, 'known_cell'
                    elif M_blind is not None and result['blind'].get('matches_ref', False):
                        M_sp, src = M_blind, 'blind'
                    else:
                        M_sp, src = None, None
                    if M_sp is None:
                        result['spurious'] = {'run': False,
                                              'reason': 'no oriented basis: known-cell and blind both missed the reference'}
                    else:
                        meter = spurious_meter(q, M_sp)
                        result['spurious']['basis'] = src
                        result['spurious']['z'] = meter.get('z', None)
                        result['spurious']['wall'] = meter.get('wall', False)  # should be False
                        result['spurious']['blank'] = meter.get('blank', False)  # should be False

                # Test 4: Geometry validation via fast radial integration
                result['geometry'] = {}
                if self._geom_init_error is not None:
                    result['geometry']['error'] = self._geom_init_error
                    result['geometry']['stability'] = 'error'
                elif self._integrator is not None and image is not None:
                    try:
                        # Fast radial integration (cupy/CPU CSR matvec). integrate() returns
                        # (q_centres, I) on the pool's own q map; the profile is compared to the
                        # baseline in |q|, so a wrong distance (a rescaled q map) moves the rings.
                        q_c, I_q = self._integrator.integrate(image)
                        q_c = np.asarray(_to_host(q_c), dtype=float).ravel()
                        I_q = np.asarray(_to_host(I_q), dtype=float).ravel()
                        result['geometry']['baseline'] = self._baseline
                        if self._reference_profile is None:
                            # Seed reference profile on first injection. From here on the check
                            # measures CHANGE since this frame, not whether the geometry is right.
                            self._reference_profile = (q_c, I_q)
                            result['geometry']['profile_correlation'] = 1.0
                            result['geometry']['stability'] = 'seeded'
                        else:
                            q_b, I_b = self._reference_profile
                            result['geometry']['profile_correlation'] = _profile_corr(
                                I_q, I_b, q=q_c, q_base=q_b)
                            corr = result['geometry']['profile_correlation']
                            result['geometry']['stability'] = (
                                'stable' if corr > 0.95 else
                                'drift' if corr < 0.90 else
                                'monitor'
                            )
                    except Exception as e:
                        # A configured check that raised is a failure, not a silent skip.
                        result['geometry']['error'] = str(e)
                        result['geometry']['stability'] = 'error'

                # Overall validation
                all_agree = (
                    result['blind'].get('found', False) and
                    result['blind'].get('matches_ref', False) and
                    result['known_cell'].get('hit', False) and
                    result['known_cell'].get('inliers', 0) > 50 and
                    result['spurious'].get('z', -1) > 3.0 and
                    not result['spurious'].get('wall', True) and
                    not result['spurious'].get('blank', True) and
                    # 'drift' is the fault we are looking for; 'error' means the check
                    # was configured but could not run, which must not read as healthy.
                    result['geometry'].get('stability') not in ('drift', 'error')
                )
                result['validation'] = {'all_agree': all_agree}

                self.diag.append(self.frame_count, 0, 'reference_validation', result)
                self.reference_validations.append(result)
                return result
            except Exception as e:
                self.diag.append(self.frame_count, 0, 'reference_validation', {'error': str(e)})
                return None

        if self.use_threading:
            return self.executor.submit(task)
        else:
            return task()

    def activate_on_new_cell(self, frame_id, miss_buffer, Mn, blind_indexer=None, spurious_meter=None):
        """
        Activate idle GPUs when a new cell locks.

        Args:
            frame_id: current frame number
            miss_buffer: list of (q_vectors, old_frame_id) tuples to re-index
            Mn: newly locked cell (3×3 matrix)
            blind_indexer: function(qs) -> list[M or None]
            spurious_meter: function(q, M) -> dict with z, wall, etc.

        Returns:
            List of future objects (if threading) or results (if sync)
        """
        # No cupy/torch gate: the work is done by the caller's callbacks, which carry their own
        # dependencies (a CPU host used to get a silent [] here).
        if not blind_indexer:
            return []

        results = []
        # The rescue publishes each frame's blind basis here and the sweep scores on them, so a frame
        # is blind-indexed once (the sweep used to index every frame again, contending with the fast
        # path). The sweep is submitted only when the rescue's future is done -- finished, failed or
        # cancelled -- so it never holds a worker while it waits, and a rescue cancelled in the queue
        # cannot leave it waiting: it then finds no bases and indexes the frames itself.
        shared = {'bases': None}
        rescue = None

        # Task 1: Blind re-index miss-buffer in parallel
        if miss_buffer and self.n_gpus > 1:
            qs = [q for q, _ in miss_buffer]
            rescue = self._spawn_blind_rescue(frame_id, qs, Mn, blind_indexer, shared=shared)
            results.append(rescue)

        # Task 2: Gather spurious meter on rejected frames (if spurious_meter is wired)
        if miss_buffer and spurious_meter and self.n_gpus > 2:
            task = self._spawn_spurious_sweep(frame_id, miss_buffer, Mn, spurious_meter, blind_indexer,
                                              shared=shared,
                                              after=rescue if isinstance(rescue, Future) else None)
            results.append(task)

        # Store for later collection
        if self.use_threading:
            self.active_tasks.extend(results)

        return results

    def _spawn_blind_rescue(self, frame_id, qs, Mn, blind_indexer, shared=None):
        """Blind re-index buffered misses in parallel. With `shared`, publish the per-frame bases."""
        def task():
            bases = []
            try:
                # The chunks run one after another inside this one task, on whatever device
                # blind_indexer uses -- no per-GPU placement happens here (module docstring).
                chunk_size = max(1, len(qs) // self.n_gpus)
                rescued = 0
                for i in range(0, len(qs), chunk_size):
                    chunk = qs[i:i+chunk_size]
                    Ms = blind_indexer(chunk)  # returns list[M or None]
                    if len(Ms) != len(chunk):
                        raise ValueError(f"blind_indexer returned {len(Ms)} results for {len(chunk)} frames")
                    Bs = [_basis(M, 'blind_indexer') for M in Ms]
                    bases.extend(Bs)
                    rescued += sum(1 for B in Bs if B is not None)
                if shared is not None:
                    shared['bases'] = bases

                result = {
                    'qs_count': len(qs),
                    'rescued': rescued,
                    'rescue_rate': rescued / len(qs) if qs else 0.0
                }
                self.diag.append(frame_id, 0, 'blind_rescue', result)
                return result
            except Exception as e:
                self.diag.append(frame_id, 0, 'blind_rescue', {'error': str(e)})
                return None

        if self.use_threading:
            return self.executor.submit(task)
        else:
            return task()

    def _spawn_spurious_sweep(self, frame_id, miss_buffer, Mn, spurious_meter, blind_indexer, shared=None,
                              after=None):
        """Gather spurious meter diagnostics on rejected frames.

        With threading and `after` (the rescue's future), the sweep is submitted when `after` is done and
        a placeholder future is returned at once; it resolves to the sweep's result, or to None if the
        pool was shut down before the sweep could be submitted.

        The meter asks how many peaks sit on a basis against random orientations of it, so each
        frame needs its OWN oriented basis. Mn is the new cell in one setting; scored against it,
        a frame in any other orientation reads as noise. Each frame is scored against its blind
        basis when that basis is the new cell's lattice, and otherwise counted as not scored."""
        from glint.multishot import same_lattice

        def task():
            try:
                zs = []
                wall_count = 0
                blank_count = 0
                not_scored = 0

                bases = shared['bases'] if shared is not None else None
                if bases is not None and len(bases) != len(miss_buffer):
                    bases = None
                for idx, (q, old_frame_id) in enumerate(miss_buffer):
                    if bases is not None:
                        M = bases[idx]
                    else:                    # no rescue ran, or it failed: index this frame here
                        out = blind_indexer([q])
                        M = _basis(out[0], 'blind_indexer') if out else None
                    if M is None or not same_lattice(M, np.asarray(_to_host(Mn), float)):
                        not_scored += 1
                        continue
                    r = spurious_meter(q, M)
                    z = r.get('z', None)
                    if z is not None:
                        zs.append(z)
                    if r.get('wall', False):
                        wall_count += 1
                    if r.get('blank', False):
                        blank_count += 1

                n_scored = len(miss_buffer) - not_scored
                result = {
                    'z_median': np.median(zs) if zs else None,
                    'z_min': min(zs) if zs else None,
                    'z_max': max(zs) if zs else None,
                    'n_scored': n_scored,
                    'n_not_scored': not_scored,      # no blind basis on the new cell's lattice
                    'wall_fraction': wall_count / n_scored if n_scored else 0.0,
                    'blank_fraction': blank_count / n_scored if n_scored else 0.0,
                }
                self.diag.append(frame_id, 0, 'spurious_sweep', result)
                return result
            except Exception as e:
                self.diag.append(frame_id, 0, 'spurious_sweep', {'error': str(e)})
                return None

        if not self.use_threading:
            return task()
        if after is None:
            return self.executor.submit(task)
        placeholder = Future()

        def relay(inner):
            if inner.cancelled():
                placeholder.set_result(None)
            elif inner.exception() is not None:
                placeholder.set_exception(inner.exception())
            else:
                placeholder.set_result(inner.result())

        def launch(_):
            if not placeholder.set_running_or_notify_cancel():      # the caller cancelled the sweep
                return
            try:
                inner = self.executor.submit(task)
            except RuntimeError as e:                               # the pool was shut down meanwhile
                self.diag.append(frame_id, 0, 'spurious_sweep', {'error': f'not run: {e}'})
                placeholder.set_result(None)
                return
            inner.add_done_callback(relay)

        after.add_done_callback(launch)
        return placeholder

    def collect_results(self, timeout=0.1):
        """
        Non-blocking collect of completed async tasks.

        Waits at most `timeout` seconds in total, then returns what has finished; tasks still
        running stay in active_tasks and are counted in 'tasks_pending' (never raised).

        Args:
            timeout: max total wait in seconds

        Returns:
            dict summarizing results collected
        """
        if not self.use_threading:
            return {'tasks_run': 0}

        completed, collected = [], set()
        try:
            for future in as_completed(self.active_tasks, timeout=timeout):
                collected.add(future)
                try:
                    completed.append(future.result())
                except Exception as e:
                    completed.append({'error': str(e)})
        except _FuturesTimeout:
            pass                       # the rest are still running: report them as pending

        # Remove what was collected; a task that finished after the wait is collected next poll.
        self.active_tasks = [f for f in self.active_tasks if f not in collected]

        return {
            'tasks_completed': len(completed),
            'tasks_pending': len(self.active_tasks),
            'results': completed
        }

    def reference_stats(self):
        """Summary of reference validations (QA metrics)."""
        if not self.reference_validations:
            return {'count': 0}

        validations = list(self.reference_validations)
        all_pass = sum(1 for v in validations if v.get('validation', {}).get('all_agree', False))
        blind_found = sum(1 for v in validations if v.get('blind', {}).get('found', False))
        kc_hit = sum(1 for v in validations if v.get('known_cell', {}).get('hit', False))
        z_scores = [v.get('spurious', {}).get('z') for v in validations
                   if v.get('spurious', {}).get('z') is not None]

        # Geometry correlation metrics (if available)
        geom_corrs = [v.get('geometry', {}).get('profile_correlation') for v in validations
                     if v.get('geometry', {}).get('profile_correlation') is not None]
        geom_stable = sum(1 for v in validations
                         if v.get('geometry', {}).get('stability') == 'stable')
        geom_drift = sum(1 for v in validations
                        if v.get('geometry', {}).get('stability') == 'drift')
        geom_error = sum(1 for v in validations
                        if v.get('geometry', {}).get('stability') == 'error')

        stats = {
            'count': len(validations),
            'all_pass': all_pass,
            'pass_rate': all_pass / len(validations) if validations else 0.0,
            'blind_hit_rate': blind_found / len(validations) if validations else 0.0,
            'known_cell_hit_rate': kc_hit / len(validations) if validations else 0.0,
            'spurious_z_median': float(np.median(z_scores)) if z_scores else None,
            'spurious_z_min': float(np.min(z_scores)) if z_scores else None,
            'spurious_z_max': float(np.max(z_scores)) if z_scores else None,
        }

        # Add geometry metrics if available
        if geom_corrs:
            stats.update({
                'geometry_profile_correlation_median': float(np.median(geom_corrs)),
                'geometry_profile_correlation_min': float(np.min(geom_corrs)),
                'geometry_stable_count': geom_stable,
                'geometry_drift_count': geom_drift,
            })
        # Surface a broken check even when no correlation was ever produced -- otherwise
        # a geometry check that never ran is indistinguishable from one that passed.
        if geom_error:
            stats['geometry_error_count'] = geom_error

        return stats

    def stats(self):
        """Summary of GPU pool state."""
        return {
            'n_gpus': self.n_gpus,
            'use_threading': self.use_threading,
            'active_tasks': len(self.active_tasks),
            'diag_history': len(self.diag.results),
            'reference': self.reference_stats()
        }

    def shutdown(self):
        """Shutdown the thread pool."""
        if self.executor:
            self.executor.shutdown(wait=True)
