# envbridge (vendored)

Copied from `slac-lcls/drp-benchmarks`, directory `envbridge/envbridge/`, at commit 5cd09f8
(includes drp-benchmarks#34, the conda PYTHONPATH fix). Same author as GLINT; covered by GLINT's
`LICENSE.md`. Vendored so that `glint_xtc.py --psana 2` works without access to drp-benchmarks.

Running psana1 and psana2 as separate processes joined by a socket goes back to Mona's
[xtc1to2](https://github.com/monarin/xtc1to2) (2022). The idea carried over; no code did.

Changes from upstream:

**`Worker(..., call_timeout=...)`.** Upstream bounds every call by the
activation timeout (120 s), which ended any `--psana 2` run longer than two minutes, since the reader
reads the whole run in one call. `call_timeout` defaults to the activation timeout, so other callers
behave as before; `glint_xtc.py --bridge-timeout` sets it (default: no limit).

**Review fixes (glint#275), all with tests that fail on the upstream code:**
- literal PYTHONPATH entries and the socket path are shell-quoted, so a checkout path with a space
  no longer stops the worker from starting;
- a failed activation (timeout or bad handshake) kills the worker and closes the socket before
  raising, since `__exit__` never runs when `__enter__` raises;
- `close()` removes the socket file (an AF_UNIX socket leaves it behind);
- a 0-d array keeps shape `()` (it came back as `(1,)`), and object or structured dtypes are refused
  at encode (they came back as raw bytes or failed on the far side).
- `Worker.call` kills and closes the worker when the socket fails mid-call (a call timeout included),
  so a timed-out worker cannot hand a later call the earlier call's reply;
- `@remote` used as a decorator runs the body in the worker (`_worker._resolve` unwraps through
  `__wrapped__`); before, the worker got the wrapper back and called `call()` again, recursively;
- a dict holding the reserved key `__nd__` is refused at encode (the decoder read it as an array
  placeholder, and the failure happened outside the worker's error handling).
- the handshake read has the activation timeout (an accepted socket does not inherit the listener's),
  so a worker that connects and stalls cannot hang `start()`;
- the worker runs in its own process group and cleanup kills the group, so a hung activation's
  children (a stuck `conda activate`) do not outlive the timeout.
- the socket is bound in a private 0700 directory (`tempfile.mkdtemp`), removed on close, instead
  of straight in the shared temp dir, where it took the umask's mode: under umask 002 any group
  member could connect first and play the worker. On Linux the connecting process must also run as
  this user (`SO_PEERCRED`).
- any interruption of `Worker.call` (not only a socket error: also an exception from a signal
  handler, or Ctrl-C the caller catches) kills the worker, so the next call cannot receive the
  interrupted call's reply. The request is encoded before anything is sent, so data the codec
  refuses still leaves the worker usable;
- `@remote` applied to an `@remote` wrapper raises `TypeError` (each worker unwrapped one layer and
  started another worker, without end);
- the worker runs an `@remote` function's body through `_envbridge_body`, not `__wrapped__`, so an
  ordinary `functools.wraps` decorator on top of `@remote` no longer sends it back to the `@remote`
  wrapper (which started another worker, without end);
- `Env.conda` and `Env.spack` shell-quote the conda base, the env name or path, and spack's setup
  script, so a path with a space activates; a spack `spec=` stays unquoted, since it is spack syntax.
- `Env.conda` without `base` finds the conda install from `$CONDA_EXE`, then the first of
  `$CONDA_PREFIX_1` / `$CONDA_PREFIX` that holds `etc/profile.d/conda.sh`, and raises `ValueError`
  when none does. Upstream took `$CONDA_PREFIX_1` or else `$CONDA_PREFIX`, which with one env
  activated directly is the env itself, so the worker sourced a `conda.sh` that does not exist.

**A worker dies with its caller.** Upstream notices a closed socket only between calls, so a caller killed
during a call (an MPI abort, for example) left the worker running until the call returned. A thread in the
worker now watches the socket and kills the worker's process group when the caller goes away mid-call.

API and design notes: the upstream README. Tests: `../test_envbridge_local.py`.
