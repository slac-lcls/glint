"""Regression tests for the number guard's reach: LaTeX unit forms, and the pre-push hook checking
what is PUSHED rather than the working tree.

  1. "<value>~ms" (a LaTeX tie) and "\\mathrm{ms}" must trip the same RETIRED rules as "<value> ms".
     Every `\\s*ms` rule missed the tie, which is how the guarded manuscripts write units (~180 sites).
  2. --block-only <root> blocks only on targets under <root>; everything else prints as a warning.
  3. GLINT_NUMCHECK_TREE="<root>=<dir>" reads targets under <root> from <dir> (the pushed commit).
  4. The installed hook, in a throwaway repo under a fake $HOME (so ~/git/papers/glint is the temp
     repo): a stale COMMIT with a fixed working copy is blocked; a clean commit with a stale working
     copy is not; pushing a branch other than the checked-out one checks that branch; and
     GLINT_NUMCHECK=off still bypasses.
  5. Round 2 (#304): a push from a WORKTREE of the papers repo reads its own files; a commit that
     deletes a manuscript target is refused; a TMPDIR with a space is cleaned up; a checker from
     before --block-only runs unscoped with a warning instead of blocking every push.

CPU only, stdlib only, no network (the remote is a local bare repo).
    PYTHONPATH=. python experiments/test_numcheck_hook.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_numbers as cn  # noqa: E402

CHECKER = HERE / "check_numbers.py"
HOOK = Path(os.environ.get("NUMCHECK_HOOK_SRC", HERE / "hooks" / "pre-push"))
INSTALL = HERE / "hooks" / "install.sh"
STALE = "The streaming wall is $4.16$~ms per frame.\n"
CLEAN = "The streaming wall is reported in the text.\n"


def _hits(text: str) -> list[str]:
    return [f.split("]")[0].split("[")[1] for f in cn.scan(Path("p.tex"), text)]


def test_latex_tie_and_roman_units_trip_the_ms_rules():
    cases = {
        "the blind pipeline runs at 34~ms per frame": "RETIRED/blind-34ms",
        STALE: "RETIRED/stream-4.16",
        "predict was 1.11~ms.": "RETIRED/predict-1.11",
        "a 2.38~ms peakfind": "RETIRED/peakfind-2.38",
        "blind at $34\\mathrm{ms}$ per frame": "RETIRED/blind-34ms",
        "predict 1.11{\\rm ms}": "RETIRED/predict-1.11",
        "the legacy 4.42\\,ms wall": "RETIRED/stream-4.42",       # was already caught; must stay
    }
    for text, rule in cases.items():
        assert rule in _hits(text), (text, _hits(text))
    # the separator widening must not reach a decimal that merely CONTAINS the value
    assert "RETIRED/stream-4.16" not in _hits("a 14.16~ms wall")


def _run_checker(args, env_extra=None, cwd=None):
    env = dict(os.environ, **(env_extra or {}))
    return subprocess.run([sys.executable, str(CHECKER), *args], capture_output=True, text=True,
                          env=env, cwd=cwd)


def test_block_only_scopes_the_exit_status():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "inside").mkdir(); (d / "outside").mkdir()
        bad = d / "outside" / "x.tex"
        bad.write_text(STALE)
        r = _run_checker([str(bad), "--block-only", str(d / "inside")])
        assert r.returncode == 0, r.stdout
        assert "stream-4.16" in r.stdout and "not blocking" in r.stdout, r.stdout
        r = _run_checker([str(bad), "--block-only", str(d / "outside")])
        assert r.returncode == 1, r.stdout
        r = _run_checker([str(bad)])                  # unscoped: unchanged behaviour
        assert r.returncode == 1, r.stdout


def test_tree_env_reads_the_pushed_copy():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        work, pushed = d / "work", d / "pushed"
        work.mkdir(); pushed.mkdir()
        (work / "x.tex").write_text(CLEAN)            # fixed in the working tree...
        (pushed / "x.tex").write_text(STALE)          # ...but the commit still says 4.16
        r = _run_checker([str(work / "x.tex")])
        assert r.returncode == 0, r.stdout
        r = _run_checker([str(work / "x.tex")], {"GLINT_NUMCHECK_TREE": f"{work}={pushed}"})
        assert r.returncode == 1 and "stream-4.16" in r.stdout and "(as pushed)" in r.stdout, r.stdout


def _git(repo, *a, env=None, check=True, stdin=None):
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, env=env,
                          check=check, input=stdin)


def _hook_repo(tmp: Path):
    """A fake $HOME whose ~/git/papers/glint is a fresh repo with the hook installed, strict."""
    home = tmp / "home"
    repo = home / "git" / "papers" / "glint"
    repo.mkdir(parents=True)
    bare = tmp / "remote.git"
    env = dict(os.environ, HOME=str(home), GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
               GLINT_NUMCHECK_PATH=str(CHECKER))
    env.pop("GLINT_NUMCHECK", None)
    env.pop("GLINT_NUMCHECK_TREE", None)
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True, env=env)
    _git(repo, "init", "-q", "-b", "main", env=env)
    _git(repo, "config", "user.email", "t@example.invalid", env=env)
    _git(repo, "config", "user.name", "t", env=env)
    _git(repo, "remote", "add", "origin", str(bare), env=env)
    dest = repo / ".git" / "hooks" / "pre-push"
    dest.write_text(HOOK.read_text().replace("@MODE@", "strict"))
    dest.chmod(0o755)
    # the papers repo carries its manuscript targets; under --block-only they are required (#304)
    for name in PAPERS_FILES[:3]:                          # glint_r1.tex comes from _commit
        (repo / name).write_text(CLEAN)
    _git(repo, "add", *PAPERS_FILES[:3], env=env)
    _git(repo, "commit", "-q", "-m", "manuscripts", env=env)
    return repo, env


PAPERS_FILES = ("glint_rewrite_JAC_refined.tex", "glint_SI.tex", "cover_letter_JAC.tex", "glint_r1.tex")


def _commit(repo, env, text, msg):
    (repo / "glint_r1.tex").write_text(text)
    _git(repo, "add", "glint_r1.tex", env=env)
    _git(repo, "commit", "-q", "-m", msg, env=env)


def _push(repo, env, *refs):
    return subprocess.run(["git", "-C", str(repo), "push", "-q", "origin", *refs],
                          capture_output=True, text=True, env=env)


def test_hook_checks_the_pushed_commit_not_the_working_tree():
    with tempfile.TemporaryDirectory() as t:
        repo, env = _hook_repo(Path(t))
        _commit(repo, env, STALE, "stale")
        (repo / "glint_r1.tex").write_text(CLEAN)          # fixed, NOT committed
        r = _push(repo, env, "main")
        out = r.stdout + r.stderr
        assert r.returncode != 0, out                       # the stale commit must not leave
        assert "stream-4.16" in out, out


def test_hook_ignores_uncommitted_drift_and_out_of_repo_failures():
    with tempfile.TemporaryDirectory() as t:
        repo, env = _hook_repo(Path(t))
        _commit(repo, env, CLEAN, "clean")
        (repo / "glint_r1.tex").write_text(STALE)          # stale edit, NOT committed
        r = _push(repo, env, "main")
        out = r.stdout + r.stderr
        # the fake HOME has no deck PDFs: --pdf reports them MISSING, outside this repo -> warn only
        assert r.returncode == 0, out
        assert "stream-4.16" not in out, out


def test_hook_checks_the_branch_pushed_not_the_one_checked_out():
    with tempfile.TemporaryDirectory() as t:
        repo, env = _hook_repo(Path(t))
        _commit(repo, env, CLEAN, "clean")
        _git(repo, "checkout", "-q", "-b", "stale", env=env)
        _commit(repo, env, STALE, "stale")
        _git(repo, "checkout", "-q", "main", env=env)
        r = _push(repo, env, "stale")
        out = r.stdout + r.stderr
        assert r.returncode != 0 and "stream-4.16" in out, out
        env_off = dict(env, GLINT_NUMCHECK="off")
        r = _push(repo, env_off, "stale")
        assert r.returncode == 0, r.stdout + r.stderr


# ---- the hook in a repo that CARRIES the checker (glint itself) ---------------------------------
# The tests above pin GLINT_NUMCHECK_PATH, so the checker always ran from the real checkout. When the
# pushed commit carries check_numbers.py, the hook runs THAT copy, from the temp export, and the
# checker's REPO is then the export, not the checkout --block-only names. Before the fix nothing in
# the pushed repo blocked: a retired number and a self-contradicting FACTS table both printed and
# pushed.
SRC = HERE.parent


_BINARY = {".png", ".gif", ".jpg", ".mp4", ".webm", ".npz", ".npy", ".h5", ".cxi", ".pdf", ".html", ".pt"}


def _tracked_text():
    """This checkout's tracked files minus media and data: the targets plus the code the FACTS
    arithmetic reads (glint_fast.py's gate constants and so on), as the working copy has them."""
    r = subprocess.run(["git", "-C", str(SRC), "ls-files", "-z"], capture_output=True, text=True, check=True)
    return [Path(f) for f in r.stdout.split("\0") if f and Path(f).suffix.lower() not in _BINARY
            and (SRC / f).is_file()]


def _glint_repo(tmp: Path, name="glint"):
    """A fake $HOME/<name> holding the checker and every in-repo target from this checkout, with the
    hook installed strict and NO GLINT_NUMCHECK_PATH, so the pushed commit's own checker runs."""
    home = tmp / "home"
    repo = home / name
    repo.mkdir(parents=True)
    bare = tmp / "remote.git"
    env = dict(os.environ, HOME=str(home), GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    for k in ("GLINT_NUMCHECK", "GLINT_NUMCHECK_TREE", "GLINT_NUMCHECK_PATH"):
        env.pop(k, None)
    for rel in _tracked_text():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SRC / rel, repo / rel)
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True, env=env)
    _git(repo, "init", "-q", "-b", "main", env=env)
    _git(repo, "config", "user.email", "t@example.invalid", env=env)
    _git(repo, "config", "user.name", "t", env=env)
    _git(repo, "remote", "add", "origin", str(bare), env=env)
    _git(repo, "add", "-A", env=env)
    _git(repo, "commit", "-q", "-m", "clean", env=env)
    dest = repo / ".git" / "hooks" / "pre-push"
    dest.write_text(HOOK.read_text().replace("@MODE@", "strict"))
    dest.chmod(0o755)
    return repo, env


def _commit_edit(repo, env, rel, old, new, msg):
    f = repo / rel
    t = f.read_text()
    assert old in t, (rel, old)
    f.write_text(t.replace(old, new, 1))
    _git(repo, "commit", "-q", "-am", msg, env=env)


def _readme_stale(repo, env):
    f = repo / "README.md"
    f.write_text(f.read_text() + "\nThe blind pipeline runs at 34 ms per frame.\n")
    _git(repo, "commit", "-q", "-am", "stale readme", env=env)


def test_hook_blocks_the_pushed_repo_when_the_commit_carries_the_checker():
    with tempfile.TemporaryDirectory() as t:
        repo, env = _glint_repo(Path(t))
        r = _push(repo, env, "main")                        # control: a clean commit pushes
        assert r.returncode == 0, r.stdout + r.stderr
        _readme_stale(repo, env)
        r = _push(repo, env, "main")
        out = r.stdout + r.stderr
        assert r.returncode != 0 and "blind-34ms" in out and "BLOCKED" in out, out[-1500:]
        _git(repo, "reset", "-q", "--hard", "HEAD~1", env=env)
        _commit_edit(repo, env, "experiments/check_numbers.py", '"stream_fps":          275.0,',
                     '"stream_fps":          999.0,', "facts contradict themselves")
        r = _push(repo, env, "main")
        out = r.stdout + r.stderr
        assert r.returncode != 0 and "ARITHMETIC" in out and "BLOCKED" in out, out[-1500:]


def test_hook_handles_a_repo_path_with_a_space():
    with tempfile.TemporaryDirectory() as t:
        repo, env = _glint_repo(Path(t), name="with space")
        _readme_stale(repo, env)
        r = _push(repo, env, "main")
        out = r.stdout + r.stderr
        assert "checked 0 file(s)" not in out, out[-1500:]
        assert r.returncode != 0 and "blind-34ms" in out, out[-1500:]


def test_hook_fails_loudly_when_the_export_fails():
    with tempfile.TemporaryDirectory() as t:
        repo, env = _hook_repo(Path(t))                     # papers-like: no checker in the repo
        _commit(repo, env, CLEAN, "clean")
        bogus = "1" * 40
        r = subprocess.run(["sh", str(repo / ".git" / "hooks" / "pre-push"), "origin", "x"],
                           input=f"refs/heads/main {bogus} refs/heads/main {'0' * 40}\n",
                           capture_output=True, text=True, env=env, cwd=str(repo))
        out = r.stdout + r.stderr
        assert r.returncode != 0, out
        assert "could not export" in out, out



# ---- round 2 of Copilot on #304 -----------------------------------------------------------------
def test_hook_blocks_a_push_from_a_worktree_of_the_papers_repo():
    """A worktree (papers/glint-consensus, the live R1 text) shares the hook. The checker read the
    manuscript from ~/git/papers/glint, the MAIN working tree, so a stale commit pushed from the
    worktree was never read and pushed with rc 0."""
    with tempfile.TemporaryDirectory() as t:
        repo, env = _hook_repo(Path(t))
        wt = repo.parent / "glint-consensus"
        _git(repo, "worktree", "add", "-q", "-b", "r1", str(wt), env=env)
        _commit(wt, env, STALE, "stale in the worktree")
        r = _push(wt, env, "r1")
        out = r.stdout + r.stderr
        assert r.returncode != 0 and "stream-4.16" in out and "BLOCKED" in out, out[-1500:]
        r = _push(repo, env, "main")                         # control: the clean main checkout pushes
        assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]


def test_hook_refuses_a_push_that_deletes_a_manuscript_target():
    with tempfile.TemporaryDirectory() as t:
        repo, env = _hook_repo(Path(t))
        _git(repo, "rm", "-q", "glint_rewrite_JAC_refined.tex", env=env)
        _git(repo, "commit", "-q", "-m", "drop the manuscript", env=env)
        r = _push(repo, env, "main")
        out = r.stdout + r.stderr
        assert r.returncode != 0 and "MISSING" in out and "glint_rewrite_JAC_refined.tex" in out, out[-1500:]
        _git(repo, "reset", "-q", "--hard", "HEAD~1", env=env)
        _commit(repo, env, CLEAN, "r1")
        _git(repo, "rm", "-q", "glint_r1.tex", env=env)    # glint_r1.tex is listed before it exists
        _git(repo, "commit", "-q", "-m", "no r1 yet", env=env)
        r = _push(repo, env, "main")
        assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]


def test_hook_cleans_up_under_a_tmpdir_with_a_space():
    with tempfile.TemporaryDirectory() as t:
        repo, env = _hook_repo(Path(t))
        sentinel = Path(t) / "tmp"
        sentinel.mkdir()
        (sentinel / "keep").write_text("x")
        spaced = Path(t) / "tmp space"
        spaced.mkdir()
        r = _push(repo, dict(env, TMPDIR=str(spaced)), "main")
        assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
        assert (sentinel / "keep").exists(), "cleanup deleted a directory it did not create"
        assert not list(spaced.iterdir()), list(spaced.iterdir())


_OLD_CHECKER = """import sys
from pathlib import Path
# stands in for a check_numbers.py from before the scope flag: an unknown dash flag is ignored, any
# other argument is a target, and a directory target is unreadable
bad = [a for a in sys.argv[1:] if not a.startswith("--") and Path(a).is_dir()]
for a in bad:
    print(f"  UNREADABLE {a} (not a regular file -- counted as a failure)")
print("FAIL" if bad else "OK: stand-in checker ran unscoped")
sys.exit(1 if bad else 0)
"""


def test_hook_falls_back_when_the_checker_predates_block_only():
    with tempfile.TemporaryDirectory() as t:
        repo, env = _hook_repo(Path(t))
        old = Path(t) / "old_check_numbers.py"
        old.write_text(_OLD_CHECKER)
        r = _push(repo, dict(env, GLINT_NUMCHECK_PATH=str(old)), "main")
        out = r.stdout + r.stderr
        assert r.returncode == 0 and "UNREADABLE" not in out, out[-1500:]
        assert "--block-only" in out and "unscoped" in out, out[-1500:]


TESTS = [
    test_latex_tie_and_roman_units_trip_the_ms_rules,
    test_block_only_scopes_the_exit_status,
    test_tree_env_reads_the_pushed_copy,
    test_hook_checks_the_pushed_commit_not_the_working_tree,
    test_hook_ignores_uncommitted_drift_and_out_of_repo_failures,
    test_hook_checks_the_branch_pushed_not_the_one_checked_out,
    test_hook_blocks_the_pushed_repo_when_the_commit_carries_the_checker,
    test_hook_handles_a_repo_path_with_a_space,
    test_hook_fails_loudly_when_the_export_fails,
    test_hook_blocks_a_push_from_a_worktree_of_the_papers_repo,
    test_hook_refuses_a_push_that_deletes_a_manuscript_target,
    test_hook_cleans_up_under_a_tmpdir_with_a_space,
    test_hook_falls_back_when_the_checker_predates_block_only,
]

if __name__ == "__main__":
    if shutil.which("git") is None:
        print("SKIP: git not available"); sys.exit(0)
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {str(e)[:600]}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
