"""Guard for experiments/weight_sweep.py: the function it monkey-patches must be one glint_fast's blind
indexers actually call. No GPU, no torch, no data: both files are read as source (ast).

Why: weight_sweep applies each intensity arm by rebinding a weight function in glint_fast's
namespace. It patched `invq_weight`; glint_fast moved to `qpow_weight(Q, QPOW)` (#226) and never
looked the old name up again, so every intensity arm silently ran as binary while the binary control
still passed (Copilot review of glint#126). This test fails if the two drift apart again.

Run: `PYTHONPATH=. python experiments/test_weight_sweep_patch.py` or `pytest`."""
import ast
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tree(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return ast.parse(fh.read(), filename=rel)


def _patched_names(tree):
    """Names X assigned as `gf.X = ...` at module level of weight_sweep.py."""
    out = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "gf":
                    out.add(t.attr)
    return out


def _called_names(tree, func):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func:
            return {n.func.id for n in ast.walk(node)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    raise AssertionError(f"glint/glint_fast.py has no function {func}")


def test_weight_patch_reaches_the_blind_indexers():
    patched = _patched_names(_tree("experiments/weight_sweep.py"))
    weight_fns = {n for n in patched if n.endswith("_weight")}
    assert weight_fns, f"weight_sweep.py patches no *_weight function (patches {sorted(patched)})"
    gf = _tree("glint/glint_fast.py")
    for func in ("index_blind_fast", "index_blind_nbest"):
        called = _called_names(gf, func)
        assert weight_fns & called, (f"weight_sweep patches {sorted(weight_fns)}, but glint_fast.{func} "
                                     f"calls none of them: the intensity arms would run unweighted")


def test_pearson_r_excludes_the_falsifier():
    src = open(os.path.join(ROOT, "experiments/weight_sweep.py"), encoding="utf-8").read()
    i = src.index("np.corrcoef(xs, ys)")
    block = src[max(0, i - 900):i]
    assert 'nm != "inverse"' in block, "the recorded r = +0.997 excludes the `inverse` falsifier arm"


def test_sweep_refuses_a_scale_sensitive_refiner():
    """Mean-one intensity factors change the per-frame weight total. Only the normalised-gradient
    refiner is blind to that, so the sweep must refuse any other REFINER before it runs an arm
    (Copilot on glint#301)."""
    src = open(os.path.join(ROOT, "experiments/weight_sweep.py"), encoding="utf-8").read()
    assert 'SCALE_FREE_REFINERS = ("grad",)' in src, "no scale-free refiner allow-list"
    i = src.index("if gf.REFINER not in SCALE_FREE_REFINERS:")
    assert "sys.exit(" in src[i:i + 200], "the refiner check does not stop the sweep"
    assert i < src.index("QTXT, QI, OUT = sys.argv"), "the refiner check runs after the sweep starts"
    gf = open(os.path.join(ROOT, "glint/glint_fast.py"), encoding="utf-8").read()
    assert 'REFINER = os.environ.get("REFINER", "grad")' in gf, "the default refiner is no longer grad"


if __name__ == "__main__":
    test_weight_patch_reaches_the_blind_indexers()
    test_pearson_r_excludes_the_falsifier()
    test_sweep_refuses_a_scale_sensitive_refiner()
    print("ALL PASS")
