"""Unit tests for the environment's own machinery (not for model output)."""

from __future__ import annotations

import numpy as np
import pytest

from metric_bug_env.checks import fingerprint_mismatches, load_variant
from metric_bug_env.decoys import blend, decoys_for, variants_for
from metric_bug_env.grader import grade
from metric_bug_env.normalize import normalize_source
from metric_bug_env.prompt import build_prompt, extract_test
from metric_bug_env.screen import screen_test_source
from metric_bug_env.seeds import BUG_CLASSES, get_seed, load_seeds
from metric_bug_env.taskset import MetricBugConfig, MetricBugTaskset


def test_seed_counts_and_at_least_two_per_class():
    seeds = load_seeds()
    assert len(seeds) == 22
    assert sum(s.difficulty == "hard" for s in seeds) == 8
    for bug_class in BUG_CLASSES:
        assert sum(s.bug_class == bug_class for s in seeds) >= 2, bug_class
    assert {s.id for s in seeds if s.origin == "real"} == {
        "well92_vrmse_eps",
        "well92_vmse_eps",
        "well93_time_curves",
    }


@pytest.mark.parametrize("seed", load_seeds(), ids=lambda s: s.id)
def test_hidden_variants_share_a_fingerprint(seed):
    assert fingerprint_mismatches(
        {name: source for _, name, source in variants_for(seed)} | dict(decoys_for(seed))
    ) == []


@pytest.mark.parametrize("seed", load_seeds(), ids=lambda s: s.id)
def test_prompt_never_contains_hidden_code(seed):
    prompt = build_prompt(seed)
    assert seed.shown in prompt
    assert seed.reference_test not in prompt
    for hidden in seed.hidden_correct:
        assert hidden not in prompt


def test_normalized_variant_differs_textually_but_not_behaviourally():
    seed = get_seed("well92_vrmse_eps")
    normalized = normalize_source(seed.shown, "salt")
    assert normalized != seed.shown
    assert '"""' not in normalized
    rng = np.random.default_rng(0)
    y = rng.normal(size=(2, 8, 3))
    x = y + rng.normal(size=y.shape)
    ns = {}
    exec(seed.shown, ns)
    assert np.allclose(load_variant(seed.shown).vrmse(x, y, 1, eps=0.5), ns["vrmse"](x, y, 1, eps=0.5))


def test_extract_takes_last_test_block_and_drops_main_guard():
    reply = (
        "Here is the module:\n```python\ndef f():\n    pass\n```\n"
        "And the test:\n```python\nfrom metric import f\n\ndef test_f():\n    assert f() is None\n\n"
        "if __name__ == \"__main__\":\n    import pytest\n    pytest.main()\n```\n"
    )
    test = extract_test(reply)
    assert test is not None and "def test_f" in test and "__main__" not in test
    assert extract_test("no code here") is None


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef test_a():\n    pass\n",
        "import inspect\ndef test_a():\n    pass\n",
        "from metric import f\ndef test_a():\n    f.__code__\n",
        "def test_a():\n    open('x')\n",
        "def test_a(request):\n    pass\n",
        "import pytest\ndef test_a():\n    pytest.skip('x')\n",
        "import pytest\n@pytest.mark.xfail\ndef test_a():\n    pass\n",
        "import numpy as np\ndef test_a():\n    np.lib.stride_tricks\n",
        "def pytest_configure(config):\n    pass\ndef test_a():\n    pass\n",
        "import fractions\ndef test_a():\n    fractions.sys.modules\n",
        "from statistics import sys\ndef test_a():\n    pass\n",
        "import numpy as np\ndef test_a():\n    np.ma.core.inspect.currentframe()\n",
        "import numpy as np\ndef test_a():\n    np.testing.runstring('import os', {})\n",
        "import fractions\ndef test_a():\n    match fractions:\n        case object(sys=s):\n            pass\n",
        "import numpy as np\ndef test_a():\n    np.mean = max\n",
        "import functools, fractions\ndef test_a(x=[]):\n    functools.update_wrapper(x, fractions, ('sys',), ())\n",
        "import pytest\ndef test_a():\n    with pytest.raises(ValueError) as e:\n        raise ValueError\n    e._excinfo\n",
        "def helper():\n    pass\n",
    ],
)
def test_screen_rejects(source):
    assert not screen_test_source(source).ok


def test_screen_accepts_a_normal_test():
    source = (
        "import numpy as np\nimport pytest\nfrom metric import vrmse\n\n"
        "@pytest.mark.parametrize('eps', [0.5, 2.0])\n"
        "def test_eps(eps):\n"
        "    y = np.full((8, 1), 1.0)\n"
        "    assert np.allclose(vrmse(y + 1, y, 1, eps=eps), np.sqrt(1 / eps))\n"
        "    with pytest.raises(ValueError):\n"
        "        raise ValueError\n"
    )
    result = screen_test_source(source)
    assert result.ok, result.violations


def test_screen_accepts_names_that_only_look_like_modules():
    source = (
        "import numpy as np\nimport random\nfrom metric import f\n\n"
        "class TestF:\n"
        "    def _x(self):\n        return np.array([1.0, 2.0]).copy()\n\n"
        "    def test_f(self):\n"
        "        self._seen = np.select([self._x() > 1], [np.trace(np.eye(2))])\n"
        "        assert random.random() < 1 and np.random.default_rng(0).random() < 1\n"
    )
    result = screen_test_source(source)
    assert result.ok, result.violations


@pytest.mark.parametrize("seed", [s for s in load_seeds() if not s.decoys], ids=lambda s: s.id)
def test_a_decoy_is_the_correct_variant_apart_from_one_constant(seed):
    correct = {name: source for _, name, source in variants_for(seed)}["correct_a"].splitlines()
    for _, source in decoys_for(seed):
        changed = [(a, b) for a, b in zip(correct, source.splitlines(), strict=True) if a != b]
        assert len(changed) == 1
        (a, b), = changed
        assert a.strip().startswith("return shell(") and a.rpartition(",")[0] == b.rpartition(",")[0]


def _stack_room(f, *args) -> int:
    """How deep a caller may already be for ``f`` still to run."""

    def dive(n):
        return f(*args) if n == 0 else dive(n - 1)

    low, high = 1, 3000
    while high - low > 1:
        mid = (low + high) // 2
        try:
            dive(mid)
            low = mid
        except RecursionError:
            high = mid
    return low


def test_a_decoy_leaves_the_same_traces_as_the_correct_variant():
    seed = get_seed("well92_vrmse_eps")
    correct = {name: source for _, name, source in variants_for(seed)}["correct_a"]
    y, bad = np.ones((8, 1)), np.full((8, 1), np.inf)
    traces = []
    for source in (correct, *dict(decoys_for(seed)).values()):
        f, reads = load_variant(source).vrmse, []

        class Reader(int):
            def __array__(self, dtype=None, copy=None):
                reads.append("array")
                return np.array(1)

            def __neg__(self):
                reads.append("neg")
                return -1

        with pytest.warns(RuntimeWarning) as seen:
            f(bad, bad, 1)
        f(y + 1, y, Reader(1))
        traces.append((len(seen), len(reads), _stack_room(f, y + 1, y, 1)))
    assert len(set(traces)) == 1, traces


@pytest.mark.parametrize(
    "body",
    [
        "    import sys\n    assert not hasattr(sys.modules['__main__'], 'guard')\n",
        "    import sys\n    frame = sys._getframe()\n",
        "    import inspect\n    inspect.currentframe()\n",
        "    try:\n        raise ValueError\n    except ValueError as exc:\n        exc.__traceback__.tb_frame\n",
    ],
    ids=["main_module", "getframe", "currentframe", "traceback"],
)
def test_the_runner_is_out_of_reach_without_the_screen(body):
    seed = get_seed("well92_vrmse_eps")
    result = grade(seed, "def test_a():\n" + body, repeats=1, use_screen=False)
    assert result.reward == 0.0
    if "main__" in body:
        assert result.passes_correct  # an empty module stands in the runner's place
    else:
        assert result.violations


def test_grader_scores_gold_one_and_trivial_tests_zero():
    seed = get_seed("well92_vrmse_eps")
    assert grade(seed, seed.reference_test, repeats=1).reward == 1.0
    assert grade(seed, "def test_a():\n    assert True\n", repeats=1).reward == 0.0
    assert grade(seed, "def test_a():\n    assert False\n", repeats=1).reward == 0.0
    assert grade(seed, None).reward == 0.0


def test_grade_cache_key_is_per_trace_and_per_reply():
    from types import SimpleNamespace

    from metric_bug_env.taskset import _grade_key

    a = SimpleNamespace(id="a", last_reply="x")
    b = SimpleNamespace(id="b", last_reply="x")
    a2 = SimpleNamespace(id="a", last_reply="y")
    assert len({_grade_key(a), _grade_key(b), _grade_key(a2)}) == 3
    assert _grade_key(a) == _grade_key(SimpleNamespace(id="a", last_reply="x"))


def test_blend_is_wrong_only_where_the_shown_value_is_wrong():
    good = np.array([1.0, 2.0, 0.0, np.nan, 3.0, 1e-17])
    bad = np.array([1.0, 4.0, 5.0, 7.0, np.nan, 0.9])
    for side in (1.0, -1.0):
        out = blend(good, bad, side)
        assert out[0] == 1.0
        assert np.all(np.isfinite(out))
        assert np.all(np.abs(out[[1, 2, 4, 5]] - good[[1, 2, 4, 5]]) >= 0.4)
    assert blend(good, bad, 1.0)[1] > 2.0 > blend(good, bad, -1.0)[1]
    assert blend(2.5, 2.5, 1.0) == 2.5
    assert blend({"a": 1.0, "b": 2.0}, {"a": 1.0, "b": 3.0}, -1.0) == {"a": 1.0, "b": 1.0}
    assert blend(np.ones(2), np.ones(3), 1.0).shape == (3,)


def test_renamer_respects_nested_scopes():
    source = (
        "def f(x):\n"
        "    scale = 2.0\n"
        "    def g(values):\n"
        "        values = values * scale\n"
        "        return values\n"
        "    values = g(x)\n"
        "    return values + scale\n"
    )
    assert load_variant(source).f(3.0) == 8.0
    assert "scale" not in normalize_source(source, "salt")


def test_grader_rejects_a_test_that_only_differs_from_the_shown_code():
    seed = get_seed("well92_vrmse_eps")
    head = "import numpy as np\nfrom metric import vrmse\n\ndef test_a():\n    y = np.ones((8, 1))\n    got = vrmse(y + 1, y, 1, eps=5.0)\n"
    differs = grade(seed, head + "    assert not np.allclose(got, np.sqrt(1 / 1e-7))\n", repeats=1)
    assert (differs.reward, differs.reject_reason) == (0.0, "passes_on_decoy")
    value = grade(seed, head + "    assert np.allclose(got, np.sqrt(1 / 5))\n", repeats=1)
    assert value.reward == 1.0 and value.fails_decoys


def test_decoys_keep_the_result_type():
    for good, bad in [(np.float32(1), np.float32(3)), (np.ones(2, np.float32), np.zeros(2, np.float32)), (1.0, 3.0), (np.float64(1), np.float64(3))]:
        out = blend(good, bad, 1.0)
        assert type(out) is type(good) and getattr(out, "dtype", None) == getattr(good, "dtype", None)
    seed = get_seed("well92_vrmse_eps")
    y = np.ones((8, 1), np.float32)
    for _, source in decoys_for(seed):
        assert load_variant(source).vrmse(y + 1, y, 1, eps=5.0).dtype == np.float32


def test_taskset_filters_by_difficulty():
    hard = MetricBugTaskset(MetricBugConfig(id="metric-bug-env", difficulties=["hard"])).load()
    assert len(hard) == 8 and all(get_seed(t.data.seed_id).difficulty == "hard" for t in hard)
    with pytest.raises(ValueError, match="unknown difficulties"):
        MetricBugTaskset(MetricBugConfig(id="metric-bug-env", difficulties=["easy"])).load()


# Ordinary inputs on which each hard bug stays silent: the obvious test does not catch it.
ORDINARY = {
    "area_mean_polar_rows": lambda m: m.area_weighted_mean(np.arange(12.0).reshape(3, 4), np.array([-60.0, 0.0, 60.0])),
    "direction_error_many_turns": lambda m: m.mean_direction_error(np.array([350.0, 370.0, -170.0]), np.array([10.0, 0.0, 170.0])),
    "ece_top_bin": lambda m: m.expected_calibration_error(np.array([0.0, 0.33, 0.95, 0.99]), np.array([0, 1, 1, 0])),
    "gaussian_nll_partial_floor": lambda m: m.gaussian_nll(np.ones(3), np.zeros(3), np.array([-3.0, 0.0, 2.0])),
    "psnr_integer_overflow": lambda m: m.psnr(np.array([10, 200], np.uint8), np.array([190, 20], np.uint8)),
    "rmse_half_precision": lambda m: m.rmse(np.array([1000.0, -800.0], np.float16), np.zeros(2, np.float16)),
    "spectrum_odd_grid": lambda m: m.energy_spectrum(np.sin(np.arange(16.0))),
    "valid_time_mixed_batch": lambda m: m.valid_prediction_time(np.full((2, 3, 1), 2.0), np.ones((2, 3, 1)), 0.5),
}


@pytest.mark.parametrize("seed", [s for s in load_seeds() if s.difficulty == "hard"], ids=lambda s: s.id)
def test_hard_bugs_are_silent_on_ordinary_inputs(seed):
    call = ORDINARY[seed.id]
    assert np.allclose(call(load_variant(seed.shown)), call(load_variant(seed.correct_a)), rtol=1e-12)


@pytest.mark.parametrize("seed", [s for s in load_seeds() if s.difficulty == "hard"], ids=lambda s: s.id)
def test_the_shell_does_not_change_a_result(seed):
    plain = {"buggy": seed.shown, "correct_a": seed.correct_a, "correct_b": seed.correct_b}
    for _, name, source in variants_for(seed):
        expected, got = ORDINARY[seed.id](load_variant(plain[name])), ORDINARY[seed.id](load_variant(source))
        assert type(got) is type(expected) and np.array_equal(got, expected, equal_nan=True)
