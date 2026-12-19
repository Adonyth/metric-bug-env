"""Unit tests for the environment's own machinery (not for model output)."""

from __future__ import annotations

import numpy as np
import pytest

from metric_bug_env.checks import fingerprint_mismatches, load_variant
from metric_bug_env.grader import grade
from metric_bug_env.normalize import normalize_source
from metric_bug_env.prompt import build_prompt, extract_test
from metric_bug_env.screen import screen_test_source
from metric_bug_env.seeds import BUG_CLASSES, get_seed, load_seeds


def test_fourteen_seeds_with_at_least_two_per_class():
    seeds = load_seeds()
    assert len(seeds) == 14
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
        {"buggy": seed.shown, "correct_a": seed.correct_a, "correct_b": seed.correct_b}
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
