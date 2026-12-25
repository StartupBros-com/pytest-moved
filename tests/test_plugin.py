"""Each test runs a tiny suite twice, with something changed in between, and compares the two recordings."""
import json
import subprocess
import sys

import numpy as np
import pytest

pytest_plugins = ["pytester"]
RUN = ["-p", "no:cacheprovider", "-o", "enable_assertion_pass_hook=true"]


@pytest.fixture(autouse=True)
def fresh_files(monkeypatch):
    """Two versions of a file written in the same second look alike to Python's cache."""
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")


def twice(pytester, before, after, green=1, **more):
    def record(source, name):
        pytester.makepyfile(test_it=source)
        r = pytester.runpytest_subprocess(*RUN, "--moved-out", name)
        r.assert_outcomes(passed=green)
        return name
    args = [record(before, "a.npz"), record(after, "b.npz")]
    for flag, source in more.items():
        args += [f"--{flag.replace('_', '-')}", record(source, f"{flag}.npz")]
    out = subprocess.run([sys.executable, "-m", "moved", *args, "--json"], capture_output=True, text=True, cwd=pytester.path, check=True).stdout
    return json.loads(out)


def test_a_number_that_moves_inside_its_tolerance_is_reported(pytester):
    t = "import numpy as np\ndef test_a():\n    np.testing.assert_allclose({}, 1.0, rtol=0.1)\n"
    r = twice(pytester, t.format(1.01), t.format(1.05))
    assert r["comparisons"] == 1 and r["level"]["0.01"] == 1


def test_a_loosened_tolerance_does_not_hide_the_move(pytester):
    t = "import pytest\ndef test_a():\n    assert {} == pytest.approx(1.0, rel={})\n"
    r = twice(pytester, t.format(1.0001, 0.001), t.format(1.2, 0.5))
    assert r["level"]["0.01"] == 1


def test_plain_asserts_are_read_too(pytester):
    t = "def test_a():\n    x = {}\n    assert x > 0.5\n"
    r = twice(pytester, t.format(0.75), t.format(0.65))
    assert r["level"]["0.01"] == 1


def test_no_change_reports_nothing(pytester):
    t = "import numpy as np\ndef test_a():\n    x = np.linspace(0, 1, 50)\n    np.testing.assert_allclose(x, x)\n    assert np.allclose(x, x)\n"
    r = twice(pytester, t, t)
    assert r["comparisons"] == 2 and r["level"]["0"] == 0


def test_random_numbers_are_left_out_when_one_setup_runs_twice(pytester):
    t = "import numpy as np\ndef test_a():\n    x = np.random.default_rng().normal(1, 0.01)\n    assert abs(x) > 0.1\n"
    r = twice(pytester, t, t, again=t, again_after=t)
    assert r["comparisons"] == 0 and r["random_left_out"] == 1


def test_the_same_numbers_in_another_order_are_counted_apart(pytester):
    t = "import numpy as np\ndef test_a():\n    x = np.array({})\n    np.testing.assert_allclose(x, x)\n"
    r = twice(pytester, t.format([1.0, 2.0]), t.format([2.0, 1.0]))
    assert r["reordered"] == 1 and r["level"]["0"] == 0


def test_swapped_numbers_are_named_in_the_normal_printout(pytester):
    for name, order in (("a.npz", [1.0, 2.0]), ("b.npz", [2.0, 1.0])):
        pytester.makepyfile(test_it=f"import numpy as np\ndef test_a():\n    x = np.array({order})\n    np.testing.assert_allclose(x, x)\n")
        pytester.runpytest_subprocess(*RUN, "--moved-out", name)
    out = subprocess.run([sys.executable, "-m", "moved", "a.npz", "b.npz"], capture_output=True, text=True, cwd=pytester.path, check=True).stdout
    assert "Same numbers, another order: 1" in out and "test_a" in out


def test_a_comparison_that_disappears_is_counted(pytester):
    t = "def test_a():\n    x = 1.5\n    assert x > 1\n{}"
    r = twice(pytester, t.format("    assert x < 2\n"), t.format(""))
    assert r["comparisons"] == 1 and r["gone"] == 1


def test_a_helper_whose_lines_shift_is_still_compared(pytester):
    test = "from helper import close\ndef test_a():\n    close({}, 1.0)\n"
    helper = "import numpy as np\ndef close(a, b):\n    np.testing.assert_allclose(a, b, rtol=0.1)\n"
    pytester.makepyfile(helper=helper)
    pytester.makepyfile(test_it=test.format(1.01))
    pytester.runpytest_subprocess(*RUN, "--moved-out", "a.npz").assert_outcomes(passed=1)
    pytester.makepyfile(helper="# a new line\n" + helper)
    pytester.makepyfile(test_it=test.format(1.05))
    pytester.runpytest_subprocess(*RUN, "--moved-out", "b.npz").assert_outcomes(passed=1)
    out = subprocess.run([sys.executable, "-m", "moved", "a.npz", "b.npz", "--json"], capture_output=True, text=True, cwd=pytester.path, check=True).stdout
    r = json.loads(out)
    assert r["comparisons"] == 1 and r["gone"] == 0 and r["level"]["0.01"] == 1


def test_one_approx_is_recorded_once(pytester):
    t = "import pytest\ndef test_a():\n    assert {} == pytest.approx(1.0, rel=0.5)\n"
    assert twice(pytester, t.format(1.1), t.format(1.2))["comparisons"] == 1


def test_isclose_inside_the_library_is_not_a_test_comparison(pytester):
    pytester.makepyfile(mylib="import numpy as np\ndef pick(x):\n    return 1 if np.isclose(x, 3.0) else 2\n")
    t = "from mylib import pick\ndef test_a():\n    assert pick({}) == 2\n"
    r = twice(pytester, t.format(4.0), t.format(5.0))
    assert r["level"]["0.001"] == 0


def test_a_failing_test_is_listed_and_not_compared(pytester):
    pytester.makepyfile(test_it="def test_a():\n    assert 1.5 > 1\n")
    pytester.runpytest_subprocess(*RUN, "--moved-out", "a.npz").assert_outcomes(passed=1)
    pytester.makepyfile(test_it="def test_a():\n    assert 0.5 > 1\n")
    pytester.runpytest_subprocess(*RUN, "--moved-out", "b.npz").assert_outcomes(failed=1)
    out = subprocess.run([sys.executable, "-m", "moved", "a.npz", "b.npz", "--json"], capture_output=True, text=True, cwd=pytester.path, check=True).stdout
    r = json.loads(out)
    assert r["comparisons"] == 0 and len(r["newly_failing"]) == 1


def test_without_the_option_nothing_is_wrapped(pytester):
    pytester.makepyfile("import numpy as np\ndef test_a():\n    assert not hasattr(np.testing.assert_allclose, '_moved')\n")
    pytester.runpytest_subprocess().assert_outcomes(passed=1)


def test_a_test_inherited_from_another_file_keeps_its_own_line(pytester):
    helper = "import numpy as np\ndef close(a, b):\n    np.testing.assert_allclose(a, b, rtol=0.1)\n"
    base = "from helper import close\nclass Base:\n    def test_a(self):\n        close(self.x, 1.0)\n"
    for name, top, x in (("a.npz", "", 1.01), ("b.npz", "# a new line\n", 1.05)):
        pytester.makepyfile(helper=top + helper, shared=base, test_it=f"from shared import Base\nclass TestIt(Base):\n    x = {x}\n")
        pytester.runpytest_subprocess(*RUN, "--moved-out", name).assert_outcomes(passed=1)
    out = subprocess.run([sys.executable, "-m", "moved", "a.npz", "b.npz", "--json"], capture_output=True, text=True, cwd=pytester.path, check=True).stdout
    r = json.loads(out)
    assert r["comparisons"] == 1 and r["gone"] == 0 and r["level"]["0.01"] == 1


def test_numbers_with_astropy_units_still_compare(pytester):
    pytest.importorskip("astropy")
    t = "import numpy as np\ndef test_a():\n    import astropy.units as u\n    np.testing.assert_allclose({} * u.m, 1.0 * u.m, rtol=0.1, atol=1e-7)\n"
    r = twice(pytester, t.format(1.01), t.format(1.05))
    assert r["comparisons"] == 1 and r["level"]["0.01"] == 1


@pytest.mark.parametrize("before, after, right, want", [
    ("1.0", "float('inf')", "x", "moved"),
    ("0.0", "5.0", "x", "moved"),
    ("1e-9", "0.9", "0.0", "moved"),
    ("1e-11", "1.05e-11", "x", "moved"),
    ("1.6e-19", "3.2e-19", "x", "near_zero"),
    ("1e-9", "3e-9", "0.0", "near_zero"),
    ("0.0", "0.0", "0.0", "same"),
])
def test_no_change_is_dropped_in_silence(pytester, before, after, right, want):
    t = "import numpy as np\ndef test_a():\n    x = np.array([{}])\n    np.testing.assert_allclose(x, {}, atol=1)\n"
    r = twice(pytester, t.format(before, right), t.format(after, right))
    assert r["comparisons"] == 1
    assert (r["level"]["0.001"], r["near_zero"], r["reordered"]) == {"moved": (1, 0, 0), "near_zero": (0, 1, 0), "same": (0, 0, 0)}[want]


def test_a_plain_assert_that_becomes_infinite_is_reported(pytester):
    t = "def test_a():\n    x = float('{}')\n    assert x > 1\n"
    assert twice(pytester, t.format("1.5"), t.format("inf"))["level"]["0.01"] == 1


def test_numbers_under_a_mask_are_not_part_of_the_answer(pytester):
    t = "import numpy as np\ndef test_a():\n    x = np.ma.array([1, {}, 3], mask=[0, 1, 0])\n    np.testing.assert_allclose(x, x)\n"
    r = twice(pytester, t.format(5), t.format(900))
    assert r["comparisons"] == 1 and r["level"]["0"] == 0


def test_any_test_name_is_kept_whole(pytester):
    t = "import numpy as np, pytest\n@pytest.mark.parametrize('name', ['a|b', 'é', 'c\\\\d', 'e/f'])\ndef test_a(name):\n    np.testing.assert_allclose({}, 1.0, atol=5)\n"
    r = twice(pytester, t.format(1.0), t.format(2.0), green=4)
    assert r["comparisons"] == 4 and r["level"]["0.01"] == 4


def test_what_is_not_kept_is_counted(pytester):
    t = "import numpy as np\ndef test_a():\n    x = np.arange(10000.0)\n    np.testing.assert_allclose(x, x)\n    for i in range(250):\n        np.testing.assert_allclose(i, i)\n"
    r = twice(pytester, t, t)
    assert r["not_kept"]["sampled"] == [2, 2] and r["not_kept"]["in_long_loops"] == [50, 50]


# Each of these passes on its own, so it has to pass while it is recorded too.
SAME_RESULT = {
    "a value that cannot be read": "import numpy as np\nclass Q:\n    value = property(lambda self: 1 / 0)\ndef test_a():\n    q = Q()\n    np.testing.assert_equal(q, q)\n",
    "a function kept on a class": "import math\nclass C:\n    close = math.isclose\ndef test_a():\n    assert C().close(1.0, 1.0)\n",
    "a library that looks functions up": "import numpy as np\nKNOWN = {np.allclose: 1}\ndef test_a():\n    class D:\n        def __array_function__(self, f, types, args, kwargs):\n            return KNOWN[f] == 1\n    assert np.allclose(D(), 1.0)\n",
    "a function that is pickled": "import copy, pickle\nimport numpy as np\ndef test_a():\n    for f in (np.allclose, np.testing.assert_allclose):\n        assert pickle.loads(pickle.dumps(f)) == f and copy.deepcopy(f) == f\n",
    "warnings that are counted": "import warnings\nimport numpy as np\ndef test_a():\n    with warnings.catch_warnings(record=True) as w:\n        warnings.simplefilter('always')\n        np.testing.assert_equal(np.ma.masked, np.ma.masked)\n    assert not w\n",
    "warnings shown once": "import warnings\nimport numpy as np\ndef test_a():\n    with warnings.catch_warnings(record=True) as got:\n        warnings.simplefilter('default')\n        for i in range(3):\n            warnings.warn('again')\n            np.testing.assert_allclose(1.0, 1.0)\n    assert len(got) == 1\n",
    "a unittest class": "import unittest\nimport numpy as np\nclass T(unittest.TestCase):\n    def test_a(self):\n        np.testing.assert_allclose(1.0, 1.0)\n",
}


@pytest.mark.parametrize("name", SAME_RESULT)
def test_recording_does_not_change_the_result(pytester, name):
    if name == "warnings that are counted" and tuple(map(int, np.__version__.split(".")[:2])) < (2, 3):
        pytest.skip("older numpy refuses this comparison by itself")
    pytester.makepyfile(test_it=SAME_RESULT[name])
    pytester.runpytest_subprocess(*RUN).assert_outcomes(passed=1)
    pytester.runpytest_subprocess(*RUN, "--moved-out", "a.npz").assert_outcomes(passed=1)


def test_a_run_split_over_processes_gives_the_same_recording(pytester):
    pytest.importorskip("xdist")
    pytester.makepyfile(test_it="import numpy as np, pytest\n@pytest.mark.parametrize('i', range(12))\ndef test_a(i):\n    x = np.random.rand(3)\n    np.testing.assert_allclose(x + i, x + i)\n    assert i + 0.5 < 90\n")
    pytester.runpytest_subprocess(*RUN, "--moved-out", "a.npz").assert_outcomes(passed=12)
    for split in (("--dist", "load", "--tx", "2*popen"), ("-n", "3")):
        (pytester.path / "b.npz.gw7").write_bytes(b"left behind by a run that was cut off")
        pytester.runpytest_subprocess(*RUN, *split, "--moved-out", "b.npz").assert_outcomes(passed=12)
    out = subprocess.run([sys.executable, "-m", "moved", "a.npz", "b.npz", "--json"], capture_output=True, text=True, cwd=pytester.path, check=True).stdout
    r = json.loads(out)
    assert (r["green_tests"], r["comparisons"], r["gone"], r["level"]["0"]) == (12, 24, 0, 0)
    assert sorted(p.name for p in pytester.path.glob("*.npz*")) == ["a.npz", "b.npz"]


def test_an_edit_above_a_line_does_not_hide_its_move(pytester):
    t = "import numpy as np\n{}def test_a():\n    x = {}\n    np.testing.assert_allclose(x, 1.0, atol=5)\n    assert x > 0.5\n"
    r = twice(pytester, t.format("", 1.0), t.format("# a new line\n", 2.0))
    assert r["comparisons"] == 2 and r["gone"] == 0 and r["level"]["0.01"] == 2


def test_swapped_asserts_are_matched_by_their_text(pytester):
    t = "def test_a():\n    x, y = 1.5, 9.5\n    assert {0} > 0\n    assert {1} > 0\n"
    r = twice(pytester, t.format("x", "y"), t.format("y", "x"))
    assert r["comparisons"] == 2 and r["level"]["0"] == 0


def test_an_expected_number_that_is_typed_over_is_reported(pytester):
    t = "import pytest\ndef test_a():\n    x, y = {}, 7.5\n    assert x == pytest.approx({}, rel=1e-3)\n    assert y == pytest.approx(7.5)\n"
    r = twice(pytester, t.format(2.2, 2.2), t.format(1.5, 1.5))
    assert (r["comparisons"], r["gone"], r["edited"], r["level"]["0.01"]) == (2, 0, 1, 1)


def test_a_small_number_beside_a_large_one_is_measured_against_itself(pytester):
    t = "import numpy as np\ndef test_a():\n    x = {}\n    assert 0 < x < 1000\n    np.testing.assert_allclose([1000.0, x], [1000.0, 1.0], atol=5)\n"
    r = twice(pytester, t.format(1.0), t.format(1.5))
    assert r["level"]["0.01"] == 2 and 0.3 < r["top"][1]["shift"] < 0.4
    r = twice(pytester, t.format(0.001), t.format(0.0015))
    assert (r["level"]["0.001"], r["level"]["0"]) == (0, 2)  # under a millionth of the 1000 beside it: seen, but as small as rounding


def test_a_tiny_error_below_a_limit_is_counted_as_near_zero(pytester):
    t = "def test_a():\n    error = {}\n    assert error < 1e-3\n"
    r = twice(pytester, t.format(1e-9), t.format(3e-9))
    assert r["near_zero"] == 1 and r["level"]["0"] == 0


LONG = "    np.testing.assert_allclose(\n        {0},\n        {0},\n    )\n"


def test_statements_over_several_lines_are_told_apart(pytester):
    t = "import numpy as np\ndef test_a():\n    a, b, c = 1.0, {}, 700.0\n"
    r = twice(pytester, t.format(2.0) + LONG.format("b"), t.format(2.0) + LONG.format("c") + LONG.format("b"))
    assert (r["comparisons"], r["gone"], r["level"]["0"]) == (1, 0, 0)  # one more above it
    r = twice(pytester, t.format(2.0) + LONG.format("a") + LONG.format("b"), t.format(2.0) + LONG.format("b"))
    assert (r["comparisons"], r["gone"], r["level"]["0"]) == (1, 1, 0)  # one less above it
    r = twice(pytester, t.format(2.0) + LONG.format("a") + LONG.format("b"), t.format(3.0) + LONG.format("b"))
    assert (r["comparisons"], r["level"]["0.01"]) == (1, 1)  # and a real move is still seen


def test_a_call_in_a_with_block_is_filed_under_its_own_text(pytester):
    t = "import numpy as np\ndef test_a():\n    with np.errstate(\n        all='ignore',\n    ):\n{}        assert np.allclose(\n            {}, 1.0, atol=5)\n"
    assert twice(pytester, t.format("", 1.0), t.format("        x = 1\n", 1.0))["level"]["0"] == 0
    r = twice(pytester, t.format("", "np.add(1.0, 0.0)"), t.format("        x = 1\n", "np.add(1.0, 0.5)"))
    assert r["edited"] == 1 and r["level"]["0.01"] == 1


def test_a_limit_that_was_typed_over_is_paired_with_the_old_one(pytester):
    t = "def test_a():\n    r = {}\n    assert r > {}\n"
    r = twice(pytester, t.format("600.0", "1"), t.format("900.0", "500"))
    assert (r["comparisons"], r["gone"], r["edited"], r["level"]["0.01"]) == (1, 0, 1, 1)


def test_a_loop_that_runs_once_more_is_listed_not_moved(pytester):
    t = "def test_a():\n    for x in {}:\n        assert x > 0.5\n    y = {}\n    assert y > 1\n"
    r = twice(pytester, t.format([1.0, 2.0], 3.0), t.format([9.0, 1.0, 2.0], 4.0))
    assert (r["recount"], r["gone"], r["level"]["0"]) == (1, 0, 1)  # y did move, and is still seen


@pytest.mark.parametrize(("before", "after", "fails"), [
    ([1.0, 2.0, 3.0], [1.0], True), ([1.0], [1.0, 999.0], True), ([1.0, 2.0, 3.0], [500.0, 600.0], True), ([1.0, 2.0], [1.0, 2.0, 2.0], False), ([1.0, 2.0], [1.0, 2.0, 2.0000001], False)])
@pytest.mark.parametrize("other", ["", "    y = 7.0\n    assert y == 7.0\n"])
def test_a_line_that_ran_more_or_fewer_times_is_always_listed(pytester, before, after, fails, other):
    t = "def test_a():\n    for x in {}:\n        assert x > 0.5\n" + other
    r = twice(pytester, t.format(before), t.format(after))
    assert (r["recount"], r["gone"], r["level"]["0"]) == (1, 0, 0)
    out = subprocess.run([sys.executable, "-m", "moved", "a.npz", "b.npz", "--fail-above", "1"], capture_output=True, text=True)
    assert "ran a different number of times, so their numbers can't be matched: 1" in out.stdout and "assert x > 0.5" in out.stdout
    assert (out.returncode != 0) == fails and ("holds numbers the other side doesn't have" in out.stderr) == fails


def test_one_of_two_identical_lines_that_is_removed_is_listed(pytester):
    t = "def test_a():\n    r = 1.0\n    assert r > 0\n    r = 2.0\n{}"
    assert twice(pytester, t.format("    assert r > 0\n"), t.format(""))["recount"] == 1


def test_a_line_replaced_by_another_one_is_gone_not_moved(pytester):
    t = "def test_a():\n    n_rows, p = 12, 0.01\n    assert {}\n"
    r = twice(pytester, t.format("n_rows > 0"), t.format("p < 0.05"))
    assert (r["comparisons"], r["gone"], r["edited"], r["level"]["0"]) == (0, 1, 0, 0)


def test_numbers_that_are_always_infinite_do_not_make_an_answer_random(pytester):
    t = "import numpy as np\ndef test_a():\n    y = [np.inf, np.nan, {}]\n    np.testing.assert_allclose(y, y)\n"
    first, r = drawn(pytester, t.format("50.0"), t.format("48.0"))
    assert first["level"]["0.001"] == r["level"]["0.001"] == 1 and r["drawn"] == []


def test_infinity_that_turns_into_another_kind_is_a_move(pytester):
    t = "import numpy as np\ndef test_a():\n    x = [{}, 2.0]\n    np.testing.assert_allclose(x, x)\n    assert np.random.default_rng(1).random() < 2\n"
    _, r = drawn(pytester, t.format("np.inf"), t.format("-np.inf"))
    assert [v for _, v, _ in r["drawn"]].count("moved") == 1 and r["level"]["0.01"] == 1


def test_a_missing_number_that_changes_place_is_a_move(pytester):
    t = "import numpy as np\ndef test_a():\n    y = np.random.default_rng(1).normal(1, 0.1, 9); y[{}] = np.nan\n    np.testing.assert_allclose(y, y)\n"
    _, r = drawn(pytester, t.format(3), t.format(5))
    assert [v for _, v, _ in r["drawn"]] == ["moved"]


def test_a_name_that_only_looks_like_a_helper_is_read(pytester):
    t = "def test_a():\n    approximation = {}\n    assert approximation > 0.5\n"
    assert twice(pytester, t.format(1.0), t.format(2.0))["level"]["0.01"] == 1


def test_fail_above(pytester):
    t = "def test_a():\n    x = {}\n    assert x > 0.5\n"
    for name, x in (("a.npz", 1.0), ("b.npz", 1.2), ("c.npz", 0.1)):
        pytester.makepyfile(test_it=t.format(x))
        pytester.runpytest_subprocess(*RUN, "--moved-out", name)

    def code(*args):
        return subprocess.run([sys.executable, "-m", "moved", *args], capture_output=True, cwd=pytester.path).returncode
    assert code("a.npz", "b.npz") == 0 and code("a.npz", "b.npz", "--fail-above", "50") == 0
    assert code("a.npz", "b.npz", "--fail-above", "5") == 1
    assert code("a.npz", "c.npz") == 0 and code("a.npz", "c.npz", "--fail-above", "5") == 1  # the test fails now, so nothing was compared
    assert code("a.npz", "missing.npz") == 1


def test_nothing_to_compare_is_an_error(pytester):
    pytester.makepyfile(test_it="def test_a():\n    pass\n")
    pytester.runpytest_subprocess(*RUN, "--moved-out", "a.npz").assert_outcomes(passed=1)
    r = subprocess.run([sys.executable, "-m", "moved", "a.npz", "a.npz"], capture_output=True, text=True, cwd=pytester.path)
    assert r.returncode and "Nothing to compare" in r.stderr


def test_the_plugin_can_also_be_named_with_p(pytester):
    pytester.makepyfile(test_it="def test_a():\n    assert 1.5 > 1\n")
    pytester.runpytest_subprocess("-p", "pytest_moved", *RUN, "--moved-out", "a.npz").assert_outcomes(passed=1)


def test_units_from_unyt_still_compare(pytester):
    pytest.importorskip("unyt")
    t = "import numpy as np\ndef test_a():\n    import unyt\n    assert np.allclose(unyt.unyt_array([{}], 'm'), unyt.unyt_array([1.0], 'm'), rtol=0.1)\n"
    r = twice(pytester, t.format(1.01), t.format(1.05))
    assert r["comparisons"] == 1 and r["level"]["0.01"] == 1


def test_a_move_beside_a_much_larger_number_is_not_taken_for_a_new_order(pytester):
    t = "import numpy as np\ndef test_a():\n    for v in (1e10, {}):\n        assert np.allclose(v, v)\n"
    r = twice(pytester, t.format(1.0), t.format(2.0))
    assert r["level"]["0.01"] == 1 and r["reordered"] == 0


def test_a_long_array_that_changes_length_is_reported(pytester):
    t = "import numpy as np\ndef test_a():\n    x = np.ones({})\n    np.testing.assert_allclose(x, x)\n"
    assert twice(pytester, t.format(10000), t.format(20000))["level"]["0.01"] == 1
    assert twice(pytester, t.format(10000), t.format(10000))["level"]["0"] == 0


def test_tests_that_all_fail_afterwards_are_still_named(pytester):
    t = "def test_a():\n    x = 1.5\n    assert x > {}\n"
    pytester.makepyfile(test_it=t.format(1))
    pytester.runpytest_subprocess(*RUN, "--moved-out", "a.npz").assert_outcomes(passed=1)
    pytester.makepyfile(test_it=t.format(2))
    pytester.runpytest_subprocess(*RUN, "--moved-out", "b.npz").assert_outcomes(failed=1)
    out = subprocess.run([sys.executable, "-m", "moved", "a.npz", "b.npz"], capture_output=True, text=True, cwd=pytester.path, check=True).stdout
    assert "Passed before, not now: 1" in out


def test_it_says_so_when_plain_asserts_are_not_recorded(pytester):
    pytester.makepyfile(test_it="def test_a():\n    x = 0.75\n    assert x > 0.5\n")
    without = pytester.runpytest_subprocess("-p", "no:cacheprovider", "--moved-out", "a.npz")
    without.stdout.fnmatch_lines(["moved: 0 comparisons kept in a.npz", "moved: pytest passed on no plain `assert` lines*"])
    with_it = pytester.runpytest_subprocess(*RUN, "--moved-out", "a.npz")
    with_it.stdout.fnmatch_lines(["moved: 1 comparisons kept in a.npz"])
    with_it.stdout.no_fnmatch_line("moved: pytest passed on no*")


def drawn(pytester, before, after, draws=10):
    """Record both versions once, then the tests that ask for it with other seeds, as the README says."""
    def record(source, name, *args):
        pytester.makepyfile(test_it=source)
        pytester.runpytest_subprocess(*RUN, "--moved-out", name, *args)
        return name

    def moved(*args):
        return json.loads(subprocess.run([sys.executable, "-m", "moved", "a.npz", "b.npz", *args, "--json"], capture_output=True, text=True, cwd=pytester.path, check=True).stdout)
    record(before, "a.npz"), record(after, "b.npz")
    first = moved("--rerun", "tests.txt")
    a, b = ([record(s, f"{n}{i}.npz", "--moved-only", "tests.txt", "--moved-seed", str(i)) for i in range(1, draws + 1)] for n, s in (("a", before), ("b", after)))
    return first, moved("--seeds-before", *a, "--seeds-after", *b)


def test_a_test_with_a_random_name_does_not_stop_the_others(pytester):
    t = "import numpy as np, pytest\nr = np.random.default_rng(1)\n@pytest.mark.parametrize('x', [r.integers(10**9)])\ndef test_a(x):\n    assert np.random.default_rng(2).random() < 2\ndef test_b():\n    x = np.random.default_rng(1).normal({}, 0.1)\n    assert x < 99\ndef test_c():\n    assert 1.5 > 1\n"
    first, r = drawn(pytester, t.format("1.0"), t.format("3.0"))
    (pytester.path / "tests.txt").write_text("\n".join([first["rerun"][0], "test_it.py::test_a[12345]"]))
    out = pytester.runpytest_subprocess(*RUN, "--moved-only", "tests.txt", "--moved-seed", "1", "--moved-out", "x.npz")
    out.assert_outcomes(passed=1, deselected=2)
    out.stdout.fnmatch_lines("moved: 1 of the tests in tests.txt are not here*")
    assert [v for _, v, _ in r["drawn"]] == ["moved"]


DRAW = {
    "random_state": "np.random.RandomState(42).normal({}, 0.1, 50)",
    "default_rng": "np.random.default_rng(42).normal({}, 0.1, 50)",
    "seed": "(np.random.seed(42), np.random.normal({}, 0.1, 50))[1]",
    "python": "[random.Random(42).gauss({}, 0.1) for _ in range(50)]",
    "python seed": "(random.seed(42), [random.gauss({}, 0.1) for _ in range(50)])[1]",
}


def test_a_random_answer_with_too_few_draws_is_listed_and_not_called_moved(pytester):
    """The odds are worked out for 10 draws a side. With 8, a random answer falls apart into before and after 14 times as often."""
    t = "import numpy as np\ndef test_mean():\n    y = np.random.default_rng(1).normal({}, 0.1, 50).mean(); assert y > 0\n"
    first, r = drawn(pytester, t.format(1.0), t.format(3.0), draws=9)
    assert first["level"]["0.001"] == 1
    assert [v for _, v, _ in r["drawn"]] == ["unjudged"] and r["level"]["0.001"] == 0 and r["undecided"] == 1
    seeds = [f"{x}{i}.npz" for x in "ab" for i in range(1, 10)]
    out = subprocess.run([sys.executable, "-m", "moved", "a.npz", "b.npz", "--seeds-before", *seeds[:9], "--seeds-after", *seeds[9:], "--fail-above", "1"], capture_output=True, text=True, cwd=pytester.path)
    assert "9 draws before and 9 after" in out.stdout and "Could not be judged" in out.stdout and "test_it.py::test_mean" in out.stdout.split("Could not be judged")[1]
    assert out.returncode and "too few draws" in out.stderr


@pytest.mark.parametrize("draws", [1, 9])
def test_an_unseeded_answer_with_too_few_draws_does_not_pass_the_check(pytester, draws):
    t = "import numpy as np\ndef test_mean():\n    y = np.random.default_rng().normal({}, 0.1, 50).mean(); assert y > 0\n"
    def record(m, name, *args):
        pytester.makepyfile(test_it=t.format(m))
        pytester.runpytest_subprocess(*RUN, "--moved-out", name, *args)
        return name
    base = [record(1, "a.npz"), record(3, "b.npz"), "--again", record(1, "a_.npz"), "--again-after", record(3, "b_.npz")]
    seeds = [[record(m, f"{n}{i}.npz", "--moved-seed", str(i)) for i in range(1, draws + 1)] for n, m in (("a", 1), ("b", 3))]
    out = subprocess.run([sys.executable, "-m", "moved", *base, "--seeds-before", *seeds[0], "--seeds-after", *seeds[1], "--fail-above", "1"], capture_output=True, text=True, cwd=pytester.path)
    assert "1 that could not be judged" in out.stdout
    assert out.returncode and "too few draws" in out.stderr


def test_a_fixed_answer_counts_as_moved_however_few_draws_got_to_it(pytester):
    t = "import numpy as np\ndef test_both():\n    y = np.random.default_rng(1).normal(1, 0.1, 50).mean(); assert y > 0\n    x = {}; assert x < 9\n"
    _, r = drawn(pytester, t.format(1.0), t.format(3.0), draws=9)
    assert r["level"]["0.001"] == 1 and "x < 9" in r["top"][0]["where"]


@pytest.mark.parametrize("how", DRAW)
def test_another_draw_of_the_same_answer_is_not_a_move(pytester, how):
    t = "import random\nimport numpy as np\ndef test_a():\n    x = {}\n    assert np.allclose(np.mean(x), 1.0, atol=0.5)\n"
    before, same = t.format(DRAW[how].format(1.0)), t.format(DRAW[how].format(1.0).replace("(42", "(43"))
    first, r = drawn(pytester, before, same)
    assert first["level"]["0.001"] == 1 and first["rerun"] == ["test_it.py::test_a"]
    assert r["level"]["0.001"] == 0 and [v for _, v, _ in r["drawn"]] == ["inside"]


def test_a_random_answer_that_really_moves_is_reported(pytester):
    t = "import numpy as np\ndef test_a():\n    x = np.random.default_rng(1).normal({}, 0.1, 50)\n    assert np.allclose(np.mean(x), 1.0, atol=0.9)\n"
    _, r = drawn(pytester, t.format(1.0), t.format(1.3))
    (_, verdict, size), = r["drawn"]
    assert verdict == "moved" and 0.15 < size < 0.3 and r["level"]["0.01"] == 1


def test_a_fixed_answer_that_moves_is_not_called_random(pytester):
    t = "import numpy as np\ndef test_a():\n    np.testing.assert_allclose({}, 1.0, rtol=0.1)\n"
    _, r = drawn(pytester, t.format(1.01), t.format(1.05))
    assert r["drawn"] == [] and r["level"]["0.01"] == 1


HIDDEN = {  # a real change beside a random number, which a check of the whole comparison would miss
    "a fixed answer against a random reference": ("1.0", "1.2", "np.testing.assert_allclose({}, np.random.default_rng(1).normal(1, 0.1), rtol=0.9)"),
    "a fixed answer beside a random one": ("0.1", "0.3", "np.testing.assert_allclose([{}, np.random.default_rng(1).normal(9, 3)], [0, 9], atol=99)"),
    "one of a hundred": ("51.0", "56.0", "y = np.arange(100.0); y[51] = {}; y[7] += np.random.default_rng(1).normal(0, 0.1); np.testing.assert_allclose(y, y)"),
    "half the draws gone": ("1000", "500", "y = np.random.default_rng(1).normal(1, 0.1, {}); np.testing.assert_allclose(y, y)"),
    "a few of the draws now missing": ("9.0", "1.15", "y = np.random.default_rng(1).normal(1, 0.1, 200); y[y > {}] = np.nan; np.testing.assert_allclose(y, y)"),
    "a small move beside a very noisy number": ("1.0", "1.03", "g = np.random.default_rng(1); y = [g.normal({}, 0.003), g.normal(0, 50)]; np.testing.assert_allclose(y, y)"),
    "a little more of a long array": ("100_000", "100_050", "y = np.random.default_rng(1).normal(1, 0.1, {}); np.testing.assert_allclose(y, y)"),
    "all draws missing": ("1.0", "np.nan", "y = {} * np.random.default_rng(1).normal(1, 0.1, 50); np.testing.assert_allclose(y, y)"),
}


@pytest.mark.parametrize("name", HIDDEN)
def test_a_random_neighbour_does_not_hide_a_real_move(pytester, name):
    before, after, line = HIDDEN[name]
    t = "import numpy as np\ndef test_a():\n    " + line + "\n"
    first, r = drawn(pytester, t.format(before), t.format(after))
    assert first["level"]["0.001"] == 1 and r["level"]["0.001"] == 1 and [v for _, v, _ in r["drawn"]] == ["moved"]


def test_a_shifted_seed_changes_nothing_else(pytester):
    pytester.makepyfile(test_it="""
        import copy, pickle, random
        import pytest
        import numpy as np
        from numpy.random import RandomState, default_rng

        def test_types():
            real = np.random.mtrand._rand
            assert isinstance(real, np.random.RandomState) and isinstance(RandomState(1), np.random.RandomState)
            assert not isinstance(1, np.random.RandomState)
            assert isinstance(default_rng(1), np.random.Generator) and default_rng(g := default_rng(1)) is g
            assert isinstance(random.Random(1), random.Random)
            class Mine(random.Random): pass
            assert not isinstance(random.Random(1), Mine) and isinstance(Mine(1), Mine)

        def test_same_seed_same_draw():
            for make in (RandomState, default_rng, random.Random):
                a, b, c = make(3), make(3), make(4)
                f = lambda g: g.random() if hasattr(g, "random") else g.rand()
                x = f(a)
                assert x == f(b) != f(c)
            r = RandomState(5)
            assert pickle.loads(pickle.dumps(r)).rand() == copy.deepcopy(r).rand() == r.rand()
            random.seed("words"), random.seed(None), np.random.seed(None), RandomState(), RandomState([1, 2])
            assert pickle.loads(pickle.dumps(random.Random(3))).random() == random.Random(3).random()
            for name in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
                g = np.random.Generator(getattr(np.random, name)(9))
                assert pickle.loads(pickle.dumps(g)).random() == copy.deepcopy(g).random() == g.random()
            q = np.random.SeedSequence(5)
            assert pickle.loads(pickle.dumps(q)).generate_state(1) == q.generate_state(1)
            assert type(random.Random(3)).__name__ == "Random" and default_rng(2**32 + 1).random() != default_rng(1).random()
            for bad in (-1, 1.5):
                with pytest.raises((ValueError, TypeError)):
                    default_rng(bad)

        class Mine(RandomState):
            def __init__(self, seed, extra):
                super().__init__(seed)
                self.extra = extra

        class Yours(random.Random):
            pass

        def test_a_class_of_your_own():
            assert Yours(42).random() == random.Random(42).random()  # both shifted, or neither
            assert Mine(42, 1).rand() == RandomState(42).rand()
            assert Mine(1, 2).extra == 2 and 0 <= Mine(1, 2).rand() < 1
    """)
    pytester.runpytest_subprocess(*RUN, "--moved-out", "a.npz").assert_outcomes(passed=3)
    pytester.runpytest_subprocess(*RUN, "--moved-out", "b.npz", "--moved-seed", "3").assert_outcomes(passed=3)


def test_every_way_to_give_numpy_a_seed_is_shifted(pytester):
    pytester.makeconftest("import numpy as np\nfrom numpy.random import default_rng\ndef early():\n    return default_rng(42).random()\n")
    pytester.makepyfile(test_it="""
        import numpy as np
        import pytest
        from conftest import early
        G = np.random.Generator
        MAKE = [early] + [lambda c=c: G(getattr(np.random, c)(42)).random() for c in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64")] + [
            lambda: np.random.default_rng(np.random.SeedSequence(42)).random(), lambda: np.random.default_rng([4, 2]).random(),
            lambda: np.random.default_rng(seed=42).random(), lambda: np.random.RandomState(seed=42).rand()]

        @pytest.mark.parametrize("i", range(len(MAKE)))
        def test_a(i):
            assert MAKE[i]() == MAKE[i]() < 2
    """)
    for name, more in (("a.npz", ()), ("b.npz", ("--moved-seed", "1"))):
        pytester.runpytest_subprocess(*RUN, "--moved-out", name, *more).assert_outcomes(passed=10)
    out = subprocess.run([sys.executable, "-m", "moved", "a.npz", "b.npz", "--json"], capture_output=True, text=True, cwd=pytester.path, check=True).stdout
    assert json.loads(out)["level"]["0.001"] == 10
