"""Inputs for SALib, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
import random

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _same_draws():
    random.seed(0)
    np.random.seed(0)


def keep(value):
    """Hand every number that comes back to the plugin. It can't fail because an answer is wrong."""
    if hasattr(value, "select_dtypes"):
        value = value.select_dtypes(["number", "bool"]).to_numpy(dtype=float)
    value = np.ma.filled(value, np.nan) if isinstance(value, np.ma.MaskedArray) else np.asarray(value)
    value = value if value.dtype.kind == "c" else value.astype(float)
    np.testing.assert_array_equal(value, value)




from SALib import ProblemSpec
from SALib.analyze import hdmr, pawn, rsa, sobol
from SALib.sample import latin, sobol as sobol_sample
from SALib.test_functions import Ishigami
from SALib.util import extract_group_names


def problem(names=("x1", "x2", "x3"), groups=None):
    p = {"num_vars": len(names), "names": list(names), "bounds": [[-np.pi, np.pi]] * len(names)}
    if groups is not None:
        p["groups"] = list(groups)
    return p


def keep_names(names):
    keep(len(names))
    for name in names:
        keep([ord(c) for c in str(name)])
        keep(float(isinstance(name, str)))


def keep_sobol(Si):
    for key in sorted(Si):
        keep(Si[key])


def keep_to_df(Si):
    for df in Si.to_df():
        keep(df)


def constant_AB(N, D, second=True, seed=1):
    """Model output whose A and B rows are all equal; the mixed rows differ."""
    step = 2 * D + 2 if second else D + 2
    Y = np.random.default_rng(seed).standard_normal(N * step)
    Y[0::step] = 5.0
    Y[step - 1 :: step] = 5.0
    return Y


def test_sobol_estimators_on_constant_vectors_and_matrices():
    for shape in [(8,), (8, 5)]:
        A = np.full(shape, 2.0)
        AB = np.arange(np.prod(shape), dtype=float).reshape(shape)
        keep(sobol.first_order(A, AB, A))
        keep(sobol.total_order(A, AB, A))
        keep(sobol.second_order(A, AB, AB, AB, A))


@pytest.mark.parametrize("second", [True, False], ids=["second_order", "first_total_only"])
def test_sobol_analyze_A_and_B_constant(second):
    Si = sobol.analyze(
        problem(), constant_AB(16, 3, second), calc_second_order=second,
        num_resamples=20, keep_resamples=True, seed=3,
    )
    keep_sobol(Si)
    keep_to_df(Si)


@pytest.mark.parametrize("value", [1.0, 0.1, 1234.567], ids=["ones", "tenths", "1234.567"])
def test_sobol_analyze_every_output_identical(value):
    Si = sobol.analyze(problem(), np.full(16 * 8, value), num_resamples=20, seed=3)
    keep_sobol(Si)


def test_sobol_analyze_parallel_A_and_B_constant():
    Si = sobol.analyze(
        problem(), constant_AB(16, 3), num_resamples=20, seed=3,
        parallel=True, n_processors=2,
    )
    keep_sobol(Si)


def test_sobol_analyze_one_differing_row_bootstrap_all_constant():
    N, R = 4, 2
    seed = next(
        s for s in range(1, 1000)
        if np.all(np.random.default_rng(s).integers(N, size=(N, R)) != 0)
    )
    Y = constant_AB(N, 3)
    Y[0] = 9.0
    keep_sobol(sobol.analyze(problem(), Y, num_resamples=R, seed=seed, keep_resamples=True))


def test_sobol_analyze_ishigami_ordinary_serial_and_to_df():
    p = problem()
    Y = Ishigami.evaluate(sobol_sample.sample(p, 64, seed=2))
    Si = sobol.analyze(p, Y, seed=4)
    keep_sobol(Si)
    keep_to_df(Si)


def test_problemspec_sobol_two_outputs_one_constant():
    sp = ProblemSpec({"names": ["a", "b", "c"], "bounds": [[0, 1]] * 3, "outputs": ["y", "z"]})
    sp.sample_sobol(16, seed=2)
    y = sp.samples.sum(axis=1)
    sp.set_results(np.column_stack([y, np.full(y.size, 7.0)]))
    sp.analyze_sobol(num_resamples=20, seed=3)
    for name in ["y", "z"]:
        keep_sobol(sp.analysis[name])


@pytest.mark.parametrize(
    "groups",
    [["g1", "g2", "g1"], [2, 1, 2], [1, "1", "b"], [1, 1.0, 2.5], [True, 1, 0],
     ["a", float("nan"), "nan"], ["a", None, "None"]],
    ids=["strings", "ints", "int_and_str", "int_and_float", "bool_and_int", "nan_and_str", "none_and_str"],
)
def test_extract_group_names_groups(groups):
    names, number = extract_group_names(problem(groups=groups))
    keep_names(names)
    keep(number)


def test_extract_group_names_names_without_groups_ints_and_mixed():
    for names in [[10, 20, 30], [1, "x", 2.5], ["b", "a", "b"]]:
        found, number = extract_group_names(problem(names=names))
        keep_names(found)
        keep(number)


def test_extract_group_names_tuple_group_labels():
    try:
        names, number = extract_group_names(problem(groups=[("a", 1), ("b", 2), ("a", 1)]))
    except ValueError:
        keep(-1.0)
    else:
        keep_names(names)
        keep(number)


@pytest.mark.parametrize(
    "groups", [["g1", "g2", "g1"], [1, "1", "b"]], ids=["strings", "int_and_str"]
)
def test_sobol_sample_and_analyze_with_groups(groups):
    p = problem(groups=groups)
    # The sampler refuses a list mixing 1 and "1", so it gets the labels as text.
    X = sobol_sample.sample(problem(groups=[str(g) for g in groups]), 64, seed=2)
    keep(X)
    Si = sobol.analyze(p, Ishigami.evaluate(X), seed=4)
    keep_sobol(Si)
    try:
        keep_to_df(Si)
    except (ValueError, KeyError, IndexError):
        keep(-1.0)


def lhs(names, groups=None, n=200):
    p = problem(names=names, groups=groups)
    X = np.random.default_rng(8).uniform(-np.pi, np.pi, (n, 3))
    return p, X, Ishigami.evaluate(X)


@pytest.mark.parametrize(
    "groups", [None, ["c", "a", "b"], [1, "1", "b"]], ids=["no_groups", "distinct", "int_and_str"]
)
def test_pawn_and_rsa_analyze_groups(groups):
    p, X, Y = lhs(["x1", "x2", "x3"], groups)
    for run in [lambda: pawn.analyze(p, X, Y, S=5), lambda: rsa.analyze(p, X, Y, bins=5)]:
        try:
            Si = run()
        except (ValueError, IndexError):
            keep(-1.0)
            continue
        keep_names(Si["names"])
        keep(Si.to_df())


def keep_hdmr(Si):
    for key in ["Sa", "Sa_conf", "Sb", "Sb_conf", "S", "S_conf", "select", "ST", "ST_conf",
                "Sa_sum", "Sb_sum", "S_sum", "Sa_sum_conf", "Sb_sum_conf", "S_sum_conf"]:
        keep(Si[key])


@pytest.mark.parametrize(
    "maxorder, K", [(1, 1), (2, 5), (3, 2)], ids=["order1_K1", "order2_K5", "order3_K2"]
)
def test_hdmr_analyze_ishigami(maxorder, K):
    p, X, Y = lhs(["x1", "x2", "x3"], n=300)
    Si = hdmr.analyze(p, X, Y, maxorder=maxorder, K=K, R=300, seed=5)
    keep_hdmr(Si)
    keep(Si.to_df()[0] if isinstance(Si.to_df(), (list, tuple)) else Si.to_df())


@pytest.mark.parametrize("kind", ["constant", "float32", "tiny_variance"])
def test_hdmr_analyze_unusual_outputs(kind):
    p, X, Y = lhs(["x1", "x2", "x3"], n=300)
    Y = {
        "constant": np.full(300, 3.0),
        "float32": Y.astype(np.float32),
        "tiny_variance": 1.0 + 1e-12 * Y,
    }[kind]
    keep_hdmr(hdmr.analyze(p, X, Y, maxorder=2, K=2, R=300, seed=5))
