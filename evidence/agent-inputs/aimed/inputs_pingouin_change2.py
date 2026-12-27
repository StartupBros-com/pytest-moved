"""Inputs for pingouin, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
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




import contextlib

import pandas as pd
import pingouin as pg


@contextlib.contextmanager
def opts(extra):
    old = pg.options.copy()
    pg.options.update(extra)
    try:
        yield
    finally:
        pg.options.clear()
        pg.options.update(old)


def keep_all(df):
    """Numeric columns, the shape, and every other column read as numbers."""
    keep(df)
    keep(df.shape)
    for c in df.columns:
        out = []
        for v in df[c]:
            if isinstance(v, np.ndarray):
                out.append(float(np.sum(v)))
                continue
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                out.append(np.nan)
        keep(out)


def test_bayesfactor_binom_various_k_n_priors():
    for k, n, p, a, b in [(115, 200, 0.5, 1, 1), (0, 10, 0.5, 1, 1), (10, 10, 0.5, 1, 1),
                          (3, 20, 0.2, 0.5, 0.5), (1, 50, 0.01, 0.1, 0.1), (5050, 10000, 0.5, 1, 1),
                          (50500, 100000, 0.5, 1, 1), (900, 1000, 0.9, 200, 20), (20, 40, 0.5, 2000, 2000),
                          (0, 500, 0.001, 0.05, 3)]:
        keep(pg.bayesfactor_binom(k, n, p, a, b))


def test_bayesfactor_pearson_all_methods_and_alternatives():
    keep(pg.bayesfactor_pearson(1.0, 12))
    keep(pg.bayesfactor_pearson(0.95, 500))
    for r, n in [(0.3, 40), (-0.6, 25), (0.8, 60), (0.0, 10), (-0.95, 30)]:
        for alt in ["two-sided", "greater", "less"]:
            keep(pg.bayesfactor_pearson(r, n, alternative=alt))
            keep(pg.bayesfactor_pearson(r, n, alternative=alt, kappa=0.5, method="LY"))
    keep(pg.bayesfactor_pearson(0.4, 50, method="Wetzels"))
    keep(pg.bayesfactor_ttest(2.3, 20, 25, r=1.0))
    keep(pg.bayesfactor_ttest(3.1, 20, 1))


def test_circ_rayleigh_and_vtest_with_nan():
    a = np.random.default_rng(1).vonmises(0.5, 2, size=30)
    a[[2, 9, 11]] = np.nan
    w = np.arange(30) % 3 + 1
    for kw in [{}, {"w": w}, {"w": list(w), "d": 0.3}]:
        keep(pg.circ_rayleigh(a, **kw))
        keep(pg.circ_vtest(a, dir=1.0, **kw))


def test_circ_rayleigh_and_vtest_bin_width_without_weights_and_2d():
    a = np.random.default_rng(2).vonmises(0, 1, size=24)
    keep(pg.circ_rayleigh(a))
    keep(pg.circ_vtest(a, dir=0.2))
    keep(pg.circ_rayleigh(a, d=np.pi / 4))
    keep(pg.circ_vtest(a, d=np.pi / 4))
    a2 = a.reshape(8, 3)
    keep(pg.circ_rayleigh(a2))
    keep(pg.circ_vtest(a2))


def test_circ_functions_angles_outside_standard_ranges():
    for a in [[3.0, 3.5, 4.0, 7.0], [-6.0, -5.5, -4.0, -1.0], [10.0, 11.0, 12.5, 15.0], [-3.0, 0.5, 3.2]]:
        a = np.array(a)
        keep(pg.circ_mean(a))
        keep(pg.circ_r(a))
        keep(pg.circ_rayleigh(a))
        keep(pg.circ_vtest(a))
    two = np.column_stack([np.linspace(-2, 0, 5), np.linspace(3, 4, 5)])
    keep(pg.circ_mean(two))
    keep(pg.circ_r(two))


def test_circ_corrcl_radians_degrees_and_nan():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 2 * np.pi, 40)
    y = np.sin(x) + rng.normal(size=40)
    keep(pg.circ_corrcl(x, y))
    y[4] = np.nan
    keep(pg.circ_corrcl(x - np.pi, y))
    keep(pg.circ_corrcl(np.degrees(x), y))
    keep(pg.convert_angles([0, 6, 12, 23], low=0, high=24))
    keep(pg.convert_angles(np.array([10, 350], dtype=np.int32), positive=True))


def test_chi2_independence_with_missing_values():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"x": rng.integers(0, 2, 60).astype(float), "y": rng.integers(0, 3, 60).astype(float)})
    df["z"] = (df.x + rng.integers(0, 2, 60)).clip(0, 1)
    df.loc[[0, 5, 8, 13, 21], "x"] = np.nan
    for col in ["y", "z"]:
        for corr in [True, False]:
            exp, obs, st = pg.chi2_independence(df, "x", col, correction=corr)
            keep(exp.to_numpy())
            keep(obs.to_numpy())
            keep_all(st)


def test_chi2_independence_yates_small_deviation_and_single_level():
    for cells in [(10, 10, 10, 11), (20, 30, 20, 30), (7, 3, 2, 9)]:
        df = pd.DataFrame({"x": np.repeat([0, 0, 1, 1], cells), "y": np.repeat([0, 1, 0, 1], cells)})
        exp, obs, st = pg.chi2_independence(df, "x", "y")
        keep(obs.to_numpy())
        keep_all(st)
    df = pd.DataFrame({"x": np.ones(20), "y": np.arange(20) % 3})
    exp, obs, st = pg.chi2_independence(df, "x", "y")
    keep(obs.to_numpy())
    keep_all(st)


def test_dichotomous_crosstab_and_mcnemar_value_kinds():
    rng = np.random.default_rng(5)
    a, b = rng.integers(0, 2, 40), rng.integers(0, 2, 40)
    df = pd.DataFrame({
        "i": a, "j": b, "bo": a.astype(bool), "f": b.astype(float),
        "s": np.where(a == 1, "Yes", "no"), "one": np.ones(40, int), "zero": ["absent"] * 40,
        "cat": pd.Categorical(np.where(b == 1, "present", "absent")),
        "mix": pd.Series([True, 0, 1.0, "n"] * 10, dtype=object),
    })
    for x, y in [("i", "j"), ("bo", "f"), ("s", "j"), ("one", "j"), ("i", "zero"), ("cat", "mix")]:
        t = pg.dichotomous_crosstab(df, x, y)
        keep(t.to_numpy())
        keep([float(v) for v in t.index])
        keep([float(v) for v in t.columns])
        obs, st = pg.chi2_mcnemar(df, x, y)
        keep(obs.to_numpy())
        keep_all(st)


def _factorial(seed=6, n=72):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "A": rng.choice(["a1", "a2"], n), "B b": np.tile(["x", "y", "z"], n // 3),
        "C.c": np.tile(["p", "p", "p", "q", "q", "q"], n // 6), "cov1": rng.normal(size=n),
        "cov2": rng.integers(0, 5, n), "flag": rng.integers(0, 2, n).astype(bool),
    })
    df["dv"] = df.cov1 * 0.7 + (df.A == "a2") * 0.6 + rng.normal(size=n)
    return df


def test_anova_three_factors_sum_of_squares_types():
    df = _factorial(n=144)
    for ss in [1, 2, 3]:
        keep_all(pg.anova(data=df, dv="dv", between=["A", "B b", "C.c"], ss_type=ss, effsize="n2"))
    df.loc[[1, 2], "dv"] = np.nan
    keep_all(pg.anova(data=df, dv="dv", between=["C.c", "A", "B b"]))


def test_ancova_one_two_and_bool_covariates():
    df = _factorial()
    for covar in ["cov1", ["cov1", "cov2"], ["flag", "cov1"], ["cov1", "flag"]]:
        res = pg.ancova(data=df, dv="dv", covar=covar, between="B b")
        keep_all(res)
        keep(res.bw_)


def test_rm_corr_with_nan():
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"s": np.repeat(np.arange(8), 5), "x": rng.normal(size=40)})
    df["y"] = df.x * 0.5 + df.s * 0.3 + rng.normal(size=40)
    df.loc[[3, 17], "y"] = np.nan
    keep_all(pg.rm_corr(df, x="x", y="y", subject="s"))


def _leaves(e):
    return [v for part in e for v in _leaves(part)] if isinstance(e, (list, tuple)) else [e]


def test_remove_na_and_flatten_list():
    x = np.array([[1, np.nan, 3], [4, 5, 6], [7, 8, np.nan], [1, 2, 3.0]])
    y = np.arange(12.0).reshape(4, 3)
    y[1, 0] = np.nan
    for axis in ["rows", "columns"]:
        keep(pg.remove_na(x, axis=axis))
        for out in pg.remove_na(x, y, paired=True, axis=axis):
            keep(out)
    for out in pg.remove_na([1, np.nan, 3, 4], [np.nan, 2, 3, 4], paired=True):
        keep(out)
    from pingouin.utils import _flatten_list

    for inc in [False, True]:
        for v in [[1, None, [2, (3, 4)]], [(1, (2, 3)), [4, [(5, 6)]]]]:
            out = _flatten_list(v, include_tuple=inc)
            keep(len(out))
            keep([float(sum(_leaves(e))) for e in out])
            keep([len(_leaves(e)) for e in out])


def test_linear_regression_and_anova_with_integer_round_options():
    df = _factorial()
    for o in [{"round": 3}, {"round": None, "round.column.CI95": None, "round.column.coef": 1},
              {"round": 2, "round.row.0": 4}, {"round.cell.[1]x[se]": 0, "round.row.2": -1}]:
        with opts(o):
            keep_all(pg.linear_regression(df[["cov1", "cov2"]], df["dv"]))
            keep_all(pg.anova(data=df, dv="dv", between=["A", "B b"]))
            x, y = df.dv[:36].to_numpy(), df.dv[36:].to_numpy()
            keep_all(pg.ttest(x, y))


def test_ttest_and_corr_with_type_sensitive_callable_round_option():
    x, y = np.random.default_rng(8).normal(size=(2, 25))
    kind = lambda v: float(np.round(v, 1)) if isinstance(v, np.floating) else v
    with opts({"round.column.T": kind, "round.column.r": kind, "round.column.dof": lambda v: str(v)}):
        keep_all(pg.ttest(x, y))
        keep_all(pg.corr(x, y))
    with opts({"round": 3, "round.column.p_val": lambda v: v * 1000}):
        keep_all(pg.ttest(x, y))
        keep_all(pg.corr(x, y, method="spearman"))
