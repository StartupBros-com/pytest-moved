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
from scipy import stats as st


@contextlib.contextmanager
def opts(**kw):
    old = pg.options.copy()
    pg.options.update({k.replace("__", "."): v for k, v in kw.items()})
    try:
        yield
    finally:
        pg.options.clear()
        pg.options.update(old)


def _cell(v):
    if isinstance(v, (np.ndarray, list, tuple)):
        return float(np.sum(v))
    if v == "-":
        return -999.0
    if isinstance(v, str) and v and set(v) == {"*"}:
        return 1000.0 + len(v)
    if v == "":
        return 1000.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def keep_all(df):
    """Numeric columns as they are, plus every column (also str/object ones) read as numbers."""
    keep(df)
    keep(df.shape)
    for c in df.columns:
        keep([_cell(v) for v in df[c]])


def long_mixed(seed=1, n=16, nan=False):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n):
        g = "ctl" if s < n // 2 else "trt"
        base = rng.normal()
        for i, t in enumerate(["t1", "t2", "t3"]):
            for j, c in enumerate(["x", "y"]):
                rows.append((s, g, t, c, base + 0.4 * i + 0.3 * j + (g == "trt") * 0.5 + rng.normal()))
    df = pd.DataFrame(rows, columns=["id", "group", "time", "cond", "val"])
    if nan:
        df.loc[[3, 20, 41], "val"] = np.nan
    return df


def wide(seed=3, n=30):
    rng = np.random.default_rng(seed)
    X = rng.multivariate_normal([0, 0.2, 0.5, 0.1], 0.6 * np.eye(4) + 0.4, size=n)
    return pd.DataFrame(X, columns=["a", "b", "c", "d"])


def test_multicomp_all_methods_float32_and_out_of_range_and_nan():
    p32 = np.array([0.001, 0.0123, 0.02, 0.04, 0.3, np.nan, 1e-8], dtype=np.float32)
    odd = [0.01, 1.5, 0.2]
    for m in ["bonf", "holm", "sidak", "fdr_bh", "fdr_by", "none"]:
        for p in [p32, [0.01, 0.2, 0.3] if m.startswith("fdr") else odd, p32[:4].reshape(2, 2), [np.nan, np.nan], [0.02, 0.02, 0.5], p32.astype(np.float16)]:
            rej, corr = pg.multicomp(p, method=m)
            keep(rej)
            keep(corr)
            keep(np.asarray(corr).dtype.itemsize)


def test_pairwise_tests_simple_within_and_between_default_and_numeric_levels():
    df = long_mixed()
    keep_all(pg.pairwise_tests(data=df, dv="val", within="time", subject="id", padjust="holm", return_desc=True))
    keep_all(pg.pairwise_tests(data=df, dv="val", between="group"))
    df["lvl"] = df["time"].map({"t1": 1, "t2": 2, "t3": 10})
    keep_all(pg.pairwise_tests(data=df, dv="val", within="lvl", subject="id", parametric=False, padjust="bonf"))


def test_pairwise_tests_simple_with_round_option_and_padjust():
    df = long_mixed()
    with opts(round=2):
        keep_all(pg.pairwise_tests(data=df, dv="val", within="time", subject="id", padjust="bonf"))
        keep_all(pg.pairwise_tests(data=df, dv="val", within="time", subject="id", padjust="holm", parametric=False))
    with opts(round__column__p_val=1, round__column__dof=0):
        keep_all(pg.pairwise_tests(data=df, dv="val", within="time", subject="id", padjust="sidak"))


def test_pairwise_tests_mixed_both_orders_marginal():
    for nan in [False, True]:
        df = long_mixed(nan=nan)
        for wf in [True, False]:
            for marg in [True, False]:
                keep_all(pg.pairwise_tests(data=df, dv="val", within="time", between="group", subject="id",
                                           within_first=wf, marginal=marg, padjust="fdr_bh", return_desc=True,
                                           nan_policy="pairwise" if nan else "listwise"))


def test_pairwise_tests_two_within_and_two_between():
    df = long_mixed(nan=True)
    for np_ in ["listwise", "pairwise"]:
        keep_all(pg.pairwise_tests(data=df, dv="val", within=["time", "cond"], subject="id",
                                   nan_policy=np_, padjust="holm"))
    keep_all(pg.pairwise_tests(data=df, dv="val", between=["group", "cond"], parametric=False, padjust="bonf"))
    keep_all(pg.pairwise_tests(data=df, dv="val", within=["cond", "time"], subject="id", parametric=False,
                               alternative="greater", interaction=True))


def test_pairwise_tests_mixed_with_round_3():
    df = long_mixed()
    with opts(round=2):
        keep_all(pg.pairwise_tests(data=df, dv="val", within="time", between="group", subject="id", padjust="bonf"))
        keep_all(pg.pairwise_tests(data=df, dv="val", within=["time", "cond"], subject="id", padjust="holm"))


def test_pairwise_tests_without_bf_format():
    df = long_mixed()
    with opts(round__column__BF10=None):
        keep_all(pg.pairwise_tests(data=df, dv="val", within="time", subject="id"))


def test_pairwise_tests_constant_values_and_huge_effect():
    df = pd.DataFrame({"g": np.repeat(["a", "b", "c"], 8), "v": np.r_[np.ones(8), np.ones(8), np.arange(8) + 100.0]})
    keep_all(pg.pairwise_tests(data=df, dv="v", between="g", padjust="holm"))
    keep_all(pg.pairwise_tests(data=df[df.g != "c"], dv="v", between="g"))


def test_pairwise_tukey_gameshowell_ordinary_categorical_nan_values_and_rounding():
    df = long_mixed(nan=True)
    df["g3"] = pd.Categorical(df["time"], categories=["t3", "t1", "t2", "unused"])
    for f in [pg.pairwise_tukey, pg.pairwise_gameshowell]:
        keep_all(f(data=df, dv="val", between="time"))
        keep_all(f(data=df, dv="val", between="g3", effsize="cohen"))
    with opts(round__column__MS=0):
        keep_all(pg.pairwise_tukey(data=long_mixed(), dv="val", between="time"))


def test_pairwise_corr_columns_variants():
    df = wide()
    df.iloc[[2, 7], 1] = np.nan
    cols = [["a", "b"]]
    keep_all(pg.pairwise_corr(df, columns=cols, padjust="holm"))
    keep(len(cols))
    for columns in [None, "a", ["a", "b", "c"], [["a"], ["c", "d"]], [["a", "b"], "all"]]:
        for nanp in ["listwise", "pairwise"]:
            keep_all(pg.pairwise_corr(df, columns=columns, nan_policy=nanp, padjust="bonf"))
    keep_all(pg.pairwise_corr(df, columns=["a", "b"], covar=["c"]))


def test_pairwise_corr_methods_constant_and_multiindex():
    df = wide()
    df.iloc[0, 0] = 9.0
    for m in ["spearman", "kendall", "bicor", "percbend", "shepherd", "skipped"]:
        keep_all(pg.pairwise_corr(df[["a", "b", "c"]], method=m, padjust="fdr_bh", alternative="greater"))
    df["k"] = 1.0
    df["k2"] = 2.0
    m = wide()
    m.columns = pd.MultiIndex.from_tuples([("p", "a"), ("p", "b"), ("q", "c"), ("q", "d")])
    keep_all(pg.pairwise_corr(m, padjust="holm")[["n", "r", "p_unc", "p_corr", "power", "BF10"]])
    keep_all(pg.pairwise_corr(m, columns=[[("p", "a")], [("q", "c"), ("q", "d")]])[["r", "p_unc"]])


def test_pairwise_corr_with_round_options():
    df = wide()
    with opts(round=2):
        keep_all(pg.pairwise_corr(df, padjust="bonf"))
    with opts(round__column__r=1, round__column__p_val=2, round__row__pearson=1):
        keep_all(pg.pairwise_corr(df, padjust="holm"))


def test_ptests_variants_with_reordered_stars_and_float32():
    df = wide()
    df.iloc[[1, 5, 9], 2] = np.nan
    for paired in [False, True]:
        keep_all(pg.ptests(df, paired=paired, decimals=10, stars=False))
        keep_all(pg.ptests(df, paired=paired, padjust="holm", pval_stars={0.5: "*", 0.05: "**", 0.001: "***"}))
    keep_all(pg.ptests(df, equal_var=False, trim=0.1, decimals=8, stars=False))
    keep_all(pg.ptests(df.astype(np.float32), decimals=10, stars=False))
    keep_all(pg.ptests(df.astype(np.float32), paired=True, decimals=10))


def test_ptests_permutation_and_constant_columns():
    df = wide(n=14)
    keep_all(pg.ptests(df, stars=False, decimals=5,
                       method=st.PermutationMethod(n_resamples=199, rng=np.random.default_rng(5))))
    df["k"] = 1.0
    df["e"] = np.nan
    df["k2"] = 1.0
    keep_all(pg.ptests(df, stars=False))
    keep_all(pg.ptests(df, paired=True))
    keep_all(pg.rcorr(wide(), stars=False, decimals=5, padjust="holm"))
    keep_all(pg.rcorr(df[["a", "b", "k"]], upper="n"))


def test_rm_corr_and_icc_with_column_rounding():
    df = long_mixed()
    df["cov"] = df["val"] * 0.5 + np.random.default_rng(2).normal(size=len(df))
    icc = df[df.cond == "x"]
    keep_all(pg.rm_corr(df, x="val", y="cov", subject="id"))
    keep_all(pg.intraclass_corr(icc, targets="id", raters="time", ratings="val"))
    with opts(round__column__SS=0, round__column__MS=0, round__column__DF=-1, round__column__np2=1):
        keep_all(pg.rm_corr(df, x="val", y="cov", subject="id"))
        keep_all(pg.intraclass_corr(icc, targets="id", raters="time", ratings="val"))


def test_mediation_and_tost_with_rounding():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"x": rng.normal(size=60)})
    df["m"] = 0.5 * df.x + rng.normal(size=60)
    df["y"] = 0.4 * df.m + rng.normal(size=60)
    x, y = rng.normal(size=25), rng.normal(0.6, 1, size=25)
    keep_all(pg.tost(x, y))
    keep_all(pg.mediation_analysis(data=df, x="x", m="m", y="y", n_boot=100, seed=1))
    with opts(round__column__coef=1, round__column__pval=2, round__column__p_val=1, round__column__dof=0):
        keep_all(pg.mediation_analysis(data=df, x="x", m="m", y="y", n_boot=100, seed=1))
        keep_all(pg.tost(x, y))
        keep_all(pg.tost(x, y, paired=True))
    with opts(round=2):
        keep_all(pg.tost(x, y, correction=True))


def test_linear_regression_with_callable_round_options():
    df = wide()
    for kw in [
        {"round__column__coef": lambda v: int(round(v * 10))},
        {"round__column__T": lambda v: round(v)},
        {"round__row__0": lambda v: v if isinstance(v, str) else int(v)},
        {"round__column__pval": lambda v: np.float32(v)},
        {"round__cell__[1]x[se]": lambda v: f"{v:.2f}"},
    ]:
        with opts(**kw):
            keep_all(pg.linear_regression(df[["a", "b", "c"]], df["d"]))


def test_bayesfactor_and_power_and_tests_ordinary_alternatives():
    x, y = np.random.default_rng(8).normal(size=(2, 20))
    for alt in ["two-sided", "greater", "less"]:
        keep(pg.bayesfactor_pearson(0.4, 30, alternative=alt))
        keep_all(pg.ttest(x, y, alternative=alt))
        keep_all(pg.corr(x, y, alternative=alt))
        keep_all(pg.mwu(x, y, alternative=alt))
        keep_all(pg.wilcoxon(x, y, alternative=alt))
        keep(pg.power_ttest(d=0.5, n=20, power=None, alternative=alt))
