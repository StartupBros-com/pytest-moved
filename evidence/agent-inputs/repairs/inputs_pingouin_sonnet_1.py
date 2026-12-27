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


import warnings

import pandas as pd
import pingouin as pg


def keep_table(df):
    """String tables (rcorr, ptests): encode every cell as a number and keep the labels' shape."""
    def code(v):
        if not isinstance(v, str):
            return -888888.0 if pd.isna(v) else float(v)
        if v == "-":
            return -999999.0
        if v == "nan":
            return -777777.0
        try:
            return float(v)
        except ValueError:
            return 1000.0 + len(v) + sum(map(ord, v)) / 1e5
    keep(np.array([[code(v) for v in row] for row in df.to_numpy(dtype=object)]))
    keep(np.array(df.shape))
    # text width of every cell, so that a change in formatting shows as well
    keep(np.array([[len(v) if isinstance(v, str) else -1 for v in row] for row in df.to_numpy(dtype=object)]))


def frame(seed=1, n=40, k=4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, k))
    x[:, 1] += 0.6 * x[:, 0]
    if k > 2:
        x[:, 2] += 0.35 * x[:, 0]
    return pd.DataFrame(x, columns=list("ABCDEFGH")[:k])


def test_rcorr_default_n_and_padjust_each_method():
    df = frame()
    keep_table(df.rcorr())
    keep_table(df.rcorr(upper="n"))
    keep_table(df.rcorr(stars=False, decimals=8))
    df = frame(2, 30, 5)
    for m in ["none", "bonf", "sidak", "holm", "fdr_bh", "fdr_by"]:
        keep_table(df.rcorr(padjust=m, stars=False, decimals=6))
    keep_table(df.rcorr(method="spearman", padjust="holm"))


def test_rcorr_missing_constant_text_columns():
    df = frame(3, 25, 4)
    df.iloc[[1, 4, 9], 2] = np.nan
    df["const"] = 1.0
    df["txt"] = "a"
    df["int"] = np.arange(25) % 4
    df["flag"] = df["int"] > 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep_table(df.rcorr(stars=False))
        keep_table(df.rcorr(upper="n"))
        keep_table(df.rcorr(padjust="fdr_bh", stars=False))
        keep_table(df.rcorr(padjust="bonf"))


def test_ptests_independent_paired_missing_constant_identical():
    df = frame(5, 30, 4) + np.array([0, 0.5, 1.0, 0])
    keep_table(df.ptests())
    keep_table(df.ptests(paired=True, stars=False, decimals=6))
    df = frame(7, 15, 3)
    df.iloc[[0, 3], 0] = np.nan
    df["D"] = df["C"]
    df["E"] = 2.0
    df["F"] = 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep_table(df.ptests(stars=False))
        keep_table(df.ptests(paired=True, padjust="bonf", stars=False))
        keep_table(df.ptests(alternative="less", equal_var=False, decimals=2))


def test_ptests_padjust_each_method():
    df = frame(6, 20, 5) + np.array([0, 0.3, 0.8, -0.4, 0.1])
    for m in ["none", "bonf", "sidak", "holm", "fdr_bh", "fdr_by"]:
        keep_table(df.ptests(padjust=m, stars=False, decimals=6))
    keep_table(df.ptests(paired=True, padjust="holm"))


def rm_long(seed, na=3, nb=4, ns=10, labels_a=None, labels_b=None):
    rng = np.random.default_rng(seed)
    la = labels_a or ["a%d" % i for i in range(na)]
    lb = labels_b or ["b%d" % i for i in range(nb)]
    rows = []
    for s in range(ns):
        base = rng.normal()
        for i, a in enumerate(la):
            for j, b in enumerate(lb):
                rows.append((s, a, b, base + 0.3 * i + 0.2 * j * (i + 1) + rng.normal() * (1 + 0.4 * j)))
    return pd.DataFrame(rows, columns=["S", "A", "B", "Y"])


def wide(values, la, lb, names=("A", "B")):
    return pd.DataFrame(values, columns=pd.MultiIndex.from_product([la, lb], names=list(names)))


def sph(data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c in ["gg", "hf", "lb"]:
            keep(pg.epsilon(data, correction=c, **kw))
        for m in ["mauchly", "jns"]:
            out = pg.sphericity(data, method=m, **kw)
            for v in out:
                keep(np.nan if v is None else v)


def test_epsilon_sphericity_long_two_within_2xk_and_kx2():
    sph(rm_long(10, 2, 4), dv="Y", subject="S", within=["A", "B"])
    sph(rm_long(11, 5, 2), dv="Y", subject="S", within=["A", "B"])
    sph(rm_long(12, 2, 2), dv="Y", subject="S", within=["A", "B"])


def test_epsilon_sphericity_wide_multiindex_unsorted_and_categorical_labels():
    rng = np.random.default_rng(13)
    v = rng.normal(size=(12, 8)) * np.arange(1, 9)
    sph(wide(v, ["z", "a"], ["q", "c", "m", "b"]))
    cat = pd.CategoricalIndex(["hi", "lo"], categories=["lo", "hi"], ordered=True)
    catb = pd.CategoricalIndex(["w", "x", "y", "z"], categories=["z", "y", "x", "w"], ordered=True)
    sph(wide(v, cat, catb))
    sph(wide(v, [2, 1], [10, 9, 100, 1]))


def test_epsilon_sphericity_wide_missing_values():
    rng = np.random.default_rng(14)
    v = rng.normal(size=(12, 8))
    v[2, 1] = np.nan
    v[5, 6] = np.nan
    sph(wide(v, ["a", "b"], ["c", "d", "e", "f"]))


def test_epsilon_sphericity_wide_mixed_and_nullable_dtypes():
    rng = np.random.default_rng(15)
    df = wide(rng.integers(0, 50, size=(11, 6)), ["a", "b"], ["c", "d", "e"])
    sph(df)
    mixed = df.copy()
    mixed[("a", "c")] = mixed[("a", "c")].astype("float32") + np.float32(0.1)
    mixed[("b", "d")] = mixed[("b", "d")] + 0.123456789
    sph(mixed)
    sph(df.astype("Int64"))
    sph(df.astype("float32") / 7)


def test_epsilon_sphericity_wide_uint8_and_int8_data():
    rng = np.random.default_rng(16)
    df = wide(rng.integers(0, 255, size=(14, 8)).astype("uint8"), ["pre", "post"], list("cdef"))
    sph(df)
    rng = np.random.default_rng(17)
    df = wide(rng.integers(-128, 127, size=(14, 8)).astype("int8"), ["pre", "post"], list("cdef"))
    sph(df)


def test_rm_anova_two_within_2xk():
    for a, b in [(2, 4), (3, 2), (2, 2)]:
        df = rm_long(20 + a * b, a, b)
        for es in ["ng2", "np2", "n2"]:
            keep(pg.rm_anova(data=df, dv="Y", subject="S", within=["A", "B"], correction=True, effsize=es,
                             detailed=True))


def test_friedman_ties_wide_and_long():
    rng = np.random.default_rng(40)
    for k, hi in [(3, 3), (5, 4), (4, 100), (2, 2)]:
        df = pd.DataFrame(rng.integers(0, hi, size=(15, k)), columns=list("abcde")[:k])
        keep(pg.friedman(df))
        keep(pg.friedman(df, method="f"))
    long = df.reset_index().melt(id_vars="index")
    keep(pg.friedman(data=long, dv="value", within="variable", subject="index"))


def test_friedman_all_tied_rows_floats_infinities_large_ints():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        same = pd.DataFrame(np.ones((6, 3)), columns=list("abc"))
        keep(pg.friedman(same))
        half = pd.DataFrame([[1, 1, 1], [2, 2, 2], [1, 2, 3], [3, 1, 2], [0.0, -0.0, 1]], columns=list("abc"))
        keep(pg.friedman(half))
        keep(pg.friedman(half, method="f"))
        inf = pd.DataFrame([[np.inf, np.inf, 1], [1, -np.inf, -np.inf], [1, 2, 3], [3, 2, np.nan], [2, 2, 1]],
                           columns=list("abc"))
        keep(pg.friedman(inf))
        big = 2**60
        keep(pg.friedman(pd.DataFrame([[big, big + 1, big + 2]] * 3 + [[1, 3, 2]], columns=list("abc"))))


def anova_data(seed):
    rng = np.random.default_rng(seed)
    n = 48
    df = pd.DataFrame({"g": rng.choice(["x", "y", "z"], n), "h": rng.choice(["u", "v"], n),
                       "i": rng.choice(["s", "t"], n), "c": rng.normal(size=n), "c2": rng.normal(size=n)})
    df["y"] = rng.normal(size=n) + (df["g"] == "y") + 0.5 * df["c"]
    return df


def test_ancova_n2_and_np2():
    df = anova_data(51)
    for es in ["n2", "np2"]:
        keep(pg.ancova(data=df, dv="y", between="g", covar="c", effsize=es))
        keep(pg.ancova(data=df, dv="y", between="g", covar=["c", "c2"], effsize=es))


def test_power_ttest_ordinary_all_unknowns():
    for alt in ["two-sided", "greater", "less"]:
        d = -0.5 if alt == "less" else 0.5
        for c in ["two-samples", "paired", "one-sample"]:
            keep(pg.power_ttest(d=d, n=20, contrast=c, alternative=alt))
        keep(pg.power_ttest(d=d, power=0.8, alternative=alt))
        keep(pg.power_ttest(n=30, power=0.8, alternative=alt))
        keep(pg.power_ttest(d=d, n=20, power=0.8, alpha=None, alternative=alt))


def test_power_ttest_large_n_and_d():
    for alt in ["two-sided", "greater", "less"]:
        sign = -1 if alt == "less" else 1
        for d in [0.05, 0.5, 1, 2, 5, 10, 50]:
            for n in [3, 50, 200, 1000, 5000, 100000, 10000000]:
                keep(pg.power_ttest(d=sign * d, n=n, alternative=alt))


def test_power_ttest_wrong_direction_and_zero_d():
    for alt, d in [("less", 0.5), ("less", 2), ("less", 8), ("greater", -0.5), ("greater", -2), ("greater", -8),
                   ("two-sided", 0.0), ("less", 0.0)]:
        for n in [2.5, 5, 40, 500, 10000]:
            keep(pg.power_ttest(d=d, n=n, alternative=alt))
            keep(pg.power_ttest(d=d, n=n, alternative=alt, alpha=1e-8))


def test_power_ttest_solve_n_d_alpha_extremes():
    for alt in ["two-sided", "less"]:
        s = -1 if alt == "less" else 1
        for d in [0.001, 0.01, 1.5, 3, 8]:
            keep(pg.power_ttest(d=s * d, power=0.99, alternative=alt))
        for n in [3, 1000, 1000000]:
            keep(pg.power_ttest(n=n, power=0.999, alternative=alt))
            keep(pg.power_ttest(n=n, power=0.06, alpha=1e-6, alternative=alt))
        for d, n in [(0.1, 10), (2, 100), (1, 5000)]:
            keep(pg.power_ttest(d=s * d, n=n, power=0.9, alpha=None, alternative=alt))


def test_power_ttest2n_grid_and_solving():
    for alt in ["two-sided", "greater", "less"]:
        s = -1 if alt == "less" else 1
        for nx, ny in [(20, 15), (2, 3), (500, 700), (5000, 20), (100000, 100000)]:
            for d in [0.01, 0.5, 3, 12]:
                keep(pg.power_ttest2n(nx, ny, d=s * d, alternative=alt))
                keep(pg.power_ttest2n(nx, ny, d=-s * d, alternative=alt))
            keep(pg.power_ttest2n(nx, ny, power=0.8, alternative=alt))
            keep(pg.power_ttest2n(nx, ny, d=s * 0.4, power=0.8, alpha=None, alternative=alt))


def test_ttest_power_column_large_effects():
    rng = np.random.default_rng(60)
    for n, shift in [(20, 0.5), (300, 3), (2000, 1), (5000, 0.01)]:
        x = rng.normal(size=n) + shift
        y = rng.normal(size=n)
        for alt in ["two-sided", "less", "greater"]:
            keep(pg.ttest(x, y, alternative=alt))
        keep(pg.ttest(x, y[: n // 2 + 3]))
        keep(pg.ttest(x, 0))


def logit_data(seed=70, n=80):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)) * [1, 3, 0.5], columns=["u", "v", "w"])
    y = (rng.random(n) < 1 / (1 + np.exp(-(0.3 + X["u"] - 0.4 * X["v"])))).astype(int)
    return X, y


def logit(**kw):
    X, y = logit_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            keep(pg.logistic_regression(X, y, **kw))
        except Exception as e:
            keep(-1000 - len(type(e).__name__))


def test_logistic_regression_defaults_solvers_and_C_without_penalty():
    logit()
    logit(fit_intercept=False)
    logit(solver="lbfgs", max_iter=1000)
    logit(solver="sag", max_iter=10000, random_state=42)
    logit(class_weight="balanced")
    logit(penalty=None, tol=1e-10)
    logit(multi_class="auto")
    logit(multi_class="ovr")
    logit(C=0.01)
    logit(C=1.0)
    logit(C=np.inf)


def test_logistic_regression_penalties():
    logit(penalty="l2")
    logit(penalty="l2", C=0.05)
    logit(penalty="l1", C=0.2, solver="liblinear", random_state=0)
    logit(penalty="l1", solver="saga", max_iter=5000, random_state=0)
    logit(penalty="elasticnet", solver="saga", l1_ratio=0.4, C=0.3, max_iter=5000, random_state=0)
    logit(l1_ratio=0.5)
    logit(penalty="none")


def test_mediation_analysis_binary_mediator():
    X, y = logit_data(71, 70)
    rng = np.random.default_rng(72)
    df = pd.DataFrame({"x": X["u"], "m": y, "cov": X["w"], "y": 0.8 * y + 0.2 * X["u"] + rng.normal(size=70)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep(pg.mediation_analysis(data=df, x="x", m="m", y="y", n_boot=40, seed=1))
        keep(pg.mediation_analysis(data=df, x="x", m="m", y="y", covar="cov", n_boot=30, seed=1,
                                   logreg_kwargs=dict(C=0.1)))
        keep(pg.mediation_analysis(data=df, x="x", m="m", y="y", n_boot=30, seed=1,
                                   logreg_kwargs=dict(penalty="l2", C=0.5)))


def wil(x, y=None, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for alt in ["two-sided", "greater", "less"]:
            np.random.seed(0)
            keep(pg.wilcoxon(x, y, alternative=alt, **kw))


def test_wilcoxon_small_with_ties_zeros_and_zero_methods():
    x = np.array([1, 2, 3, 4, 5, 6, 7, 8.0])
    y = np.array([2, 1, 4, 3, 7, 4, 9, 6.0])
    wil(x, y)
    wil(x - y)
    wil(x, y, correction=False)
    x = np.array([5, 7, 3, 9, 6, 8, 4, 10, 12, 11.0])
    y = np.array([5, 6, 3, 7, 9, 4, 4, 5, 6, 4.0])
    wil(x, y)
    wil(x, y, zero_method="pratt")
    wil(x - y, zero_method="zsplit")


def test_wilcoxon_around_n13_and_n50_with_ties_zeros_na():
    rng = np.random.default_rng(80)
    for n in [13, 14, 30, 50, 51, 120]:
        x = rng.integers(0, 12, n).astype(float)
        y = rng.integers(0, 10, n).astype(float)
        wil(x, y)
        wil(rng.normal(0.3, 1, n))
    x = rng.normal(size=52)
    x[[1, 2]] = np.nan
    wil(x, rng.normal(size=52))


def test_wilcoxon_method_given_and_float32():
    rng = np.random.default_rng(81)
    x = rng.normal(size=12).astype("float32")
    y = rng.normal(size=12).astype("float32")
    wil(x, y)
    for m in ["auto", "exact", "approx"]:
        wil(x, y, method=m)
    wil(np.round(x), np.round(y), method="auto")


def test_pairwise_tests_nonparametric_small_ties():
    rng = np.random.default_rng(82)
    df = pd.DataFrame({"S": np.repeat(np.arange(9), 3), "T": np.tile(list("abc"), 9),
                       "Y": rng.integers(0, 5, 27).astype(float)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep(pg.pairwise_tests(data=df, dv="Y", within="T", subject="S", parametric=False, padjust="holm"))


def skp(x, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ct in ["spearman", "pearson"]:
            try:
                r, p, out = pg.correlation.skipped(x, y, corr_type=ct)
                keep(r)
                keep(p)
                keep(out)
            except Exception as e:
                keep(-1000 - len(type(e).__name__))


def test_skipped_many_sample_sizes_clean_and_contaminated():
    for i, n in enumerate([6, 8, 10, 15, 20, 30, 50, 100, 250]):
        rng = np.random.default_rng(90 + i)
        x = rng.normal(size=n)
        y = 0.5 * x + rng.normal(size=n)
        skp(x, y)
        x[: max(1, n // 8)] += 6
        y[: max(1, n // 8)] -= 5
        skp(x, y)


def test_skipped_heavy_tails_and_skew():
    for seed in range(8):
        rng = np.random.default_rng(200 + seed)
        x = rng.standard_t(2, 35)
        skp(x, x + rng.standard_t(2, 35))
        e = rng.exponential(size=25)
        skp(e, rng.lognormal(size=25) + e)


def test_skipped_discrete_collinear_and_degenerate():
    rng = np.random.default_rng(300)
    x = rng.integers(1, 6, 40).astype(float)
    skp(x, rng.integers(1, 6, 40).astype(float))
    z = np.arange(20.0)
    skp(z, 2 * z + 1)
    w = z.copy()
    w[-1] = 100
    skp(z, w)
    half = np.r_[np.zeros(15), rng.normal(size=10)]
    skp(half, rng.normal(size=25))
    skp(1e6 * rng.normal(size=20), 1e-6 * rng.normal(size=20))


def test_corr_and_pairwise_corr_skipped():
    df = frame(91, 45, 3)
    df.iloc[:4, 0] += 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep(pg.corr(df["A"], df["B"], method="skipped"))
        keep(pg.corr(df["A"], df["C"], method="skipped", alternative="greater"))
        keep(df.pairwise_corr(method="skipped"))
