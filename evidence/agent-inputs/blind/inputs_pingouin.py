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


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
import warnings

import pandas as pd

import pingouin as pg
from pingouin import config, distribution, effsize, nonparametric, regression, utils


def _num(v):
    """Turn one table cell into numbers: text cells hold formatted numbers, stars or labels."""
    if v is None:
        return np.nan
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return float(sum((i + 1) * ord(c) for i, c in enumerate(v)))
    if isinstance(v, (tuple, list)):
        return float(sum((i + 1) * _num(c) for i, c in enumerate(v)))
    return v


def kf(df):
    """keep() every column of a table, including object columns (CI arrays, BF10 text, labels)."""
    keep(df.shape)
    keep([_num(c) for c in df.columns])
    for j in range(df.shape[1]):
        col = df.iloc[:, j]
        if col.dtype.kind in "biufc":
            keep(col.to_numpy(dtype=float, na_value=np.nan))
            continue
        for v in col:
            keep(v if isinstance(v, np.ndarray) else _num(v))


def rng(seed=1):
    return np.random.default_rng(seed)


def xy(n=30, seed=1, slope=0.5):
    g = rng(seed)
    x = g.normal(10, 2, n)
    y = slope * x + g.normal(0, 2, n)
    return x, y


def outlier_xy(n=40, seed=2):
    x, y = xy(n, seed)
    x[:3] = [25, 27, -6]
    y[:3] = [-8, -9, 20]
    return x, y


def multi_df(n=40, seed=3):
    g = rng(seed)
    z = g.normal(size=n)
    w = g.normal(size=n)
    return pd.DataFrame(
        {
            "x": z + g.normal(size=n),
            "y": z + 0.5 * w + g.normal(size=n),
            "z": z,
            "w": w,
            "v": g.integers(0, 5, n),
            "label": ["a", "b"] * (n // 2),
        }
    )


def between_df(sizes=(12, 12, 12), seed=4, means=(0, 0.5, 1.5), sds=(1, 1, 1)):
    g = rng(seed)
    return pd.DataFrame(
        {
            "grp": np.repeat(["g%d" % i for i in range(len(sizes))], sizes),
            "dv": np.concatenate([g.normal(m, s, k) for m, s, k in zip(means, sds, sizes)]),
        }
    )


def two_between(cells, seed=5, levels=(2, 3)):
    g = rng(seed)
    rows = []
    k = 0
    for i in range(levels[0]):
        for j in range(levels[1]):
            for v in g.normal(i * 0.7 + j * 0.3 + i * j * 0.4, 1, cells[k]):
                rows.append((f"a{i}", f"b{j}", v))
            k += 1
    return pd.DataFrame(rows, columns=["A", "B", "dv"])


def within_df(n=12, k=4, seed=6, noise=(1, 1, 1, 1, 1, 1)):
    g = rng(seed)
    subj = g.normal(0, 1.5, n)
    rows = [
        (s, f"t{j}", subj[s] + 0.4 * j + g.normal(0, noise[j]))
        for s in range(n)
        for j in range(k)
    ]
    return pd.DataFrame(rows, columns=["id", "time", "dv"])


def within2_df(n=10, a=2, b=3, seed=7):
    g = rng(seed)
    subj = g.normal(0, 1, n)
    rows = [
        (s, f"a{i}", f"b{j}", subj[s] + 0.5 * i + 0.3 * j + 0.2 * i * j + g.normal(0, 1 + j * 0.5))
        for s in range(n)
        for i in range(a)
        for j in range(b)
    ]
    return pd.DataFrame(rows, columns=["id", "A", "B", "dv"])


def mixed_df(sizes=(8, 8), k=3, seed=8):
    g = rng(seed)
    rows = []
    s = 0
    for gi, size in enumerate(sizes):
        for _ in range(size):
            u = g.normal(0, 1)
            for j in range(k):
                rows.append((s, f"g{gi}", f"t{j}", u + 0.3 * j + 0.5 * gi * j + g.normal(0, 1)))
            s += 1
    return pd.DataFrame(rows, columns=["id", "group", "time", "dv"])


# ---------------------------------------------------------------------------
# bayesian
# ---------------------------------------------------------------------------
def test_bayesfactor_ttest_independent_and_paired():
    keep(pg.bayesfactor_ttest(2.3, 18, 25))
    keep(pg.bayesfactor_ttest(2.3, 18, 18, paired=True))
    keep(pg.bayesfactor_ttest(-1.7, 30))
    keep(pg.bayesfactor_ttest(-1.7, 30, 1, r=1.4))
    keep(pg.bayesfactor_ttest(0, 12, r=0.2))


def test_bayesfactor_ttest_huge_nan_and_inf_t():
    keep(pg.bayesfactor_ttest(40.0, 200, 200))
    keep(pg.bayesfactor_ttest(float("nan"), 20))
    keep(pg.bayesfactor_ttest(float("inf"), 20, 20))


def test_bayesfactor_pearson_ly_kappa():
    for r in [-0.8, 0.0, 0.35]:
        keep(pg.bayesfactor_pearson(r, 25))
        keep(pg.bayesfactor_pearson(r, 25, kappa=0.5))


def test_bayesfactor_pearson_one_sided():
    for r in [-0.45, 0.45]:
        keep(pg.bayesfactor_pearson(r, 40, alternative="greater"))
        keep(pg.bayesfactor_pearson(r, 40, alternative="less", kappa=0.7))


def test_bayesfactor_pearson_wetzels_and_fallback():
    keep(pg.bayesfactor_pearson(0.4, 30, method="wetzels"))
    keep(pg.bayesfactor_pearson(0.4, 30, method="Wetzels", alternative="greater"))
    keep(pg.bayesfactor_pearson(float("nan"), 30))
    keep(pg.bayesfactor_pearson(0.3, 1))
    keep(pg.bayesfactor_pearson(0.3, 3))
    keep(pg.bayesfactor_pearson(0.99, 500))


def test_bayesfactor_binom_priors():
    keep(pg.bayesfactor_binom(14, 20))
    keep(pg.bayesfactor_binom(0, 15, p=0.2, a=2, b=8))
    keep(pg.bayesfactor_binom(15, 15, p=0.9, a=0.5, b=0.5))


# ---------------------------------------------------------------------------
# circular
# ---------------------------------------------------------------------------
def angles(n=25, seed=9, mu=0.8, kappa=2.0):
    return rng(seed).vonmises(mu, kappa, n)


def test_convert_angles_degrees_hours_and_positive():
    a = [0, 45, 180, 270, 360]
    keep(pg.convert_angles(a))
    keep(pg.convert_angles(a, positive=True))
    keep(pg.convert_angles([[0, 6], [12, 23.5]], low=0, high=24))
    keep(pg.convert_angles([-180, -90, 0, 90, 180], low=-180, high=180))
    keep(pg.convert_angles([10, np.nan, 15, 20], low=10, high=20))


def test_circ_axial():
    keep(pg.circ_axial(angles(), 2))
    keep(pg.circ_axial([-3.0, -0.5, 0.2, 3.0], 4))


def test_circ_mean_plain_weighted_and_2d():
    a = angles(24)
    keep(pg.circ_mean(a))
    keep(pg.circ_mean(a, w=rng(10).integers(0, 5, 24)))
    keep(pg.circ_mean(a.reshape(6, 4), axis=1))
    keep(pg.circ_mean(a.reshape(6, 4), axis=None))
    a = angles()
    a[3] = np.nan
    keep(pg.circ_mean(a))


def test_circ_r_weights_binwidth_axis():
    a = angles(24)
    keep(pg.circ_r(a))
    keep(pg.circ_r(a, w=rng(10).integers(1, 5, 24)))
    keep(pg.circ_r(a, d=0.5))
    keep(pg.circ_r(a.reshape(6, 4), axis=1))
    a = angles(12)
    a[[1, 5]] = np.nan
    keep(pg.circ_r(a, w=np.arange(1, 13)))


def test_circ_corrcc_plain_and_uniform():
    x, y = angles(30, 11), angles(30, 11) * 0.5 + angles(30, 12, 0, 4)
    y = np.angle(np.exp(1j * y))
    keep(pg.circ_corrcc(x, y))
    keep(pg.circ_corrcc(x, y, correction_uniform=True))
    g = rng(13)
    x = g.uniform(-np.pi, np.pi, 40)
    y = np.angle(np.exp(1j * (x + g.normal(0, 0.3, 40))))
    x[2] = np.nan
    y[7] = np.nan
    keep(pg.circ_corrcc(x, y, correction_uniform=True))
    keep(pg.circ_corrcc(x, y))


def test_circ_corrcl_with_nan():
    a = angles(30, 14, 0, 0.7)
    y = 2 * np.cos(a) + rng(15).normal(size=30)
    keep(pg.circ_corrcl(a, y))
    y[4] = np.nan
    keep(pg.circ_corrcl(a, y))


def test_circ_rayleigh_plain():
    keep(pg.circ_rayleigh(angles()))
    keep(pg.circ_rayleigh(rng(16).uniform(-np.pi, np.pi, 50)))
    centers = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    counts = [1, 2, 6, 9, 5, 3, 1, 0]
    keep(pg.circ_rayleigh(centers, w=counts))
    keep(pg.circ_rayleigh(centers, w=counts, d=2 * np.pi / 8))


def test_circ_vtest_directions_and_weights():
    a = angles()
    keep(pg.circ_vtest(a))
    keep(pg.circ_vtest(a, dir=0.8))
    keep(pg.circ_vtest(a, dir=np.pi))
    centers = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    keep(pg.circ_vtest(centers, dir=-1.0, w=[1, 2, 6, 9, 5, 3, 1, 0], d=np.pi / 4))


# ---------------------------------------------------------------------------
# contingency
# ---------------------------------------------------------------------------
def cat_df(table):
    rows = [(i, j) for i, row in enumerate(table) for j, c in enumerate(row) for _ in range(c)]
    return pd.DataFrame(rows, columns=["r", "c"])


def keep_chi2(data, **kw):
    exp, obs, stats = pg.chi2_independence(data, "r", "c", **kw)
    keep(exp)
    keep(obs)
    kf(stats)


def test_chi2_independence_2x2_yates():
    keep_chi2(cat_df([[20, 10], [8, 22]]))
    keep_chi2(cat_df([[20, 10], [8, 22]]), correction=False)
    keep_chi2(cat_df([[10, 10], [10, 11]]))


def test_chi2_independence_3x4():
    keep_chi2(cat_df([[10, 12, 7, 9], [6, 15, 11, 8], [14, 5, 9, 13]]))


def test_chi2_independence_low_counts_with_zero_cell():
    keep_chi2(cat_df([[3, 0, 4], [1, 6, 2]]))


def test_chi2_independence_single_row_dof_zero():
    keep_chi2(cat_df([[7, 9, 4]]))


def test_dichotomous_crosstab_strings_and_bools():
    df = pd.DataFrame(
        {"a": ["yes", "No", "Y", "n", "positive", "absent"], "b": [True, False, False, True, True, True]}
    )
    keep(pg.dichotomous_crosstab(df, "a", "b"))


def test_dichotomous_crosstab_one_constant_column():
    df = pd.DataFrame({"a": [0, 1, 0, 1, 1], "b": [1, 1, 1, 1, 1]})
    keep(pg.dichotomous_crosstab(df, "a", "b"))
    keep(pg.dichotomous_crosstab(df, "b", "a"))


def test_chi2_mcnemar_corrected_and_uncorrected():
    df = cat_df([[20, 5], [15, 12]])
    for corr in [True, False]:
        obs, stats = pg.chi2_mcnemar(df, "r", "c", correction=corr)
        keep(obs)
        kf(stats)
    obs, stats = pg.chi2_mcnemar(cat_df([[4, 3], [3, 2]]), "r", "c")
    keep(obs)
    kf(stats)


# ---------------------------------------------------------------------------
# correlation
# ---------------------------------------------------------------------------
def test_corr_pearson_all_alternatives():
    x, y = xy()
    for alt in ["two-sided", "greater", "less"]:
        kf(pg.corr(x, y, alternative=alt))


def test_corr_spearman_kendall_with_nan():
    x, y = xy(seed=17)
    x[2] = np.nan
    y[9] = np.nan
    kf(pg.corr(x, y, method="spearman"))
    kf(pg.corr(x, y, method="kendall"))


def test_corr_kendall_ties_variant_one_sided():
    g = rng(18)
    x = g.integers(0, 4, 30)
    y = x + g.integers(0, 3, 30)
    kf(pg.corr(x, y, method="kendall", variant="c", alternative="greater"))


def test_corr_bicor_c_and_alternative():
    x, y = outlier_xy()
    kf(pg.corr(x, y, method="bicor"))
    kf(pg.corr(x, y, method="bicor", c=5, alternative="less"))
    kf(pg.corr([1, 1, 1, 1, 1, 2, 3], [2, 4, 3, 5, 7, 6, 1], method="bicor"))


def test_corr_percbend():
    x, y = outlier_xy()
    kf(pg.corr(x, y, method="percbend"))
    kf(pg.corr(x, y, method="percbend", beta=0.1, alternative="greater"))


def test_corr_shepherd():
    x, y = outlier_xy()
    kf(pg.corr(x, y, method="shepherd", n_boot=100))


def test_corr_skipped_spearman_and_pearson():
    x, y = outlier_xy()
    kf(pg.corr(x, y, method="skipped"))
    kf(pg.corr(x, y, method="skipped", corr_type="pearson", alternative="greater"))


def test_corr_perfect():
    x = np.arange(10.0)
    kf(pg.corr(x, 2 * x + 1))
    kf(pg.corr(x, -x, method="spearman", alternative="less"))
    kf(pg.corr([1, 2, 3, 4], [2, 1, 4, 3]))


def test_partial_corr_covar_list_and_method():
    df = multi_df()
    kf(pg.partial_corr(df, x="x", y="y", covar=["z", "w"]))
    kf(pg.partial_corr(df, x="x", y="y", covar="z", method="spearman"))


def test_partial_corr_no_covar_and_one_sided():
    df = multi_df()
    kf(pg.partial_corr(df, x="x", y="y", alternative="greater"))
    kf(pg.partial_corr(df, x="x", y="y", covar=["z"], alternative="less"))


def test_partial_corr_semi_partial_x_and_y():
    df = multi_df()
    kf(pg.partial_corr(df, x="x", y="y", x_covar=["z", "w"]))
    kf(df.partial_corr(x="x", y="y", y_covar="z"))
    kf(pg.partial_corr(df, x="x", y="y", y_covar=["z", "v"], method="spearman"))


def test_partial_corr_collinear_covariates_with_nan():
    df = multi_df()
    df["z2"] = 2 * df["z"]
    df.loc[[0, 5], "x"] = np.nan
    kf(pg.partial_corr(df, x="x", y="y", covar=["z", "z2"]))


def test_pcorr_and_collinear_pcorr():
    df = multi_df()
    keep(df.pcorr())
    df["s"] = df["x"] + df["y"]
    keep(df.pcorr())


def test_rcorr_default_and_counts_with_nan():
    df = multi_df()[["x", "y", "z", "w"]]
    df.loc[[1, 2], "w"] = np.nan
    kf(df.drop(columns="w").rcorr())
    kf(df.rcorr(upper="n", method="spearman", decimals=2))


def test_rcorr_padjust_no_stars_and_custom_stars():
    df = multi_df()[["x", "y", "z", "v"]]
    kf(df.rcorr(stars=False, padjust="holm", decimals=4))
    kf(df.rcorr(method="spearman", padjust="bonf", pval_stars={0.01: "##", 0.2: "#"}))


def test_rm_corr():
    g = rng(19)
    subj = np.repeat(np.arange(6), 5)
    x = g.normal(size=30) + subj
    y = -0.6 * x + 2 * subj + g.normal(size=30)
    df = pd.DataFrame({"s": subj, "x": x, "y": y})
    kf(pg.rm_corr(df, x="x", y="y", subject="s"))


def test_rm_corr_unbalanced_with_nan():
    g = rng(20)
    subj = np.repeat(["a", "b", "c", "d"], [3, 7, 5, 4])
    x = g.normal(size=19)
    y = 0.4 * x + g.normal(size=19)
    x[4] = np.nan
    df = pd.DataFrame({"s": subj, "x": x, "y": y})
    kf(pg.rm_corr(df, x="x", y="y", subject="s"))


def test_distance_corr_1d_permutation_alternatives():
    x, y = xy(25)
    for alt in ["greater", "less", "two-sided"]:
        keep(pg.distance_corr(x, y, alternative=alt, n_boot=100, seed=3))


def test_distance_corr_multivariate_no_boot():
    g = rng(21)
    x = g.normal(size=(20, 3))
    y = np.c_[x[:, 0] ** 2, g.normal(size=20)]
    keep(pg.distance_corr(x, y, n_boot=None))
    keep(pg.distance_corr(x, y[:, 0], n_boot=1))


# ---------------------------------------------------------------------------
# distribution
# ---------------------------------------------------------------------------
def test_gzscore_1d_2d_and_masked():
    g = rng(22)
    x = g.lognormal(size=(8, 3))
    keep(pg.gzscore(x[:, 0]))
    keep(pg.gzscore(x, axis=1, ddof=0))
    keep(pg.gzscore(np.ma.masked_greater(x[:, 0], 2.0)))
    x[1, 1] = np.nan
    keep(pg.gzscore(x, nan_policy="omit"))


def test_normality_array_methods():
    x = rng(23).exponential(size=40)
    x[5] = np.nan
    for m in ["shapiro", "normaltest", "jarque_bera"]:
        kf(pg.normality(x, method=m))
    kf(pg.normality(list(rng(24).normal(size=25)), alpha=0.5))


def test_normality_series_and_wide_frame():
    df = multi_df()
    df.loc[[0, 1], "y"] = np.nan
    kf(pg.normality(df["y"]))
    kf(pg.normality(df, method="jarque_bera"))


def test_normality_grouped_with_tiny_group():
    df = between_df((15, 3, 12))
    df.loc[0, "dv"] = np.nan
    kf(pg.normality(df, dv="dv", group="grp"))
    kf(pg.normality(df.iloc[::-1], dv="dv", group="grp", method="normaltest"))


def test_homoscedasticity_long_levene_center_and_bartlett():
    df = between_df((10, 14, 12), sds=(1, 3, 1))
    kf(pg.homoscedasticity(df, dv="dv", group="grp"))
    kf(pg.homoscedasticity(df, dv="dv", group="grp", center="mean"))
    kf(pg.homoscedasticity(df, dv="dv", group="grp", method="bartlett", alpha=0.3))


def test_homoscedasticity_wide_list_dict():
    g = rng(25)
    a, b, c = g.normal(0, 1, 15), g.normal(0, 2, 15), g.normal(0, 1, 15)
    kf(pg.homoscedasticity(pd.DataFrame({"a": a, "b": b, "c": c})))
    kf(pg.homoscedasticity([list(a), b[:9]], method="bartlett"))
    kf(pg.homoscedasticity({"a": a, "c": c[:11]}, center="trimmed"))


def test_anderson_one_and_many_distributions():
    g = rng(26)
    keep(pg.anderson(g.normal(size=50)))
    keep(pg.anderson(g.normal(size=50), g.exponential(size=50), g.uniform(size=50)))
    keep(pg.anderson(g.exponential(size=60), dist="expon"))


def test_epsilon_long_all_corrections():
    df = within_df(noise=(0.3, 1, 2, 3))
    for c in ["gg", "hf", "lb"]:
        keep(pg.epsilon(df, dv="dv", within="time", subject="id", correction=c))
    keep(pg.epsilon(within_df(k=2), dv="dv", within="time", subject="id"))


def test_epsilon_two_way_2x3_and_3x3():
    d = within2_df()
    keep(pg.epsilon(d, dv="dv", within=["A", "B"], subject="id"))
    keep(pg.epsilon(d, dv="dv", within=["B", "A"], subject="id", correction="hf"))
    d = within2_df(a=3, b=3)
    keep(pg.epsilon(d, dv="dv", within=["A", "B"], subject="id"))
    keep(pg.epsilon(d, dv="dv", within=["A", "B"], subject="id", correction="lb"))


def test_epsilon_wide_with_nan_small_n():
    w = pd.DataFrame(rng(27).normal(size=(6, 5)) * [1, 2, 3, 1, 1])
    w.iloc[0, 0] = np.nan
    keep(pg.epsilon(w, correction="hf"))


def keep_spher(res):
    for v in res:
        keep(v)


def test_sphericity_mauchly_and_jns():
    df = within_df(noise=(0.3, 1, 2, 3))
    keep_spher(pg.sphericity(df, dv="dv", within="time", subject="id"))
    keep_spher(pg.sphericity(df, dv="dv", within="time", subject="id", method="jns", alpha=0.2))


def test_sphericity_three_levels_wide():
    w = pd.DataFrame(rng(28).normal(size=(9, 3)) * [1, 1, 3])
    keep_spher(pg.sphericity(w))
    keep_spher(pg.sphericity(w, method="jns"))
    keep_spher(pg.sphericity(pd.DataFrame(rng(29).normal(size=(9, 2)))))


def test_sphericity_two_way_2x3_and_2x2():
    keep_spher(pg.sphericity(within2_df(), dv="dv", within=["A", "B"], subject="id"))
    keep_spher(pg.sphericity(within2_df(b=2), dv="dv", within=["A", "B"], subject="id"))


# ---------------------------------------------------------------------------
# effsize
# ---------------------------------------------------------------------------
def test_compute_esci_pearson_alternatives():
    for alt in ["two-sided", "greater", "less"]:
        keep(pg.compute_esci(0.45, 30, eftype="r", alternative=alt, decimals=5))


def test_compute_esci_cohen_independent_paired_onesample():
    keep(pg.compute_esci(0.6, 20, 35, eftype="cohen", decimals=5))
    keep(pg.compute_esci(0.6, 20, 20, paired=True, eftype="d", confidence=0.9, decimals=5))
    keep(pg.compute_esci(-0.3, 25, 1, eftype="hedges", decimals=5))


def test_compute_bootci_univariate_strings_and_methods():
    x = rng(30).exponential(size=25)
    for func in ["mean", "std", "var"]:
        for method in ["cper", "norm", "per"]:
            keep(pg.compute_bootci(x, func=func, method=method, seed=1, n_boot=300, decimals=5))


def test_compute_bootci_custom_func_return_dist():
    x = rng(31).normal(size=20)
    ci, dist = pg.compute_bootci(x, func=np.median, seed=2, n_boot=200, return_dist=True, confidence=0.8)
    keep(ci)
    keep(dist)


def test_compute_bootci_correlations():
    x, y = xy(20)
    for func in ["pearson", "spearman"]:
        keep(pg.compute_bootci(x, y, func=func, paired=True, seed=3, n_boot=200, decimals=4))


def test_compute_bootci_effect_sizes_unpaired_and_paired():
    g = rng(32)
    x, y = g.normal(1, 1, 18), g.normal(0, 2, 24)
    keep(pg.compute_bootci(x, y, func="cohen", seed=4, n_boot=200, decimals=4))
    keep(pg.compute_bootci(x, y[:18], func="hedges", paired=True, seed=4, n_boot=200, method="percentile"))


def test_compute_bootci_two_sample_custom_unpaired():
    g = rng(33)
    keep(
        pg.compute_bootci(
            g.normal(size=15), g.normal(1, 1, 22), func=lambda a, b: a.mean() - b.mean(),
            seed=5, n_boot=200, method="normal",
        )
    )


def test_convert_effsize_from_cohen_all_outputs():
    for out in ["cohen", "hedges", "pointbiserialr", "eta_square", "odds_ratio", "auc", "none"]:
        keep(pg.convert_effsize(0.7, "cohen", out))
        keep(pg.convert_effsize(0.7, "cohen", out, nx=8, ny=30))


def test_convert_effsize_from_pointbiserial():
    for out in ["cohen", "hedges", "eta_square", "auc", "pointbiserialr"]:
        keep(pg.convert_effsize(-0.4, "pointbiserialr", out, nx=10, ny=12))


def test_compute_effsize_all_types_unpaired():
    g = rng(34)
    x, y = g.normal(1, 1, 12), g.normal(0, 2, 20)
    for e in ["none", "cohen", "hedges", "eta_square", "odds_ratio", "auc", "cles", "pointbiserialr"]:
        keep(pg.compute_effsize(x, y, eftype=e))
    keep(pg.compute_effsize([1, 2, 2, 3, 3], [2, 2, 3, 4], eftype="CLES"))


def test_compute_effsize_paired_with_nan_and_r():
    x, y = xy(20)
    for e in ["cohen", "hedges", "r", "cles"]:
        keep(pg.compute_effsize(x, y, paired=True, eftype=e))
    x[0] = np.nan
    y[1] = np.nan
    keep(pg.compute_effsize(x, y, paired=True))
    keep(pg.compute_effsize(x, y, paired=False))


def test_compute_effsize_one_sample_and_unequal_paired():
    x = rng(35).normal(2, 1, 15)
    keep(pg.compute_effsize(x, 1.5))
    keep(pg.compute_effsize(x, x[:9] + 1, paired=True, eftype="hedges"))


def test_compute_effsize_from_t():
    for e in ["cohen", "hedges", "eta_square", "pointbiserialr"]:
        keep(pg.compute_effsize_from_t(2.4, nx=14, ny=22, eftype=e))
        keep(pg.compute_effsize_from_t(-2.4, N=36, eftype=e))


# ---------------------------------------------------------------------------
# equivalence / multicomp / multivariate
# ---------------------------------------------------------------------------
def test_tost_independent_paired_welch():
    g = rng(36)
    x, y = g.normal(0, 1, 30), g.normal(0.2, 2, 30)
    kf(pg.tost(x, y))
    kf(pg.tost(x, y, bound=0.5, paired=True))
    kf(pg.tost(x, y[:20], bound=0.8, correction=True))
    kf(pg.tost(rng(37).normal(5, 1, 20), 5.2, bound=0.6))


PVALS = [0.001, 0.04, 0.02, 0.8, 0.012, 0.03, 0.2, 0.012]


def keep_multi(p, **kw):
    reject, corr = pg.multicomp(p, **kw)
    keep(reject)
    keep(corr)


def test_multicomp_every_method():
    for m in ["bonf", "holm", "sidak", "fdr_bh", "fdr_by", "none"]:
        keep_multi(PVALS, method=m)
    for m in ["bonferroni", "holm", "fdr"]:
        keep_multi(pd.Series([0.9, 0.6, 0.99, 0.4]), method=m)


def test_multicomp_nan_and_2d():
    p = np.array([[0.001, np.nan, 0.03], [0.04, 0.5, np.nan]])
    for m in ["b", "h", "s", "bh", "by", "none"]:
        keep_multi(p, method=m, alpha=0.1)


def keep_mvn(res):
    keep(res.hz)
    keep(res.pval)
    keep(res.normal)


def test_multivariate_normality_normal_and_skewed():
    g = rng(38)
    keep_mvn(pg.multivariate_normality(g.normal(size=(40, 3))))
    X = g.exponential(size=(40, 2))
    X[3, 0] = np.nan
    keep_mvn(pg.multivariate_normality(X, alpha=0.01))


def test_multivariate_normality_rank_deficient_and_float32():
    x = rng(39).normal(size=(30, 2))
    keep_mvn(pg.multivariate_normality(np.c_[x, x[:, 0] + x[:, 1]]))
    keep_mvn(pg.multivariate_normality(x.astype(np.float32)))


def test_multivariate_ttest_one_sample_zero_and_mu():
    X = rng(40).normal(0.3, 1, size=(20, 3))
    X[2, 1] = np.nan
    kf(pg.multivariate_ttest(X))
    kf(pg.multivariate_ttest(X, [0.3, 0.1, 0.5]))


def test_multivariate_ttest_two_sample_and_paired():
    g = rng(41)
    X, Y = g.normal(0, 1, (18, 3)), g.normal(0.5, 1.5, (25, 3))
    kf(pg.multivariate_ttest(X, Y))
    Y2 = g.normal(0.5, 1, (18, 3))
    X[0, 0] = np.nan
    Y2[1, 2] = np.nan
    kf(pg.multivariate_ttest(X, Y2, paired=True))
    kf(pg.multivariate_ttest(X, Y2))


def test_box_m_equal_and_unequal_sizes_with_nan():
    g = rng(42)
    df = pd.DataFrame(g.normal(size=(45, 3)), columns=["a", "b", "c"])
    df["g"] = np.repeat([1, 2, 3], 15)
    kf(pg.box_m(df, ["a", "b", "c"], "g"))
    df.loc[[0, 1, 20], "a"] = np.nan
    kf(pg.box_m(df, ["a", "b"], "g", alpha=0.5))
    kf(pg.box_m(df.iloc[7:], ["b", "c"], "g"))


# ---------------------------------------------------------------------------
# nonparametric
# ---------------------------------------------------------------------------
def test_mad_variants():
    a = rng(43).normal(size=(6, 5))
    a[1, 2] = np.nan
    keep(pg.mad(a))
    keep(pg.mad(a, axis=1, normalize=False))
    keep(pg.mad(a, axis=None))


def test_madmedianrule():
    keep(pg.madmedianrule([1, 2, 3, 4, 5, 6, 30, -20, 4.5, 3.2]))


def test_mwu_alternatives_ties_nan():
    g = rng(44)
    x = g.integers(0, 8, 15).astype(float)
    y = g.integers(2, 10, 19).astype(float)
    x[0] = np.nan
    for alt in ["two-sided", "greater", "less"]:
        kf(pg.mwu(x, y, alternative=alt))
    x, y = [1.1, 2.3, 3.7, 4.1, 5.9], [2.0, 6.5, 7.2, 8.8, 9.1, 10.4]
    kf(pg.mwu(x, y, method="exact"))
    kf(pg.mwu(x, y, method="asymptotic", use_continuity=False))


def test_wilcoxon_paired_alternatives():
    x, y = xy(18, slope=1.1)
    x[1] = np.nan
    for alt in ["two-sided", "greater", "less"]:
        kf(pg.wilcoxon(x, y, alternative=alt))


def test_wilcoxon_one_sample_with_zeros_and_nan():
    x = [0, 0, 1, -2, 3, 4, -1, 5, 6, np.nan, 2, 7]
    kf(pg.wilcoxon(x))
    kf(pg.wilcoxon(x, alternative="less", correction=False))
    kf(pg.wilcoxon(x, zero_method="pratt", alternative="greater"))


def test_kruskal_ties_nan_unequal():
    df = between_df((8, 13, 10, 6), means=(0, 1, 0, 2), sds=(1, 1, 1, 1))
    kf(pg.kruskal(df, dv="dv", between="grp"))
    df["dv"] = df["dv"].round(0)
    df.loc[[2, 9], "dv"] = np.nan
    kf(pg.kruskal(df, dv="dv", between="grp", detailed=True))


def test_friedman_long_chisq_and_f():
    df = within_df()
    for m in ["chisq", "f"]:
        kf(pg.friedman(df, dv="dv", within="time", subject="id", method=m))


def test_friedman_wide_with_ties_and_nan():
    w = pd.DataFrame(rng(45).integers(1, 6, (14, 4)).astype(float), columns=list("abcd"))
    w.iloc[3, 1] = np.nan
    kf(pg.friedman(w))
    kf(pg.friedman(w, method="f"))


def test_cochran_long_and_wide():
    w = pd.DataFrame((rng(46).random((20, 3)) < [0.3, 0.5, 0.8]).astype(float), columns=list("abc"))
    w.iloc[0, 0] = np.nan
    kf(pg.cochran(w))
    long = w.iloc[1:].reset_index().melt(id_vars="index", var_name="cond", value_name="ok")
    kf(pg.cochran(long, dv="ok", within="cond", subject="index"))


def test_harrelldavis_quantiles_and_axes():
    a = rng(47).normal(size=(5, 8))
    keep(pg.harrelldavis(a[0]))
    keep(pg.harrelldavis(a[0], quantile=[0.1, 0.5, 0.9]))
    keep(pg.harrelldavis(a, quantile=0.25))
    keep(pg.harrelldavis(a, quantile=[0.25, 0.75], axis=0))


# ---------------------------------------------------------------------------
# parametric
# ---------------------------------------------------------------------------
def test_ttest_one_sample_alternatives():
    x = rng(48).normal(5.5, 1, 20)
    for alt in ["two-sided", "greater", "less"]:
        kf(pg.ttest(x, 5, alternative=alt))


def test_ttest_paired_alternatives_nan_confidence():
    x, y = xy(20, slope=1.1)
    x[3] = np.nan
    for alt in ["two-sided", "greater", "less"]:
        kf(pg.ttest(x, y, paired=True, alternative=alt, confidence=0.9))


def test_ttest_equal_n_auto_and_forced_welch():
    g = rng(49)
    x, y = g.normal(0, 1, 20), g.normal(1, 3, 20)
    kf(pg.ttest(x, y))
    kf(pg.ttest(x, y, correction=True, confidence=0.99))
    g = rng(50)
    x, y = g.normal(0, 1, 12), g.normal(1, 3, 27)
    kf(pg.ttest(x, y))
    kf(pg.ttest(x, y, correction=False, r=1.0))
    kf(pg.ttest(x, y, alternative="less"))


def test_ttest_identical_paired_and_unequal_paired():
    x = rng(51).normal(size=10)
    kf(pg.ttest(x, x, paired=True))
    kf(pg.ttest(x, x[:7] * 2 + 1, paired=True))


def test_rm_anova_detailed_and_effsizes():
    df = within_df(noise=(0.3, 1, 2, 3))
    for e in ["ng2", "np2", "n2"]:
        kf(pg.rm_anova(df, dv="dv", within="time", subject="id", detailed=True, effsize=e))


def test_rm_anova_correction_true_false_auto():
    df = within_df(noise=(1, 1, 1, 1))
    for c in [True, False, "auto"]:
        kf(pg.rm_anova(df, dv="dv", within=["time"], subject="id", correction=c))


def test_rm_anova_wide_with_nan_two_levels():
    w = pd.DataFrame(rng(52).normal(size=(12, 3)), columns=list("abc"))
    w.iloc[2, 0] = np.nan
    kf(pg.rm_anova(w, correction=True))
    kf(pg.rm_anova(w[["a", "b"]], correction=True, detailed=True))


def test_rm_anova_two_way_effsizes():
    d = within2_df()
    for e in ["ng2", "np2", "n2"]:
        kf(pg.rm_anova(d, dv="dv", within=["A", "B"], subject="id", effsize=e))


def test_rm_anova_two_way_3x3_with_missing_cell():
    d = within2_df(a=3, b=3, seed=53)
    d.loc[4, "dv"] = np.nan
    kf(d.rm_anova(dv="dv", within=["A", "B"], subject="id"))


def test_anova_oneway_unbalanced_detailed_nan():
    df = between_df((8, 13, 10))
    df.loc[1, "dv"] = np.nan
    kf(pg.anova(df, dv="dv", between="grp"))
    kf(df.anova(dv="dv", between=["grp"], detailed=True, effsize="n2"))


def test_anova_twoway_balanced_effsizes():
    d = two_between([7] * 6)
    kf(pg.anova(d, dv="dv", between=["A", "B"]))
    kf(pg.anova(d, dv="dv", between=["A", "B"], effsize="n2"))
    d = two_between([5, 9, 7, 8, 4, 10])
    kf(pg.anova(d, dv="dv", between=["A", "B"], effsize="n2"))


def test_anova_twoway_unbalanced_ss_types():
    d = two_between([5, 9, 7, 8, 4, 10])
    for t in [1, 2, 3]:
        kf(pg.anova(d, dv="dv", between=["A", "B"], ss_type=t))


def test_anova_threeway():
    d = two_between([6] * 6)
    d["D"] = np.tile(["u", "v", "w"], 12)
    kf(pg.anova(d, dv="dv", between=["A", "B", "D"]))
    kf(pg.anova(d.iloc[3:], dv="dv", between=["A", "B", "D"], ss_type=3, effsize="n2"))


def test_welch_anova():
    df = between_df((8, 20, 13, 5), means=(0, 1, 0.5, 2), sds=(0.5, 2, 1, 4))
    kf(pg.welch_anova(df, dv="dv", between="grp"))
    df.loc[[0, 30], "dv"] = np.nan
    kf(df.welch_anova(dv="dv", between="grp"))


def test_mixed_anova_balanced_effsizes():
    d = mixed_df()
    for e in ["np2", "n2", "ng2"]:
        kf(pg.mixed_anova(d, dv="dv", within="time", between="group", subject="id", effsize=e))


def test_mixed_anova_unbalanced_three_groups_correction():
    d = mixed_df(sizes=(5, 11, 7), k=4, seed=54)
    d.loc[2, "dv"] = np.nan
    for c in [True, "auto"]:
        kf(d.mixed_anova(dv="dv", within="time", between="group", subject="id", correction=c))


def ancova_df():
    g = rng(55)
    d = between_df((11, 14, 9))
    d["c1"] = g.normal(size=34)
    d["c2"] = g.normal(size=34)
    d["dv"] = d["dv"] + 0.8 * d["c1"] - 0.3 * d["c2"]
    d.loc[3, "c1"] = np.nan
    return d


def test_ancova_one_and_two_covariates():
    a = pg.ancova(ancova_df(), dv="dv", between="grp", covar="c1")
    kf(a)
    keep(a.bw_)
    kf(ancova_df().ancova(dv="dv", between="grp", covar=["c1", "c2"], effsize="n2"))


# ---------------------------------------------------------------------------
# pairwise
# ---------------------------------------------------------------------------
def test_pairwise_tests_between_padjust_desc():
    df = between_df((9, 14, 11))
    kf(pg.pairwise_tests(df, dv="dv", between="grp", padjust="holm", return_desc=True))
    kf(pg.pairwise_tests(between_df((9, 14), means=(0, 1)), dv="dv", between="grp", padjust="holm"))


def test_pairwise_tests_between_one_sided_effsize_cles():
    df = between_df((9, 14, 11))
    kf(df.pairwise_tests(dv="dv", between=["grp"], alternative="greater", effsize="CLES", correction=False))


def test_pairwise_tests_between_nonparametric():
    df = between_df((9, 14, 11))
    kf(pg.pairwise_tests(df, dv="dv", between="grp", parametric=False, padjust="bonf", effsize="eta_square"))
    kf(pg.pairwise_ttests(between_df(), dv="dv", between="grp"))


def test_pairwise_tests_within_nan_listwise_and_pairwise():
    df = within_df()
    df.loc[[1, 10], "dv"] = np.nan
    for policy in ["listwise", "pairwise"]:
        kf(pg.pairwise_tests(df, dv="dv", within="time", subject="id", nan_policy=policy, padjust="fdr_bh"))


def test_pairwise_tests_within_nonparametric():
    kf(pg.pairwise_tests(within_df(k=3), dv="dv", within="time", subject="id", parametric=False, alternative="less", return_desc=True))


def test_pairwise_tests_mixed_within_first_and_between_first():
    d = mixed_df((7, 9))
    for first in [True, False]:
        kf(pg.pairwise_tests(d, dv="dv", within="time", between="group", subject="id",
                             within_first=first, padjust="sidak", return_desc=True))


def test_pairwise_tests_mixed_no_interaction_not_marginal():
    d = mixed_df((7, 9))
    kf(pg.pairwise_tests(d, dv="dv", within="time", between="group", subject="id", interaction=False, marginal=False))


def test_pairwise_tests_mixed_nonparametric():
    d = mixed_df((7, 9))
    kf(pg.pairwise_tests(d, dv="dv", within="time", between="group", subject="id", parametric=False, padjust="holm"))


def test_pairwise_tests_two_between():
    d = two_between([5, 9, 7, 8, 4, 10])
    kf(pg.pairwise_tests(d, dv="dv", between=["A", "B"], padjust="by"))


def test_pairwise_tests_two_within_parametric_and_not():
    d = within2_df()
    kf(pg.pairwise_tests(d, dv="dv", within=["A", "B"], subject="id", padjust="holm"))
    kf(pg.pairwise_tests(d, dv="dv", within=["B", "A"], subject="id", parametric=False, marginal=False))


def test_ptests_default_and_paired_values():
    df = multi_df()[["x", "y", "z", "w"]]
    df.loc[[0, 3], "x"] = np.nan
    kf(df.ptests())
    kf(df.ptests(paired=True, stars=False, decimals=2))


def test_ptests_padjust_and_kwargs():
    df = multi_df()[["x", "y", "z", "v"]]
    kf(df.ptests(padjust="bonf", stars=False, decimals=5))
    kf(df.ptests(equal_var=False, alternative="greater", pval_stars={0.5: "+"}))


def test_pairwise_tukey():
    df = between_df((9, 14, 11, 7), means=(0, 0.5, 1.5, 3), sds=(1, 1, 1, 1))
    kf(pg.pairwise_tukey(df, dv="dv", between="grp"))
    kf(df.pairwise_tukey(dv="dv", between="grp", effsize="cohen"))


def test_pairwise_gameshowell():
    df = between_df((9, 14, 11), sds=(0.3, 2, 5))
    df.loc[2, "dv"] = np.nan
    kf(pg.pairwise_gameshowell(df, dv="dv", between="grp"))
    kf(pg.pairwise_gameshowell(df.dropna(), dv="dv", between="grp", effsize="CLES"))


def test_pairwise_corr_all_padjust():
    kf(pg.pairwise_corr(multi_df(), padjust="bonf"))


def test_pairwise_corr_one_column_and_lists():
    df = multi_df()
    kf(pg.pairwise_corr(df, columns="x", method="spearman", alternative="greater"))
    kf(pg.pairwise_corr(df, columns=[["x", "y"]]))
    kf(pg.pairwise_corr(df, columns=[["x"], ["y", "w"]], method="kendall"))


def test_pairwise_corr_columns_subset_nan_policies():
    df = multi_df()
    df.loc[[0, 1], "x"] = np.nan
    df.loc[[2], "y"] = np.nan
    for p in ["pairwise", "listwise"]:
        kf(df.pairwise_corr(columns=["x", "y", "z"], nan_policy=p, padjust="fdr_bh"))


def test_pairwise_corr_covar():
    df = multi_df()
    kf(pg.pairwise_corr(df, covar="z"))
    kf(pg.pairwise_corr(df, columns=["x", "y", "v"], covar=["z", "w"], method="spearman", padjust="holm"))


def test_pairwise_corr_robust_method_and_multiindex():
    df = multi_df()[["x", "y", "z"]]
    kf(pg.pairwise_corr(df, method="bicor"))
    df.columns = pd.MultiIndex.from_tuples([("a", "x"), ("a", "y"), ("b", "z")])
    kf(pg.pairwise_corr(df))
    kf(pg.pairwise_corr(df, columns=[[("a", "x")], [("b", "z")]]))


# ---------------------------------------------------------------------------
# power
# ---------------------------------------------------------------------------
def test_power_ttest_solve_power():
    for c in ["two-samples", "paired", "one-sample"]:
        for alt, d in [("two-sided", -0.5), ("greater", 0.5), ("less", -0.5)]:
            keep(pg.power_ttest(d=d, n=25, contrast=c, alternative=alt))


def test_power_ttest_solve_n_and_d():
    for alt, d in [("two-sided", 0.5), ("greater", 0.5), ("less", -0.5)]:
        keep(pg.power_ttest(d=d, power=0.8, alternative=alt))
        keep(pg.power_ttest(n=30, power=0.8, alternative=alt, contrast="paired"))
    keep(pg.power_ttest(d=0.6, n=30, power=0.7, alpha=None))
    keep(pg.power_ttest(d=-0.6, power=0.8, alternative="greater"))


def test_power_ttest2n_all_solutions():
    for alt, d in [("two-sided", 0.5), ("greater", 0.5), ("less", -0.5)]:
        keep(pg.power_ttest2n(20, 35, d=d, alternative=alt))
        keep(pg.power_ttest2n(20, 35, power=0.75, alternative=alt))
        keep(pg.power_ttest2n(20, 35, d=d, power=0.6, alpha=None, alternative=alt))


def test_power_anova_each_unknown():
    keep(pg.power_anova(eta_squared=0.1, k=3, n=20))
    keep(pg.power_anova(eta_squared=0.1, k=3, power=0.8))
    keep(pg.power_anova(eta_squared=0.1, n=20, power=0.8))
    keep(pg.power_anova(k=3, n=20, power=0.8))
    keep(pg.power_anova(eta_squared=0.1, k=3, n=20, power=0.8, alpha=None))


def test_power_rm_anova_each_unknown():
    keep(pg.power_rm_anova(eta_squared=0.1, m=4, n=20))
    keep(pg.power_rm_anova(eta_squared=0.1, m=4, power=0.8))
    keep(pg.power_rm_anova(eta_squared=0.1, n=15, power=0.8))
    keep(pg.power_rm_anova(m=4, n=20, power=0.8))
    keep(pg.power_rm_anova(eta_squared=0.1, m=4, n=20, power=0.8, alpha=None))


def test_power_rm_anova_corr_and_epsilon():
    for c, e in [(0.0, 1), (0.8, 0.5), (-0.3, 0.7)]:
        keep(pg.power_rm_anova(eta_squared=0.08, m=3, n=18, corr=c, epsilon=e))


def test_power_corr_power_and_small_n():
    for alt, r in [("two-sided", -0.4), ("greater", 0.4), ("less", -0.4), ("greater", -0.4)]:
        keep(pg.power_corr(r=r, n=30, alternative=alt))
    keep(pg.power_corr(r=0.4, n=4))


def test_power_corr_solve_n_r_alpha():
    for alt, r in [("two-sided", 0.4), ("greater", 0.4), ("less", -0.4)]:
        keep(pg.power_corr(r=r, power=0.8, alternative=alt))
        keep(pg.power_corr(n=40, power=0.8, alternative=alt))
        keep(pg.power_corr(r=r, n=40, power=0.6, alpha=None, alternative=alt))


def test_power_chi2_each_unknown():
    keep(pg.power_chi2(dof=2, w=-0.3, n=80))
    keep(pg.power_chi2(dof=2, w=0.3, power=0.9))
    keep(pg.power_chi2(dof=5, n=100, power=0.8))
    keep(pg.power_chi2(dof=1, w=0.3, n=80, power=0.7, alpha=None))


# ---------------------------------------------------------------------------
# reliability
# ---------------------------------------------------------------------------
def items_df(n=20, k=4, seed=56):
    g = rng(seed)
    base = g.normal(size=(n, 1))
    return pd.DataFrame(np.round(base + g.normal(size=(n, k)), 2), columns=[f"i{j}" for j in range(k)])


def keep_alpha(res):
    keep(res[0])
    keep(res[1])


def test_cronbach_alpha_wide_nan_policies_and_ci():
    d = items_df()
    keep_alpha(pg.cronbach_alpha(d))
    d.iloc[[0, 3], [1, 2]] = np.nan
    keep_alpha(pg.cronbach_alpha(d, nan_policy="pairwise", ci=0.8))
    keep_alpha(pg.cronbach_alpha(d, nan_policy="listwise", ci=0.99))
    d = items_df(12, 3)
    d["i2"] = -d["i2"]
    long = d.reset_index().melt(id_vars="index", var_name="item", value_name="score")
    keep_alpha(pg.cronbach_alpha(long, items="item", scores="score", subject="index"))


def icc_long(seed=57):
    d = items_df(9, 3, seed)
    d += [0, 0.5, 1.2]
    return d.reset_index().melt(id_vars="index", var_name="rater", value_name="score")


def test_intraclass_corr():
    kf(pg.intraclass_corr(icc_long(), targets="index", raters="rater", ratings="score"))
    d = icc_long(58)
    d.loc[[2, 14], "score"] = np.nan
    kf(pg.intraclass_corr(d, targets="index", raters="rater", ratings="score", nan_policy="omit"))


# ---------------------------------------------------------------------------
# regression
# ---------------------------------------------------------------------------
def reg_data(n=40, seed=59):
    g = rng(seed)
    X = pd.DataFrame(g.normal(size=(n, 3)), columns=["a", "b", "c"])
    X["b"] += 0.5 * X["a"]
    y = 1 + 2 * X["a"] - X["b"] + 0.3 * X["c"] + g.normal(size=n)
    return X, y


def keep_lm(res):
    kf(res)
    keep(res.df_model_)
    keep(res.df_resid_)
    keep(res.residuals_)


def test_linear_regression_frame_and_alpha():
    X, y = reg_data()
    keep_lm(pg.linear_regression(X, y, alpha=0.1))
    X, y = reg_data()
    keep_lm(pg.linear_regression(X["a"], y, add_intercept=False))
    keep_lm(pg.linear_regression(X["a"].to_numpy(), y))


def test_linear_regression_weights_with_zeros():
    X, y = reg_data()
    w = rng(60).uniform(0, 2, 40)
    w[:4] = 0
    keep_lm(pg.linear_regression(X, y, weights=w))
    keep_lm(pg.linear_regression(X, y, weights=w, add_intercept=False))


def test_linear_regression_redundant_columns():
    X, y = reg_data()
    X["zero"] = 0.0
    X["one"] = 1.0
    X["five"] = 5.0
    X["dup"] = X["a"]
    keep_lm(pg.linear_regression(X, y))
    keep_lm(pg.linear_regression(X, y, add_intercept=False))


def test_linear_regression_rank_deficient():
    X, y = reg_data()
    X["d"] = X["a"] + X["b"]
    keep_lm(pg.linear_regression(X, y))


def test_linear_regression_remove_na_and_coef_only():
    X, y = reg_data()
    X.iloc[2, 0] = np.nan
    y.iloc[5] = np.nan
    keep_lm(pg.linear_regression(X, y, remove_na=True))
    keep(pg.linear_regression(X, y, remove_na=True, coef_only=True))


def test_linear_regression_relimp_with_and_without_intercept():
    X, y = reg_data()
    kf(pg.linear_regression(X, y, relimp=True))
    kf(pg.linear_regression(X, y, relimp=True, add_intercept=False))


def test_linear_regression_dict_output_weighted():
    X, y = reg_data(15)
    res = pg.linear_regression(X, y, weights=np.arange(1, 16), as_dataframe=False)
    for k in sorted(res):
        if k != "names":
            keep(res[k])


def logit_data(n=60, seed=61):
    X, y = reg_data(n, seed)
    b = (y + rng(seed + 1).normal(0, 2, n) > 1).astype(int)
    return X, b


def test_logistic_regression_default_and_alpha():
    X, b = logit_data()
    kf(pg.logistic_regression(X, b, alpha=0.1))


def test_logistic_regression_l2_penalty_and_solver():
    X, b = logit_data()
    kf(pg.logistic_regression(X, b, penalty="l2", C=0.5, solver="lbfgs"))


def test_logistic_regression_redundant_columns_na_coef_only():
    X, b = logit_data()
    X["const"] = 3.0
    X["dup"] = X["c"]
    X.iloc[4, 1] = np.nan
    kf(pg.logistic_regression(X, b, remove_na=True))
    keep(pg.logistic_regression(X["a"], b, coef_only=True))


def test_logistic_regression_dict_1d_bool():
    X, b = logit_data()
    res = pg.logistic_regression(X["a"].to_numpy(), b.astype(bool), as_dataframe=False)
    for k in ["coef", "se", "z", "pval", "CI2.5", "CI97.5"]:
        keep(res[k])


def med_data(n=60, seed=63):
    g = rng(seed)
    x = g.normal(size=n)
    m1 = 0.6 * x + g.normal(size=n)
    m2 = -0.4 * x + g.normal(size=n)
    y = 0.5 * m1 + 0.3 * m2 + 0.2 * x + g.normal(size=n)
    return pd.DataFrame(
        {"x": x, "m1": m1, "m2": m2, "y": y, "c": g.normal(size=n), "mb": (m1 > 0).astype(int)}
    )


def test_mediation_analysis_single_with_dist():
    stats, dist = pg.mediation_analysis(med_data(), x="x", m="m1", y="y", seed=1, n_boot=80, return_dist=True)
    kf(stats)
    keep(dist)


def test_mediation_analysis_two_mediators_covar_alpha():
    d = med_data()
    d.loc[3, "m2"] = np.nan
    kf(d.mediation_analysis(x="x", m=["m1", "m2"], y="y", covar="c", seed=2, n_boot=80, alpha=0.1))


def test_mediation_analysis_binary_mediator():
    kf(pg.mediation_analysis(med_data(), x="x", m="mb", y="y", covar=["c"], seed=3, n_boot=50))
    kf(pg.mediation_analysis(med_data(), x="x", m=["mb"], y="y", seed=3, n_boot=50, logreg_kwargs={"solver": "lbfgs"}))


# ---------------------------------------------------------------------------
# utils / config
# ---------------------------------------------------------------------------
def test_remove_na_single_and_paired_2d():
    a = np.arange(12.0).reshape(4, 3)
    b = a * 2
    a[1, 0] = np.nan
    b[3, 2] = np.nan
    keep(pg.remove_na(a))
    keep(pg.remove_na(a, axis="columns"))
    for paired, axis in [(True, "rows"), (True, "columns"), (False, "rows")]:
        x, y = pg.remove_na(a, b, paired=paired, axis=axis)
        keep(x)
        keep(y)
    a = np.array([1, np.nan, 3])
    for other in [2.0, [5.0], np.array([[1, 2], [np.nan, 4]])]:
        x, y = pg.remove_na(a, other, paired=True)
        keep(x)
        keep(y)


def test_perm_pval_alternatives():
    boot = [-3, -1, 0, 1, 2, 2, 5]
    for alt in ["two-sided", "greater", "less"]:
        keep(utils._perm_pval(boot, 2, alternative=alt))


def test_options_round_column_row_cell_and_callable():
    df = between_df()
    try:
        pg.options["round"] = 3
        pg.options["round.column.F"] = 1
        pg.options["round.row.1"] = 0
        pg.options["round.cell.[0]x[p_unc]"] = None
        kf(pg.anova(df, dv="dv", between="grp", detailed=True))
        pg.options["round.column.r"] = lambda v: v * 100
        x, y = xy()
        kf(pg.corr(x, y))
    finally:
        pg.set_default_options()
    kf(pg.anova(df, dv="dv", between="grp", detailed=True))


def test_power_corr_r_zero_and_near_one():
    keep(pg.power_corr(r=0.0, n=20))
    keep(pg.power_corr(r=0.999, n=6))
    keep(pg.power_corr(r=0.0, n=20, alternative="less"))


def test_read_dataset_penguins_anova_string_factors():
    df = pg.read_dataset("penguins")
    kf(pg.anova(df, dv="body_mass_g", between=["species", "sex"]))
    kf(pg.welch_anova(df, dv="bill_length_mm", between="species"))
