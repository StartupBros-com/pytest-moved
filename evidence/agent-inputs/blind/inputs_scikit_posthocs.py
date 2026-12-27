"""Inputs for scikit-posthocs, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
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

import scikit_posthocs as sp


def kt(res):
    """Keep a table or series, together with the order its labels came back in."""
    if isinstance(res, (pd.DataFrame, pd.Series)):
        labels = [list(res.index)]
        if isinstance(res, pd.DataFrame):
            labels.append(list(res.columns))
        for lab in labels:
            flat = []
            for item in lab:
                for part in item if isinstance(item, tuple) else (item,):
                    flat.append(float(part) if isinstance(part, (int, float, np.number)) else float(sum(map(ord, str(part)))))
            keep(flat)
    keep(res)


def groups(sizes=(12, 15, 10, 13), shifts=(0.0, 0.7, 0.1, 1.5), sds=(1.0, 1.0, 1.0, 1.0), seed=1):
    rng = np.random.default_rng(seed)
    return [list(rng.normal(m, s, n)) for n, m, s in zip(sizes, shifts, sds)]


def tied(seed=2):
    rng = np.random.default_rng(seed)
    return [list(rng.integers(lo, lo + 4, n).astype(float)) for lo, n in ((0, 9), (1, 11), (2, 8), (0, 10))]


def long_df(data=None, names=("gamma", "alpha", "delta", "beta"), shuffle=True, seed=3):
    data = data or groups()
    df = pd.DataFrame({"score": [v for g in data for v in g], "arm": [names[i] for i, g in enumerate(data) for _ in g]})
    if shuffle:
        df = df.iloc[np.random.default_rng(seed).permutation(len(df))].reset_index(drop=True)
    return df


def blocks(n=10, k=4, seed=4, effect=0.6, integer=False):
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 1, (n, k)) + np.arange(k) * effect + rng.normal(0, 2, (n, 1))
    return np.round(m).astype(float) if integer else m


def wide_df(n=10, seed=4, cols=("zeta", "eta", "beta", "mu")):
    return pd.DataFrame(blocks(n, len(cols), seed), columns=list(cols))


def melted_df(n=9, seed=5, drop=(), shuffle=True):
    w = wide_df(n, seed)
    w["subject"] = [f"s{i:02d}" for i in range(n)]
    m = w.melt(id_vars="subject", var_name="treat", value_name="resp")
    m["sid"] = m["subject"]
    m = m.drop(index=list(drop))
    if shuffle:
        m = m.iloc[np.random.default_rng(seed).permutation(len(m))]
    return m.reset_index(drop=True)


MELT = dict(y_col="resp", group_col="treat", block_col="subject", block_id_col="sid", melted=True)
LONG = dict(val_col="score", group_col="arm")

# ---- independent groups: every test on lists, ties, and a long frame with unsorted labels

INDEP = ["conover", "dunn", "nemenyi", "ttest", "tukey_hsd", "mannwhitney", "scheffe", "tamhane", "tukey", "dscf",
         "games_howell", "dunnett_t3", "lsd", "snk", "duncan", "median", "vanwaerden"]


@pytest.mark.parametrize("name", INDEP)
def test_posthoc_lists_unbalanced_unequal_variance(name):
    kt(getattr(sp, "posthoc_" + name)(groups(sizes=(6, 19, 9, 14), sds=(0.3, 2.0, 1.0, 0.6))))


@pytest.mark.parametrize("name", INDEP)
def test_posthoc_long_frame_shuffled_string_labels_both_sorts(name):
    df = long_df(tied() if name != "median" else groups())
    f = getattr(sp, "posthoc_" + name)
    kt(f(df, sort=False, **LONG))
    kt(f(df, sort=True, **LONG))


@pytest.mark.parametrize("name", ["conover", "dunn", "mannwhitney", "ttest", "lsd", "median", "vanwaerden", "anderson"])
def test_posthoc_p_adjust_methods(name):
    data = groups(sizes=(6, 6, 6, 6))
    for method in ("bonferroni", "holm", "fdr_bh", "sidak"):
        kt(getattr(sp, "posthoc_" + name)(data, p_adjust=method))


@pytest.mark.parametrize("name", ["conover", "dunn", "nemenyi"])
def test_posthoc_rank_tests_with_missing_values(name):
    df = long_df()
    df.loc[[0, 5, 11], "score"] = np.nan
    df.loc[[7], "arm"] = None
    kt(getattr(sp, "posthoc_" + name)(df, **LONG))


@pytest.mark.parametrize("name", ["tukey", "scheffe", "lsd", "games_howell", "tamhane", "dscf", "vanwaerden", "median", "snk"])
def test_posthoc_frame_with_one_missing_value(name):
    df = long_df(groups(sizes=(8, 9, 10, 11)))
    df.loc[[2], "score"] = np.nan
    kt(getattr(sp, "posthoc_" + name)(df, **LONG))


def test_posthoc_nemenyi_tukey_dist_with_ties():
    kt(sp.posthoc_nemenyi(tied(), dist="tukey"))
    kt(sp.posthoc_nemenyi(tied(), dist="chi"))


def test_posthoc_dunn_two_column_array_either_column_order():
    df = long_df()
    codes = pd.factorize(df["arm"])[0]
    arr = np.column_stack([codes, df["score"].to_numpy()])
    kt(sp.posthoc_dunn(arr))
    kt(sp.posthoc_dunn(arr[:, ::-1]))


def test_posthoc_conover_two_column_array():
    df = long_df()
    arr = np.vstack([df["score"].to_numpy(), pd.factorize(df["arm"])[0]])
    kt(sp.posthoc_conover(arr.T))


def test_posthoc_tukey_2d_array_of_equal_groups():
    kt(sp.posthoc_tukey(np.random.default_rng(8).normal(size=(3, 9)) + np.array([[0], [1], [0.2]])))


def test_posthoc_tamhane_welch_false_balanced_and_unbalanced():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kt(sp.posthoc_tamhane(groups(sizes=(10, 10, 10, 10)), welch=False))
        kt(sp.posthoc_tamhane(groups(sizes=(4, 20, 9, 30), sds=(3, 0.5, 1, 1)), welch=False))


def test_posthoc_ttest_welch_unequal_var():
    kt(sp.posthoc_ttest(groups(sizes=(6, 19, 9, 14), sds=(0.3, 2.0, 1.0, 0.6)), equal_var=False))


def test_posthoc_ttest_pooled_sd_with_adjust():
    data = groups(sizes=(6, 19, 9, 14), sds=(0.3, 2.0, 1.0, 0.6))
    kt(sp.posthoc_ttest(data, pool_sd=True))
    kt(sp.posthoc_ttest(data, pool_sd=True, p_adjust="holm"))


def test_posthoc_scheffe_snk_duncan_two_groups():
    data = groups(sizes=(7, 12), shifts=(0, 1), sds=(1, 1))
    for f in (sp.posthoc_scheffe, sp.posthoc_snk, sp.posthoc_duncan, sp.posthoc_tukey):
        kt(f(data))


def test_posthoc_snk_duncan_six_groups_means_out_of_order():
    data = groups(sizes=(5, 9, 6, 8, 7, 5), shifts=(2, 0, 3, 1, 2.5, 0.5), sds=(1,) * 6)
    kt(sp.posthoc_snk(data))
    kt(sp.posthoc_duncan(data))


def test_posthoc_very_separated_groups_tiny_p_values():
    data = groups(shifts=(0, 30, 60, 90))
    for f in (sp.posthoc_ttest, sp.posthoc_tamhane, sp.posthoc_dunnett_t3, sp.posthoc_lsd, sp.posthoc_tukey_hsd, sp.posthoc_duncan):
        kt(f(data))


def test_posthoc_mannwhitney_less_and_greater_without_continuity():
    for alternative in ["less", "greater"]:
        kt(sp.posthoc_mannwhitney(tied(), alternative=alternative, use_continuity=False))


def test_posthoc_wilcoxon_paired_groups_default():
    kt(sp.posthoc_wilcoxon(list(blocks(12, 4).T)))


def test_posthoc_wilcoxon_each_zero_method_with_zeros():
    for zero_method in ["wilcox", "pratt", "zsplit"]:
        data = list(blocks(30, 3, integer=True, effect=0.4).T)
        kt(sp.posthoc_wilcoxon(data, zero_method=zero_method, method="approx"))
        kt(sp.posthoc_wilcoxon(data, zero_method=zero_method, method="approx", correction=True, p_adjust="holm"))


def test_posthoc_wilcoxon_long_frame_sort_true_pairs_by_value():
    df = long_df(list(blocks(9, 3).T), names=("c", "a", "b"), shuffle=False)
    kt(sp.posthoc_wilcoxon(df, sort=True, **LONG))
    kt(sp.posthoc_wilcoxon(df, sort=False, **LONG))


def test_posthoc_anderson_small_samples_exact_permutation():
    data = groups(sizes=(5, 6, 6), shifts=(0, 0.5, 2), sds=(1, 1, 1))
    kt(sp.posthoc_anderson(data))
    kt(sp.posthoc_anderson(data, midrank=False))


def test_posthoc_anderson_ties_midrank_and_right():
    data = [g[:6] for g in tied()]
    kt(sp.posthoc_anderson(data))
    kt(sp.posthoc_anderson(data, midrank=False))


def test_posthoc_anderson_long_frame_sorted_with_nan():
    df = long_df(groups(sizes=(6, 6, 6, 6)))
    df.loc[[3], "score"] = np.nan
    kt(sp.posthoc_anderson(df, sort=True, **LONG))


def test_posthoc_npm_test_greater_and_less():
    for alternative in ["greater", "less"]:
        kt(sp.posthoc_npm_test(groups(), alternative=alternative, nperm=300))


def test_posthoc_npm_test_long_frame_sorted_and_missing():
    df = long_df()
    df.loc[[1, 9], "score"] = np.nan
    kt(sp.posthoc_npm_test(df, sort=True, nperm=200, **LONG))


# ---- comparisons against a control


def test_posthoc_dunnett_each_alternative():
    for alternative in ["two-sided", "less", "greater"]:
        df = long_df(groups(shifts=(0, 3, 0.1, 6), sizes=(9, 9, 9, 9)))
        kt(np.round(sp.posthoc_dunnett(df, control="alpha", alternative=alternative, **LONG), 3))


def test_posthoc_dunnett_series_output_from_lists():
    kt(np.round(sp.posthoc_dunnett(groups(), control=1, to_matrix=False), 3))


def test_posthoc_steel_each_alternative():
    for alternative in ["two-sided", "less", "greater"]:
        df = long_df(tied())
        kt(sp.posthoc_steel(df, control="delta", alternative=alternative, **LONG))


def test_posthoc_steel_series_adjusted_sorted():
    kt(sp.posthoc_steel(long_df(), control="beta", p_adjust="holm", sort=True, to_matrix=False, **LONG))
    kt(sp.posthoc_steel(groups(), control=3, p_adjust="bonferroni"))


def test_posthoc_demsar_array_fast_path_series_each_alternative():
    for alternative in ["two-sided", "less", "greater"]:
        kt(sp.posthoc_demsar(blocks(12, 4), control=1, alternative=alternative, to_matrix=False))
        kt(sp.posthoc_demsar(blocks(12, 4), control=2, alternative=alternative, to_matrix=False, p_adjust="holm"))


def test_posthoc_demsar_melted_frame_each_alternative():
    for alternative in ["two-sided", "less", "greater"]:
        kt(sp.posthoc_demsar(melted_df(), control="beta", alternative=alternative, **MELT))


def test_posthoc_demsar_wide_frame_sorted_adjusted_series():
    kt(sp.posthoc_demsar(wide_df(), control="mu", sort=True, p_adjust="bonferroni"))
    kt(sp.posthoc_demsar(wide_df(), control="mu", sort=True, to_matrix=False))


def test_posthoc_demsar_array_with_nan_slow_path():
    m = blocks(12, 4)
    m[2, 1] = m[7, 3] = np.nan
    kt(sp.posthoc_demsar(m, control=0))


# ---- block designs

BLOCK = ["nemenyi_friedman", "conover_friedman", "siegel_friedman", "miller_friedman", "durbin", "quade"]


@pytest.mark.parametrize("name", BLOCK)
def test_block_posthoc_array_with_ties(name):
    kt(getattr(sp, "posthoc_" + name)(blocks(9, 5, integer=True)))


@pytest.mark.parametrize("name", BLOCK)
def test_block_posthoc_wide_frame_and_melted_unsorted_and_sorted(name):
    f = getattr(sp, "posthoc_" + name)
    kt(f(wide_df()))
    kt(f(wide_df(), sort=True))
    kt(f(melted_df(), **MELT))
    kt(f(melted_df(), sort=True, **MELT))


@pytest.mark.parametrize("name", BLOCK)
def test_block_posthoc_missing_array_cells_and_absent_melted_rows(name):
    m = blocks(11, 4)
    m[0, 2] = m[5, 0] = np.nan
    f = getattr(sp, "posthoc_" + name)
    kt(f(m))
    kt(f(melted_df(drop=(1, 14)), **MELT))


@pytest.mark.parametrize("method", ["holm", "single-step"])
def test_posthoc_conover_friedman_adjust_array_and_melted(method):
    kt(sp.posthoc_conover_friedman(blocks(), p_adjust=method))
    kt(sp.posthoc_conover_friedman(melted_df(), p_adjust=method, **MELT))


@pytest.mark.parametrize("name", ["siegel_friedman", "durbin", "quade"])
def test_block_posthoc_p_adjust_array_and_melted(name):
    f = getattr(sp, "posthoc_" + name)
    kt(f(blocks(), p_adjust="fdr_bh"))
    kt(f(melted_df(), p_adjust="bonferroni", **MELT))


def test_posthoc_quade_normal_dist_array_and_melted():
    kt(sp.posthoc_quade(blocks(), dist="normal"))
    kt(sp.posthoc_quade(melted_df(), dist="normal", p_adjust="holm", **MELT))


def test_posthoc_durbin_balanced_incomplete_block_design():
    nan = np.nan
    m = np.array([[1, 2, 3, nan], [2, 5, nan, 4], [3, nan, 6, 8], [nan, 2, 4, 9]] * 2, dtype=float)
    kt(sp.posthoc_durbin(m))
    keep(sp.test_durbin(m))


# ---- omnibus


def test_mackwolfe_known_peak_each_position():
    data = groups(sizes=(7, 8, 9, 6, 7), shifts=(0, 1, 2, 1, 0), sds=(1,) * 5)
    for p in range(5):
        keep(sp.test_mackwolfe(data, p=p))


def test_mackwolfe_unknown_peak_permutation():
    keep(sp.test_mackwolfe(groups(sizes=(7, 8, 9, 6), shifts=(0, 1.5, 1, 0), sds=(1,) * 4), n_perm=200))


def test_mackwolfe_ties_string_labels_sort_and_unsorted():
    df = long_df(tied())
    keep(sp.test_mackwolfe(df, p=2, **LONG))
    keep(sp.test_mackwolfe(df, p=2, sort=True, **LONG))
    keep(sp.test_mackwolfe(df, n_perm=100, sort=True, **LONG))


def test_osrt_lists_and_frame():
    keep(sp.test_osrt(groups(sizes=(6, 19, 9, 14))))
    df = long_df()
    keep(sp.test_osrt(df, **LONG))
    keep(sp.test_osrt(df, sort=True, **LONG))


def test_osrt_with_missing_value():
    df = long_df()
    df.loc[[4], "score"] = np.nan
    keep(sp.test_osrt(df, **LONG))


def test_durbin_array_ties():
    keep(sp.test_durbin(blocks(9, 5, integer=True)))
    keep(sp.test_durbin(blocks(9, 5), sort=False))


def test_durbin_wide_frame_and_melted():
    keep(sp.test_durbin(wide_df()))
    keep(sp.test_durbin(melted_df(), **MELT))
    keep(sp.test_durbin(melted_df(), sort=False, **MELT))


def test_durbin_array_with_missing_cell():
    m = blocks(11, 4)
    m[3, 2] = np.nan
    keep(sp.test_durbin(m))


def test_jonckheere_no_ties_each_alternative_and_continuity():
    for alternative in ["two-sided", "greater", "less"]:
        keep(sp.test_jonckheere(groups(), alternative=alternative))
        keep(sp.test_jonckheere(groups(), alternative=alternative, continuity=True))


def test_jonckheere_ties():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep(sp.test_jonckheere(tied()))
        keep(sp.test_jonckheere(tied(), continuity=True, alternative="greater"))


def test_jonckheere_string_labels_sort_option():
    df = long_df()
    keep(sp.test_jonckheere(df, **LONG))
    keep(sp.test_jonckheere(df, sort=True, **LONG))


def test_jonckheere_missing_value():
    df = long_df()
    df.loc[[4], "score"] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep(sp.test_jonckheere(df, **LONG))


def test_page_array_and_melted_each_alternative():
    for alternative in ["two-sided", "greater", "less"]:
        keep(sp.test_page(blocks(effect=0.3), alternative=alternative))
        keep(sp.test_page(melted_df(), alternative=alternative, **MELT))


def test_page_decreasing_trend_two_sided():
    keep(sp.test_page(blocks(effect=-1.0)))


def test_page_wide_frame_sort_and_missing():
    keep(sp.test_page(wide_df(), sort=True))
    m = blocks(11, 4)
    m[3, 2] = np.nan
    keep(sp.test_page(m))
    keep(sp.test_page(melted_df(), sort=True, **MELT))


def test_hartley_balanced():
    keep(sp.test_hartley(groups(sizes=(10, 10, 10), sds=(1, 2, 1.3)), n_perm=25000))


def test_hartley_unbalanced_frame_sorted():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep(sp.test_hartley(long_df(groups(sds=(1, 3, 1, 1))), sort=True, n_perm=5000, **LONG))


def test_median_omnibus_correction_and_ties():
    keep(sp.test_median(groups()))
    keep(sp.test_median(tied()))
    keep(sp.test_median(groups(sizes=(9, 11), shifts=(0, 1), sds=(1, 1)), correction=True))


def test_median_omnibus_frame_sorted_with_nan():
    df = long_df()
    df.loc[[4], "score"] = np.nan
    keep(sp.test_median(df, sort=True, **LONG))


# ---- global


def test_global_simes_various_vectors():
    for p in ([0.04], [0.5, 0.01, 0.2, 0.03], [0.0, 1.0], [1.0, 1.0, 1.0]):
        keep(sp.global_simes_test(p))


def test_global_f_test_with_and_without_stat():
    p = np.random.default_rng(1).uniform(size=20)
    keep(sp.global_f_test(p))
    keep(sp.global_f_test(p, stat=True))


def test_global_f_test_zero_and_one_pvalues():
    with np.errstate(divide="ignore"):
        keep(sp.global_f_test([0.0, 0.3], stat=True))
    keep(sp.global_f_test([1.0], stat=True))


# ---- outliers


def outlier_data(seed=6, n=30):
    x = np.random.default_rng(seed).normal(10, 1, n)
    x[[3, 17]] = [19.0, 2.5]
    x[11] = 15.5
    return x


def test_outliers_iqr_each_return_kind_and_coef():
    for ret in ["filtered", "indices", "outliers", "outliers_indices"]:
        keep(sp.outliers_iqr(outlier_data(), ret=ret))
        keep(sp.outliers_iqr(list(outlier_data()), ret=ret, coef=3.0))


def test_outliers_iqr_two_dimensional_and_nan():
    keep(sp.outliers_iqr(outlier_data().reshape(5, 6), ret="outliers_indices"))
    keep(sp.outliers_iqr([1.0, 2.0, np.nan, 3.0, 50.0]))


def test_outliers_grubbs_float_and_hypo():
    keep(sp.outliers_grubbs(outlier_data()))
    keep(sp.outliers_grubbs(outlier_data(), hypo=True))
    keep(sp.outliers_grubbs(outlier_data(), hypo=True, alpha=1e-12))


def test_outliers_grubbs_integer_list_and_clean_data():
    keep(sp.outliers_grubbs([4, 5, 6, 5, 4, 6, 5, 40]))
    keep(sp.outliers_grubbs([1, 2, 3, 4, 5]))


def test_outliers_tietjen_k1_and_k3():
    for k in [1, 3]:
        keep(sp.outliers_tietjen(outlier_data(), k))
        keep(sp.outliers_tietjen(outlier_data(), k, hypo=True))


def test_outliers_tietjen_clean_data_and_integers():
    keep(sp.outliers_tietjen(np.arange(12), 2))
    keep(sp.outliers_tietjen([5, 6, 5, 7, 6, 5, 6, 60, 61], 2, alpha=0.01))


def test_outliers_gesd_filtered_and_mask():
    keep(sp.outliers_gesd(outlier_data()))
    keep(sp.outliers_gesd(outlier_data(), hypo=True))


def test_outliers_gesd_report_and_alpha():
    keep(sp.outliers_gesd(outlier_data(), outliers=3, report=True, alpha=0.2))
    keep(sp.outliers_gesd(outlier_data(), outliers=1, hypo=True, alpha=0.001))


def test_outliers_gesd_no_outliers_returns_sorted():
    x = [3.0, 1.0, 2.0, 5.0, 4.0, 6.0, 2.5, 3.5]
    keep(sp.outliers_gesd(x, outliers=2))
    keep(sp.outliers_gesd(x, outliers=2, hypo=True))


def test_outliers_gesd_integers_with_duplicates():
    x = [5, 5, 5, 6, 6, 4, 4, 5, 30, 30, -20, 5, 6, 4]
    keep(sp.outliers_gesd(x, outliers=4))
    keep(sp.outliers_gesd(x, outliers=4, hypo=True))


# ---- significance arrays, tables, letters

PV = np.array([[1.0, 0.0, 0.0005, 0.005], [0.0, 1.0, 0.02, 0.05], [0.0005, 0.02, 1.0, 0.7], [0.005, 0.05, 0.7, 1.0]])
CODES = {"NS": 0.0, "*": 1.0, "**": 2.0, "***": 3.0, "-": -1.0, "": -2.0}


def test_sign_array_boundaries_and_alpha():
    keep(sp.sign_array(PV))
    keep(sp.sign_array(PV, alpha=0.01))


def test_sign_array_negative_and_nan_entries():
    p = PV.copy()
    p[0, 1] = -1.0
    p[2, 3] = np.nan
    keep(sp.sign_array(pd.DataFrame(p)))
    keep(sp.sign_array(p.tolist(), alpha=0.5))


def test_sign_table_both_upper_only_lower_only():
    for lower, upper in ((True, True), (False, True), (True, False)):
        res = sp.sign_table(PV, lower=lower, upper=upper)
        keep([[CODES.get(v, 99.0) for v in row] for row in np.asarray(res)])


def test_sign_table_frame_with_negative_and_nan():
    p = PV.copy()
    p[0, 1] = -1.0
    p[2, 3] = np.nan
    res = sp.sign_table(pd.DataFrame(p, index=list("abcd"), columns=list("abcd")))
    keep([[CODES.get(v, 99.0) for v in row] for row in np.asarray(res)])


def letters(s):
    keep([len(s), len(s.iloc[0])])
    keep([[0.0 if c == " " else float(ord(c)) for c in v] for v in s])
    keep([float(sum(map(ord, str(i)))) for i in s.index])


def test_compact_letter_display_from_posthoc_frame():
    p = sp.posthoc_ttest(long_df(groups(shifts=(0, 0.5, 1.0, 2.5))), **LONG)
    letters(sp.compact_letter_display(p))
    letters(sp.compact_letter_display(p, alpha=0.001))


def test_compact_letter_display_all_same_and_all_different():
    letters(sp.compact_letter_display(np.ones((4, 4))))
    letters(sp.compact_letter_display(np.eye(4) * 1.0, names=["w", "x", "y", "z"]))


def test_compact_letter_display_chain_overlap():
    p = np.full((6, 6), 0.001)
    for i in range(5):
        p[i, i + 1] = p[i + 1, i] = 0.5
    letters(sp.compact_letter_display(p))


def test_compact_letter_display_random_matrix_with_negative_entries():
    rng = np.random.default_rng(12)
    p = rng.uniform(0, 0.2, (8, 8))
    p = np.triu(p, 1) + np.triu(p, 1).T
    p[0, 5] = p[5, 0] = -1
    letters(sp.compact_letter_display(p, alpha=0.08))


def test_compact_letter_display_maxiter_limits():
    p = np.full((6, 6), 0.5)
    p[0, 5] = p[5, 0] = p[1, 3] = p[3, 1] = p[2, 4] = p[4, 2] = 0.001
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for m in (0, 1, 100):
            letters(sp.compact_letter_display(p, maxiter=m))


@pytest.mark.parametrize("name", ["nemenyi_friedman", "quade", "durbin"])
def test_block_posthoc_list_of_lists_integers(name):
    kt(getattr(sp, "posthoc_" + name)(blocks(7, 3, integer=True).astype(int).tolist()))
