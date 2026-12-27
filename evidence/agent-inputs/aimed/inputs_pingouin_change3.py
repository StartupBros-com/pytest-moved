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




import pandas as pd
import pingouin as pg


def keep_all(df):
    keep(df)
    keep(df.shape)
    for c in df.columns:
        out = []
        for v in df[c]:
            if isinstance(v, np.ndarray):
                out.append(float(np.sum(v[np.isfinite(v)])))
                continue
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                out.append(np.nan)
        keep(out)


def _xy(n=20, m=20, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, n), rng.normal(0.5, 2, m)


def test_ttest_paired_true_and_false_equal_sizes():
    x, y = _xy()
    for alt in ["two-sided", "greater", "less"]:
        keep_all(pg.ttest(x, y, paired=True, alternative=alt))
        keep_all(pg.ttest(x, y, paired=False, alternative=alt))
    keep_all(pg.ttest(x, y, correction=True))


def test_ttest_unequal_sizes_paired_true_switches():
    x, y = _xy(18, 25)
    keep_all(pg.ttest(x, y, paired=True))
    keep_all(pg.ttest(x, y))
    keep_all(pg.ttest(x, y, correction=False))


def test_ttest_one_sample_with_non_bool_paired():
    x, _ = _xy()
    for paired in [False, True, 0, 1, None, np.False_, np.True_]:
        keep_all(pg.ttest(x, 0.3, paired=paired))


def test_ttest_nan_pairs_leaving_two_or_one():
    x = np.array([1.0, 2.5, np.nan, 4.0, 6.0])
    y = np.array([1.5, np.nan, 3.0, 5.5, 6.2])
    keep_all(pg.ttest(x, y, paired=True))
    keep_all(pg.ttest(x, y))
    keep_all(pg.ttest([1.0, 2.0, 3.0, np.nan], [np.nan, 1.0, np.nan, 2.0], paired=True))
    keep_all(pg.ttest(x, x, paired=True))


def test_ttest_paired_one_value_y_after_nan_removal():
    keep_all(pg.ttest([3.0, np.nan, np.nan], [1.0, 2.0, 4.0], paired=True))
    keep_all(pg.ttest([1.0, 2.0, 4.0, 7.0], [2.0, np.nan, np.nan, np.nan]))


def _two_way(counts, seed=2):
    rng = np.random.default_rng(seed)
    rows = []
    for (a, b), n in counts.items():
        for _ in range(n):
            rows.append((a, b, rng.normal() + (a == "a2") + 0.4 * (b == "b3")))
    return pd.DataFrame(rows, columns=["A", "B", "dv"])


def test_anova_two_way_balanced_and_unbalanced_full():
    cells = {(a, b): 6 for a in ["a1", "a2"] for b in ["b1", "b2", "b3"]}
    keep_all(pg.anova(data=_two_way(cells), dv="dv", between=["A", "B"]))
    cells[("a1", "b2")] = 9
    for ss in [1, 2, 3]:
        keep_all(pg.anova(data=_two_way(cells), dv="dv", between=["A", "B"], ss_type=ss))


def test_anova_two_way_balanced_counts_with_empty_cells():
    cells = {("a1", "b1"): 6, ("a2", "b2"): 6, ("a3", "b3"): 6}
    keep_all(pg.anova(data=_two_way(cells), dv="dv", between=["A", "B"]))
    cells = {(a, b): 5 for a in ["a1", "a2", "a3"] for b in ["b1", "b2", "b3"] if (a, b) != ("a2", "b3")}
    keep_all(pg.anova(data=_two_way(cells), dv="dv", between=["A", "B"]))


def test_anova_two_way_unbalanced_with_empty_cell():
    cells = {("a1", "b1"): 8, ("a1", "b2"): 5, ("a1", "b3"): 6, ("a2", "b1"): 7, ("a2", "b2"): 9}
    for ss in [1, 2]:
        keep_all(pg.anova(data=_two_way(cells), dv="dv", between=["A", "B"], ss_type=ss))


def test_anova_two_way_cell_emptied_by_nan_dv():
    cells = {(a, b): 5 for a in ["a1", "a2"] for b in ["b1", "b2", "b3"]}
    df = _two_way(cells)
    df.loc[(df.A == "a2") & (df.B == "b1"), "dv"] = np.nan
    keep_all(pg.anova(data=df, dv="dv", between=["A", "B"]))


def test_anova_two_way_categorical_unused_level_and_nan_factor():
    cells = {(a, b): 6 for a in ["a1", "a2"] for b in ["b1", "b2", "b3"]}
    df = _two_way(cells)
    df["A"] = pd.Categorical(df.A, categories=["a2", "a1", "a9"])
    df.loc[[0, 13], "B"] = np.nan
    keep_all(pg.anova(data=df, dv="dv", between=["A", "B"]))


def _one_way(seed=3):
    rng = np.random.default_rng(seed)
    g = np.repeat(["a", "b", "c", "d"], [8, 11, 9, 10])
    return pd.DataFrame({"g": g, "dv": rng.normal(size=g.size) * (1 + (g == "c")) + (g == "b")})


def test_welch_anova_complete_and_nan_dv():
    df = _one_way()
    keep_all(pg.welch_anova(data=df, dv="dv", between="g"))
    df.loc[[1, 10, 30], "dv"] = np.nan
    keep_all(df.welch_anova(dv="dv", between="g"))


def test_welch_anova_nan_group_labels():
    df = _one_way()
    df.loc[[0, 9, 20, 33], "g"] = np.nan
    keep_all(pg.welch_anova(data=df, dv="dv", between="g"))
    df.loc[[2, 3], "dv"] = np.nan
    keep_all(pg.welch_anova(data=df, dv="dv", between="g"))


def test_welch_anova_group_with_only_nan_dv():
    df = _one_way()
    df.loc[df.g == "d", "dv"] = np.nan
    keep_all(pg.welch_anova(data=df, dv="dv", between="g"))


def test_welch_anova_categorical_and_group_of_one():
    df = _one_way()
    df["g"] = pd.Categorical(df.g, categories=["d", "c", "b", "a", "z"])
    keep_all(pg.welch_anova(data=df, dv="dv", between="g"))
    df.loc[df.index[df.g == "a"][1:], "dv"] = np.nan
    keep_all(pg.welch_anova(data=df, dv="dv", between="g"))


def test_tost_and_pairwise_tests_use_ttest():
    x, y = _xy()
    keep_all(pg.tost(x, y, paired=True))
    keep_all(pg.tost(x, y))
    df = _one_way()
    keep_all(pg.pairwise_tests(data=df, dv="dv", between="g", padjust="holm"))
