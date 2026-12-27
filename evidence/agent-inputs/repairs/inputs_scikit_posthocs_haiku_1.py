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




# ---- helpers ----
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import pandas as pd
import scikit_posthocs as sp

METHODS = ["bonferroni", "sidak", "holm-sidak", "holm", "simes-hochberg", "hommel",
           "fdr_bh", "fdr_by", "fdr_tsbh", "fdr_tsbky"]
CODES = {"-": -1.0, "NS": 10.0, "*": 11.0, "**": 12.0, "***": 13.0, "": 14.0}


def _code(v):
    """Turn a cell of a significance table into a number so keep() sees it."""
    if isinstance(v, str):
        if v in CODES:
            return CODES[v]
        if v.lower() == "nan":
            return -998.0
        if v == "<NA>":
            return -997.0
        try:
            return 1000.0 + float(v)
        except ValueError:
            return -996.0
    if v is None or v is pd.NA or v != v:
        return -999.0
    return 2000.0 + float(v)


def keep_table(t):
    keep(np.array([[_code(t.iat[i, j]) for j in range(t.shape[1])] for i in range(t.shape[0])], dtype=float))
    keep(t.shape)


def table(p, **kw):
    keep_table(sp.sign_table(p, **kw))
    if kw == {}:
        keep_table(sp.sign_table(p, lower=False))
        keep_table(sp.sign_table(p, upper=False))


def plot(x, **kw):
    plt.close("all")
    out = sp.sign_plot(x, **kw)
    hax, cbar = out if isinstance(out, tuple) else (out, None)
    mesh = hax.collections[0]
    data = mesh.get_array()
    keep(np.ma.filled(data.astype(float), -999.0))
    keep(np.ma.getmaskarray(data))
    keep(mesh.get_clim())
    keep(np.nan_to_num(np.asarray(mesh.cmap(mesh.norm(data)), dtype=float)))
    keep([float(t.get_text()) for t in hax.texts])
    keep([len(hax.get_xticklabels()), len(hax.get_yticklabels())])
    if cbar is not None:
        keep(cbar.get_ticks())
    plt.close("all")


P = np.array([[1.0, 0.0004, 0.003, 0.03],
              [0.0004, 1.0, 0.2, 0.05],
              [0.003, 0.2, 1.0, 0.001],
              [0.03, 0.05, 0.001, 1.0]])
S = np.array([[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 1, 1], [0, 0, 1, 1]])
NAMES = list("abcd")


def pframe(values=P, names=NAMES):
    return pd.DataFrame(np.array(values), index=names, columns=names)


def fragmented(values, dtypes=None, names=NAMES):
    """A square frame put together one column at a time."""
    v = np.asarray(values)
    df = pd.DataFrame(index=names)
    for j, n in enumerate(names):
        col = v[:, j].copy()
        df[n] = col if dtypes is None else col.astype(dtypes[j])
    df.columns = names
    return df


def groups(seed=1, sizes=(12, 15, 10, 14), shifts=(0.0, 0.4, 1.1, 1.8)):
    rng = np.random.default_rng(seed)
    return [list(rng.normal(s, 1.0, n)) for s, n in zip(shifts, sizes)]


def blocks(seed=2, n=12, k=4):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, (n, k)) + np.arange(k) * 0.5 + rng.normal(0, 1, (n, 1))


def every_method(fn, data, **kw):
    keep(fn(data, **kw))
    for m in METHODS:
        keep(fn(data, p_adjust=m, **kw))


# ---- sign_table ----
def test_sign_table_ndarray_and_nested_list_all_thresholds():
    table(P)
    table(P.tolist())


def test_sign_table_dataframe_named_and_input_left_alone():
    df = pframe()
    table(df)
    keep(df)
    table(df.astype(object))


def test_sign_table_nan_pvalues():
    p = P.copy()
    p[0, 1] = p[1, 0] = p[2, 2] = p[3, 0] = np.nan
    table(p)
    table(pframe(p))
    table(np.full((3, 3), np.nan))


def test_sign_table_boundaries_zero_negative_above_one():
    table(np.array([[0.0, 0.05, 0.01], [0.001, -1.0, -0.5], [1.5, np.inf, 0.049999999]]))


def test_sign_table_integer_input():
    table(np.array([[1, 0, 1], [0, 1, 2], [1, 2, -1]]))


def test_sign_table_float32_input():
    table(P.astype(np.float32))


def test_sign_table_mixed_dtype_columns():
    df = pframe()
    df["a"] = df["a"].astype(np.float32)
    df["d"] = np.array([0, 0, 0, 1])
    table(df)


def test_sign_table_column_by_column_frame():
    table(fragmented(P))


def test_sign_table_nullable_float64_with_missing():
    df = pframe().astype("Float64")
    table(df, lower=True, upper=True)
    df.iloc[0, 2] = pd.NA
    table(df.copy(), lower=True, upper=True)


def test_sign_table_wide_2x4_and_tall_4x2():
    table(P[:2])
    table(P[:, :2], lower=True, upper=True)


def test_sign_table_1x1():
    table(np.array([[0.2]]))


def test_sign_table_of_posthoc_dunn_result():
    table(sp.posthoc_dunn(groups(), p_adjust="holm"))


# ---- sign_plot, p values ----
def test_sign_plot_pvalues_ndarray_annot_and_group_names():
    plot(P)
    plot(P, g=NAMES, annot=True, fmt=".0f", labels=False)


def test_sign_plot_pvalues_dataframe_input_left_alone():
    df = pframe()
    plot(df, annot=True, fmt=".3f")
    keep(df)


def test_sign_plot_pvalues_nan_negative_boundaries():
    p = np.array([[np.nan, 0.05, 0.01], [0.001, 0.0, -0.5], [np.nan, 1.5, 0.3]])
    plot(p, annot=True, fmt=".2f")


def test_sign_plot_pvalues_mixed_float32_float64_columns():
    df = pframe()
    df["b"] = df["b"].astype(np.float32)
    df["d"] = df["d"].astype(np.float32)
    plot(df, annot=True, fmt=".2f")


def test_sign_plot_pvalues_column_by_column_frame():
    plot(fragmented(P), annot=True, fmt=".2f")


def test_sign_plot_pvalues_float_and_int_columns():
    df = pframe()
    df["a"] = np.array([1, 0, 0, 0])
    plot(df, annot=True, fmt=".2f")


def test_sign_plot_pvalues_non_square_and_custom_cmap():
    plot(pd.DataFrame(P[:3], index=NAMES[:3], columns=NAMES), annot=True, fmt=".0f")
    plot(P, cmap=["0.9", "0.1", "red", "green", "blue"], cbar_ax_bbox=(0.9, 0.2, 0.05, 0.5),
         mask=np.triu(np.ones((4, 4), dtype=bool), 1))


def test_sign_plot_pvalues_from_posthoc_conover():
    plot(sp.posthoc_conover(groups(), p_adjust="fdr_bh"), annot=True, fmt=".0f")


# ---- sign_plot, flat ----
def test_sign_plot_flat_sign_array_ndarray():
    a = sp.sign_array(P).astype(int)
    keep(a)
    plot(a, flat=True, annot=True)
    plot(S, flat=True, g=NAMES, labels=False, annot=True)


def test_sign_plot_flat_dataframe_int8_input_left_alone():
    df = pframe(S).astype(np.int8)
    plot(df, flat=True, annot=True)
    keep(df)


def test_sign_plot_flat_mixed_int_widths():
    df = pframe(S)
    df["b"] = df["b"].astype(np.int8)
    df["c"] = df["c"].astype(np.int32)
    plot(df, flat=True, annot=True)
    keep(df)


def test_sign_plot_flat_column_by_column_and_non_square():
    plot(fragmented(S), flat=True, annot=True)
    plot(pd.DataFrame(S[:3], index=NAMES[:3], columns=NAMES), flat=True, annot=True)


# ---- adjusted p values (multipletests) ----
def test_posthoc_dunn_and_conover_every_p_adjust():
    d = groups()
    every_method(sp.posthoc_dunn, d)
    every_method(sp.posthoc_conover, d)


def test_posthoc_ttest_mannwhitney_every_p_adjust():
    d = groups(3, shifts=(0, 0, 0.7, 2.5))
    every_method(sp.posthoc_ttest, d)
    every_method(sp.posthoc_mannwhitney, d)


def test_posthoc_wilcoxon_anderson_vanwaerden_every_p_adjust():
    every_method(sp.posthoc_wilcoxon, groups(4, sizes=(11, 11, 11, 11)))
    every_method(sp.posthoc_vanwaerden, groups(5))
    every_method(sp.posthoc_anderson, groups(6, sizes=(9, 9, 9), shifts=(0, 0.5, 1.5)))


def test_posthoc_block_designs_every_p_adjust():
    b = blocks()
    for fn in (sp.posthoc_conover_friedman, sp.posthoc_siegel_friedman, sp.posthoc_durbin, sp.posthoc_quade):
        every_method(fn, b)


def test_posthoc_dunn_and_mannwhitney_ties_identical_groups_every_p_adjust():
    d = [[1, 2, 2, 3, 3], [1, 2, 2, 3, 3], [2, 3, 3, 4, 4], [5, 5, 5, 5, 5]]
    every_method(sp.posthoc_dunn, d)
    every_method(sp.posthoc_mannwhitney, d)


def test_posthoc_ttest_constant_groups_nan_pvalues_every_p_adjust():
    d = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [2.0, 2.5, 3.0], [4.0, 4.2, 4.9]]
    every_method(sp.posthoc_ttest, d)
