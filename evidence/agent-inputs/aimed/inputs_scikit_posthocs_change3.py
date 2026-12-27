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



import pandas as pd
import scikit_posthocs as sp


def _wide(seed=1, n=20, k=3):
    rng = np.random.default_rng(seed)
    base = rng.normal(10, 3, n)
    return [base + 0.6 * i + rng.normal(0, 1, n) for i in range(k)]


def _long(order=("a", "b", "c"), seed=1, n=20):
    cols = _wide(seed, n, len(order))
    return pd.DataFrame({"v": np.concatenate(cols), "g": np.repeat(list(order), n),
                         "id": np.tile(np.arange(n), len(order))})


def _run(data, **kw):
    for sort in (True, False):
        keep(sp.posthoc_wilcoxon(data, sort=sort, **kw))


def test_wilcoxon_list_input():
    _run(_wide())


def test_wilcoxon_list_input_already_sorted_values():
    _run([np.sort(v) for v in _wide()])


def test_wilcoxon_dataframe_groups_in_order():
    _run(_long(), val_col="v", group_col="g")


def test_wilcoxon_dataframe_groups_reversed_names():
    _run(_long(order=("z", "m", "a")), val_col="v", group_col="g")


def test_wilcoxon_dataframe_interleaved_by_subject():
    df = _long().sort_values(["id", "g"], kind="stable")
    _run(df, val_col="v", group_col="g")


def test_wilcoxon_dataframe_shuffled_rows():
    df = _long(seed=4).sample(frac=1, random_state=3)
    _run(df, val_col="v", group_col="g")


def test_wilcoxon_categorical_group_order():
    df = _long(order=("low", "mid", "high"))
    df["g"] = pd.Categorical(df["g"], categories=["low", "mid", "high"], ordered=True)
    _run(df, val_col="v", group_col="g")


def test_wilcoxon_holm_adjust_four_groups():
    _run(_wide(seed=5, k=4), p_adjust="holm")


def test_wilcoxon_fdr_bh_correction_approx():
    _run(_wide(seed=6, n=40), p_adjust="fdr_bh", correction=True, method="approx")


def test_wilcoxon_zero_method_pratt_integer_ties():
    rng = np.random.default_rng(7)
    _run([rng.integers(1, 6, 25) for _ in range(3)], zero_method="pratt")


def test_wilcoxon_zero_method_zsplit_integer_ties():
    rng = np.random.default_rng(8)
    _run([rng.integers(1, 6, 25) for _ in range(3)], zero_method="zsplit")


def test_wilcoxon_exact_small_sample():
    _run(_wide(seed=9, n=8), method="exact")


def test_wilcoxon_many_rows_per_group_unstable_sort_check():
    df = _long(seed=10, n=200).sort_values(["id", "g"], kind="stable")
    _run(df, val_col="v", group_col="g")


def test_wilcoxon_with_nan_value():
    df = _long(seed=11)
    df.loc[3, "v"] = np.nan
    _run(df, val_col="v", group_col="g")
