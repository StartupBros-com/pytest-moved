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


def _data(dtype, loc=(60, 75, 95), n=(8, 9, 7), seed=1, scale=15):
    rng = np.random.default_rng(seed)
    vals = np.concatenate([rng.normal(m, scale, k) for m, k in zip(loc, n)])
    if np.issubdtype(np.dtype(dtype), np.integer):
        vals = np.round(vals)
    grp = np.repeat(["low", "mid", "high"], n)
    return pd.DataFrame({"v": vals.astype(dtype), "g": grp})


def _run(data, **kw):
    for alternative in ("less", "greater"):
        p, stat, df = sp.test_osrt(data, alternative=alternative, **kw)
        keep([p, stat, df])


def test_osrt_float_dataframe():
    _run(_data("float64"), val_col="v", group_col="g")


def test_osrt_float_dataframe_sort_true():
    _run(_data("float64"), val_col="v", group_col="g", sort=True)


def test_osrt_float32_values():
    _run(_data("float32"), val_col="v", group_col="g")


def test_osrt_int64_values():
    _run(_data("int64"), val_col="v", group_col="g")


def test_osrt_uint8_values_dataframe():
    _run(_data("uint8"), val_col="v", group_col="g")


def test_osrt_uint16_values_decreasing_means():
    _run(_data("uint16", loc=(900, 700, 500), scale=80), val_col="v", group_col="g")


def test_osrt_uint32_values_with_zeros_sort_true():
    df = pd.DataFrame({"v": np.array([0, 3, 1, 4, 0, 2, 0, 0, 1], dtype="uint32"),
                       "g": np.repeat([1, 2, 3], 3)})
    _run(df, val_col="v", group_col="g", sort=True)


def test_osrt_uint64_values():
    _run(_data("uint64"), val_col="v", group_col="g")


def test_osrt_nullable_uint8_with_missing():
    df = _data("uint8")
    df["v"] = df["v"].astype("UInt8")
    df.loc[[2, 11], "v"] = pd.NA
    _run(df, val_col="v", group_col="g")


def test_osrt_nullable_int64_with_missing():
    df = _data("int64")
    df["v"] = df["v"].astype("Int64")
    df.loc[[2, 11], "v"] = pd.NA
    _run(df, val_col="v", group_col="g")


def test_osrt_int8_values_containing_minimum():
    df = pd.DataFrame({"v": np.array([-128, -100, -90, -50, -40, -60, 10, 20, 5], dtype="int8"),
                       "g": np.repeat(["a", "b", "c"], 3)})
    _run(df, val_col="v", group_col="g")


def test_osrt_bool_values():
    v = np.array([0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1], dtype=bool)
    df = pd.DataFrame({"v": v, "g": np.repeat(["a", "b", "c"], [6, 6, 7])})
    _run(df, val_col="v", group_col="g")


def test_osrt_list_of_uint8_arrays():
    rng = np.random.default_rng(5)
    _run([rng.integers(lo, lo + 40, 10).astype("uint8") for lo in (20, 35, 50)])


def test_osrt_list_of_float_lists():
    rng = np.random.default_rng(6)
    _run([list(rng.normal(m, 1, 6)) for m in (0, 0.5, 1.5, 1.0)])


def test_osrt_ndarray_two_columns_uint8():
    rng = np.random.default_rng(7)
    vals = rng.integers(0, 200, 30)
    arr = np.column_stack([vals, np.repeat([1, 2, 3], 10)]).astype("uint8")
    for alternative in ("less", "greater"):
        keep(list(sp.test_osrt(arr, alternative=alternative)))


def test_osrt_object_dtype_values_with_nan():
    df = _data("float64")
    df["v"] = df["v"].astype(object)
    df.loc[4, "v"] = np.nan
    _run(df, val_col="v", group_col="g")


def test_osrt_large_offset_floats():
    df = _data("float64", loc=(0.1, 0.2, 0.3), scale=0.01)
    df["v"] = df["v"] + 1e9
    _run(df, val_col="v", group_col="g")
