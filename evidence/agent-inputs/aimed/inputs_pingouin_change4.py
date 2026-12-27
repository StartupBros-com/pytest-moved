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
                out.append(float(np.sum(v)))
                continue
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                out.append(np.nan)
        keep(out)


def _data(n=40, seed=1):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    w = rng.normal(size=n)
    return pd.DataFrame({"x": z + rng.normal(size=n), "y": 0.5 * z + w + rng.normal(size=n), "z": z, "w": w})


def _scaled(factors, offsets=(0, 0, 0, 0), **kw):
    return _data(**kw) * np.array(factors) + np.array(offsets)


def _partial(df, **kw):
    for alt in ["two-sided", "greater"]:
        keep_all(pg.partial_corr(df, x="x", y="y", alternative=alt, **kw))


def test_partial_corr_ordinary():
    _partial(_data(), covar="z")
    _partial(_data(), covar=["z", "w"])
    _partial(_data(), covar=["z"], method="spearman")


def test_partial_and_semipartial_corr_moderate_scales():
    df = _scaled([1e3, 1e-3, 50, 7], (100, -5, 3, 0))
    _partial(df, covar=["z", "w"])
    _partial(df, x_covar=["z", "w"])
    _partial(df, y_covar="z")


def test_partial_corr_very_different_magnitudes():
    for f in [[1e-9, 1, 1e9, 1], [1, 1, 1e12, 1e-6], [1e10, 1e-10, 1, 1], [1e-6, 1e-6, 1e-6, 1e-6]]:
        df = _scaled(f)
        _partial(df, covar=["z", "w"])
        _partial(df, x_covar="z")
        _partial(df, y_covar=["z", "w"])


def test_partial_corr_extreme_scales_near_overflow():
    for f in [[1e160, 1, 1, 1], [1e-170, 1, 1, 1]]:
        _partial(_scaled(f), covar="z")


def test_partial_corr_large_offset_small_spread():
    df = _scaled([1e-3, 1, 1e-2, 1], (1e12, 1.7e9, 1e10, 0))
    _partial(df, covar=["z", "w"])
    _partial(df, x_covar="z")


def test_partial_corr_collinear_covariates():
    df = _data()
    df["w"] = 2 * df["z"] + 1
    _partial(df, covar=["z", "w"])
    df["w"] = df["z"] * 1e8
    _partial(df, covar=["z", "w"])
    df["w"] = df["z"] + 1e-9 * np.random.default_rng(3).normal(size=len(df))
    _partial(df, covar=["z", "w"])


def test_partial_corr_constant_covariate():
    df = _data()
    df["w"] = 3.0
    _partial(df, covar=["z", "w"])
    _partial(df, x_covar=["w"])


def test_partial_corr_nan_bool_and_int_columns():
    df = _data()
    df.loc[[1, 5], "x"] = np.nan
    df.loc[[7], "z"] = np.nan
    df["w"] = df["w"] > 0
    _partial(df, covar=["z", "w"])
    df["z"] = (df["z"].fillna(0) * 1000).astype(np.int64)
    _partial(df, covar=["z", "w"])


def test_pairwise_corr_with_covar_scaled():
    df = _scaled([1e8, 1e-8, 1, 1])
    keep_all(pg.pairwise_corr(df, covar=["z"], padjust="holm"))
    keep_all(pg.pairwise_corr(_data(), covar=["z", "w"]))


def test_pcorr_ordinary_and_with_string_column():
    df = _data()
    keep_all(df.pcorr())
    df["name"] = "a"
    keep_all(df.pcorr())


def test_pcorr_very_different_magnitudes():
    for f in [[1e-9, 1, 1e9, 1], [1, 1, 1e12, 1e-6], [1e-12, 1e-12, 1e-12, 1e-12], [1e160, 1, 1, 1]]:
        keep_all(_scaled(f).pcorr())


def test_pcorr_with_nan_pairwise():
    df = _data()
    df.iloc[[1, 2, 3], 0] = np.nan
    df.iloc[[10, 11], 2] = np.nan
    keep_all(df.pcorr())


def test_pcorr_with_bool_column():
    df = _data()
    df["flag"] = df["z"] + df["x"] > 0
    keep_all(df.pcorr())


def test_pcorr_with_nullable_int_and_float32():
    df = _data()
    df["x"] = (df["x"] * 10).round().astype("Int64")
    df["y"] = df["y"].astype(np.float32)
    keep_all(df.pcorr())


def test_pcorr_constant_column():
    df = _data()
    df["k"] = 5.0
    keep_all(df.pcorr())


def test_pcorr_collinear_and_fewer_rows_than_columns():
    df = _data()
    df["s"] = df["x"] + df["y"]
    keep_all(df.pcorr())
    keep_all(_data(n=3).pcorr())
