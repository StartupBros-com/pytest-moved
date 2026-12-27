"""Inputs for statsmodels, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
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


from statsmodels.tsa.arima_process import ar2arma, arma_impulse_response
from statsmodels.tsa.filters.filtertools import miso_lfilter


def _run(nobs, kx, q=3, kma=None, ar=(1.0, -0.6), useic=False, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(nobs, kx))
    ma = rng.normal(size=(q, kx if kma is None else kma))
    y, inp = miso_lfilter(np.array(ar), ma, x, useic=useic)
    keep(y)
    keep(inp)


def test_miso_lfilter_2_columns():
    _run(30, 2)


def test_miso_lfilter_3_columns():
    _run(30, 3)


def test_miso_lfilter_4_columns():
    _run(30, 4)


def test_miso_lfilter_5_columns_ar2():
    _run(30, 5, ar=(1.0, -0.5, 0.2))


def test_miso_lfilter_8_columns_single_lag():
    _run(25, 8, q=1)


def test_miso_lfilter_12_columns_long_ma():
    _run(40, 12, q=6)


def test_miso_lfilter_1_column_with_2_column_ma():
    _run(20, 1, kma=2)


def test_miso_lfilter_4_columns_with_1_column_ma():
    _run(20, 4, kma=1)


def test_miso_lfilter_3_columns_with_5_column_ma():
    _run(20, 3, kma=5)


def test_miso_lfilter_6_columns_with_2_column_ma():
    _run(20, 6, kma=2)


def test_miso_lfilter_2_columns_with_useic():
    _run(20, 2, useic=[0.7])


def test_miso_lfilter_6_columns_with_useic():
    _run(20, 6, useic=[1.5])


def test_miso_lfilter_fewer_rows_than_ma_lags():
    _run(3, 4, q=6)


def test_miso_lfilter_identity_ma_4_columns():
    x = np.arange(24, dtype=float).reshape(6, 4)
    ma = np.array([[1.0, 10.0, 100.0, 1000.0]])
    y, inp = miso_lfilter([1.0], ma, x)
    keep(y)
    keep(inp)


def test_ar2arma_ar2_target():
    target = arma_impulse_response([1.0], [1.0, -0.6, 0.2], 20)
    ar_app, ma_app, res = ar2arma(target, 3, 2, n=20)
    keep(ar_app)
    keep(ma_app)
    keep(res[0])
