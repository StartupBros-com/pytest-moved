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


from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.gam.smooth_basis import (
    UnivariateBSplines, _eval_bspline_basis, get_knots_bsplines)
import statsmodels.api as sm

EQ = {"spacing": "equal"}


def _knots(x, df, degree=3):
    keep(get_knots_bsplines(x, df=df, degree=degree, spacing="equal"))


def _keep_smoother(s, new=None):
    keep(s.knots)
    keep(s.basis)
    keep(s.der_basis)
    keep(s.der2_basis)
    keep(s.cov_der2)
    if new is not None:
        keep(s.transform(new))


def test_get_knots_equal_unit_interval():
    x = np.linspace(0, 1, 50)
    for df, degree in [(6, 3), (10, 3), (13, 3), (5, 2), (7, 1)]:
        _knots(x, df, degree)


def test_get_knots_equal_irregular_ranges():
    for lo, hi in [(0.1, 0.7), (-3.3, 2.9), (1e-3, 17.31), (-101.7, -0.3)]:
        x = np.linspace(lo, hi, 31)
        for df in (6, 9, 14):
            _knots(x, df)


def test_get_knots_equal_large_offset():
    x = 1e9 + np.linspace(0, 1, 40)
    _knots(x, 8)
    _knots(x, 17)
    _knots(1.7e12 + np.linspace(0, 3, 40), 12)


def test_get_knots_equal_float32_x():
    x = np.linspace(0.1, 9.7, 45).astype(np.float32)
    _knots(x, 8)
    _knots(x + np.float32(1000.3), 11)


def test_get_knots_equal_integer_x():
    _knots(np.arange(1990, 2021), 9)
    _knots(np.arange(0, 11), 8, 2)


def test_get_knots_equal_degree0():
    for lo, hi in [(0.0, 1.0), (0.1, 0.7), (2.3, 11.9)]:
        x = np.linspace(lo, hi, 25)
        _knots(x, 4, 0)
        _knots(x, 10, 0)


def test_get_knots_quantile_default():
    x = np.random.default_rng(1).gamma(2.0, size=80)
    keep(get_knots_bsplines(x, df=9, degree=3))


def test_UnivariateBSplines_equal_uniform_x():
    x = np.random.default_rng(2).uniform(-2, 5, size=60)
    _keep_smoother(UnivariateBSplines(x, df=9, degree=3, **EQ), np.sort(x)[::7])


def test_UnivariateBSplines_equal_large_offset():
    x = 1e8 + np.random.default_rng(3).uniform(0, 1, size=50)
    _keep_smoother(UnivariateBSplines(x, df=8, degree=3, **EQ), np.sort(x)[::7])


def test_UnivariateBSplines_equal_float32_x():
    x = np.random.default_rng(4).uniform(0, 10, size=50).astype(np.float32)
    _keep_smoother(UnivariateBSplines(x, df=8, degree=3, **EQ), np.sort(x)[::7])


def _design(x, df, degree):
    knots = get_knots_bsplines(x, df=df, degree=degree, spacing="equal")
    keep(knots)
    keep(_eval_bspline_basis(x, knots, degree, deriv=0))


def test_bspline_basis_equal_degree0_data_on_knots():
    _design(np.arange(0, 13, dtype=float), 6, 0)


def test_bspline_basis_equal_degree1_data_on_knots():
    _design(np.linspace(0, 1, 11), 6, 1)


def _gam(x, y, family=None, **kwds):
    k = x.shape[1]
    bs = BSplines(x, df=[8] * k, degree=[3] * k, knot_kwds=[dict(EQ)] * k)
    kw = {} if family is None else {"family": family}
    res = GLMGam(y, smoother=bs, **kwds, **kw).fit()
    keep(res.params)
    keep(res.bse)
    keep(res.fittedvalues)
    return res, bs


def test_GLMGam_gaussian_equal_spacing_predict():
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 4, size=(80, 1))
    y = np.sin(x[:, 0]) + 0.2 * rng.normal(size=80)
    res, _ = _gam(x, y, alpha=[0.5])
    keep(res.predict(exog_smooth=np.array([[x.min()], [1.0], [x.max()]])))


def test_GLMGam_poisson_two_smooths_equal_spacing():
    rng = np.random.default_rng(6)
    x = np.column_stack([rng.uniform(-1, 1, 90), rng.uniform(100, 200, 90)])
    y = rng.poisson(np.exp(0.5 + x[:, 0]))
    _gam(x, y, family=sm.families.Poisson(), alpha=[1.0, 10.0])


def test_GLMGam_year_covariate_equal_spacing():
    rng = np.random.default_rng(7)
    x = rng.integers(1950, 2025, size=(70, 1)).astype(float)
    y = 0.02 * x[:, 0] + rng.normal(size=70)
    _gam(x, y, alpha=[2.0])


def test_BSplines_mixed_equal_and_quantile_spacing():
    x = np.random.default_rng(8).normal(size=(60, 2))
    bs = BSplines(x, df=[7, 7], degree=[3, 3], knot_kwds=[dict(EQ), {}])
    keep(bs.basis)
    for s in bs.smoothers:
        keep(s.knots)
    for p in bs.penalty_matrices:
        keep(p)
