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


import warnings

import statsmodels.api as sm
from statsmodels.genmod.families import links, varfuncs
from statsmodels.genmod.qif import QIF, QIFExchangeable, QIFIndependence

MU = np.array([0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99])


def _binary(n=120, b=(-0.3, 0.8), seed=1):
    rng = np.random.default_rng(seed)
    x = sm.add_constant(rng.normal(size=(n, len(b) - 1)))
    p = 1 / (1 + np.exp(-x @ np.array(b)))
    return rng.binomial(1, p).astype(float), x


def _keep_fit(res):
    keep(res.params)
    keep(res.bse)
    keep(res.cov_params())


def test_variance_binary_call_and_deriv_interior_mu():
    keep(varfuncs.binary(MU))
    keep(varfuncs.binary.deriv(MU))


def test_variance_Binomial_n10_call_and_deriv():
    v = varfuncs.Binomial(n=10)
    mu = MU * 10
    keep(v(mu))
    keep(v.deriv(mu))
    keep(v.deriv(3.0))


def test_variance_Binomial_array_n_deriv():
    n = np.array([1, 2, 5, 10, 20, 50, 100])
    keep(varfuncs.Binomial(n=n).deriv(MU * n))


def test_variance_binary_deriv_at_and_outside_bounds():
    mu = np.array([-0.5, -1e-20, 0.0, 1e-18, 1.0, 1 - 1e-18, 1.3, 4.0, np.nan])
    keep(varfuncs.binary.deriv(mu))


def test_family_Binomial_variance_deriv_after_two_column_endog():
    fam = sm.families.Binomial()
    y = np.array([[3, 7], [5, 5], [9, 1]], float)
    prop, n = fam.initialize(y, np.ones(3))
    keep(prop)
    keep(fam.variance.deriv(prop))


def test_GLM_logit_fit_newton_and_influence():
    y, x = _binary()
    model = sm.GLM(y, x, family=sm.families.Binomial())
    res = model.fit(method="newton", disp=0)
    _keep_fit(res)
    keep(model.hessian(res.params, observed=True))
    keep(res.get_influence().hat_matrix_diag)


def test_GLM_probit_two_column_counts_observed_hessian():
    rng = np.random.default_rng(2)
    x = sm.add_constant(rng.normal(size=(40, 1)))
    s = rng.binomial(15, 1 / (1 + np.exp(-x[:, 1])))
    y = np.column_stack([s, 15 - s])
    model = sm.GLM(y, x, family=sm.families.Binomial(link=links.Probit()))
    res = model.fit()
    _keep_fit(res)
    keep(model.hessian(res.params, observed=True))
    keep(res.get_hat_matrix_diag(observed=True))


def test_GLM_log_link_hessian_at_params_with_mu_above_one():
    y, x = _binary()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.GLM(y, x, family=sm.families.Binomial(link=links.Log()))
        params = np.array([-0.4, 0.6])
        keep(model.predict(params))
        keep(model.hessian(params, observed=True))
        keep(model.hessian_factor(params, observed=True))
        keep(model.hessian(params, observed=False))


def test_GLM_identity_link_hessian_at_params_with_mu_outside_unit():
    y, x = _binary()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.GLM(y, x, family=sm.families.Binomial(link=links.Identity()))
        params = np.array([0.5, 0.35])
        keep(model.predict(params))
        keep(model.hessian_factor(params, observed=True))
        keep(model.hessian(params))


def _uniform_log_binary(n, a, b, seed):
    rng = np.random.default_rng(seed)
    x = sm.add_constant(rng.uniform(0, 1, size=n))
    y = rng.binomial(1, np.minimum(np.exp(a + b * x[:, 1]), 1)).astype(float)
    return y, x


def test_GLM_log_link_fit_newton_from_irls_solution():
    y, x = _uniform_log_binary(300, -1.6, 0.8, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.GLM(y, x, family=sm.families.Binomial(link=links.Log()))
        start = model.fit(start_params=[-1.5, 0.5]).params
        res = model.fit(method="newton", start_params=start, disp=0)
        _keep_fit(res)
        keep(model.hessian_factor(res.params, observed=True))


def test_GLM_log_link_irls_high_prevalence_hessian():
    y, x = _uniform_log_binary(200, -0.7, 0.68, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.GLM(y, x, family=sm.families.Binomial(link=links.Log()))
        res = model.fit(start_params=[-0.7, 0.5], maxiter=30)
        _keep_fit(res)
        keep(res.mu)
        keep(model.hessian_factor(res.params, observed=True))
        keep(model.hessian(np.array([-0.5, 0.8]), observed=True))


def test_GLM_logit_separated_data_observed_hessian():
    x = sm.add_constant(np.linspace(-3, 3, 30))
    y = (x[:, 1] > 0).astype(float)
    model = sm.GLM(y, x, family=sm.families.Binomial())
    keep(model.hessian(np.array([0.0, 40.0]), observed=True))
    keep(model.hessian_factor(np.array([0.0, 40.0]), observed=True))


def test_GLM_cloglog_score_test_observed():
    y, x = _binary(n=150, b=(-0.5, 0.6, 0.2), seed=5)
    model = sm.GLM(y, x[:, :2], family=sm.families.Binomial(link=links.CLogLog()))
    res = model.fit()
    for v in res.score_test(exog_extra=x[:, 2:]):
        keep(v)


def _qif(link, b, cov_struct, seed=6):
    y, x = _binary(n=160, b=b, seed=seed)
    groups = np.repeat(np.arange(40), 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = QIF(y, x, groups=groups, family=sm.families.Binomial(link=link),
                    cov_struct=cov_struct)
        for v in model.objective(np.asarray(b) * 0.8):
            keep(v)
        res = model.fit()
        keep(res.params)
        keep(res.bse)


def test_QIF_logit_exchangeable_fit():
    _qif(links.Logit(), (-0.3, 0.8), QIFExchangeable())


def test_QIF_probit_independence_fit():
    _qif(links.Probit(), (-0.3, 0.6), QIFIndependence())


def test_QIF_log_link_objective_with_mu_above_one():
    y, x = _binary(n=80)
    groups = np.repeat(np.arange(20), 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = QIF(y, x, groups=groups,
                    family=sm.families.Binomial(link=links.Log()),
                    cov_struct=QIFIndependence())
        out = model.objective(np.array([-0.5, 0.3]))
        for v in out:
            keep(v)


def test_GLM_custom_variance_Binomial_n8_fit_newton():
    rng = np.random.default_rng(7)
    x = sm.add_constant(rng.normal(size=(60, 1)))
    y = rng.binomial(8, 1 / (1 + np.exp(-x[:, 1]))) / 8
    fam = sm.families.Binomial(link=links.Probit())
    fam.variance = varfuncs.Binomial(n=8)
    model = sm.GLM(y, x, family=fam)
    res = model.fit()
    _keep_fit(res)
    keep(model.hessian(res.params, observed=True))
