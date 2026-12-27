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

import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


def _data(n=60, seed=1):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "a": np.array(list("abc"))[np.arange(n) % 3],
        "b": np.array(list("uv"))[(np.arange(n) // 3) % 2],
        "x": rng.normal(size=n),
        "z": rng.normal(size=n),
    })
    d["y"] = 1 + 0.5 * d.x + (d.a == "b") + rng.normal(size=n)
    d["count"] = rng.poisson(np.exp(0.3 + 0.2 * d.x))
    d["bin"] = rng.binomial(1, 1 / (1 + np.exp(-d.x)))
    d["g"] = np.arange(n) % 3
    d["x2"] = 2 * d.x
    return d


def _keep_terms(res, **kwds):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = res.wald_test_terms(**kwds)
    t = w.table
    keep([np.squeeze(v) for v in t["statistic"]])
    keep([np.squeeze(v) for v in t["pvalue"]])
    keep(np.asarray(t["df_constraint"], float))
    if "df_denom" in t:
        keep(np.asarray(t["df_denom"], float))


def test_ols_formula_full_rank_interaction():
    res = smf.ols("y ~ C(a) * C(b) + x", _data()).fit()
    _keep_terms(res)
    _keep_terms(res, skip_single=True, scalar=False)


def test_ols_interaction_with_empty_cell():
    d = _data()
    d = d[~((d.a == "c") & (d.b == "v"))]
    _keep_terms(smf.ols("y ~ C(a) * C(b)", d).fit())


def test_glm_poisson_interaction_with_empty_cell():
    d = _data()
    d = d[~((d.a == "c") & (d.b == "v"))]
    _keep_terms(smf.glm("count ~ C(a) * C(b)", d, family=sm.families.Poisson()).fit())


def test_ols_collinear_columns_combine_terms():
    res = smf.ols("y ~ x + x2 + z", _data()).fit()
    _keep_terms(res, combine_terms=["x"])


def test_ols_nested_factor_collinear():
    d = _data()
    d["a2"] = d["a"].map({"a": "p", "b": "q", "c": "q"})
    _keep_terms(smf.ols("y ~ C(a) + C(a2)", d).fit(), combine_terms=["C(a"])


def test_ols_cluster_robust_three_groups():
    d = _data()
    res = smf.ols("y ~ C(a) * C(b) + x + z", d).fit(
        cov_type="cluster", cov_kwds={"groups": d.g})
    _keep_terms(res, combine_terms=["C(a)"])


def test_poisson_cluster_robust_three_groups_chi2():
    d = _data()
    res = smf.poisson("count ~ C(a) * C(b) + x", d).fit(
        cov_type="cluster", cov_kwds={"groups": d.g}, disp=0)
    _keep_terms(res, combine_terms=["C(a)", "x"])


def test_ols_hc0_singleton_level():
    d = _data()
    d.loc[0, "a"] = "d"
    _keep_terms(smf.ols("y ~ C(a) + x", d).fit(cov_type="HC0"), combine_terms=["C(a)"])


def test_ols_extra_constraints_duplicated_rows():
    res = smf.ols("y ~ x + z", _data()).fit()
    extra = [("dup", np.array([[0, 1.0, 0], [0, 1.0, 0]])),
             ("dep", np.array([[0, 1.0, 0], [0, 0, 1.0], [0, 1.0, 1.0]]))]
    _keep_terms(res, extra_constraints=extra)
    _keep_terms(res, extra_constraints=extra, scalar=False)


def test_logit_formula_extra_constraints_dependent_chi2():
    res = smf.logit("bin ~ x + z", _data()).fit(disp=0)
    extra = [("dep", np.array([[0, 1.0, -1.0], [0, -2.0, 2.0]]))]
    _keep_terms(res, extra_constraints=extra)


def test_ols_arrays_without_formula_collinear_combine():
    d = _data()
    X = np.column_stack([np.ones(len(d)), d.x, d.x2, d.z])
    res = sm.OLS(d.y.to_numpy(), X).fit()
    _keep_terms(res, combine_terms=["x"])
    _keep_terms(res, skip_single=True, combine_terms=["x"])


def test_glm_binomial_arrays_full_rank_combine():
    d = _data()
    X = sm.add_constant(d[["x", "z"]])
    res = sm.GLM(d.bin, X, family=sm.families.Binomial()).fit()
    _keep_terms(res, combine_terms=["x", "z"])


def test_ols_use_t_false_and_robust_use_t():
    d = _data()
    d = d[~((d.a == "c") & (d.b == "v"))]
    _keep_terms(smf.ols("y ~ C(a) * C(b)", d).fit(use_t=False))
    _keep_terms(smf.ols("y ~ C(a) * C(b)", d).fit(cov_type="HC1", use_t=True))


def test_wls_all_zero_regressor():
    d = _data()
    d["zero"] = 0.0
    res = smf.wls("y ~ x + zero + z", d, weights=np.linspace(1, 2, len(d))).fit()
    _keep_terms(res, combine_terms=["z"])
