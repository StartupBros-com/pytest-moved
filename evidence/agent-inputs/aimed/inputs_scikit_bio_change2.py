"""Inputs for scikit-bio, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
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

from skbio.stats.composition import ancom, ancombc, dirmult_lme, dirmult_ttest, struc_zero


def counts(n=18, m=10, seed=0, effect=4.0, groups=3, dtype=np.int64):
    rng = np.random.default_rng(seed)
    g = np.arange(n) % groups
    mu = rng.uniform(10, 200, size=m) * np.ones((n, 1))
    mu[g == 1, :3] *= effect
    mu[g == 2, 2:5] /= effect
    table = (rng.poisson(mu * rng.uniform(0.5, 2, size=(n, 1))) + 1).astype(dtype)
    meta = pd.DataFrame(
        {"grp": np.array(list("abcdef"))[g], "age": rng.uniform(20, 70, size=n)},
        index=["s%d" % i for i in range(n)],
    )
    df = pd.DataFrame(table, index=meta.index, columns=["f%d" % i for i in range(m)])
    return df, meta


def run_ancombc(table, meta, formula, grouping=None, **kw):
    res = ancombc(table, meta, formula, grouping=grouping, **kw)
    glob = None
    if hasattr(res, "result"):
        main = res.result
        if grouping is not None:
            glob = res.global_test()
    elif isinstance(res, tuple):
        main, glob = res
    else:
        main = res
    keep(main)
    if glob is not None:
        keep(glob)


def test_ancombc_two_groups():
    t, m = counts(groups=2)
    run_ancombc(t, m, "grp")


def test_ancombc_covariates_with_global_test():
    t, m = counts(n=30, m=15, seed=1)
    run_ancombc(t, m, "grp + age", grouping="grp")


def test_ancombc_global_test_four_groups_bh_no_intercept():
    t, m = counts(n=24, m=8, seed=2, groups=4, effect=1.5)
    run_ancombc(t, m, "0 + grp", grouping="grp", p_adjust="bh", alpha=0.2)
    run_ancombc(t, m, "grp", grouping="grp", p_adjust="bonferroni")


def test_ancombc_float32_and_float16_table():
    t, m = counts(seed=3, m=12)
    run_ancombc(t.astype(np.float32), m, "grp + age", grouping="grp")
    run_ancombc((t / 7).astype(np.float16), m, "grp")


def test_ancombc_relative_abundances_array_input():
    t, m = counts(seed=4, m=20)
    x = t.to_numpy() / t.to_numpy().sum(1, keepdims=True)
    run_ancombc(x, m.reset_index(drop=True), "grp + age")


def test_ancombc_few_features_and_max_iter():
    t, m = counts(seed=5, m=4)
    run_ancombc(t, m, "grp")
    run_ancombc(t, m, "grp", max_iter=1)
    run_ancombc(t, m, "grp", tol=1e-2, p_adjust="sidak")


def test_ancombc_badly_scaled_and_collinear_covariates():
    t, m = counts(seed=6)
    m["big"] = m["age"] * 1e6 + 1e9
    m["twice"] = m["age"] * 2
    run_ancombc(t, m, "big")
    run_ancombc(t, m, "age + twice")


def test_ancombc_interaction_formula_and_shuffled_metadata():
    t, m = counts(n=24, m=9, seed=7)
    m["sex"] = np.array(["f", "m"])[(np.arange(24) // 3) % 2]
    run_ancombc(t, m.iloc[::-1], "grp * sex + np.log(age)", grouping="grp")


def dup_counts(seed, n=18, base=6, copies=4, groups=3, effect=1.6):
    t, m = counts(n=n, m=base, seed=seed, groups=groups, effect=effect)
    for k in range(copies):
        t["dup%d" % k] = t["f%d" % (k % 2)]
    return t, m


@pytest.mark.parametrize("p_adjust", ["holm", "bh", "bonferroni"])
def test_ancom_duplicate_features_nan_pvalues(p_adjust):
    for seed in (0, 1, 2, 3):
        t, m = dup_counts(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res, pct = ancom(t, m["grp"], p_adjust=p_adjust, alpha=0.05)
        keep(res)
        keep(pct)


def test_ancom_ordinary_p_adjust_names():
    t, m = counts(seed=8, effect=1.7, m=12)
    for p_adjust in ("holm-bonferroni", "fdr_bh", "benjamini-hochberg", "fdr_by", None):
        res, pct = ancom(t, m["grp"], p_adjust=p_adjust)
        keep(res)
        keep(pct)


@pytest.mark.parametrize("p_adjust", ["holm", "bh", "bonferroni", "sidak"])
def test_dirmult_ttest_p_adjust(p_adjust):
    t, m = counts(seed=9, groups=2, effect=1.8, m=12)
    keep(dirmult_ttest(t, m["grp"], "b", "a", draws=16, seed=1, p_adjust=p_adjust))


def test_dirmult_ttest_single_sample_treatment_nan():
    t, m = counts(seed=10, groups=2, n=6, m=5)
    grp = ["b"] + ["a"] * 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep(dirmult_ttest(t, grp, "b", "a", draws=8, seed=1))


@pytest.mark.parametrize("p_adjust", ["holm", "bh"])
def test_dirmult_lme_two_covariates(p_adjust):
    t, m = counts(n=12, m=4, seed=11, groups=2, effect=1.5)
    m["subj"] = np.repeat(np.arange(4), 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep(dirmult_lme(t, m, "age + grp", grouping="subj", draws=4, seed=2, p_adjust=p_adjust))


def test_struc_zero_with_zeros():
    t, m = counts(seed=12)
    t.iloc[::3, 0] = 0
    keep(struc_zero(t, m, "grp").to_numpy())
    keep(struc_zero(t, m, "grp", neg_lb=True).to_numpy())
