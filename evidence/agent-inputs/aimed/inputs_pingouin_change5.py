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

ALTS = ["greater", "less", "two-sided"]


def bf(r, n, **kw):
    for alt in ALTS:
        keep(pg.bayesfactor_pearson(r, n, alternative=alt, **kw))


def bf_col(df):
    keep([float(v) for v in df["BF10"]])


def test_bayesfactor_pearson_moderate_r():
    for r, n in [(0.3, 30), (-0.3, 30), (0.5, 50), (0.0, 20), (0.1, 100)]:
        bf(r, n)


def test_bayesfactor_pearson_strong_r_moderate_n():
    for r in [0.8, -0.8, 0.9, -0.9]:
        bf(r, 50)


def test_bayesfactor_pearson_strong_r_large_n():
    for r in [0.7, -0.7]:
        bf(r, 100)
        bf(r, 200)


def test_bayesfactor_pearson_very_strong_r_wrong_sign():
    for r, n in [(0.95, 80), (-0.95, 80), (0.99, 40), (-0.99, 40), (0.999, 20), (-0.999, 20)]:
        bf(r, n)


def test_bayesfactor_pearson_large_n_small_r():
    for r, n in [(0.05, 2000), (-0.2, 1000), (0.3, 500), (-0.4, 400)]:
        bf(r, n)


def test_bayesfactor_pearson_small_n():
    for n in [2, 3, 4, 5]:
        bf(0.6, n)
        bf(-0.95, n)


def test_bayesfactor_pearson_kappa_values():
    for k in [0.1, 0.333, 0.5, 2.0, 5.0]:
        bf(0.6, 40, kappa=k)
        bf(-0.85, 60, kappa=k)


def test_bayesfactor_pearson_tiny_r():
    for r in [1e-12, -1e-8, 1e-3]:
        bf(r, 25)


def test_bayesfactor_pearson_numpy_scalar_inputs():
    bf(np.float64(0.45), np.int64(35))
    bf(np.float32(-0.45), 35)


def test_bayesfactor_pearson_wetzels_and_invalid_r():
    bf(0.5, 40, method="wetzels")
    keep(pg.bayesfactor_pearson(np.nan, 40, alternative="greater"))
    keep(pg.bayesfactor_pearson(0.4, 1, alternative="less"))


def _xy(slope, n, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return x, slope * x + rng.normal(size=n)


def test_corr_one_sided_moderate_and_strong():
    for slope, n in [(0.3, 30), (-1.0, 60), (3.0, 80), (-5.0, 100)]:
        x, y = _xy(slope, n)
        for alt in ALTS:
            res = pg.corr(x, y, alternative=alt)
            keep(res)
            bf_col(res)


def test_corr_one_sided_without_bf_formatting():
    old = pg.options.copy()
    pg.options["round.column.BF10"] = None
    try:
        for slope in [0.2, -2.0, 6.0]:
            x, y = _xy(slope, 50, seed=2)
            for alt in ["greater", "less"]:
                keep(pg.corr(x, y, alternative=alt)["BF10"].to_numpy(dtype=float))
    finally:
        pg.options.clear()
        pg.options.update(old)


def test_pairwise_corr_one_sided():
    rng = np.random.default_rng(3)
    z = rng.normal(size=70)
    df = pd.DataFrame({"a": z, "b": z + 0.2 * rng.normal(size=70), "c": -z + 0.3 * rng.normal(size=70),
                       "d": rng.normal(size=70)})
    for alt in ["greater", "less"]:
        res = pg.pairwise_corr(df, alternative=alt)
        keep(res)
        bf_col(res)
