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


from skbio.stats.distance import DistanceMatrix, permanova


def dm_of(n, dtype, seed, shift=0.0, groups=3, scale=1.0, offset=0.0):
    rng = np.random.default_rng(seed)
    g = np.arange(n) % groups
    x = rng.standard_normal((n, 5)) + shift * g[:, None]
    d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)) * scale
    d = d + offset
    np.fill_diagonal(d, 0)
    d = np.triu(d) + np.triu(d, 1).T
    return DistanceMatrix(d.astype(dtype)), ["g%d" % i for i in g]


def keep_result(res):
    keep([res["test statistic"], res["p-value"], res["sample size"], res["number of groups"]])


def run(dm, grouping, **kw):
    kw.setdefault("permutations", 99)
    kw.setdefault("seed", 42)
    keep_result(permanova(dm, grouping, **kw))


def test_permanova_float32_small():
    run(*dm_of(12, np.float32, 0, shift=0.5))


def test_permanova_float64_small():
    run(*dm_of(12, np.float64, 0, shift=0.5))


def test_permanova_float32_no_group_effect_200():
    run(*dm_of(200, np.float32, 1))


def test_permanova_float32_no_group_effect_600():
    run(*dm_of(600, np.float32, 2), permutations=19)


def test_permanova_float32_distances_near_one_1000():
    run(*dm_of(1000, np.float32, 3, scale=1e-3, offset=1.0), permutations=9)


def test_permanova_float32_large_magnitudes():
    run(*dm_of(300, np.float32, 4, scale=1e4), permutations=49)


def test_permanova_float32_squares_overflow_float32():
    run(*dm_of(20, np.float32, 5, shift=0.3, scale=1e19))


def test_permanova_float32_tiny_distances_underflow():
    run(*dm_of(20, np.float32, 6, shift=0.3, scale=1e-22))


def test_permanova_float32_strong_effect():
    run(*dm_of(150, np.float32, 7, shift=20.0))


def test_permanova_float32_many_small_groups_ties():
    run(*dm_of(90, np.float32, 8, groups=30), permutations=199)


def test_permanova_float32_binary_distances_many_ties():
    rng = np.random.default_rng(9)
    d = rng.integers(1, 3, size=(60, 60)).astype(np.float32) / 3
    d = np.triu(d, 1)
    run(DistanceMatrix(d + d.T), [i % 2 for i in range(60)], permutations=999)


def test_permanova_float32_zero_permutations():
    run(*dm_of(400, np.float32, 10), permutations=0)


def test_permanova_float32_condensed_matrix():
    dm, g = dm_of(300, np.float32, 11)
    cond = DistanceMatrix(dm.data, dm.ids, condensed=True)
    keep(cond.data.dtype.itemsize)
    run(cond, g, permutations=49)


def test_permanova_float32_dataframe_grouping():
    import pandas as pd

    dm, g = dm_of(100, np.float32, 12, shift=0.1)
    df = pd.DataFrame({"grp": g}, index=dm.ids).iloc[::-1]
    run(dm, df, column="grp")


@pytest.mark.parametrize("dtype,n", [(np.float32, 12), (np.float32, 300), (np.float64, 60)])
def test_private_permanova_array_api_on_numpy_array(dtype, n):
    # the array-API path is only reached publicly with a non-NumPy buffer
    from skbio.stats.distance._permanova import _permanova_array_api

    dm, g = dm_of(n, dtype, 13)
    keep_result(_permanova_array_api(np.asarray(dm.data), g, None, 19, 42, ids=dm.ids))
