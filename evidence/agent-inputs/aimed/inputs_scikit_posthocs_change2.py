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



import scikit_posthocs as sp


def _sample(seed=3, n=50, out=(9.0, -8.0, 7.5)):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    x[[4, 17, 31][: len(out)]] = out
    return x


def _both(x, *args, **kw):
    keep(sp.outliers_gesd(x, *args, hypo=True, **kw))
    keep(sp.outliers_gesd(x, *args, hypo=False, **kw))


def test_gesd_unsorted_with_three_outliers():
    _both(_sample())


def test_gesd_sorted_input():
    _both(np.sort(_sample()))


def test_gesd_reverse_sorted_input():
    _both(np.sort(_sample())[::-1])


def test_gesd_docstring_data_shuffled():
    data = np.array([-0.25, 0.68, 0.94, 1.15, 1.2, 1.26, 1.26, 1.34, 1.38, 1.43, 1.49, 1.49,
                     1.55, 1.56, 1.58, 1.65, 1.69, 1.7, 1.76, 1.77, 1.81, 1.91, 1.94, 1.96,
                     1.99, 2.06, 2.09, 2.1, 2.14, 2.15, 2.23, 2.24, 2.26, 2.35, 2.37, 2.4,
                     2.47, 2.54, 2.62, 2.64, 2.9, 2.92, 2.92, 2.93, 3.21, 3.26, 3.3, 3.59,
                     3.68, 4.3, 4.64, 5.34, 5.42, 6.01])
    _both(data)
    _both(np.random.default_rng(2).permutation(data))


def test_gesd_list_input_one_outlier_first():
    _both([50.0, 1.2, 0.8, 1.0, 1.1, 0.9, 1.3, 0.7, 1.05, 0.95], 2)


def test_gesd_integer_input_with_tied_outliers():
    _both(np.array([100, 10, 11, 9, 10, 100, 12, 8, 10, 11, 9, 10, 10, 11, 9, 10]), 4)


def test_gesd_duplicates_symmetric_extremes():
    _both(np.array([0, 20, 0.1, -0.1, -20, 0.2, -0.2, 0, 20, 0.1, -0.1, 0, 0.05, -0.05]), 3)


def test_gesd_no_outliers():
    _both(np.random.default_rng(8).normal(size=40))


def test_gesd_single_candidate_alpha_001():
    _both(_sample(seed=9, out=(12.0,)), 1, alpha=0.01)


def test_gesd_many_candidates_report_true():
    _both(_sample(seed=10, n=100), 10, report=True)


def test_gesd_alpha_010_skewed():
    _both(np.random.default_rng(11).lognormal(0, 1.2, 60), 8, alpha=0.1)


def test_gesd_masking_cluster():
    rng = np.random.default_rng(12)
    x = np.concatenate([rng.normal(0, 1, 30), [15, 15.5, 16, 15.2]])
    _both(rng.permutation(x), 6)


def test_gesd_with_nan():
    x = _sample()
    x[0] = np.nan
    _both(x, 3)
