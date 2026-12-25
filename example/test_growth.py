import numpy as np
import pytest

from growth import growth_rate

HOURS = np.arange(10)
COUNTS = [102, 119, 151, 178, 225, 262, 340, 391, 489, 604]


def test_rate():
    rate, _ = growth_rate(HOURS, COUNTS)
    assert rate == pytest.approx(0.2, rel=0.05)


def test_error_bar():
    _, error = growth_rate(HOURS, COUNTS)
    assert error == pytest.approx(0.0026, rel=0.2)


def test_perfect_growth_has_no_error():
    _, error = growth_rate(HOURS, 100 * np.exp(0.2 * HOURS))
    assert error < 1e-12
