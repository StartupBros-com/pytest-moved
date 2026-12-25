"""How fast does it grow? A straight line through log(counts), with the error bar of its slope."""
import numpy as np


def growth_rate(hours, counts):
    """Growth per hour and its standard error."""
    hours, y = np.asarray(hours, float), np.log(counts)
    x = hours - hours.mean()
    rate = (x * y).sum() / (x * x).sum()
    residuals = y - y.mean() - rate * x
    free = len(y) - 2  # the slope and the height of the line were both fitted
    variance = (residuals**2).sum() / free
    return rate, np.sqrt(variance / (x * x).sum())
