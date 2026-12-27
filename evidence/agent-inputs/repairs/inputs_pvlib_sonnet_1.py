"""Inputs for pvlib, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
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

from pvlib import solarposition, spa

# change.diff edits docstrings only, so these call the functions whose docstrings changed.


def times(tz, start="2020-03-07", periods=72, freq="7h", unit="ns"):
    return pd.date_range(start, periods=periods, freq=freq, tz=tz).as_unit(unit)


def unix(t):
    return np.array((t - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta("1s"))


def test_hour_angle_us_eastern_across_dst():
    t = times("US/Eastern")
    keep(solarposition.hour_angle(t, -78.0, 5.0))
    keep(solarposition.hour_angle(t, -78.0, np.linspace(-14, 16, len(t))))


def test_hour_angle_fixed_offsets_and_time_units():
    for tz in ("UTC", "Etc/GMT+4", "Asia/Kolkata", "Asia/Kathmandu"):
        for unit in ("s", "ms", "us", "ns"):
            keep(solarposition.hour_angle(times(tz, periods=12, unit=unit), 77.2, -3.5))


def test_hour_angle_dst_shift_at_midnight_nonexistent():
    t = times("America/Havana", start="2020-03-08 01:00", periods=10, freq="2h")
    keep(solarposition.hour_angle(t, -82.4, 1.0))


def test_sun_rise_set_transit_geometric_oslo_and_quito():
    for tz, lat, lon in (("Europe/Oslo", 59.9, 10.7), ("America/Guayaquil", -0.2, -78.5)):
        t = times(tz, periods=20, freq="D")
        dec = solarposition.declination_spencer71(t.dayofyear)
        eot = solarposition.equation_of_time_spencer71(t.dayofyear)
        for out in solarposition.sun_rise_set_transit_geometric(t, lat, lon, np.asarray(dec), np.asarray(eot)):
            keep(unix(out))


def test_spa_solar_position_numpy_from_unixtime():
    t = times("US/Arizona", periods=30, freq="11h")
    keep(spa.solar_position(unix(t), 32.2, -110.9, 700, 930, 20, 69.0, 0.5667, numthreads=1))


def test_spa_solar_position_sst_and_polar_latitude():
    u = unix(times("UTC", start="1900-06-21", periods=10, freq="3h"))
    keep(spa.solar_position(u, 78.2, 15.6, 0, 1013.25, -5, 0.0, 0.5667, numthreads=1))
    keep(spa.solar_position(u, -89.9, 0, 2800, 700, -40, 67.0, 0.5667, numthreads=1, sst=True))


def test_spa_earthsun_distance_from_unixtime():
    u = unix(times("UTC", periods=40, freq="10D"))
    keep(spa.earthsun_distance(u, 67.0, numthreads=1))


def test_solarposition_get_solarposition_and_nrel_earthsun_distance():
    t = times("Europe/Berlin", periods=30, freq="5h")
    keep(solarposition.get_solarposition(t, 52.5, 13.4, altitude=30, temperature=10))
    keep(solarposition.nrel_earthsun_distance(t))


def test_solarposition_sun_rise_set_transit_spa():
    t = times("US/Mountain", start="2020-03-05", periods=8, freq="D")
    out = solarposition.sun_rise_set_transit_spa(t, 39.7, -105.2)
    for col in out.columns:
        keep(unix(pd.DatetimeIndex(out[col])))
