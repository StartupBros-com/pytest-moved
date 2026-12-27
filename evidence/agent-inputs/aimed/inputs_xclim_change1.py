"""Inputs for xclim, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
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

import xarray as xr

import xclim
from xclim import atmos, compute


def series(values, units, standard_name=None, start="2001-01-01"):
    time = xr.date_range(start, periods=len(values), freq="D")
    attrs = {"units": units}
    if standard_name:
        attrs["standard_name"] = standard_name
    if units in ("K", "degC", "degF"):
        attrs["units_metadata"] = "temperature: on_scale"
    return xr.DataArray(np.asarray(values, float), dims="time", coords={"time": time}, attrs=attrs)


def conv(c, units):
    return {"degC": c, "K": c + 273.15, "degF": c * 9 / 5 + 32}[units]


def keep_out(out):
    """An indicator may hand back a Dataset; keep each of its variables."""
    if isinstance(out, xr.Dataset):
        for name in sorted(out.data_vars):
            keep(out[name])
    else:
        keep(out)


def temps(umax="degC", umin="degC", uavg="degC", n=730, seed=1, mean=12.0):
    rng = np.random.default_rng(seed)
    tas = mean + 10 * np.sin(np.arange(n) * 2 * np.pi / 365) + rng.normal(0, 3, n)
    tasmax = tas + rng.uniform(1, 8, n)
    tasmin = tas - rng.uniform(1, 8, n)
    return (
        series(conv(tasmax, umax), umax, "air_temperature"),
        series(conv(tasmin, umin), umin, "air_temperature"),
        series(conv(tas, uavg), uavg, "air_temperature"),
    )


def hdd(args, thresh="17 degC", freq="YS"):
    out = compute.degree_days_below_approximation(*args, thresh=thresh, freq=freq)
    keep(out)


def test_degree_days_below_approximation_all_degC():
    hdd(temps())
    hdd(temps(), thresh="290 K", freq="MS")


def test_degree_days_below_approximation_all_kelvin():
    hdd(temps("K", "K", "K"))


def test_degree_days_below_approximation_tasmax_degC_tas_K():
    hdd(temps("degC", "K", "K"))
    hdd(temps("degC", "degC", "K"), thresh="10 degC", freq="MS")


def test_degree_days_below_approximation_tasmax_K_tas_degC():
    hdd(temps("K", "degC", "degC"))
    hdd(temps("K", "K", "degC"), thresh="283.15 K")


def test_degree_days_below_approximation_tasmax_degF_tas_degC():
    hdd(temps("degF", "degC", "degC"))


def test_degree_days_below_approximation_tasmax_degC_tas_degF():
    hdd(temps("degC", "degF", "degF"), thresh="60 degF")


def test_degree_days_below_approximation_only_tasmin_differs():
    hdd(temps("degC", "K", "degC"))


def test_degree_days_below_approximation_each_branch_mixed_units():
    tasmax = series([10.0, 20.0, 22.0, 30.0, 17.0, 18.0], "degC", "air_temperature")
    tas = series(np.array([8.0, 15.0, 18.0, 25.0, 12.0, 17.0]) + 273.15, "K", "air_temperature")
    tasmin = series([5.0, 10.0, 12.0, 20.0, 8.0, 17.0], "degC", "air_temperature")
    hdd((tasmax, tasmin, tas))


def test_degree_days_below_approximation_dataarray_thresh_mixed_units():
    args = temps("degC", "K", "K", n=365)
    thresh = series(np.linspace(10, 20, 365), "degC")
    hdd(args, thresh=thresh, freq="MS")


def test_heating_degree_days_approximation_compute_mixed_units():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep(compute._threshold.heating_degree_days_approximation(*temps("degC", "K", "K")))
        keep(compute._threshold.heating_degree_days_approximation(*temps()))


def test_atmos_heating_degree_days_approximation_mixed_units_indexer():
    with xclim.set_options(check_missing="skip"):
        keep_out(atmos.heating_degree_days_approximation(*temps("K", "degC", "degC"), thresh="15 degC", freq="YS"))
        keep_out(atmos.heating_degree_days_approximation(*temps("degC", "K", "K"), freq="MS"))


def test_atmos_heating_degree_days_approximation_ordinary():
    keep_out(atmos.heating_degree_days_approximation(*temps("K", "K", "K")))


def snow(units, n=730, seed=5, standard_name="snowfall_flux"):
    rng = np.random.default_rng(seed)
    mm = np.where(rng.random(n) < 0.4, rng.gamma(1.0, 3.0, n), 0.0)
    mm[:6] = [0.0, 1.0, 0.999999, 1.000001, 10.0, np.nan]
    val = mm / 86400 if units == "kg m-2 s-1" else mm
    return series(val, units, standard_name, start="2001-07-01")


def test_snowfall_frequency_mm_per_day():
    keep(compute.snowfall_frequency(snow("mm/day")))
    keep(compute.snowfall_frequency(snow("mm/day"), thresh="5 mm/day", freq="MS"))


def test_snowfall_frequency_flux_with_flux_threshold():
    keep(compute.snowfall_frequency(snow("kg m-2 s-1"), thresh="1.1574074074074073e-05 kg m-2 s-1"))


def test_snowfall_frequency_flux_precipitation_standard_name_mm_threshold():
    prsn = snow("kg m-2 s-1", standard_name="solid_precipitation_flux")
    keep(compute.snowfall_frequency(prsn))
    keep(compute.snowfall_frequency(prsn, thresh="0.1 cm/day", freq="MS"))


def test_snowfall_frequency_mm_per_day_with_flux_threshold_lwe_name():
    prsn = snow("mm/day", standard_name="lwe_thickness_of_snowfall_amount")
    keep(compute.snowfall_frequency(prsn, thresh="2e-05 kg m-2 s-1"))


def test_atmos_snowfall_frequency_flux_default_and_month_indexer():
    with xclim.set_options(check_missing="skip"):
        keep_out(atmos.snowfall_frequency(snow("kg m-2 s-1")))
        keep_out(atmos.snowfall_frequency(snow("kg m-2 s-1"), thresh="3 mm/day", month=[12, 1, 2]))


def test_atmos_days_with_snow_flux_mm_bounds():
    keep_out(atmos.days_with_snow(snow("kg m-2 s-1"), low="1 mm/day", high="20 mm/day"))
