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


import xarray as xr

from xclim import analog, ensembles
from xclim.compute import clix, generic, helpers, reducers, run_length as rl, stats
from xclim.compute import _agro as agro
from xclim.compute import _anuclim as anu
from xclim.compute import _hydrology as hyd
from xclim.compute import _multivariate as mv
from xclim.compute import _simple as si
from xclim.compute import _synoptic as syn
from xclim.compute import _threshold as th
from xclim.compute import classify
from xclim.compute import converters as cv
from xclim.compute import fire
from xclim.core import bootstrapping, calendar as cal, dataflags, formatting, missing, units, utils


def keep_all(obj):
    """Keep every numeric array in a DataArray, Dataset, tuple, list or dict."""
    if isinstance(obj, xr.Dataset):
        for name in sorted(obj.data_vars, key=str):
            keep_all(obj[name])
    elif isinstance(obj, (tuple, list)):
        for o in obj:
            keep_all(o)
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            keep_all(obj[k])
    else:
        arr = np.asarray(getattr(obj, "values", obj))
        if arr.dtype.kind in "biufc":
            keep(arr)
        elif arr.dtype.kind == "m":
            keep(arr / np.timedelta64(1, "D"))
        elif arr.dtype.kind == "M":
            keep((arr - np.datetime64("2000-01-01")) / np.timedelta64(1, "D"))


def series(values, unit, name="x", sn=None, start="2000-01-01", freq="D", calendar="standard", lat=45.0, cm=None):
    values = np.asarray(values)
    time = xr.date_range(start, periods=len(values), freq=freq, calendar=calendar, use_cftime=calendar != "standard")
    attrs = {"units": unit}
    if sn:
        attrs["standard_name"] = sn
    if cm:
        attrs["cell_methods"] = cm
    da = xr.DataArray(values, coords={"time": time}, dims="time", name=name, attrs=attrs)
    if lat is not None:
        da = da.assign_coords(lat=xr.DataArray(lat, attrs={"units": "degrees_north", "standard_name": "latitude"}))
    return da


N = 1096


def season_wave(n=N, mean=8.0, amp=14.0, noise=4.0, seed=1):
    rng = np.random.default_rng(seed)
    doy = np.arange(n) % 365.25
    return mean - amp * np.cos(2 * np.pi * (doy - 15) / 365.25) + rng.normal(0, noise, n)


def tas(n=N, seed=1, mean=8.0, gaps=False, **kw):
    v = season_wave(n, mean=mean, seed=seed)
    if gaps:
        v[40:45] = np.nan
        v[500] = np.nan
    return series(v, "degC", "tas", "air_temperature", cm="time: mean", **kw)


def tasmin(n=N, seed=2, **kw):
    return (tas(n, seed=1, **kw) - np.random.default_rng(seed).uniform(2, 9, n)).assign_attrs(
        units="degC", standard_name="air_temperature", cell_methods="time: minimum"
    ).rename("tasmin")


def tasmax(n=N, seed=3, **kw):
    return (tas(n, seed=1, **kw) + np.random.default_rng(seed).uniform(2, 9, n)).assign_attrs(
        units="degC", standard_name="air_temperature", cell_methods="time: maximum"
    ).rename("tasmax")


def pr_values(n=N, seed=4, wet=0.45):
    rng = np.random.default_rng(seed)
    return np.where(rng.random(n) < wet, rng.gamma(0.8, 8.0, n), 0.0)


def pr(n=N, seed=4, wet=0.45, unit="mm/d", name="pr", **kw):
    v = pr_values(n, seed, wet)
    if unit == "kg m-2 s-1":
        v = v / 86400
    return series(v, unit, name, "precipitation_flux", cm="time: mean", **kw)


def hurs(n=N, seed=5):
    return series(np.random.default_rng(seed).uniform(20, 100, n), "%", "hurs", "relative_humidity")


def wind(n=N, seed=6):
    return series(np.random.default_rng(seed).gamma(3, 1.7, n), "m s-1", "sfcWind", "wind_speed", cm="time: mean")


def snd(n=N, seed=7):
    v = np.clip(-season_wave(n, mean=4, amp=14, noise=5, seed=seed) / 40, 0, None)
    return series(v, "m", "snd", "surface_snow_thickness")


def snw(n=N, seed=7):
    return series(snd(n, seed).values * 300, "kg m-2", "snw", "surface_snow_amount")


def flow(n=N, seed=8):
    rng = np.random.default_rng(seed)
    v = 20 + np.convolve(rng.gamma(0.5, 30, n + 9), np.ones(10) / 10, "valid")
    return series(v, "m3 s-1", "rivo", "water_volume_transport_in_river_channel")


def rad(mean, seed, name, sn, n=N):
    v = season_wave(n, mean=mean, amp=-0.0 if mean > 250 else 90, noise=15, seed=seed)
    return series(np.clip(v, 0, None), "W m-2", name, sn)


def bools(n=400, seed=9, p=0.6):
    return series(np.random.default_rng(seed).random(n) < p, "", "cond", lat=None)


def each(*cases):
    """Run one test body over several options of the same call."""

    def deco(f):
        def test():
            for case in cases:
                f(*case) if isinstance(case, tuple) else f(case)

        test.__name__ = f.__name__
        return test

    return deco


# ---------------- simple and threshold indices ----------------


def test_simple_tas_monthly_with_gaps():
    for name in ['tg_max', 'tg_mean', 'tg_min']:
        keep_all(getattr(si, name)(tas(gaps=True), freq="MS"))


def test_simple_day_counts_kelvin_input():
    for name in ['frost_days', 'ice_days', 'hot_days']:
        da = units.convert_units_to(tas(), "K")
        keep_all(getattr(si, name)(da, freq="QS-DEC"))


def test_max_n_day_precipitation_window5_season():
    keep_all(si.max_n_day_precipitation_amount(pr(), window=5, freq="YS", month=[6, 7, 8]))


def test_max_pr_intensity_hourly_window6():
    keep_all(si.max_pr_intensity(pr(n=2000, freq="h"), window=6, freq="MS"))


def test_max_1day_precip_flux_units_and_sfcwind_stats():
    keep_all(si.max_1day_precipitation_amount(pr(unit="kg m-2 s-1"), freq="MS"))
    keep_all(si.sfcWind_max(wind(), freq="MS"))
    keep_all(si.sfcWind_min(wind(), freq="QS-DEC"))
    keep_all(si.snow_depth(snd(), freq="MS"))


def test_calm_and_windy_days():
    keep_all(th.calm_days(wind(), thresh="3 m s-1"))
    keep_all(th.windy_days(wind(), thresh="25 km h-1", freq="YS"))


def test_cold_spells():
    for name in ['cold_spell_days', 'cold_spell_frequency', 'cold_spell_max_length', 'cold_spell_total_length']:
        for rbr in [True, False]:
            keep_all(getattr(th, name)(tas(), thresh="0 degC", window=3, freq="MS", op="<=", resample_before_rl=rbr))


def test_snd_season():
    for name in ['snd_season_start', 'snd_season_end', 'snd_season_length']:
        keep_all(getattr(th, name)(snd(), thresh="3 cm", window=7))


def test_snw_season_start_end_length_storm_and_days_above():
    for f in (th.snw_season_start, th.snw_season_end, th.snw_season_length):
        keep_all(f(snw()))
    keep_all(th.snw_storm_days(snw(), thresh="3 kg m-2"))
    keep_all(th.snd_storm_days(snd(), thresh="1 cm"))
    keep_all(th.snw_days_above(snw(), op=">"))
    keep_all(th.snd_days_above(snd(), thresh="10 cm", freq="MS"))


def test_dry_days_le_flux_and_daily_pr_intensity_wetdays_prop():
    keep_all(th.dry_days(pr(unit="kg m-2 s-1"), thresh="0 mm/day", freq="MS", op="<="))
    for op in [">", ">="]:
        keep_all(th.daily_pr_intensity(pr(), thresh="2 mm/day", freq="MS", op=op))
        keep_all(th.wetdays(pr(), thresh="0 mm/day", freq="MS", op=op))
        keep_all(th.wetdays_prop(pr(), thresh="5 mm/day", freq="MS", condition=op))


@each(True, False)
def test_max_consecutive_wet_dry_monthly(rbr):
    keep_all(th.maximum_consecutive_wet_days(pr(wet=0.7), freq="MS", resample_before_rl=rbr))
    keep_all(th.maximum_consecutive_dry_days(pr(wet=0.2), freq="MS", resample_before_rl=rbr))


def test_degree_days_and_degree_days_approximation():
    for name in ['cooling_degree_days', 'growing_degree_days', 'heating_degree_days']:
        keep_all(getattr(th, name)(tas(gaps=True), freq="MS"))
    for name in ["cooling_degree_days_approximation", "heating_degree_days_approximation"]:
        keep_all(getattr(th, name)(tasmax(), tasmin(), tas(), thresh="12 degC", freq="MS"))


def test_growing_season_north_and_no_mid_date():
    for name in ['growing_season_start', 'growing_season_end', 'growing_season_length']:
        keep_all(getattr(th, name)(tas()))
        keep_all(getattr(th, name)(tas(), thresh="12 degC", window=3, mid_date=None))


def test_frost_free_season_and_frost_season_length_and_frost_free_spell():
    for name in ['frost_free_season_start', 'frost_free_season_end', 'frost_free_season_length']:
        keep_all(getattr(th, name)(tasmin(), thresh="2 degC", window=4))
    keep_all(th.frost_season_length(tasmin()))
    keep_all(th.frost_season_length(tasmin(), window=3, mid_date=None))
    keep_all(th.frost_free_spell_max_length(tasmin(), window=5, resample_before_rl=False, freq="MS"))


def test_last_spring_frost_and_first_day_below_above():
    keep_all(th.last_spring_frost(tasmin(), window=3))
    keep_all(th.last_spring_frost(tasmin(), before_date=None))
    keep_all(th.first_day_temperature_below(tas(), after_date="09-01", window=2))
    keep_all(th.first_day_temperature_above(tas(), thresh="15 degC", window=4))
    keep_all(th.first_day_temperature_above(tas(), thresh="60 degC"))


def test_snowfall_indices():
    p = pr().rename("prsn").assign_attrs(standard_name="snowfall_flux")
    keep_all(th.first_snowfall(p))
    keep_all(th.last_snowfall(p, thresh="5 mm/day"))
    keep_all(th.days_with_snow(p, low="1 mm/day", high="10 mm/day", freq="MS"))
    keep_all(th.snowfall_frequency(p, freq="MS"))
    keep_all(th.snowfall_intensity(p, thresh="3 mm/day", freq="MS"))


def test_hot_spell_max_magnitude_and_tx_tn_tg_days_above_below_and_warm_frequency():
    keep_all(th.hot_spell_max_magnitude(tasmax(), thresh="20 degC", window=2, freq="MS"))
    for f in (th.tn_days_above, th.tn_days_below, th.tg_days_above, th.tg_days_below, th.tx_days_above, th.tx_days_below):
        src = tasmin() if "tn" in f.__name__ else (tasmax() if "tx" in f.__name__ else tas())
        keep_all(f(src, thresh="7.5 degC", freq="MS"))
    keep_all(th.warm_day_frequency(tasmax(), thresh="25 degC", freq="MS"))
    keep_all(th.warm_night_frequency(tasmin(), thresh="10 degC", freq="MS", op=">="))


def test_hot_spells():
    for name in ['hot_spell_max_length', 'hot_spell_total_length', 'hot_spell_frequency']:
        for rbr in [True, False]:
            keep_all(getattr(th, name)(tasmax(), thresh="18 degC", window=4, freq="MS", op=">=", resample_before_rl=rbr))


def test_sea_ice_area_and_extent_and_rprctot():
    rng = np.random.default_rng(0)
    conc = xr.DataArray(rng.uniform(0, 100, (5, 3, 4)), dims=("time", "y", "x"), attrs={"units": "%", "standard_name": "sea_ice_area_fraction"})
    conc = conc.assign_coords(time=xr.date_range("2000-01-01", periods=5))
    area = xr.DataArray(rng.uniform(1, 2, (3, 4)) * 1e8, dims=("y", "x"), attrs={"units": "m2", "standard_name": "cell_area"})
    keep_all(th.sea_ice_area(conc, area))
    keep_all(th.sea_ice_extent(conc, area, thresh="30 %"))
    keep_all(th.rprctot(pr(), pr(seed=40, name="prc"), thresh="2 mm/day", freq="MS"))


@each((">", None, None), (">=", "04-01", 300), ("<", "09-01", "12-31"), ("<=", None, 1))
def test_degree_days_exceedance_date(cond, after, never):
    keep_all(th.degree_days_exceedance_date(tas(), thresh="5 degC", sum_thresh="400 K days", condition=cond, after_date=after, never_reached=never))


def test_dry_spells():
    for name in ['dry_spell_frequency', 'dry_spell_total_length', 'dry_spell_max_length']:
        for op in ["sum", "max"]:
            keep_all(getattr(th, name)(pr(), thresh="3 mm", window=3, op=op, freq="MS"))


@each("wet_spell_frequency", "wet_spell_total_length", "wet_spell_max_length")
def test_wet_spells_mean_with_month_indexer(name):
    keep_all(getattr(th, name)(pr(wet=0.7), thresh="4 mm", window=4, op="mean", freq="YS", resample_before_rl=False, month=[4, 5, 6, 7]))


def test_holiday_snow_days_and_snowfall():
    p = pr(seed=41).rename("prsn").assign_attrs(standard_name="snowfall_flux")
    keep_all(th.holiday_snow_days(snd(), snd_thresh="0 mm", condition=">"))
    keep_all(th.holiday_snow_days(snd(), date_start="01-01", date_end="01-31"))
    keep_all(th.holiday_snow_and_snowfall_days(snd(), p, date_start="01-01", date_end="02-15", freq="YS-JUL"))


# ---------------- multivariate ----------------


def doy_per(da, per):
    return cal.percentile_doy(da, window=5, per=per).sel(percentiles=per)


def test_percentile_doy_multiple_percentiles_alpha_beta_and_related():
    keep_all(cal.percentile_doy(tas(), window=3, per=[10, 90], alpha=1.0, beta=1.0))
    for calendar in ["noleap", "360_day"]:
        keep_all(cal.percentile_doy(tas(800, calendar=calendar), per=50))
    per = cal.percentile_doy(tas(800, calendar="360_day"), per=50).sel(percentiles=50)
    keep_all(cal.adjust_doy_calendar(per, tas(400)))
    keep_all(cal.resample_doy(per, tas(400, calendar="noleap")))


def test_percentile_exceedance_days():
    for name,per in [('tg90p', 90), ('tg10p', 10), ('tn90p', 90), ('tn10p', 10), ('tx90p', 90), ('tx10p', 10)]:
        src = {"tg": tas, "tn": tasmin, "tx": tasmax}[name[:2]]()
        keep_all(getattr(mv, name)(src, doy_per(src, per), freq="MS"))


def test_tg90p_bootstrap_and_cold_and_warm_spell_duration_index():
    da = tas()
    p = cal.percentile_doy(da.sel(time=slice("2000", "2001")), per=90).sel(percentiles=90)
    keep_all(mv.tg90p(da, p, bootstrap=True, condition=">="))
    tn, tx = tasmin(), tasmax()
    keep_all(mv.cold_spell_duration_index(tn, doy_per(tn, 25), window=3, condition="<="))
    keep_all(mv.warm_spell_duration_index(tx, doy_per(tx, 75), window=3, resample_before_rl=False, freq="MS"))


@each("cold_and_dry_days", "warm_and_dry_days", "warm_and_wet_days", "cold_and_wet_days")
def test_compound_temperature_precip_days(name):
    t, p = tas(), pr()
    tp = doy_per(t, 25 if name.startswith("cold") else 75)
    pp = doy_per(p.where(p >= 1), 25 if "dry" in name else 75)
    keep_all(getattr(mv, name)(t, p, tp, pp, freq="MS"))


def test_days_and_fraction_over_precip_thresh():
    p = pr()
    per = doy_per(p.where(p > 1), 80)
    keep_all(mv.days_over_precip_thresh(p, per, freq="MS"))
    keep_all(mv.fraction_over_precip_thresh(p, per, thresh="3 mm/day", freq="MS", condition=">="))
    scalar = p.quantile(0.9, "time").assign_attrs(units="mm/d")
    keep_all(mv.days_over_precip_thresh(p, scalar))


@each("mean", "sum", "max")
def test_multiday_temperature_swing(stat):
    keep_all(mv.multiday_temperature_swing(tasmin(), tasmax(), window=2, statistic=stat, freq="MS"))


def test_daily_temperature_range_variants():
    for op in ["mean", "max", "std"]:
        keep_all(mv.daily_temperature_range(tasmin(), tasmax(), freq="MS", op=op))
    keep_all(mv.daily_temperature_range_variability(tasmin(), tasmax(), freq="MS"))
    keep_all(mv.extreme_temperature_range(tasmin(), tasmax(), freq="MS"))


def test_heat_waves():
    for name in ['heat_wave_frequency', 'heat_wave_max_length', 'heat_wave_total_length']:
        for rbr in (True, False):
            keep_all(getattr(mv, name)(tasmin(), tasmax(), "8 degC", "18 degC", window=2, freq="MS", resample_before_rl=rbr))


def test_liquid_precip_and_winter_rain_ratio():
    p, t = pr(), tas()
    sn = p.where(t < 1, 0).assign_attrs(p.attrs)
    keep_all(mv.liquid_precip_ratio(p, tas=t))
    keep_all(mv.liquid_precip_ratio(p, prsn=sn, freq="YS"))
    keep_all(mv.winter_rain_ratio(pr=p, prsn=sn))


@each(None, "liquid", "solid")
def test_precip_accumulation_and_average(phase):
    t = tas() if phase else None
    keep_all(mv.precip_accumulation(pr(unit="kg m-2 s-1"), t, phase=phase, thresh="1 degC", freq="MS"))
    keep_all(mv.precip_average(pr(), t, phase=phase, freq="QS-DEC"))


def test_rain_on_frozen_ground_and_high_precip_low_temp():
    keep_all(mv.rain_on_frozen_ground_days(pr(), tas(mean=0), window=7, freq="YS"))
    keep_all(mv.high_precip_low_temp(pr(), tas(), pr_thresh="2 mm/day", tas_thresh="1 degC", freq="MS"))


def test_tx_tn_days_above_blowing_snow_water_cycle():
    keep_all(mv.tx_tn_days_above(tasmin(), tasmax(), "10 degC", "20 degC", freq="MS", condition=">="))
    keep_all(mv.blowing_snow(snd(), wind(), snd_thresh="1 cm", sfcWind_thresh="10 km/h", window=2))
    ev = pr(seed=42, name="evspsbl").assign_attrs(standard_name="water_evapotranspiration_flux")
    keep_all(mv.water_cycle_intensity(pr(), ev, freq="MS"))


# ---------------- converters ----------------


def grid():
    t = series(np.linspace(-45, 45, 37), "degC", "tas", "air_temperature")
    h = series(np.linspace(3, 100, 37)[::-1], "%", "hurs", "relative_humidity")
    return t, h


def ps(n=37):
    return series(np.linspace(65000, 104000, n), "Pa", "ps", "surface_air_pressure")


def test_saturation_vapor_pressure_all_methods_over_water_and_related():
    t, _ = grid()
    for method in ["goffgratch46", "sonntag90", "tetens30", "wmo08", "its90", "buck81", "aerk96", "ecmwf"]:
        keep_all(cv.saturation_vapor_pressure(t, method=method))
    t, _ = grid()
    for method in ["goffgratch46", "sonntag90", "tetens30", "wmo08", "its90", "buck81", "aerk96", "ecmwf"]:
        keep_all(cv.saturation_vapor_pressure(t, method=method, ice_thresh="0 degC"))
    t, _ = grid()
    keep_all(cv.saturation_vapor_pressure(t, method="ecmwf", ice_thresh="-23 degC", water_thresh="0 degC", interp_power=2))


def test_vapor_pressure_and_deficit():
    t, h = grid()
    q = series(np.linspace(0.0001, 0.02, 37), "1", "huss", "specific_humidity")
    keep_all(cv.vapor_pressure(q, ps()))
    keep_all(cv.vapor_pressure_deficit(t, h, ice_thresh="0 degC", method="tetens30"))


def test_relative_humidity_from_dewpoint_and_relative_humidity_from_specific_humidity():
    for method in ["sonntag90", "bohren98", "wmo08"]:
        t, _ = grid()
        td = (t - np.linspace(-2, 25, 37)).assign_attrs(units="degC", standard_name="dew_point_temperature")
        keep_all(cv.relative_humidity(t, tdps=td, method=method))
    t, _ = grid()
    q = series(np.full(37, 0.008), "1", "huss", "specific_humidity")
    for invalid in ["clip", "mask", None]:
        keep_all(cv.relative_humidity(t, huss=q, ps=ps(), invalid_values=invalid, ice_thresh="0 degC"))


@each("clip", "mask", None)
def test_specific_humidity(invalid):
    t, h = grid()
    keep_all(cv.specific_humidity(t, (h * 1.15).assign_attrs(h.attrs), ps(), invalid_values=invalid))


@each("tetens30", "wmo08", "aerk96", "buck81")
def test_dewpoint_from_specific_humidity(method):
    q = series(np.linspace(0.0002, 0.025, 37), "1", "huss", "specific_humidity")
    keep_all(cv.dewpoint_from_specific_humidity(q, ps(), method=method))
    keep_all(cv.dewpoint_from_specific_humidity(q, ps(), method=method, variant="ice"))
    t, _ = grid()
    keep_all(cv.specific_humidity_from_dewpoint(t, ps(), method=method))


def test_humidex_and_heat_index():
    t, h = grid()
    keep_all(cv.humidex(t, hurs=h))
    keep_all(cv.humidex(t, tdps=(t - 3).assign_attrs(t.attrs)))
    keep_all(cv.heat_index(t, h))


def test_tas_mean_wind_components_roundtrip():
    keep_all(cv.tas_from_tasmin_tasmax(tasmin(30), tasmax(30)))
    u = series([0, 1, -1, 0, 0.1, -3, 4, 0], "m s-1", "uas", "eastward_wind")
    v = series([0, 0, 0, -1, 0.1, 3, -4, 7], "m s-1", "vas", "northward_wind")
    speed, direction = cv.uas_vas_to_sfcwind(u, v)
    keep_all([speed, direction])
    keep_all(cv.sfcwind_to_uas_vas(speed, direction))


def test_snowfall_approximation_all_methods_and_related():
    t, p = tas(400, mean=4), pr(400)
    for method in ["binary", "brown", "auer", "dai_annual", "dai_seasonal"]:
        keep_all(cv.snowfall_approximation(p, t, method=method))
    t, p = tas(400, mean=4), pr(400)
    for method in ["binary", "brown", "auer", "dai_annual", "dai_seasonal"]:
        keep_all(cv.rain_approximation(p, t, thresh="1 degC", method=method))
    t, p = tas(400, mean=3), pr(400)
    keep_all(cv.snowfall_approximation(p, t, method="auer", clip_temp="3 degC"))
    keep_all(cv.snowfall_approximation(p, t, method="dai_seasonal", landmask=False))


def test_snow_depth_water_equivalent_conversions_and_prsn_prsnd_conversions():
    s = snd(200)
    w = snw(200)
    dens = series(np.linspace(100, 400, 200), "kg m-3", "snr", "surface_snow_density")
    keep_all(cv.snd_to_snw(s))
    keep_all(cv.snd_to_snw(s, snr=dens, out_units="g m-2"))
    keep_all(cv.snw_to_snd(w, const="250 kg m-3"))
    keep_all(cv.snw_to_snd(w, snr=dens, out_units="cm"))
    p = series(pr_values(50) / 86400, "kg m-2 s-1", "prsn", "snowfall_flux")
    d = cv.prsn_to_prsnd(p, out_units="cm/day")
    keep_all(d)
    keep_all(cv.prsnd_to_prsn(d, const="120 kg m-3"))


def test_radiation_conversions_and_clearness_index_and_clausius_clapeyron_scaling():
    rss = rad(150, 1, "rss", "surface_net_downward_shortwave_flux", 366)
    rsds = rad(200, 2, "rsds", "surface_downwelling_shortwave_flux_in_air", 366)
    keep_all(cv.shortwave_upwelling_radiation_from_net_downwelling(rss, rsds))
    keep_all(cv.longwave_upwelling_radiation_from_net_downwelling(rss, rsds))
    ci = cv.clearness_index(rsds)
    keep_all(ci)
    keep_all(cv.shortwave_downwelling_radiation_from_clearness_index(ci))
    d = series([-2.0, 0, 1.5, 4], "delta_degC", "dt")
    keep_all(cv.clausius_clapeyron_scaled_precipitation(d, pr(4), cc_scale_factor=1.1))


@each("CAN", "US")
def test_wind_chill(method):
    t = series(np.linspace(-35, 20, 40), "degC", "tas", "air_temperature")
    w = series(np.tile([0.2, 1.0, 3.0, 9.0, 25.0], 8), "m s-1", "sfcWind", "wind_speed")
    keep_all(cv.wind_chill_index(t, w, method=method))
    keep_all(cv.wind_chill_index(t, w, method=method, mask_invalid=False))


def test_potential_evapotranspiration_temperature_methods_and_potential_evapotranspiration_thornthwaite():
    for method in ["BR65", "HG85", "MB05"]:
        if method == "MB05":
            keep_all(cv.potential_evapotranspiration(tas=tas(400), method=method))
        else:
            keep_all(cv.potential_evapotranspiration(tasmin(400), tasmax(400), method=method))
    keep_all(cv.potential_evapotranspiration(tas=tas(), method="TW48"))


def test_potential_evapotranspiration_fao_pm98_and_da02():
    n = 366
    keep_all(cv.potential_evapotranspiration(
        tasmin(n), tasmax(n), hurs=hurs(n), sfcWind=wind(n), method="FAO_PM98",
        rsds=rad(200, 2, "rsds", "surface_downwelling_shortwave_flux_in_air", n),
        rsus=rad(40, 3, "rsus", "surface_upwelling_shortwave_flux_in_air", n),
        rlds=rad(300, 4, "rlds", "surface_downwelling_longwave_flux_in_air", n),
        rlus=rad(380, 5, "rlus", "surface_upwelling_longwave_flux_in_air", n),
    ))
    mon = dict(n=24, freq="MS")
    keep_all(cv.potential_evapotranspiration(tasmin(**mon), tasmax(**mon), pr=pr(**mon), method="DA02"))


def test_mean_radiant_temperature_and_utci_and_utci_no_mask_no_caps():
    n = 120
    rads = [rad(m, i, k, s, n) for i, (m, k, s) in enumerate([
        (200, "rsds", "surface_downwelling_shortwave_flux_in_air"), (40, "rsus", "surface_upwelling_shortwave_flux_in_air"),
        (300, "rlds", "surface_downwelling_longwave_flux_in_air"), (380, "rlus", "surface_upwelling_longwave_flux_in_air")])]
    rads = [r.assign_coords(lon=xr.DataArray(10.0, attrs={"units": "degrees_east", "standard_name": "longitude"})) for r in rads]
    for stat in ["sunlit", "instant"]:
        keep_all(cv.mean_radiant_temperature(*rads, stat=stat))
    keep_all(cv.universal_thermal_climate_index(tas(n), hurs(n), wind(n), mrt=cv.mean_radiant_temperature(*rads)))
    t, h = grid()
    w = series(np.linspace(0, 30, 37), "m s-1", "sfcWind", "wind_speed")
    mrt = (t + 10).assign_attrs(units="degC", standard_name="mean_radiant_temperature")
    keep_all(cv.universal_thermal_climate_index(t, h, w, mrt=mrt, mask_invalid=False, hurs_cap_min=False, wind_cap_min=False))
    keep_all(cv.universal_thermal_climate_index(t, h, w, mrt=mrt))


def test_water_budget_with_and_without_evap():
    keep_all(cv.water_budget(pr(200), evspsblpot=pr(200, seed=43, name="evspsblpot")))
    keep_all(cv.water_budget(pr(200), tasmin=tasmin(200), tasmax=tasmax(200), method="HG85"))


def test_wind_profile_and_power_potential():
    w = wind(100) * 1.6
    w.attrs = wind(1).attrs
    keep_all(cv.wind_profile(w, h="100 m", h_r="10 m"))
    keep_all(cv.wind_profile(w, h="2 m", h_r="10 m", alpha=0.25))
    keep_all(cv.wind_power_potential(w))
    keep_all(cv.wind_power_potential(w, cut_in="3 m/s", rated="11 m/s", cut_out="20 m/s"))


# ---------------- agro, anuclim, hydrology ----------------


def test_corn_heat_units_and_latitude_temperature_index_and_cool_night_and_dryness_index():
    keep_all(agro.corn_heat_units(tasmin(365), tasmax(365)))
    keep_all(agro.latitude_temperature_index(tas(lat=50.0), lat_factor=60))
    keep_all(agro.cool_night_index(tasmin(), lat="north"))
    keep_all(agro.cool_night_index(tasmin(), lat="south"))
    ev = pr(seed=44, name="evspsblpot", unit="kg m-2 s-1").assign_attrs(standard_name="water_potential_evaporation_flux")
    keep_all(agro.dryness_index(pr(unit="kg m-2 s-1"), ev, lat="north"))
    keep_all(agro.dryness_index(pr(unit="kg m-2 s-1"), ev, lat="south", wo="100 mm"))


def test_huglin_index_methods_and_huglin_index_jones_latitude_dim():
    for lat in [46.0, -35.0]:
        kw = dict(start_date="10-01", end_date="04-01", freq="YS-JUL") if lat < 0 else {}
        for method in ["huglin", "interpolated"]:
            keep_all(agro.huglin_index(tas(lat=lat, mean=13), tasmax(lat=lat, mean=13), method=method, **kw))
    keep_all(agro.huglin_index(on_lats(tas(mean=13)), on_lats(tasmax(mean=13)), method="jones"))


def on_lats(da, lats=(-40.0, 30.0, 47.0, 62.0)):
    out = da.drop_vars("lat").expand_dims(lat=list(lats)).assign_attrs(da.attrs)
    out.lat.attrs.update(units="degrees_north", standard_name="latitude")
    return out


def test_biologically_effective_degree_days_and_biologically_effective_degree_days_jones_latitude_dim():
    for method in ['gladstones', 'huglin', 'icclim', 'interpolated']:
        keep_all(agro.biologically_effective_degree_days(tasmin(mean=12), tasmax(mean=12), method=method))
    keep_all(agro.biologically_effective_degree_days(on_lats(tasmin(mean=12)), on_lats(tasmax(mean=12)), method="jones"))


@each("per_day", "total")
def test_rain_season(per_method):
    n = np.arange(N) % 365
    rng = np.random.default_rng(3)
    v = np.where((n > 140) & (n < 290), rng.gamma(2, 6, N), 0.0) * (rng.random(N) < 0.8)
    p = series(v, "mm/d", "pr", "precipitation_flux")
    keep_all(agro.rain_season(p, method_dry_start=per_method, method_dry_end=per_method, thresh_dry_end="0.5 mm"))


def monthly_pr(n=360, seed=11, zeros=0.1):
    rng = np.random.default_rng(seed)
    v = np.where(rng.random(n) < zeros, 0, rng.gamma(2, 2, n))
    return series(v, "mm/d", "pr", "precipitation_flux", start="1980-01-01", freq="MS")


def test_spi():
    for dist in ['gamma', 'fisk']:
        for method, kw in [("ML", None), ("APP", {"floc": 0})]:
            keep_all(agro.standardized_precipitation_index(monthly_pr(), freq=None, window=3, dist=dist, method=method, fitkwargs=kw))


def test_spi_calibration_period_and_zero_options_and_spi_from_fitted_params():
    keep_all(agro.standardized_precipitation_index(
        monthly_pr(zeros=0.3), freq=None, dist="gamma", method="APP", fitkwargs={"floc": 0}, cal_start="1980-01-01", cal_end="1999-12-31",
        prob_zero_interpolation="center", plotting_position_zero="weibull"))
    p = monthly_pr()
    params = stats.standardized_index_fit_params(p, freq=None, window=1, dist="gamma", method="APP", zero_inflated=True, fitkwargs={"floc": 0})
    keep_all(params)
    keep_all(agro.standardized_precipitation_index(p, freq=None, params=params))


@each("gamma", "fisk")
def test_spei(dist):
    p = monthly_pr(zeros=0)
    wb = (p - 4).assign_attrs(units="kg m-2 s-1") / 86400
    wb.attrs = {"units": "kg m-2 s-1", "standard_name": "water_budget"}
    keep_all(agro.standardized_precipitation_evapotranspiration_index(wb, freq=None, window=2, dist=dist, method="APP" if dist == "fisk" else "ML", fitkwargs={"floc": 0} if dist == "fisk" else None))


def test_standardized_streamflow_and_groundwater_index():
    q = monthly_pr(240, seed=12, zeros=0)
    q.attrs = {"units": "m3 s-1", "standard_name": "water_volume_transport_in_river_channel"}
    keep_all(hyd.standardized_streamflow_index(q, freq=None, dist="fisk", method="APP", fitkwargs={"floc": 0}))
    g = monthly_pr(240, seed=13, zeros=0)
    g.attrs = {"units": "m", "standard_name": "groundwater_level"}
    keep_all(hyd.standardized_groundwater_index(g, freq=None, dist="gamma", method="APP", fitkwargs={"floc": 0}))


def test_qian_and_effective_growing_degree_days():
    keep_all(agro.qian_weighted_mean_average(tas(100)))
    for m in ["bootsma", "qian"]:
        keep_all(agro.effective_growing_degree_days(tasmax(), tasmin(), method=m))


def test_hardiness_zones():
    t = tasmin(365 * 6)
    for m in ["usda", "anbg"]:
        keep_all(agro.hardiness_zones(t, window=3, method=m))


def test_chill_portions_and_units():
    h = series(season_wave(2400, mean=6, amp=3, noise=3) + 4 * np.sin(np.arange(2400) * np.pi / 12), "degC", "tas", "air_temperature", start="2000-11-01", freq="h")
    keep_all(agro.chill_portions(h, freq="MS"))
    keep_all(agro.chill_units(h, freq="MS"))
    keep_all(agro.chill_units(h, positive_only=True, freq="YS"))


def test_precipitation_concentration_index():
    keep_all(agro.precipitation_concentration_index(pr()))
    keep_all(agro.precipitation_concentration_index(pr(), freq="QS-DEC"))


def test_anuclim_isothermality_and_seasonality_and_anuclim_prcptot_and_periods():
    keep_all(anu.isothermality(tasmin(), tasmax()))
    keep_all(anu.temperature_seasonality(tas()))
    keep_all(anu.precip_seasonality(pr()))
    keep_all(anu.temperature_seasonality(tas(n=36, freq="MS")))
    keep_all(anu.prcptot(pr(), thresh="2 mm/d", freq="MS"))
    keep_all(anu.prcptot_wetdry_period(pr(), op="wettest"))
    keep_all(anu.prcptot_wetdry_period(pr(n=36, freq="MS"), op="driest"))


@each("D", "7D", "MS")
def test_anuclim_quarters(freq):
    n = {"D": N, "7D": 156, "MS": 36}[freq]
    t, p = tas(n, freq=freq), pr(n, freq=freq)
    keep_all(anu.tg_mean_warmcold_quarter(t, op="warmest"))
    keep_all(anu.tg_mean_wetdry_quarter(t, p, op="driest"))
    keep_all(anu.prcptot_wetdry_quarter(p, op="wettest"))
    keep_all(anu.prcptot_warmcold_quarter(p, t, op="coldest"))


def test_base_flow_and_flashiness():
    q = flow()
    keep_all(hyd.base_flow_index(q, freq="MS"))
    keep_all(hyd.rb_flashiness_index(q, freq="MS"))
    keep_all(hyd.base_flow_index_seasonal_ratio(q))


def test_snow_max_and_melt():
    keep_all(hyd.snd_max(snd()))
    keep_all(hyd.snd_max_doy(snd()))
    keep_all(hyd.snw_max(snw()))
    keep_all(hyd.snw_max_doy(snw()))
    keep_all(hyd.snow_melt_we_max(snw(), window=5))
    keep_all(hyd.melt_and_precip_max(snw(), pr()))


def test_flow_index_and_high_low_frequency_and_antecedent_precipitation_index():
    q = flow()
    keep_all(hyd.flow_index(q, q=0.8))
    keep_all(hyd.high_flow_frequency(q, threshold_factor=2))
    keep_all(hyd.low_flow_frequency(q, threshold_factor=0.8, freq="YS"))
    keep_all(hyd.antecedent_precipitation_index(pr(60), window=5, p_exp=0.8))


def test_runoff_and_aridity_and_lag():
    q = flow()
    keep_all(hyd.runoff_ratio(q, pr(), area="1000 km2"))
    ev = pr(seed=45, name="evspsblpot").assign_attrs(standard_name="water_potential_evaporation_flux")
    keep_all(hyd.aridity_index(pr(), ev))
    keep_all(hyd.lag_snowpack_flow_peaks(snw(), q, q=0.8))


def test_jetstream_metric_woollings():
    rng = np.random.default_rng(2)
    time = xr.date_range("2000-01-01", periods=420)
    lat = np.arange(10.0, 80, 5)
    lon = np.arange(280.0, 361, 20)
    plev = np.array([70000.0, 85000.0, 92500.0])
    v = rng.normal(5, 4, (420, 3, lat.size, lon.size)) + 20 * np.exp(-((lat[:, None] - 45) / 12) ** 2)
    ua = xr.DataArray(v, coords={"time": time, "plev": ("plev", plev, {"units": "Pa", "standard_name": "air_pressure"}),
                                 "lat": ("lat", lat, {"units": "degrees_north", "standard_name": "latitude"}),
                                 "lon": ("lon", lon, {"units": "degrees_east", "standard_name": "longitude"})},
                      dims=("time", "plev", "lat", "lon"), attrs={"units": "m s-1", "standard_name": "eastward_wind"})
    keep_all(syn.jetstream_metric_woollings(ua))


# ---------------- fire ----------------


def fire_inputs(n=240):
    t = series(season_wave(n, mean=10, amp=14, noise=4), "degC", "tas", "air_temperature", start="2000-03-01")
    p = series(pr_values(n, wet=0.3), "mm/d", "pr", "precipitation_flux", start="2000-03-01")
    w = series(np.random.default_rng(1).gamma(3, 5, n), "km/h", "sfcWind", "wind_speed", start="2000-03-01")
    h = series(np.random.default_rng(2).uniform(15, 95, n), "%", "hurs", "relative_humidity", start="2000-03-01")
    s = series(np.where(np.arange(n) < 30, 0.2, 0.0), "m", "snd", "surface_snow_thickness", start="2000-03-01")
    return t, p, w, h, s


def test_cffwis_indices_default():
    t, p, w, h, s = fire_inputs()
    keep_all(fire.cffwis_indices(t, p, w, h, t.lat))


@each("WF93", "LA08")
def test_cffwis_indices_with_season(season_method):
    t, p, w, h, s = fire_inputs()
    keep_all(fire.cffwis_indices(t, p, w, h, t.lat, snd=s, season_method=season_method))


def test_drought_and_duff_codes_dry_start_and_drought_code_initial_values_southern_lat():
    t, p, w, h, s = fire_inputs()
    for dry_start in ["CFS", "GFWED"]:
        keep_all(fire.drought_code(t, p, t.lat, snd=s, season_method="WF93", dry_start=dry_start))
        keep_all(fire.duff_moisture_code(t, p, h, t.lat, snd=s, season_method="WF93", dry_start=dry_start))
    t, p, w, h, s = fire_inputs()
    lat = xr.DataArray(-30.0, attrs=t.lat.attrs)
    t = t.assign_coords(lat=lat)
    p = p.assign_coords(lat=lat)
    keep_all(fire.drought_code(t, p, lat, dc0=xr.DataArray(300.0, attrs={"units": ""}), initial_start_up=False))


@each("WF93", "LA08", "GFWED")
def test_fire_season(method):
    t, p, w, h, s = fire_inputs()
    keep_all(fire.fire_season(t, snd=s, method=method))
    keep_all(fire.fire_season(t, snd=s, method=method, freq="YS", temp_start_thresh="9 degC"))


def test_isi_bui_fwi_dsr_and_overwintering():
    from xclim.compute.fire import _cffwis as c

    ws = np.array([0.0, 5, 20, 45, 70])
    ffmc = np.array([10.0, 50, 80, 92, 99])
    dmc = np.array([0.0, 5, 60, 90, 250])
    dc = np.array([0.0, 100, 50, 400, 800])
    isi = c.initial_spread_index(ws, ffmc)
    bui = c.build_up_index(dmc, dc)
    fwi = c.fire_weather_index(isi, bui)
    keep_all([isi, bui, fwi, c.daily_severity_rating(fwi)])
    last = xr.DataArray([100.0, 300, 500, 700], dims="x", attrs={"units": ""})
    wpr = xr.DataArray([0.0, 100, 200, 900], dims="x", attrs={"units": "mm"})
    keep_all(fire.overwintering_drought_code(last, wpr, carry_over_fraction=0.75, min_dc=15))


def test_keetch_byram_and_drought_factor_and_ffdi():
    from xclim.compute.fire import _ffdi as f

    t, p, w, h, s = fire_inputs()
    annual = xr.DataArray(700.0, attrs={"units": "mm/year"})
    kbdi = f.keetch_byram_drought_index(p, (t + 8).assign_attrs(t.attrs), annual)
    keep_all(kbdi)
    for lim in ["xlim", "discrete"]:
        df = f.griffiths_drought_factor(p, kbdi, limiting_func=lim)
        keep_all(df)
    keep_all(f.mcarthur_forest_fire_danger_index(df, (t + 8).assign_attrs(t.attrs), h, w))


def test_get_zones_list_bins():
    d = xr.DataArray(np.linspace(-60, 40, 41), attrs={"units": "degC"})
    def q(text):
        value, unit = text.split(" ")
        return units.units.Quantity(float(value), unit)

    keep_all(classify.get_zones(d, bins=[q("-30 degC"), q("-10 degC"), q("10 degC")]))
    keep_all(classify.get_zones(d, bins=[q("-10 degC"), q("0 degC"), q("15 degC")], exclude_boundary_zones=False, close_last_zone_right_boundary=False))


# ---------------- run length ----------------


def runs(n=400, p=0.65):
    return bools(n, p=p)


def test_rle_index_first_and_last_and_windowed_max_run_sum():
    for index in ["first", "last"]:
        keep_all(rl.rle(runs(120), index=index))
    da = series(np.random.default_rng(1).integers(0, 4, 300).astype(float), "", lat=None)
    keep_all(rl.windowed_max_run_sum(da, 3))
    keep_all(rl.windowed_max_run_sum(da, 2, freq="MS", index="last"))


def test_rle_statistics_reducers_by_month():
    for stat in ["max", "min", "mean", "sum", "count", "std", "q90"]:
        keep_all(rl.rle_statistics(runs(), stat, window=2, freq="MS"))


def test_longest_run_and_windowed_counts_2d():
    da = xr.concat([bools(seed=1), bools(seed=2)], dim="x")
    for ufunc, freq in [(False, "MS"), (False, None), (True, None)]:
        keep_all(rl.longest_run(da, freq=freq, ufunc_1dim=ufunc))
        keep_all(rl.windowed_run_count(da, 3, freq=freq, ufunc_1dim=ufunc))
        keep_all(rl.windowed_run_events(da, 3, freq=freq, ufunc_1dim=ufunc))


def test_first_and_last_run_with_coords():
    for coord in [False, "dayofyear"]:
        keep_all(rl.first_run(runs(), 5, coord=coord))
        keep_all(rl.last_run(runs(), 5, coord=coord))
        keep_all(rl.first_run(runs(), 3, freq="MS", coord=coord, ufunc_1dim=False))


def test_run_bounds_and_keep_longest_and_runs_with_holes():
    keep_all(rl.run_bounds(runs(90), coord=False))
    keep_all(rl.run_bounds(runs(90), coord="dayofyear"))
    keep_all(rl.keep_longest_run(runs(), freq="MS").astype(int))
    a = runs(p=0.7)
    keep_all(rl.runs_with_holes(a, 3, ~a, 2).astype(int))


def test_season_stats_and_mid_date():
    cond = tas(365) > 10
    keep_all(rl.season(cond, 5, mid_date="07-01", coord="dayofyear"))
    keep_all(rl.season(cond, 5, coord="dayofyear"))
    keep_all(rl.season_length(tas(lat=None).isel(time=slice(0, 365)) > 18, 3, mid_date="02-01"))


def test_runs_relative_to_dates():
    cond = runs(365)
    keep_all(rl.run_end_after_date(cond, 3, date="03-01"))
    keep_all(rl.first_run_after_date(cond, 4, date="03-01"))
    keep_all(rl.last_run_before_date(cond, 4, date="09-01"))
    keep_all(rl.first_run_before_date(cond, 4, date="09-01"))


def test_run_1d_functions():
    a = np.array([1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1], bool)
    keep_all(list(rl.rle_1d(a)))
    keep([rl.first_run_1d(a, 3), rl.windowed_run_count_1d(a, 3), rl.windowed_run_events_1d(a, 2)])
    for stat in ["max", "sum", "count", "min"]:
        keep(rl.statistics_run_1d(a, stat, 2))


def test_suspicious_run():
    v = np.r_[np.arange(5.0), np.full(12, 3.0), np.arange(5.0), np.full(11, -1.0)]
    da = series(v, "", lat=None)
    keep_all(rl.suspicious_run(da, window=10).astype(int))
    keep_all(rl.suspicious_run(da, window=11, op=">=", thresh=0).astype(int))
    keep_all(rl.suspicious_run(da, window=4, op="==", thresh=-1).astype(int))


def test_find_events_with_data_and_stop():
    p = pr(200, wet=0.7)
    keep_all(rl.find_events(p > 1, window=2, data=p))
    keep_all(rl.find_events(p > 5, window=2, condition_stop=p == 0, window_stop=2, data=p, freq="MS"))


# ---------------- generic and clix ----------------


def test_generic_statistics_and_running():
    for stat in ["min", "mean", "std", "var", "sum", "count", "integral", "doymax", "doymin", "argmax"]:
        try_stat = generic.statistics(tas(gaps=True), stat, freq="QS-DEC") if stat != "argmax" else generic.statistics(tas(), "max", freq="MS", month=[1, 2])
        keep_all(try_stat)
    keep_all(generic.running_statistics(pr(), 5, "sum", "max", freq="MS", window_center=False))
    keep_all(generic.running_statistics(tas(), 7, "mean", "min", freq="YS", out_units="K"))


def test_generic_thresholded_statistics():
    keep_all(generic.thresholded_statistics(tas(), ">", "10 degC", "mean", freq="MS"))
    keep_all(generic.thresholded_statistics(pr(), ">=", "1 mm/d", "sum", freq="MS"))
    keep_all(generic.thresholded_running_statistics(tas(), "<", "5 degC", 3, "mean", "min", freq="YS"))


def test_generic_count_occurrences_domain_bivariate():
    keep_all(generic.count_occurrences(tas(), "!=", "0 degC", freq="MS"))
    keep_all(generic.count_domain_occurrences(tas(), "0 degC", "10 degC", freq="MS", low_condition=">="))
    for reducer in ["all", "any"]:
        keep_all(generic.bivariate_count_occurrences(tasmin(), tasmax(), "<", ">", "2 degC", "15 degC", freq="MS", var_reducer=reducer))


def test_generic_percentile_occurrences():
    keep_all(generic.count_percentile_occurrences(tas(), 90, ">", ("2000-01-01", "2001-12-31"), freq="MS"))
    keep_all(generic.count_thresholded_percentile_occurrences(pr(), ">", "1 mm/d", 75, ">", ("2000-01-01", "2001-12-31"), freq="YS"))


def test_generic_spell_length_statistics_min_gap_and_generic_bivariate_spell_length():
    for gap in [1, 3]:
        keep_all(generic.spell_length_statistics(tas(), 3, "min", ">", "12 degC", ["max", "sum", "count"], freq="MS", min_gap=gap))
    keep_all(generic.bivariate_spell_length_statistics(tasmin(), tasmax(), 3, "mean", ">", "5 degC", "15 degC", "max", freq="YS", resample_before_rl=False))


def test_generic_season_aspects():
    for aspect in ["start", "end", "length"]:
        keep_all(generic.season(tas(), ">", "8 degC", 5, aspect, freq="YS", mid_date="07-01"))
    start = generic.season(tas(), ">", "8 degC", 5, "start", freq="YS")
    end = generic.season(tas(), ">", "8 degC", 5, "end", freq="YS", mid_date="07-01")
    keep_all(generic.season_length_from_boundaries(start, end))


def test_generic_difference_statistics():
    for stat in ["max", "mean", "std", "sum"]:
        keep_all(generic.difference_statistics(tas(), tasmax(), stat, freq="MS", absolute=stat == "max"))
        keep_all(generic.interday_difference_statistics(tasmin(), tasmax(), stat, freq="MS"))
    keep_all(generic.extreme_range(tasmin(), tasmax(), freq="MS"))


def test_generic_percentiles_and_reducers_doymax_doymin():
    keep_all(generic.percentile(tas(gaps=True), 90, freq="MS"))
    keep_all(generic.thresholded_percentile(pr(), ">", "1 mm/d", 95, freq="YS"))
    keep_all(reducers.doymax(tas(365)))
    keep_all(reducers.doymin(tas(365)))


def test_generic_between_dates_strings_and_arrays():
    keep_all(generic.statistics_between_dates(tas(), "04-01", "09-30", "mean", freq="YS"))
    keep_all(generic.statistics_between_dates(tas(), "11-01", "02-28", "sum", freq="YS-JUL"))
    start = th.first_day_temperature_above(tas(), thresh="12 degC", window=3)
    keep_all(generic.statistics_between_dates(tas(), start, "10-01", "max", freq="YS"))


def test_generic_integrated_difference_and_day_reached():
    for cond in [">", "<="]:
        keep_all(generic.integrated_difference(tas(), cond, "6 degC", freq="MS"))
    for which in ["first", "last"]:
        keep_all(generic.day_threshold_reached(tas(), ">", "15 degC", freq="YS", which=which, window=2, date="03-01" if which == "first" else "10-01"))


def test_generic_thresholded_events_and_variability():
    keep_all(generic.thresholded_events(pr(200, wet=0.7), ">", "2 mm/d", 2, condition_stop="<", thresh_stop="1 mm/d", window_stop=2))
    keep_all(generic.day_to_day_variability(tas()))


def test_clix_counts_and_temperature_ranges():
    keep_all(clix.count_level_crossings(tasmin(), tasmax(), "0 degC", freq="MS"))
    keep_all(clix.count_occurrences(tas(), "5 degC", ">=", freq="MS"))
    keep_all(clix.diurnal_temperature_range(tasmin(), tasmax(), "mean", freq="MS"))
    keep_all(clix.extreme_temperature_range(tasmin(), tasmax(), freq="MS"))
    keep_all(clix.interday_diurnal_temperature_range(tasmin(), tasmax(), freq="MS"))


def test_clix_percentiles():
    keep_all(clix.count_percentile_occurrences(tas(), 10, "<", ("2000-01-01", "2001-12-31"), freq="YS"))
    keep_all(clix.count_thresholded_percentile_occurrences(pr(), "1 mm/d", ">", 90, ">", ("2000-01-01", "2001-12-31"), freq="YS"))
    keep_all(clix.percentile(tas(), 25, freq="MS"))
    keep_all(clix.thresholded_percentile(tas(), "0 degC", ">", 25, freq="MS"))


def test_clix_first_last_occurrence():
    keep_all(clix.first_occurrence(tas(), "15 degC", ">", freq="YS", after_date="06-01"))
    keep_all(clix.last_occurrence(tas(), "0 degC", "<", freq="YS", before_date="07-01"))


def test_clix_statistics_family():
    keep_all(clix.running_statistics(tas(), 5, "mean", "max", freq="MS"))
    keep_all(clix.spell_length(tas(), "10 degC", ">", "max", freq="MS"))
    keep_all(clix.statistics(tas(), "std", freq="MS"))
    keep_all(clix.temperature_sum(tas(), "10 degC", "<", freq="MS"))
    keep_all(clix.thresholded_running_statistics(tas(), "5 degC", ">", "mean", 4, "min", freq="YS"))
    keep_all(clix.thresholded_statistics(pr(), "5 mm/d", ">", "mean", freq="MS"))


# ---------------- helpers and utils ----------------


def test_compare_and_spell_mask():
    keep_all(helpers.compare(tas(20), "ge", 5.0).astype(int))
    keep_all(helpers.spell_mask(tas(100), 3, "mean", ">", 8.0).astype(int))
    keep_all(helpers.spell_mask(tas(100), 3, "min", ">", 8.0, min_gap=4).astype(int))
    keep_all(helpers.spell_mask(tas(100), 3, "mean", ">", 8.0, weights=[0.2, 0.3, 0.5]).astype(int))
    for reducer in ["any", "all"]:
        keep_all(helpers.spell_mask([tasmin(100), tasmax(100)], 2, "max", ">", [3.0, 14.0], var_reducer=reducer).astype(int))


def test_detrend_degrees():
    for deg in [1, 2]:
        keep_all(helpers.detrend(tas(gaps=True), deg=deg))


def test_solar_geometry_and_extraterrestrial_solar_radiation():
    t = tas(60, start="2001-02-15").time
    for method in ["spencer", "simple"]:
        keep_all(helpers.solar_declination(t, method=method))
        keep_all(helpers.eccentricity_correction_factor(t, method=method))
    keep_all(helpers.distance_from_sun(t))
    keep_all(helpers.day_angle(t))
    keep_all(helpers.time_correction_for_solar_angle(t))
    t = tas(12, freq="MS").time
    keep_all(helpers.extraterrestrial_solar_radiation(t, lats(), method="simple", solar_constant="1367 W m-2"))


def lats():
    return xr.DataArray([-80.0, -45, 0, 45, 67, 85], dims="lat", coords={"lat": [-80.0, -45, 0, 45, 67, 85]}, attrs={"units": "degrees_north", "standard_name": "latitude"})


def test_day_lengths_polar_and_day_length_coefficients():
    t = tas(12, start="2001-06-15").time
    for infill in [False, True]:
        keep_all(helpers.day_lengths(t, lats(), infill_polar_days=infill))
    keep_all(helpers.huglin_day_length_latitude_coefficient(lats(), method="huglin"))
    keep_all(helpers.huglin_day_length_latitude_coefficient(lats(), method="interpolated", cap_value=1.06))
    t = tas(30, start="2001-04-01").time
    for constrain in [None, "40 deg"]:
        keep_all(helpers.gladstones_day_length_latitude_coefficient(t, 48.0, constrain=constrain) if constrain is None else helpers.gladstones_day_length_latitude_coefficient(t, lats(), neutral_latitude=constrain))


def test_cosine_of_solar_zenith_angle_stats_and_cosine_of_solar_zenith_angle_instant_hourly():
    t = tas(12, freq="MS").time
    dec = helpers.solar_declination(t)
    for stat in ["average", "integral"]:
        for sunlit in [False, True]:
            keep_all(helpers.cosine_of_solar_zenith_angle(t, dec, lats(), stat=stat, sunlit=sunlit))
    t = tas(48, freq="h").time
    dec = helpers.solar_declination(t)
    keep_all(helpers.cosine_of_solar_zenith_angle(t, dec, lats(), lon="75 deg", stat="instant", time_correction=helpers.time_correction_for_solar_angle(t)))


def test_wind_speed_height_conversion():
    keep_all(helpers.wind_speed_height_conversion(wind(50), h_source="10 m", h_target="2 m"))


def test_make_hourly_temperature():
    keep_all(helpers.make_hourly_temperature(on_lats(tasmin(5), (10.0, 55.0)), on_lats(tasmax(5), (10.0, 55.0))))


def test_calc_perc_and_nan_percentiles():
    a = np.random.default_rng(1).normal(size=(4, 31))
    a[1, :20] = np.nan
    a[2] = np.nan
    a[3, 1:] = np.nan
    keep(utils.calc_perc(a, [1, 50, 99]))
    keep(utils.nan_calc_percentiles(a.T, [10, 90], axis=0, alpha=1 / 3, beta=1 / 3))


# ---------------- units ----------------


def test_convert_units_to_hydro_context_and_scalars():
    p = pr(10)
    keep_all(units.convert_units_to(p, "kg m-2 s-1", context="hydro"))
    keep(units.convert_units_to("3 mm/d", "kg m-2 s-1", context="hydro"))
    keep(units.convert_units_to("20 degC", "K"))
    keep(units.convert_units_to("5 delta_degF", "delta_degC"))
    keep(units.convert_units_to("2 kg m-2", "mm", context="hydro"))


def test_rate_amount_roundtrip_monthly_and_irregular():
    p = pr(24, freq="MS")
    a = units.rate2amount(p, out_units="mm")
    keep_all(a)
    keep_all(units.amount2rate(a, out_units="mm/d"))
    irregular = p.isel(time=[0, 1, 3, 4, 8, 13])
    keep_all(units.rate2amount(irregular))
    keep_all(units.rate2amount(pr(48, freq="6h"), sampling_rate_from_coord=True))
    keep_all(units.rate2amount(pr(6, freq="YS")))


def test_lwethickness_and_flux_and_pint_multiply():
    amount = series([0.0, 2.5, 10], "kg m-2", "snw", "surface_snow_amount")
    thick = units.amount2lwethickness(amount, out_units="mm")
    keep_all(thick)
    keep_all(units.lwethickness2amount(thick))
    rate = series([0.0, 1, 5], "mm/d", "prsnd")
    flux = units.rate2flux(rate, density="150 kg m-3", out_units="kg m-2 s-1")
    keep_all(flux)
    keep_all(units.flux2rate(flux, density="150 kg m-3", out_units="cm/d"))
    keep_all(units.pint_multiply(pr(5), units.units.Quantity(1000, "kg m-3"), out_units="kg m-2 s-1"))


def test_to_agg_units_statistics():
    t = tas(31)
    for stat in ["count", "sum", "mean", "var", "integral", "doymax"]:
        out = units.to_agg_units(t.resample(time="MS").sum(), t, stat)
        keep_all(out)
        keep(units.units2pint(out).dimensionality.get("[time]", 0))


# ---------------- calendar ----------------


def test_convert_doy():
    da = series([1.0, 59, 200, 365], "1", freq="YS", start="2000-01-01", lat=None).assign_attrs(is_dayofyear=1, calendar="standard")
    for target in ["noleap", "360_day"]:
        for align in ["year", "date"]:
            keep_all(cal.convert_doy(da, target, align_on=align))


def test_climatological_mean_doy_and_within_bounds():
    mean, std = cal.climatological_mean_doy(tas(), window=7)
    keep_all([mean, std])
    keep_all(cal.within_bnds_doy(tas(), low=mean - std, high=mean + std).astype(int))


def test_doy_days_since_roundtrip():
    da = series([10.0, 200, np.nan, 360], "1", freq="YS", lat=None).assign_attrs(is_dayofyear=1, calendar="standard")
    for start in [None, "07-01"]:
        out = cal.doy_to_days_since(da, start=start)
        keep_all(out)
        keep_all(cal.days_since_to_doy(out))


def test_select_time_variants():
    t = tas(800)
    keep_all(cal.select_time(t, season="DJF", drop=True))
    keep_all(cal.select_time(t, month=[2, 3], drop=True))
    keep_all(cal.select_time(t, doy_bounds=(300, 45), drop=True, include_bounds=False))
    keep_all(cal.select_time(t, date_bounds=("02-28", "03-02"), drop=True))


def test_select_time_array_doy_bounds():
    t = tas()
    start = series([100.0, np.nan, 300], "1", freq="YS", lat=None)
    end = series([120.0, 50, np.nan], "1", freq="YS", lat=None)
    for nans in [True, False]:
        keep_all(cal.select_between_doys(t, (start, end), include_nans=nans, bounds_freq="YS"))


def test_stack_and_unstack_periods():
    stacked = cal.stack_periods(tas(365 * 5, calendar="noleap"), window=3, stride=1)
    keep_all(stacked)
    keep_all(cal.unstack_periods(stacked))


def test_time_bnds_and_split_season_year():
    b = cal.time_bnds(tas(12, freq="MS").time, freq="MS")
    keep([(x - b[0][0]).total_seconds() if hasattr(x - b[0][0], "total_seconds") else 0 for x in b.values.ravel()])
    split = cal.split_time_to_season_year(tas(24, freq="QS-DEC", lat=None), freq="QS-DEC")
    keep_all(split)


def test_offsets():
    keep([cal.compare_offsets("MS", "<", "YS"), cal.compare_offsets("7D", ">=", "W"), cal.is_offset_divisor("MS", "QS-DEC"), cal.is_offset_divisor("5D", "MS")])
    keep([cal.parse_offset("3MS")[0], cal.parse_offset("YE-JUN")[0]])
    keep(cal.doy_from_string("03-01", 2000, "standard"))
    keep(cal.doy_from_string("03-01", 2001, "360_day"))


# ---------------- missing and data flags ----------------


def holed(n=730):
    v = season_wave(n)
    v[3:7] = np.nan
    v[35:65:3] = np.nan
    v[100:117] = np.nan
    v[400] = np.nan
    return series(v, "degC", "tas", "air_temperature").drop_isel(time=np.arange(200, 210))


def test_missing_methods():
    for name in ['missing_any', 'missing_climdex', 'missing_wmo', 'missing_some_but_not_all']:
        for freq in ["MS", "YS"]:
            keep_all(getattr(missing, name)(holed(), freq=freq, src_timestep="D").astype(int))


def test_missing_pct_subfreq_and_at_least_n():
    for sub in [None, "MS"]:
        keep_all(missing.missing_pct(holed(), freq="YS", tolerance=0.02, subfreq=sub, src_timestep="D").astype(int))
        keep_all(missing.at_least_n_valid(holed(), freq="YS", n=27, subfreq=sub, src_timestep="D").astype(int))


def test_expected_count_indexers_and_missing_from_context_set_options():
    t = holed().time
    keep_all(missing.expected_count(t, src_timestep="D", freq="YS", season="DJF"))
    keep_all(missing.expected_count(t, src_timestep="D", freq="MS"))
    keep_all(missing.expected_count(t, src_timestep="D", freq="YS", doy_bounds=(350, 20)))
    keep_all(missing.expected_count(t, src_timestep="D", freq=None, month=2))
    from xclim.core.options import set_options

    with set_options(check_missing="pct", missing_options={"pct": {"tolerance": 0.3}}):
        keep_all(missing.missing_from_context(holed(), freq="MS", src_timestep="D").astype(int))


def test_temperature_flags_and_precip_and_wind_flags():
    lo, hi, t = tasmin(100), tasmax(100) - 5, tas(100)
    hi.attrs = tasmax(1).attrs
    for out in [dataflags.tasmax_below_tasmin(hi, lo), dataflags.tas_exceeds_tasmax(t, hi), dataflags.tas_below_tasmin(t, lo)]:
        keep(out.values)
    keep(dataflags.temperature_extremely_low(t, thresh="-5 degC").values)
    keep(dataflags.temperature_extremely_high(t, thresh="15 degC").values)
    p = pr(100)
    keep(dataflags.negative_accumulation_values((p - 1).assign_attrs(p.attrs)).values)
    keep(dataflags.very_large_precipitation_events(p, thresh="20 mm d-1").values)
    keep(dataflags.values_op_thresh_repeating_for_n_or_more_days(p, n=3, thresh="0 mm d-1").values)
    keep(dataflags.wind_values_outside_of_bounds(wind(100), lower="2 m s-1", upper="8 m s-1").values)


def test_climatology_outliers_and_repeats():
    keep(dataflags.outside_n_standard_deviations_of_climatology(tas(), n=2, window=5).values)
    v = np.r_[np.arange(6.0), np.full(6, 2.0), np.arange(4.0)]
    keep(dataflags.values_repeating_for_n_or_more_days(series(v, "degC", "tas"), n=5).values)
    keep(dataflags.percentage_values_outside_of_bounds(series(np.r_[v, 101, -1], "%", "hurs")).values)


def test_data_flags_on_dataset():
    ds = xr.Dataset({"tas": tas(100), "tasmin": tasmin(100), "tasmax": tasmax(100)})
    keep_all(dataflags.data_flags(ds.tas, ds, dims=None, freq="MS").astype(int))
    keep_all(dataflags.data_flags(ds.tasmax, ds, dims="all").astype(int))


# ---------------- bootstrapping and formatting ----------------


def test_build_bootstrap_year_da():
    da = tas(365 * 3, calendar="noleap")
    groups = da.resample(time="YS").groups
    label = list(groups)[1]
    keep_all(bootstrapping.build_bootstrap_year_da(da, groups, label))


# ---------------- stats ----------------


def maxima(n=60, seed=20):
    return series(np.random.default_rng(seed).gumbel(50, 10, n), "mm/d", "pr", "precipitation_flux", freq="YS", start="1950-01-01", lat=None)


def test_fit_methods():
    for method in ['ML', 'MM', 'APP', 'MSE']:
        dist = {"ML": "gumbel_r", "MM": "gumbel_r", "APP": "gamma", "MSE": "gumbel_r"}[method]
        keep_all(stats.fit(maxima(), dist, method=method, **({"floc": 0} if method == "APP" else {})))


def test_parametric_quantile_cdf_pdf_and_dist_method_and_get_dist():
    p = stats.fit(maxima(), "genextreme")
    keep_all(stats.parametric_quantile(p, [0.1, 0.5, 0.99]))
    keep_all(stats.parametric_cdf(p, [30.0, 60.0]))
    keep_all(stats.parametric_pdf(p, [30.0, 60.0]))
    p = stats.fit(maxima(), "norm")
    keep_all(stats.dist_method("ppf", p, arg=xr.DataArray([0.25, 0.75], dims="q")))
    keep_all(stats.dist_method("mean", p))
    keep(stats.get_dist("gamma").cdf(2.0, 3.0))


def test_fa_min_max():
    for mode in ["max", "min"]:
        keep_all(stats.fa(maxima(), [2, 10, 50], dist="gumbel_r", mode=mode))


def test_frequency_analysis_window_and_season():
    q = flow(365 * 12)
    keep_all(stats.frequency_analysis(q, mode="min", t=[2, 10], dist="gumbel_r", window=7, freq="YS", month=[6, 7, 8]))


def test_preprocess_standardized_index_and_standardized_index_daily_zero_inflated():
    keep_all(stats.preprocess_standardized_index(pr(), freq="MS", window=3)[0])
    keep_all(stats.preprocess_standardized_index(pr(), freq="D", window=30, season="JJA")[0])
    keep_all(stats.standardized_index(pr(wet=0.3), freq="D", window=30, dist="gamma", method="ML", zero_inflated=True, fitkwargs={"floc": 0}, cal_start=None, cal_end=None))


# ---------------- ensembles ----------------


def ensemble(m=5, n=60, seed=30):
    rng = np.random.default_rng(seed)
    v = rng.normal(10, 2, (m, n)) + np.arange(m)[:, None] * 0.7 + np.linspace(0, 3, n)
    v[1, :4] = np.nan
    time = xr.date_range("1960-01-01", periods=n, freq="YS")
    return xr.DataArray(v, dims=("realization", "time"), coords={"time": time, "realization": np.arange(m)}, name="tg", attrs={"units": "degC"})


def test_create_ensemble_different_lengths():
    a = tas(24, freq="MS", lat=None).to_dataset()
    b = (tas(36, seed=2, freq="MS", lat=None)).to_dataset()
    keep_all(ensembles.create_ensemble([a, b]))
    keep_all(ensembles.create_ensemble([a, b], resample_freq="MS", calendar="noleap"))


def test_ensemble_mean_std_max_min_weights_min_members():
    ds = ensemble().to_dataset()
    keep_all(ensembles.ensemble_mean_std_max_min(ds))
    w = xr.DataArray([1.0, 2, 3, 0, 1], dims="realization", coords={"realization": ds.realization})
    keep_all(ensembles.ensemble_mean_std_max_min(ds, weights=w, min_members=5))


def test_ensemble_percentiles_methods():
    for method in ["linear", "hazen", "weibull"]:
        keep_all(ensembles.ensemble_percentiles(ensemble(), [10, 50, 90], method=method))
    keep_all(ensembles.ensemble_percentiles(ensemble().to_dataset(), split=False, min_members=5))


def test_ensemble_percentiles_weights():
    w = xr.DataArray([1, 2, 3, 0, 1], dims="realization", coords={"realization": np.arange(5)})
    keep_all(ensembles.ensemble_percentiles(ensemble(), [25, 75], weights=w))


def futref():
    e = ensemble(8, 60)
    return e.isel(time=slice(30, 60)), e.isel(time=slice(0, 30))


def test_robustness_fractions():
    for test in [None, 'ttest', 'welch-ttest', 'mannwhitney-utest', 'brownforsythe-test', 'ipcc-ar6-c']:
        fut, ref = futref()
        if test == "ipcc-ar6-c":
            keep_all(ensembles.robustness_fractions(fut, ensemble(8, 60), test=test))
        else:
            keep_all(ensembles.robustness_fractions(fut, ref, test=test))


def test_robustness_fractions_threshold_weights():
    fut, ref = futref()
    w = xr.DataArray(np.arange(1.0, 9), dims="realization", coords={"realization": fut.realization})
    keep_all(ensembles.robustness_fractions(fut, ref, test="threshold", rel_thresh=0.1, weights=w, strict_sign=False))
    keep_all(ensembles.robustness_fractions(fut.mean("time") - ref.mean("time"), test="threshold", abs_thresh=1.5))


def test_robustness_categories():
    fut, ref = futref()
    fr = ensembles.robustness_fractions(fut, ref, test="ttest")
    keep_all(ensembles.robustness_categories(fr))
    keep_all(ensembles.robustness_categories(fr.changed, fr.agree, categories=["a", "b"], ops=[(">", None), ("<", None)], thresholds=[(0.2, None), (0.2, None)]))


def test_robustness_coefficient():
    fut, ref = futref()
    keep_all(ensembles.robustness_coefficient(fut, ref.mean("realization")))


def projections(extra=("scenario", "model", "downscaling")):
    rng = np.random.default_rng(31)
    time = xr.date_range("1950-01-01", periods=151, freq="YS")
    sizes = {"scenario": 3, "model": 4, "downscaling": 2}
    dims = ["time"] + list(extra)
    shape = [151] + [sizes[d] for d in extra]
    trend = np.linspace(0, 4, 151).reshape([151] + [1] * len(extra))
    v = 12 + trend + rng.normal(0, 0.5, shape) + rng.normal(0, 1, [1] + shape[1:])
    return xr.DataArray(v, dims=dims, coords={"time": time, **{d: [f"{d}{i}" for i in range(sizes[d])] for d in extra}}, attrs={"units": "degC"})


def test_hawkins_sutton_additive_multiplicative():
    da = projections(("scenario", "model"))
    for kind in ["+", "*"]:
        keep_all(ensembles.hawkins_sutton(da, kind=kind))


def test_lafferty_sriver_bb13_and_general_partition_and_fractional_uncertainty():
    for bb13 in [False, True]:
        keep_all(ensembles.lafferty_sriver(projections(), bb13=bb13))
    da = projections()
    g, u = ensembles.general_partition(da, var_first=["model"], mean_first=["downscaling"], weights=["model"])
    keep_all([g, u])
    keep_all(ensembles.fractional_uncertainty(u))


def criteria():
    v = np.random.default_rng(32).normal(size=(12, 3)) * [1, 5, 0.2]
    return xr.DataArray(v, dims=("realization", "criteria"), coords={"realization": np.arange(12), "criteria": np.arange(3)})


def test_make_criteria_and_kkz_reduce():
    ds = xr.Dataset({"a": ensemble(4, 3), "b": ensemble(4, 3, seed=33)})
    keep_all(ensembles.make_criteria(ds.fillna(0)))
    keep(ensembles.kkz_reduce_ensemble(criteria(), 5))
    keep(ensembles.kkz_reduce_ensemble(criteria(), 4, dist_method="cityblock", standardize=False))


# ---------------- analog ----------------


def clouds(d=2):
    rng = np.random.default_rng(34)
    return rng.normal(size=(40, d)), rng.normal(0.5, 1.3, size=(50, d))


def test_analog_metrics():
    for name in ['seuclidean', 'nearest_neighbor', 'zech_aslan', 'szekely_rizzo', 'friedman_rafsky', 'kolmogorov_smirnov', 'kldiv', 'mahalanobis']:
        for d in [2, 3]:
            keep(getattr(analog, name)(*clouds(d)))


def test_analog_kldiv_k_list_and_standardize():
    x, y = clouds()
    for k in [1, 3, 5]:
        keep(analog.kldiv(x, y, k=k))
    keep(analog.szekely_rizzo(x, y, standardize=False))
    keep_all(list(analog.standardize(x, y)))


def test_spatial_analogs():
    rng = np.random.default_rng(35)
    time = np.arange(30)
    target = xr.Dataset({k: ("time", rng.normal(size=30)) for k in ["a", "b"]}, coords={"time": time})
    cand = xr.Dataset({k: (("site", "time"), rng.normal(size=(4, 30)) + np.arange(4)[:, None] * 0.5) for k in ["a", "b"]}, coords={"time": time})
    for method in ["seuclidean", "zech_aslan", "kldiv"]:
        keep_all(analog.spatial_analogs(target, cand, method=method))
