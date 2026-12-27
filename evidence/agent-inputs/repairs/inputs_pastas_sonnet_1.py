"""Inputs for pastas, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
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

import pastas as ps
from pastas.timeseries_utils import (
    get_equidistant_series_nearest,
    get_sample,
    timestep_weighted_resample,
)


def dates(start, periods, freq="D", unit="ns"):
    return pd.date_range(start, periods=periods, freq=freq).as_unit(unit)


def irregular(n=200, unit="ns", start="2000-01-03", seed=1):
    """Observation times between midnights, irregularly spaced."""
    rng = np.random.default_rng(seed)
    hours = np.cumsum(rng.integers(30, 150, n))
    index = (pd.Timestamp(start) + pd.to_timedelta(hours, unit="h")).as_unit(unit)
    values = 10 + np.sin(np.arange(n) / 8) + 0.1 * rng.standard_normal(n)
    return pd.Series(values, index=pd.DatetimeIndex(index), name="head")


def stress(name, scale, unit="ns", start="1999-01-01", periods=1100, seed=2):
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.exponential(scale, periods), index=dates(start, periods, unit=unit), name=name
    )


def keep_series(s):
    keep(len(s))
    keep(s.index.year)
    keep(s.index.dayofyear + s.index.hour / 24 + s.index.minute / 1440)
    keep(s.values)


def keep_index(index):
    keep(len(index))
    keep(index.year)
    keep(index.dayofyear + index.hour / 24)


def model(obs_unit="ns", stress_unit="ns", constant=True):
    ml = ps.Model(irregular(unit=obs_unit), constant=constant, name="ml")
    ml.add_stressmodel(
        ps.StressModel(
            stress("prec", 2.0, unit=stress_unit),
            ps.Exponential(),
            name="prec",
            settings="prec",
        )
    )
    return ml


def recharge_model(recharge=None):
    ml = ps.Model(irregular(), name="ml")
    sm = ps.RechargeModel(
        stress("prec", 2.0, seed=3),
        stress("evap", 1.0, seed=4),
        ps.Exponential(),
        name="rch",
        recharge=recharge or ps.rch.Linear(),
    )
    ml.add_stressmodel(sm)
    return ml, sm


@pytest.mark.parametrize(
    "obs_unit, ref_unit",
    [("ns", "ns"), ("s", "ns"), ("ns", "ms")],
    ids=["ns-ns", "obs_s-ref_ns", "obs_ns-ref_ms"],
)
def test_get_sample_index_units(obs_unit, ref_unit):
    obs = irregular(80, unit=obs_unit).index
    keep_index(get_sample(obs, dates("2000-01-01", 60, "7D", ref_unit)))


@pytest.mark.parametrize(
    "s_unit, new_unit",
    [("ns", "ns"), ("s", "ns"), ("s", "s")],
    ids=["ns-ns", "series_s-index_ns", "s-s"],
)
def test_timestep_weighted_resample_units(s_unit, new_unit):
    s = stress("p", 2.0, unit=s_unit, start="2000-01-01", periods=60)
    new = dates("2000-01-02 09:00", 8, "5D", new_unit)
    keep_series(timestep_weighted_resample(s, new))
    keep_series(timestep_weighted_resample(s, new, fast=True))


def test_timestep_weighted_resample_seconds_index_year_1500():
    index = pd.DatetimeIndex(np.arange("1500-01-01", "1500-02-10", dtype="datetime64[D]").astype("datetime64[s]"))
    s = pd.Series(np.arange(index.size, dtype=float), index=index)
    new = index[2::6] + pd.Timedelta(9, "h").as_unit("s")
    try:
        keep_series(timestep_weighted_resample(s, new))
    except pd.errors.OutOfBoundsDatetime:
        keep(-1.0)


def keep_nearest(s, freq):
    """With minimize_data_loss the old code may refuse the freq; -1 records that."""
    try:
        keep_series(get_equidistant_series_nearest(s, freq, minimize_data_loss=True))
    except ValueError:
        keep(-1.0)


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_get_equidistant_series_nearest_daily(unit):
    s = irregular(60, unit=unit)
    keep_series(get_equidistant_series_nearest(s, "D"))
    keep_nearest(s, "D")
    keep_nearest(s, "1D")


@pytest.mark.parametrize("freq", ["h", "1D12h"])
def test_get_equidistant_series_nearest_freq_minimize_data_loss(freq):
    rng = np.random.default_rng(7)
    step = pd.Timedelta(pd.tseries.frequencies.to_offset(freq))
    times = np.cumsum(rng.uniform(0.3, 1.6, 60))
    index = pd.DatetimeIndex([pd.Timestamp("2000-01-01") + (step * t).round("s") for t in times])
    s = pd.Series(rng.standard_normal(60), index=index.as_unit("ns"))
    keep_nearest(s, freq)


def test_stoffer_toloi_snap_to_equidistant_us_series():
    s = irregular(150, unit="us") - 10
    for freq in ["D", "1D", "7D"]:
        try:
            keep(ps.stats.stoffer_toloi(s, freq=freq, snap_to_equidistant_timestamps=True)[:2])
        except ValueError:
            keep(-1.0)
    keep(ps.stats.stoffer_toloi(s)[:2])


def test_runs_test_float_int_bool_and_cutoffs():
    rng = np.random.default_rng(5)
    values = rng.standard_normal(100)
    index = dates("2000-01-01", 100)
    for s in [
        pd.Series(values, index),
        pd.Series((values * 3).round().astype(int), index),
        pd.Series(values > 0.2, index).astype(float),
    ]:
        before = s.copy()
        for cutoff in ["median", "mean", 0.5]:
            keep(ps.stats.runs_test(s, cutoff=cutoff))
        keep(s - before)


def keep_stats(ml):
    for stat in [ml.stats.rmse, ml.stats.evp]:
        try:
            keep(stat())
        except ZeroDivisionError:
            keep(-1.0)


@pytest.mark.parametrize(
    "obs_unit, stress_unit",
    [("ns", "ns"), ("s", "ns"), ("ns", "s")],
    ids=["ns-ns", "obs_s-stress_ns", "obs_ns-stress_s"],
)
def test_model_residuals_observations_simulate_units(obs_unit, stress_unit):
    ml = model(obs_unit, stress_unit)
    keep_series(ml.residuals())
    keep_series(ml.observations())
    keep_series(ml.simulate())
    keep_stats(ml)


def test_model_residuals_and_observations_with_tmin_tmax_strings():
    ml = model()
    keep_series(ml.residuals(tmin="2000-03", tmax="2000-12-31"))
    keep_series(ml.observations(tmin="2000", tmax="2001"))
    keep_series(ml.observations(tmin=pd.Timestamp("2000-06-01 07:00"), freq="14D"))


def test_model_observations_with_year_strings_put_in_settings():
    ml = model()
    ml.settings["tmax"] = "2000"
    keep_series(ml.observations())
    ml.settings["tmax"] = "2000-06"
    keep_series(ml.observations(update_observations=True))


def test_model_without_stressmodels_observations_and_residuals():
    ml = ps.Model(irregular(60), name="ml")
    keep_series(ml.observations())
    ml.initialize()
    keep_series(ml.observations())
    keep_series(ml.residuals())


def test_model_solve_oseries_in_seconds():
    ml = model("s", "ns")
    try:
        ml.solve(report=False)
    except ZeroDivisionError:
        keep(-1.0)
    keep(ml.get_parameters())
    keep_stats(ml)
    keep_series(ml.residuals())


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_model_plots_diagnostics_data_passed_on(unit, monkeypatch):
    import pastas.plotting.modelplots as modelplots

    def no_plot(series, sim=None, **kwargs):
        keep_series(series)
        keep_series(sim)

    monkeypatch.setattr(modelplots, "diagnostics", no_plot)
    model(unit).plots.diagnostics()


def test_recharge_linear_get_parameters_istress_1_repeated():
    ml, sm = recharge_model()
    keep(sm.get_parameters(istress=1))
    keep(sm.parameters.initial.values)
    keep(sm.get_parameters(istress=1))
    keep(sm.get_parameters(istress=0))
    keep(sm.get_parameters())
    keep(sm.parameters.initial.values)


def test_recharge_linear_simulate_after_get_parameters_istress_1():
    ml, sm = recharge_model()
    p = sm.get_parameters(istress=1)
    keep(p)
    keep_series(sm.simulate(istress=1))
    keep_series(sm.simulate())
    keep_series(sm.get_stress())


def test_recharge_linear_get_parameters_with_model_and_contribution_istress():
    ml, sm = recharge_model()
    keep(sm.get_parameters(model=ml, istress=1))
    keep(sm.get_parameters(model=ml, istress=1))
    keep(sm.get_parameters(model=ml, istress=0))
    keep_series(ml.get_contribution("rch", istress=1))
    keep_series(ml.get_contribution("rch", istress=0))
    keep(ml.get_parameters())


def test_recharge_flexmodel_get_parameters_istress():
    ml, sm = recharge_model(ps.rch.FlexModel())
    keep(sm.get_parameters(istress=1))
    keep(sm.get_parameters(istress=0))
    keep(sm.parameters.initial.values)


@pytest.mark.parametrize("unit", ["s"])
def test_stressmodel_fill_before_bfill_fill_after_ffill(unit):
    s = stress("prec", 2.0, unit=unit, start="2000-01-01", periods=100)
    ts = ps.timeseries.TimeSeries(
        s, settings={"fill_before": "bfill", "fill_after": "ffill", "fill_nan": 0.0}
    )
    ts.update_series(tmin="1999-12-20", tmax="2000-04-30")
    keep_series(ts.series)


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_dutch_gg_nearest_limit_0(unit):
    rng = np.random.default_rng(9)
    index = dates("2000-01-01", 500, "7D", unit)
    s = pd.Series(10 + rng.standard_normal(500), index=index)
    keep(ps.stats.gg(s, fill_method="nearest", limit=0))
    keep_series(ps.stats.gg(s, fill_method="nearest", limit=0, output="yearly"))
    keep_series(ps.stats.gg(s, fill_method="nearest", limit=0, output="semimonthly"))
