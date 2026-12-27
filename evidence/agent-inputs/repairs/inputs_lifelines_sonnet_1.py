"""Inputs for lifelines, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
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
from unittest import mock

import pandas as pd

import lifelines
from lifelines import utils
from lifelines.fitters.npmle import npmle

INF = np.inf


def keep_frame(df):
    """numbers of every column, after the columns' order, and missingness of the others"""
    names = [str(c) for c in df.columns]
    keep([sorted(names).index(n) for n in names])
    for c in sorted(df.columns, key=str):
        s = df[c]
        if pd.api.types.is_numeric_dtype(s.dtype) or s.dtype == bool:
            keep(s.to_numpy(dtype=float, na_value=np.nan))
        else:
            try:
                keep(np.array([float(v) for v in s]))
            except (TypeError, ValueError):
                keep([len(str(v)) for v in s])


def km_scipy(lower, upper, digits=None, **kw):
    m = lifelines.KaplanMeierFitter().fit_interval_censoring(lower, upper, **kw)
    sf = m.survival_function_.to_numpy()
    keep(sf if digits is None else np.round(sf, digits))
    keep(m.survival_function_.index.values)
    keep(m.median_survival_time_)


def both_npmle(left, right, digits=4, **kw):
    for method in ("scipy", "em"):
        p, intervals = npmle(left, right, fit_method=method, **kw)
        keep(np.round(p, digits) if method == "scipy" else p)
        keep([[i.left, i.right] for i in intervals])


def random_intervals(seed, n, censored=0.3):
    rng = np.random.default_rng(seed)
    t = rng.weibull(1.5, n) * 10
    left = np.floor(t)
    right = left + rng.integers(1, 5, n)
    right = np.where(rng.random(n) < censored, INF, right)
    return left, right


# npmle with the scipy optimiser

# the old optimiser answers differently from run to run on many inputs; the scipy inputs here are ones it repeats on

def test_npmle_scipy_and_em_small_overlapping_intervals():
    left, right = [1, 8, 8, 7, 7, 17, 37, 46, 46, 45], [7, 8, 10, 16, 14, INF, 44, INF, INF, INF]
    both_npmle(left, right, digits=2)


def test_npmle_scipy_and_em_weights():
    both_npmle([0, 3, 1], [2, 5, 4], weights=np.array([3, 3, 10]))


def test_npmle_scipy_and_em_two_masses_unequal_weights():
    both_npmle([0, 2, 0], [1, 3, 3], weights=np.array([60, 40, 5]))
    both_npmle([0, 2, 0], [1, 3, 3], weights=np.array([6, 4, 1]))


def test_npmle_scipy_single_turnbull_interval():
    both_npmle([1, 2, 3], [5, 6, 7])
    both_npmle([0, 1, 2], [2, 3, 4], weights=np.array([5, 1, 5]))


def test_npmle_scipy_all_exact_observations():
    both_npmle([1, 2, 2, 3, 5, 8], [1, 2, 2, 3, 5, 8])


def test_npmle_scipy_exact_and_censored_mixed():
    both_npmle([1, 2, 3, 3, 5, 6, 9], [1, 4, 3, INF, 5, 10, INF])


def test_npmle_scipy_loose_and_tight_tol():
    for tol in (1e-2, 1e-7, 1e-12):
        keep(np.round(npmle([0, 3, 1], [2, 5, 4], weights=np.array([3, 3, 10]), tol=tol, fit_method="scipy")[0], 4))
        keep(np.round(npmle([0, 2, 0], [1, 3, 3], weights=np.array([60, 40, 5]), tol=tol, fit_method="scipy")[0], 3))


def test_kmf_fit_interval_censoring_scipy_method():
    left, right = random_intervals(5, 25)
    km_scipy(left, right, fit_method="scipy", digits=4)
    left, right = random_intervals(3, 40)
    km_scipy(left, right)


def test_kmf_fit_interval_censoring_scipy_weights_timeline():
    w = np.array([60, 40, 5])
    km_scipy([0, 2, 0], [1, 3, 3], fit_method="scipy", weights=w, timeline=np.arange(0.0, 5, 0.5), digits=4)


# timedelta durations in several resolutions

DAYS = np.array([5, 6, 6, 2, 4, 4, 9, 12, 15, 21])
EVENT = np.array([1, 0, 1, 1, 1, 0, 1, 0, 1, 1])


def test_kmf_and_naf_fit_series_timedelta_resolutions():
    for unit in ("ns", "us", "ms", "s"):
        T = pd.Series(pd.to_timedelta(DAYS, unit="D")).astype("timedelta64[%s]" % unit)
        km = lifelines.KaplanMeierFitter().fit(T, EVENT)
        keep(km.timeline)
        keep(km.survival_function_)
        keep(km.median_survival_time_)
        naf = lifelines.NelsonAalenFitter().fit(T, EVENT)
        keep(naf.timeline)
        keep(naf.cumulative_hazard_)


def test_kmf_fit_numpy_timedelta_days_and_hours():
    for unit in ("D", "h", "s"):
        km = lifelines.KaplanMeierFitter().fit(DAYS.astype("timedelta64[%s]" % unit), EVENT)
        keep(km.timeline)
        keep(km.median_survival_time_)


def test_weibullfitter_fit_timedelta_seconds():
    T = pd.Series(pd.to_timedelta(DAYS, unit="s")).astype("timedelta64[s]")
    wf = lifelines.WeibullFitter().fit(T, EVENT)
    keep([wf.lambda_, wf.rho_])


def test_statistics_multivariate_logrank_test_every_weighting():
    rng = np.random.default_rng(9)
    T = rng.integers(1, 30, 90).astype(float)
    E = rng.integers(0, 2, 90)
    g = rng.integers(0, 3, 90)
    w = rng.integers(1, 4, 90)
    for kw in ({}, {"weightings": "wilcoxon"}, {"weightings": "tarone-ware"}, {"weightings": "peto"},
               {"weightings": "fleming-harrington", "p": 1, "q": 1}):
        r = lifelines.statistics.multivariate_logrank_test(T, g, E, weights=w, **kw)
        keep([r.test_statistic, r.p_value])


def test_weibull_aft_fit_timedelta_duration_column():
    rng = np.random.default_rng(6)
    df = pd.DataFrame({"x": rng.normal(size=60), "E": rng.integers(0, 2, 60)})
    df["T"] = pd.Series(pd.to_timedelta(rng.integers(1, 50, 60), unit="ms")).astype("timedelta64[ms]")
    m = lifelines.WeibullAFTFitter(penalizer=0.01).fit(df, "T", "E")
    keep(m.params_.values)


# datetimes_to_durations

def dur(*args, **kw):
    T, E = utils.datetimes_to_durations(*args, **kw)
    keep(T)
    keep(E)


def test_datetimes_to_durations_strings_with_missing_end():
    dur(["2015-01-01", "2015-04-01", "2014-04-05"], ["2016-02-02", None, "2014-05-06"], fill_date="2017-01-01")
    dur(["01/02/2015", "03/04/2015"], ["05/06/2015", ""], dayfirst=True, fill_date="01/01/2016", format="%d/%m/%Y")


def test_datetimes_to_durations_datetime_columns_na_values_is_a_date():
    start = pd.Series(pd.to_datetime(["2015-01-01", "2015-01-05", "2015-02-01"]))
    end = pd.Series(pd.to_datetime(["2015-03-01", "2015-04-01", None]))
    dur(start, end, fill_date="2016-01-01", na_values=["2015-03-01", "NaT"])
    dur(start, end, fill_date="2016-01-01", na_values=["2015-04-01 00:00:00"])


def test_datetimes_to_durations_datetime_seconds_unit_and_fine_fill_date():
    start = pd.Series(pd.to_datetime(["2015-01-01", "2015-01-05"])).astype("datetime64[s]")
    end = pd.Series(pd.to_datetime(["2015-03-01", None])).astype("datetime64[s]")
    for freq in ("D", "s", "ms"):
        dur(start, end, freq=freq, fill_date="2016-01-01 12:30:15.250")


def test_datetimes_to_durations_tz_aware_and_date_objects():
    start = pd.Series(pd.to_datetime(["2015-01-01 06:00", "2015-03-07 00:00"])).dt.tz_localize("US/Eastern")
    end = pd.Series(pd.to_datetime(["2015-03-09 06:00", None])).dt.tz_localize("US/Eastern")
    dur(start, end, freq="h", fill_date=pd.Timestamp("2015-04-01", tz="US/Eastern"))
    import datetime as dtm
    dur([dtm.date(2015, 1, 1), dtm.date(2015, 2, 1)], [dtm.date(2015, 3, 1), None], fill_date=dtm.date(2016, 1, 1))


def test_datetimes_to_durations_numeric_end_times_and_series_fill_date():
    start = pd.Series(pd.to_datetime(["1970-01-01", "1970-01-01", "1970-01-01"]))
    dur(start, pd.Series([86400e9, 5 * 86400e9, np.nan]), fill_date=pd.Timestamp("1970-02-01"))
    fill = pd.Series(pd.to_datetime(["2015-03-01", "2015-04-01", "2015-05-01"]))
    dur(["2015-01-01"] * 3, ["2015-02-01", None, "2016-01-01"], fill_date=fill)


# episodic format and time-varying covariates

def base_frame():
    return pd.DataFrame({"T": [3.0, 5.5, 2.0, 7.0], "E": [1, 0, 1, 0], "age": [40, 50, 60, 70]})


def test_to_episodic_format_numeric_bool_and_object_columns():
    df = base_frame()
    df["flag"] = [True, False, True, False]
    keep_frame(utils.to_episodic_format(df, "T", "E"))
    df["name"] = ["a", "bb", "ccc", "d"]
    keep_frame(utils.to_episodic_format(df, "T", "E", time_gaps=2.0))


def test_to_episodic_format_categorical_string_and_nullable_columns():
    df = base_frame()
    df["grp"] = pd.Series([1, 2, 1, 3], dtype="category")
    out = utils.to_episodic_format(df, "T", "E")
    keep_frame(out.assign(grp=out["grp"].astype(float)))
    keep(out.dtypes.astype(str).eq("category").to_numpy())
    df = base_frame()
    df["code"] = pd.Series(["007", "1.50", "2", "3"], dtype="string")
    out = utils.to_episodic_format(df, "T", "E")
    keep_frame(out)
    keep([len(v) for v in out["code"]])
    df = base_frame().astype({"age": "Int64"})
    keep_frame(utils.to_episodic_format(df, "T", "E", id_col=None, time_gaps=1.5))


def long_frame():
    df = pd.DataFrame({"id": [1, 2, 3], "T": [10.0, 8.0, 6.0], "E": [1, 0, 1], "zeta": [5.0, 6.0, 7.0], "age": [30, 40, 50]})
    return utils.to_long_format(df, "T")


def test_add_covariate_to_timeline_twice_unsorted_names():
    cv1 = pd.DataFrame({"id": [1, 1, 2], "t": [0, 4, 2], "w": [1.0, 2.0, 3.0], "b": [9, 8, 7]})
    out = utils.add_covariate_to_timeline(long_frame(), cv1, "id", "t", "E", add_enum=True)
    keep_frame(out)
    cv2 = pd.DataFrame({"id": [1, 2], "t": [3, 5], "a": [1.0, 2.0]})
    keep_frame(utils.add_covariate_to_timeline(out.drop(columns="enum"), cv2, "id", "t", "E", delay=1))


def test_add_covariate_to_timeline_overlapping_column_overwrite_and_sum():
    for overwrite in (True, False):
        cv = pd.DataFrame({"id": [1, 1, 3], "t": [0, 5, 2], "zeta": [100.0, 200.0, 300.0]})
        keep_frame(utils.add_covariate_to_timeline(long_frame(), cv, "id", "t", "E", overwrite=overwrite))


def test_add_covariate_to_timeline_cumulative_sum_and_late_covariates():
    cv = pd.DataFrame({"id": [1, 1, 1, 2], "t": [0, 2, 4, 20], "dose": [1.0, 1.0, 1.0, 5.0]})
    keep_frame(utils.add_covariate_to_timeline(long_frame(), cv, "id", "t", "E", cumulative_sum=True))


# at-risk tables and qq_plot, with stand-ins for the axes so nothing is drawn

def at_risk_labels(fitters, ticks, **kw):
    from matplotlib import pyplot as plt

    ax, ax2, fig = mock.MagicMock(), mock.MagicMock(), mock.MagicMock()
    ax.get_position.return_value = mock.Mock(y0=0.0, y1=1.0)
    ax.get_xlim.return_value = (min(ticks), max(ticks))
    fig.get_figheight.return_value = 4.0
    ax2.get_xticks.return_value = list(ticks)
    with mock.patch.object(plt, "twiny", return_value=ax2):
        lifelines.plotting.add_at_risk_counts(*fitters, ax=ax, fig=fig, xticks=list(ticks), **kw)
    text = ax2.set_xticklabels.call_args[0][0]
    for label in text:
        keep([float(tok) for tok in label.split() if tok.lstrip("-").isdigit()])


def test_plotting_add_at_risk_counts_two_fitters_all_rows():
    a = lifelines.KaplanMeierFitter().fit(DAYS, EVENT)
    b = lifelines.NelsonAalenFitter().fit(DAYS * 2, EVENT, weights=EVENT + 2)
    for start in (False, True):
        at_risk_labels([a, b], [0, 5, 10, 20, 50], at_risk_count_from_start_of_period=start)


def test_plotting_add_at_risk_counts_single_row_and_late_entry():
    a = lifelines.KaplanMeierFitter().fit(DAYS, EVENT, entry=np.where(DAYS > 5, 3, 0))
    at_risk_labels([a], [1, 4, 12], rows_to_show=["At risk"])
    at_risk_labels([a], [-1, 6], rows_to_show=["Events", "Censored"])


def qq(model):
    """qq_plot hands its quantiles to DataFrame.plot.scatter: take them there"""
    seen = []

    class Accessor:
        def __init__(self, frame):
            self.frame = frame

        def scatter(self, *args, **kwargs):
            seen.append(self.frame.copy())

    with mock.patch.object(pd.DataFrame, "plot", property(Accessor)):
        lifelines.plotting.qq_plot(model, ax=mock.MagicMock())
    for frame in seen:
        keep(frame)


def test_plotting_qq_plot_interval_censored_weibull_and_lognormal():
    left, right = random_intervals(7, 60, censored=0.15)
    left = left + 0.5
    right = right + 0.5
    for cls in (lifelines.WeibullFitter, lifelines.LogNormalFitter):
        model = cls().fit_interval_censoring(left, right)
        model.entry = None  # the Kaplan-Meier inside qq_plot refuses any entry for interval data
        try:
            qq(model)
            keep(1)
        except KeyError:  # what the code from before the change does here
            keep(-1)


def test_plotting_qq_plot_right_and_left_censored():
    rng = np.random.default_rng(8)
    T = rng.weibull(1.3, 50) * 10 + 0.1
    E = rng.integers(0, 2, 50)
    qq(lifelines.WeibullFitter().fit(T, E))
    qq(lifelines.LogLogisticFitter().fit_left_censoring(T, E))


# the other changed lines, in ordinary use

def test_percentile_and_conditional_median_piecewise_exponential_and_spline():
    rng = np.random.default_rng(10)
    T = rng.weibull(1.4, 200) * 10 + 0.1
    E = rng.random(200) < 0.8
    for m in (lifelines.PiecewiseExponentialFitter([5, 12]), lifelines.SplineFitter(np.percentile(T, [5, 50, 95]))):
        m.fit(T, E, timeline=np.linspace(0.1, 60, 40))
        keep(m.median_survival_time_)
        for p in (0.999, 0.9, 0.1, 0.001):
            keep(m.percentile(p))
        keep(m.percentile(np.array([0.25, 0.75])))
        keep(m.conditional_time_to_event_.iloc[:20])


def test_coxph_ctv_and_aalen_additive_fit():
    rng = np.random.default_rng(11)
    df = pd.DataFrame({"a": rng.normal(size=80), "b": rng.integers(0, 2, 80), "T": rng.exponential(10, 80) + 0.1, "E": rng.integers(0, 2, 80)})
    keep(lifelines.CoxPHFitter().fit(df, "T", "E").params_.values)
    keep(lifelines.AalenAdditiveFitter(coef_penalizer=0.5).fit(df, "T", "E").cumulative_hazards_)
    long = utils.to_episodic_format(df, "T", "E", time_gaps=5.0)
    keep(lifelines.CoxTimeVaryingFitter(penalizer=0.1).fit(long, id_col="id", event_col="E").params_.values)
    keep(lifelines.GeneralizedGammaRegressionFitter(penalizer=1.0).fit(df[["a", "T", "E"]], "T", "E").params_.values)
