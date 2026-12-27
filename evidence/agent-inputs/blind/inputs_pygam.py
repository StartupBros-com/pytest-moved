"""Inputs for pygam, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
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




import re
import warnings

import scipy as sp

from pygam import GAM, ExpectileGAM, GammaGAM, InvGaussGAM, LinearGAM, LogisticGAM, PoissonGAM, f, intercept, l, s, te
from pygam import datasets, distributions, links, penalties, utils
from pygam.callbacks import CallBack, validate_callback
from pygam.terms import Intercept, Term, TermList


def data(n=80, seed=1):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(0, 1, n), rng.uniform(-2, 2, n), rng.integers(0, 4, n).astype(float)])
    eta = np.sin(2 * np.pi * X[:, 0]) + 0.5 * X[:, 1] + 0.4 * X[:, 2]
    return X, eta, rng


def gauss(n=80, seed=1, sd=0.3):
    X, eta, rng = data(n, seed)
    return X, eta + rng.normal(0, sd, n)


def binary(n=120, seed=2):
    X, eta, rng = data(n, seed)
    return X, (rng.uniform(size=n) < 1 / (1 + np.exp(-(eta - 0.5)))).astype(float)


def counts(n=90, seed=3):
    X, eta, rng = data(n, seed)
    return X, rng.poisson(np.exp(0.5 * eta + 0.5)).astype(float)


def positive(n=90, seed=4):
    X, eta, rng = data(n, seed)
    return X, rng.gamma(5.0, np.exp(0.3 * eta) / 5.0)


NEW = np.array([[0.1, -1.0, 0], [0.5, 0.0, 1], [0.9, 1.5, 3], [1.4, 3.0, 2], [-0.5, -3.0, 0]])


def stats(g):
    st = g.statistics_
    keep(g.coef_)
    keep([st["n_samples"], st["m_features"], st["edof"], st["scale"], st["AIC"], st["AICc"], st["loglikelihood"], st["deviance"]])
    keep([v for v in (st["GCV"], st["UBRE"]) if v is not None])
    keep(list(st["pseudo_r2"].values()))
    keep(st["p_values"])
    keep(st["se"])
    keep(st["edof_per_coef"])


def fitted(g, X, y, new=NEW, **kw):
    g.fit(X, y, **kw)
    stats(g)
    keep(g.predict_mu(new[:, : np.atleast_2d(np.asarray(X).T).shape[0]]))
    return g


# ---- model families


def test_lineargam_auto_terms_fit_statistics():
    fitted(LinearGAM(), *gauss())


def test_lineargam_spline_linear_factor_terms():
    fitted(LinearGAM(s(0) + l(1) + f(2)), *gauss())


def test_lineargam_known_scale_gives_ubre():
    fitted(LinearGAM(s(0, n_splines=8), scale=0.25), *gauss())


def test_lineargam_sample_weights():
    X, y = gauss()
    fitted(LinearGAM(s(0) + s(1)), X, y, weights=np.random.default_rng(9).uniform(0.2, 3, len(y)))


def test_lineargam_without_intercept():
    fitted(LinearGAM(s(0) + l(1), fit_intercept=False), *gauss())


def test_lineargam_intercept_only():
    fitted(LinearGAM(None), *gauss())


def test_lineargam_one_dimensional_x():
    X, y = gauss()
    fitted(LinearGAM(), X[:, 0], y, new=NEW[:, :1])


def test_lineargam_plural_kwargs_lam_nsplines_order():
    fitted(LinearGAM(lam=[0.01, 10, 1], n_splines=[6, 9, 12], spline_order=[1, 2, 3]), *gauss())


def test_lineargam_scalar_kwargs_broadcast():
    fitted(LinearGAM(lam=5.0, n_splines=7), *gauss())


def test_lineargam_more_coefs_than_samples():
    fitted(LinearGAM(n_splines=30), *gauss(n=35))


def test_lineargam_constant_feature():
    X, y = gauss()
    X[:, 1] = 2.0
    fitted(LinearGAM(s(0, n_splines=8) + s(1, n_splines=5)), X, y)


def test_lineargam_max_iter_one_and_logs():
    g = fitted(LinearGAM(s(0), max_iter=1), *gauss())
    keep(g.logs_["deviance"])
    keep(g.logs_["diffs"])


def test_lineargam_refit_warm_start():
    X, y = gauss()
    g = LinearGAM(s(0)).fit(X, y)
    fitted(g, X, y * 2 + 1)


@pytest.mark.parametrize("constraint", ["monotonic_inc", "monotonic_dec", "convex", "concave"])
def test_lineargam_spline_constraint(constraint):
    fitted(LinearGAM(s(0, n_splines=10, constraints=constraint)), *gauss())


def test_lineargam_two_constraints_on_one_term():
    fitted(LinearGAM(s(1, n_splines=10, constraints=["monotonic_inc", "convex"])), *gauss())


def test_lineargam_tensor_with_constraints():
    fitted(LinearGAM(te(0, 1, n_splines=[6, 5], constraints=["monotonic_inc", None])), *gauss())


def test_lineargam_periodic_basis():
    fitted(LinearGAM(s(0, basis="cp", n_splines=9)), *gauss())


def test_lineargam_periodic_basis_explicit_edge_knots():
    fitted(LinearGAM(s(1, basis="cp", n_splines=8, edge_knots=[-1, 1])), *gauss())


def test_lineargam_narrow_edge_knots_extrapolation():
    fitted(LinearGAM(s(1, edge_knots=[-0.5, 0.5], n_splines=8)), *gauss())


@pytest.mark.parametrize("order", [0, 1, 5])
def test_lineargam_spline_order(order):
    fitted(LinearGAM(s(0, n_splines=8, spline_order=order)), *gauss())


@pytest.mark.parametrize("penalty", [None, "l2", "periodic"])
def test_lineargam_spline_penalty(penalty):
    fitted(LinearGAM(s(0, n_splines=9, penalties=penalty, lam=3.0)), *gauss())


def test_lineargam_multiple_penalties_with_lams():
    fitted(LinearGAM(s(0, penalties=["derivative", "l2"], lam=[2.0, 0.5])), *gauss())


def test_lineargam_callable_penalty():
    fitted(LinearGAM(s(0, n_splines=9, penalties=lambda n, coef: penalties.derivative(n, coef, derivative=1))), *gauss())


def test_lineargam_by_variable_spline():
    fitted(LinearGAM(s(0, by=1, n_splines=8)), *gauss())


def test_lineargam_tensor_by_variable():
    fitted(LinearGAM(te(0, 1, by=2, n_splines=5)), *gauss())


def test_lineargam_three_way_tensor():
    fitted(LinearGAM(te(0, 1, 2, n_splines=4, spline_order=2, lam=[0.1, 1, 10])), *gauss())


def test_lineargam_tensor_of_linear_and_spline_terms():
    fitted(LinearGAM(te(l(0), s(1, n_splines=6))), *gauss())


def test_lineargam_tensor_with_factor_marginal():
    fitted(LinearGAM(te(s(0, n_splines=6), f(2))), *gauss())


def test_lineargam_factor_dummy_coding():
    fitted(LinearGAM(f(2, coding="dummy") + s(0, n_splines=8)), *gauss())


def test_lineargam_categorical_spline_dtype():
    fitted(LinearGAM(s(2, dtype="categorical", n_splines=5, spline_order=0)), *gauss())


def test_lineargam_linear_term_lam_zero_and_no_penalty():
    fitted(LinearGAM(l(0, lam=0) + l(1, penalties=None)), *gauss())


def test_lineargam_duplicate_terms_deduplicated():
    fitted(LinearGAM(s(0) + s(0) + l(1), verbose=False), *gauss())


def test_logisticgam_auto_fit():
    X, y = binary()
    g = fitted(LogisticGAM(), X, y)
    keep(g.predict(NEW))
    keep(g.predict_proba(NEW))
    keep([g.score(X, y), g.accuracy(X, y)])
    keep([g.accuracy(mu=g.predict_mu(X), y=y)])
    keep(g.logs_["accuracy"])


def test_logisticgam_terms_weights_and_booleans():
    X, y = binary()
    fitted(LogisticGAM(s(0) + f(2)), X, y.astype(bool), weights=np.linspace(0.5, 2, len(y)))


def test_logisticgam_separable_data():
    X, _ = gauss()
    fitted(LogisticGAM(s(1, n_splines=6)), X, (X[:, 1] > 0).astype(float))


def test_poissongam_fit_counts():
    fitted(PoissonGAM(s(0) + s(1) + f(2)), *counts())


def test_poissongam_exposure_fit_and_predict():
    X, y = counts()
    ex = np.random.default_rng(5).uniform(0.5, 4, len(y))
    g = fitted(PoissonGAM(s(0) + l(1)), X, y, exposure=ex)
    keep(g.predict(NEW, exposure=np.arange(1, 6)))
    keep(g.predict(NEW))
    keep(g.loglikelihood(X, y, exposure=ex))
    keep(g.loglikelihood(X, y))


def test_poissongam_exposure_and_weights():
    X, y = counts()
    n = len(y)
    g = fitted(PoissonGAM(s(0)), X, y, exposure=np.linspace(1, 3, n), weights=np.linspace(2, 0.5, n))
    keep(g.loglikelihood(X, y, weights=np.linspace(2, 0.5, n)))


def test_gammagam_estimated_scale():
    fitted(GammaGAM(), *positive())


def test_gammagam_known_scale_weights():
    X, y = positive()
    fitted(GammaGAM(s(0) + s(1), scale=0.2), X, y, weights=np.linspace(0.5, 2, len(y)))


def test_invgaussgam_fit():
    fitted(InvGaussGAM(s(0, n_splines=8) + l(1)), *positive())


def test_invgaussgam_known_scale():
    fitted(InvGaussGAM(s(0, n_splines=8), scale=0.1), *positive())


@pytest.mark.parametrize("expectile", [0.1, 0.9])
def test_expectilegam_fit_expectile(expectile):
    fitted(ExpectileGAM(s(0) + s(1), expectile=expectile), *gauss())


@pytest.mark.parametrize("q", [0.2, 0.85])
def test_expectilegam_fit_quantile_from_unfitted(q):
    X, y = gauss()
    g = ExpectileGAM(s(0, n_splines=8)).fit_quantile(X, y, q)
    keep([g.expectile])
    keep(g.predict(NEW))


def test_expectilegam_fit_quantile_prefitted_weights_few_iterations():
    X, y = gauss()
    w = np.linspace(0.5, 2, len(y))
    g = ExpectileGAM(s(0, n_splines=8)).fit(X, y, weights=w).fit_quantile(X, y, 0.75, max_iter=2, tol=1e-6, weights=w)
    keep([g.expectile])
    keep(g.coef_)


@pytest.mark.parametrize("dist,link,maker", [
    ("normal", "log", positive), ("gamma", "inverse", positive), ("gamma", "identity", positive),
    ("poisson", "identity", positive), ("inv_gauss", "inv_squared", positive), ("normal", "inverse", positive),
    ("binomial", "logit", binary), ("normal", "identity", gauss),
])
def test_gam_distribution_and_link(dist, link, maker):
    fitted(GAM(s(0, n_splines=6), distribution=dist, link=link), *maker())


def test_gam_binomial_distribution_object_ten_levels():
    X, eta, rng = data()
    y = np.clip(rng.binomial(10, 1 / (1 + np.exp(-eta))), 1, 9).astype(float)
    fitted(GAM(s(0, n_splines=8), distribution=distributions.BinomialDist(levels=10), link="logit"), X, y)


def test_gam_link_and_distribution_objects_with_coef_callbacks():
    X, y = gauss()
    g = GAM(s(0, n_splines=6), distribution=distributions.NormalDist(scale=2.0), link=links.IdentityLink(), callbacks=["coef", "deviance"])
    fitted(g, X, y)
    keep([np.ravel(c) for c in g.logs_["coef"]])


def test_gam_custom_callback_class():
    @validate_callback
    class MaxMu(CallBack):
        def __init__(self):
            super().__init__(name="maxmu")

        def on_loop_start(self, mu):
            return mu.max()

        def on_loop_end(self, coef_new):
            return np.abs(coef_new).sum()

    g = PoissonGAM(s(0), callbacks=[MaxMu()]).fit(*counts())
    keep(g.logs_["maxmu"])


# ---- fitted-model methods


def model(kind="linear"):
    if kind == "linear":
        X, y = gauss()
        return LinearGAM(s(0, n_splines=8) + l(1) + f(2)).fit(X, y), X, y
    if kind == "logistic":
        X, y = binary()
        return LogisticGAM(s(0, n_splines=8) + l(1) + f(2)).fit(X, y), X, y
    X, y = counts()
    return PoissonGAM(s(0, n_splines=8) + l(1) + f(2)).fit(X, y), X, y


@pytest.mark.parametrize("kind", ["linear", "logistic", "poisson"])
def test_confidence_intervals_width_and_quantiles(kind):
    g, X, y = model(kind)
    keep(g.confidence_intervals(NEW))
    keep(g.confidence_intervals(NEW, width=0.5))
    keep(g.confidence_intervals(NEW, quantiles=[0.01, 0.5, 0.8]))
    keep(g.confidence_intervals(NEW, quantiles=0.3))


def test_prediction_intervals_estimated_scale():
    g, X, y = model()
    keep(g.prediction_intervals(NEW))
    keep(g.prediction_intervals(NEW, width=0.6))
    keep(g.prediction_intervals(NEW, quantiles=[0.05, 0.5]))


def test_prediction_intervals_known_scale():
    g = LinearGAM(s(0, n_splines=8), scale=0.5).fit(*gauss())
    keep(g.prediction_intervals(NEW))


@pytest.mark.parametrize("kind", ["linear", "logistic", "poisson"])
def test_deviance_residuals_scaled_and_weighted(kind):
    g, X, y = model(kind)
    keep(g.deviance_residuals(X, y))
    keep(g.deviance_residuals(X, y, scaled=True))
    keep(g.deviance_residuals(X, y, weights=np.linspace(0.1, 2, len(y))))


@pytest.mark.parametrize("kind", ["linear", "poisson"])
def test_loglikelihood_and_score_with_weights(kind):
    g, X, y = model(kind)
    w = np.linspace(0.5, 3, len(y))
    keep(g.loglikelihood(X, y))
    keep(g.loglikelihood(X, y, weights=w))
    keep(g.score(X, y))
    keep(g.score(X[:30], y[:30]))


def test_score_with_weights_lineargam():
    g, X, y = model()
    keep(g.score(X, y, weights=np.linspace(0.1, 5, len(y))))


@pytest.mark.parametrize("term", [0, 1, 2])
def test_partial_dependence_term_width_and_quantiles(term):
    g, X, y = model()
    keep(g.partial_dependence(term))
    keep(g.partial_dependence(term, width=0.9)[1])
    keep(g.partial_dependence(term, quantiles=[0.1, 0.5, 0.95])[1])
    keep(g.partial_dependence(term, X=NEW))


def test_partial_dependence_logistic_link_scale():
    g, X, y = model("logistic")
    pd_, ci = g.partial_dependence(0, X=NEW, width=0.95)
    keep(pd_)
    keep(ci)


def test_partial_dependence_tensor_meshgrid():
    X, y = gauss()
    g = LinearGAM(te(0, 1, n_splines=5)).fit(X, y)
    XX = g.generate_X_grid(0, n=12, meshgrid=True)
    keep(XX[0])
    keep(XX[1])
    keep(g.partial_dependence(0, X=XX, meshgrid=True))
    pd_, ci = g.partial_dependence(0, X=XX, meshgrid=True, width=0.8)
    keep(pd_)
    keep(ci)


def test_partial_dependence_tensor_flat_grid():
    X, y = gauss()
    g = LinearGAM(te(0, 1, n_splines=5) + s(2, n_splines=5)).fit(X, y)
    flat = g.generate_X_grid(0, n=7)
    keep(flat)
    keep(g.partial_dependence(0, X=flat))


def test_partial_dependence_spline_meshgrid_default_grid():
    g, X, y = model()
    keep(g.partial_dependence(0, meshgrid=True))


def test_generate_x_grid_spline_linear_factor():
    g, X, y = model()
    for term in (0, 1, 2):
        keep(g.generate_X_grid(term, n=9))
        keep(g.generate_X_grid(term, n=4, meshgrid=True)[0])
    keep(LinearGAM(s(0, by=1)).fit(*gauss()).generate_X_grid(0, n=6))


@pytest.mark.parametrize("quantity", ["y", "mu", "coef"])
def test_sample_quantity_lineargam(quantity):
    X, y = gauss()
    g = LinearGAM(s(0, n_splines=6)).fit(X, y)
    keep(g.sample(X, y, quantity=quantity, sample_at_X=NEW, n_draws=6, n_bootstraps=1))


def test_sample_with_bootstraps():
    X, y = gauss()
    g = LinearGAM(s(0, n_splines=6)).fit(X, y)
    keep(g.sample(X, y, quantity="mu", sample_at_X=NEW, n_draws=8, n_bootstraps=3))


@pytest.mark.parametrize("maker,cls", [(binary, LogisticGAM), (counts, PoissonGAM), (positive, GammaGAM), (positive, InvGaussGAM)])
def test_sample_y_other_families(maker, cls):
    X, y = maker()
    g = cls(s(0, n_splines=6)).fit(X, y)
    keep(g.sample(X, y, sample_at_X=NEW, n_draws=5, n_bootstraps=2))


def test_summary_printed_numbers(capsys):
    g, X, y = model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.summary()
    out = capsys.readouterr().out.split("Significance codes")[0]
    keep([float(v) for v in re.findall(r"-?\d+\.\d+(?:e[+-]?\d+)?|\b\d+\b", out)])
    keep([out.count("*"), len(out)])


# ---- gridsearch


def test_gridsearch_default_lam_gcv():
    X, y = gauss()
    g = LinearGAM(s(0, n_splines=8) + s(1, n_splines=8)).gridsearch(X, y, progress=False)
    keep(np.ravel(g.lam))
    stats(g)


@pytest.mark.parametrize("objective", ["AIC", "AICc", "GCV"])
def test_gridsearch_objective_return_scores(objective):
    X, y = gauss()
    scores = LinearGAM(s(0, n_splines=8)).gridsearch(X, y, lam=[0.001, 1, 100], objective=objective, return_scores=True, progress=False)
    keep(list(scores.values()))
    keep([m.coef_ for m in scores])


def test_gridsearch_cartesian_lam_per_term():
    X, y = gauss()
    g = LinearGAM(s(0, n_splines=8) + s(1, n_splines=8))
    scores = g.gridsearch(X, y, lam=[[0.01, 10], [0.1, 100]], return_scores=True, progress=False)
    keep(list(scores.values()))
    keep(np.ravel(g.lam))


def test_gridsearch_lam_points_array():
    X, y = gauss()
    g = LinearGAM(s(0, n_splines=8) + s(1, n_splines=8))
    scores = g.gridsearch(X, y, lam=np.array([[0.01, 10], [10, 0.01], [1, 1]]), return_scores=True, progress=False)
    keep(list(scores.values()))


def test_gridsearch_nsplines_and_lam_grids():
    X, y = gauss()
    g = LinearGAM(s(0)).gridsearch(X, y, n_splines=[5, 12], lam=[0.1, 10], progress=False)
    keep(utils.flatten(g.n_splines))
    keep(utils.flatten(g.lam))
    keep(g.predict(NEW))


def test_gridsearch_keep_best_false():
    X, y = gauss()
    g = LinearGAM(s(0, n_splines=8)).gridsearch(X, y, lam=[1e3, 1e4], keep_best=False, progress=False)
    keep(np.ravel(g.lam))
    keep([getattr(g, "coef_", np.array([])).size])


def test_gridsearch_on_already_fitted_model_with_weights():
    X, y = gauss()
    w = np.linspace(0.5, 2, len(y))
    g = LinearGAM(s(0, n_splines=8)).fit(X, y, weights=w)
    scores = g.gridsearch(X, y, weights=w, lam=[10, 1000], return_scores=True, progress=False)
    keep(list(scores.values()))
    keep(g.coef_)


def test_gridsearch_logistic_ubre():
    X, y = binary()
    g = LogisticGAM(s(0, n_splines=8))
    scores = g.gridsearch(X, y, lam=[0.01, 1, 100], return_scores=True, progress=False)
    keep(list(scores.values()))
    keep(g.predict_proba(NEW))


def test_gridsearch_poisson_exposure():
    X, y = counts()
    g = PoissonGAM(s(0, n_splines=8))
    scores = g.gridsearch(X, y, exposure=np.linspace(1, 2, len(y)), lam=[0.1, 10], return_scores=True, progress=False)
    keep(list(scores.values()))
    keep(g.predict(NEW))


def test_gridsearch_expectile_values():
    X, y = gauss()
    g = ExpectileGAM(s(0, n_splines=8))
    scores = g.gridsearch(X, y, expectile=[0.25, 0.75], return_scores=True, progress=False)
    keep(list(scores.values()))


# ---- terms


def test_term_properties_n_coefs_and_indices():
    X, y = gauss()
    g = LinearGAM(s(0, n_splines=7) + l(1) + f(2, coding="dummy") + te(0, 1, n_splines=[4, 5])).fit(X, y)
    t = g.terms
    keep([t.n_coefs, len(t), t.hasconstraint])
    for i in range(len(t)):
        keep(t.get_coef_indices(i))
    keep(t.build_penalties().toarray())
    keep(t.build_columns(X[:4], term=[0, 2]).toarray())


def test_term_info_roundtrip_and_pop():
    X, _ = gauss()
    t = s(0, n_splines=6, lam=2) + te(0, 1, n_splines=4) + f(2) + l(1) + intercept
    again = Term.build_from_info(t.info)
    again.compile(X)
    keep([again == t, again.n_coefs, len(again)])
    keep(again.build_columns(X[:5]).toarray())
    again.pop()
    again.pop(0)
    keep([again.n_coefs, len(again)])


def test_termlist_plural_setattr():
    X, _ = gauss()
    t = s(0) + te(0, 1) + l(1)
    t.lam = [1, 2, 3, 4]
    keep(np.ravel(utils.flatten(t.lam)))
    t.lam = 7
    keep(utils.flatten(t.lam))
    t.compile(X)
    keep(t.build_penalties().toarray()[::5, ::5])


def test_tensor_constraints_matrix():
    X, _ = gauss()
    t = te(0, 1, n_splines=[4, 5], constraints=["convex", "monotonic_dec"])
    t.compile(X)
    coef = np.random.default_rng(3).normal(size=20)
    keep(t.build_constraints(coef, 100.0, 0.01).toarray())


# ---- penalties


@pytest.mark.parametrize("order", [1, 2, 3])
def test_penalties_derivative_and_periodic(order):
    for n in (1, 6, 9):
        for fn in (penalties.derivative, penalties.periodic):
            if n == 1 and fn is penalties.periodic:
                continue
            keep(fn(n, None, derivative=order).toarray())


def test_penalties_l2_none_and_wrap():
    keep(penalties.l2(4, None).toarray())
    keep(penalties.none(3, None).toarray())
    wrapped = penalties.wrap_penalty(penalties.derivative, fit_linear=True, linear_penalty=2.0)
    keep(wrapped(6, None).toarray())
    keep(wrapped(1, None).toarray())
    keep(penalties.wrap_penalty(penalties.l2, fit_linear=False)(3, None).toarray())


@pytest.mark.parametrize("name", ["monotonic_inc", "monotonic_dec", "convex", "concave"])
def test_penalties_constraint_matrix(name):
    coef = np.array([0.0, 2.0, 1.0, 1.0, 4.0, 3.0, 5.0])
    keep(getattr(penalties, name)(7, coef).toarray())
    keep(getattr(penalties, name)(1, coef[:1]).toarray())


def test_penalties_sparse_diff_orders():
    A = sp.sparse.csc_matrix(np.arange(30.0).reshape(5, 6) ** 2)
    for n in (0, 1, 2):
        keep(penalties.sparse_diff(A, n=n).toarray())
    keep(penalties.sparse_diff(A, n=1, axis=0).toarray())


# ---- links and distributions


@pytest.mark.parametrize("name", ["identity", "log", "logit", "inverse", "inv_squared"])
def test_link_mu_link_gradient(name):
    link = links.LINKS[name]()
    dist = distributions.BinomialDist(levels=5)
    x = np.array([0.2, 1.0, 2.5, 4.9])
    keep(link.link(x, dist))
    keep(link.mu(x, dist))
    keep(link.gradient(x, dist))


@pytest.mark.parametrize("name", ["normal", "poisson", "binomial", "gamma", "inv_gauss"])
def test_distribution_v_deviance_logpdf_phi_sample(name):
    cls = distributions.DISTRIBUTIONS[name]
    d = cls(scale=2.5) if name in ("normal", "gamma", "inv_gauss") else cls()
    mu = np.array([0.2, 0.4, 0.6, 0.8])
    y = np.array([1.0, 1.0, 0.0, 1.0]) if name in ("binomial", "poisson") else np.array([0.3, 1.5, 0.6, 2.0])
    w = np.array([1.0, 2.0, 0.5, 3.0])
    keep(d.V(mu))
    keep(d.V(mu, weights=w))
    keep(d.deviance(y, mu))
    keep(d.deviance(y, mu, scaled=False, weights=w))
    keep(d.log_pdf(y, mu))
    keep(d.log_pdf(y, mu, weights=w))
    keep(d.phi(y, mu, 1.5, w))
    keep(d.sample(mu))


def test_distribution_unknown_scale_phi():
    mu = np.array([1.0, 2.0, 3.0, 4.0])
    for cls in (distributions.NormalDist, distributions.GammaDist, distributions.InvGaussDist):
        keep(cls().phi(mu * 1.3, mu, 2.0, np.ones(4)))


def test_binomialdist_levels_none_and_boundary_deviance():
    d = distributions.BinomialDist(levels=None)
    keep(d.deviance(np.array([0.0, 1.0]), np.array([0.3, 0.3])))


# ---- utils


@pytest.mark.parametrize("periodic", [False, True])
def test_b_spline_basis_inside_and_outside_knots(periodic):
    x = np.array([-1.0, -0.2, 0.0, 0.33, 0.999, 1.0, 1.4, 2.7])
    for order in (0, 1, 3):
        keep(utils.b_spline_basis(x, [0, 1], n_splines=6, spline_order=order, sparse=False, periodic=periodic))


def test_b_spline_basis_reversed_and_equal_knots():
    x = np.linspace(-1, 3, 9)
    keep(utils.b_spline_basis(x, [2, 0], n_splines=5, spline_order=2, sparse=False, periodic=False))
    keep(utils.b_spline_basis(x, [1, 1], n_splines=5, spline_order=2, periodic=False).toarray())


def test_tensor_product_reshape_and_not():
    a = np.arange(6.0).reshape(3, 2)
    b = sp.sparse.csc_matrix(np.arange(9.0).reshape(3, 3))
    keep(utils.tensor_product(a, b))
    keep(utils.tensor_product(a, b, reshape=False))


def test_combine_flatten_depth():
    keep(utils.combine([1, 2], [3, 4, 5], [6]))
    keep(utils.combine([1, 2]))
    keep(utils.flatten([[1, [2, 3]], 4, np.array([[5, 6]])]))
    keep([utils.check_iterable_depth([1, [2, [3]]]), utils.check_iterable_depth(5), utils.isiterable("ab"), utils.isiterable("ab", reject_string=False)])


def test_round_load_diagonal_ylogydu_sig_code():
    keep(utils.round_to_n_decimal_places(np.array([1.23456, -2.5555]), n=2))
    keep(utils.round_to_n_decimal_places(1e-07))
    keep(utils.round_to_n_decimal_places(3.14159, n=4))
    keep(utils.load_diagonal(np.zeros((3, 3))))
    keep(utils.load_diagonal(np.eye(2), load=0.5))
    keep(utils.ylogydu(np.array([0.0, 2.0]), np.array([1.0, 4.0])))
    keep([float(sum(map(ord, utils.sig_code(p)))) for p in (0, 0.001, 0.01, 0.05, 0.1, 1)])


def test_check_x_y_and_edge_knots():
    link, dist = links.LogitLink(), distributions.BinomialDist()
    keep(utils.check_y(np.array([[0, 1], [1, 0]]), link, dist, verbose=False))
    keep(utils.check_X([1, 2, 3], verbose=False))
    keep(utils.check_X(np.array([[True, False]]), verbose=False))
    keep(utils.gen_edge_knots(np.array([3, 0, 2]), "categorical"))
    keep(utils.gen_edge_knots(np.array([3.0, 0.5, 2.0]), "numerical"))
    keep(utils.get_link_domain(links.LogLink(), dist))
    keep(utils.get_link_domain(link, dist))


def test_cholesky_sparse_and_dense():
    A = np.array([[4.0, 2, 0], [2, 3, 1], [0, 1, 2]])
    keep(utils.cholesky(A, sparse=False, verbose=False))
    keep(utils.cholesky(sp.sparse.csc_matrix(A), sparse=True, verbose=False).toarray())


# ---- datasets


@pytest.mark.parametrize("name", ["toy_classification", "toy_interaction"])
def test_toy_dataset_generated(name):
    fn = getattr(datasets, name)
    X, y = fn(n=200)
    keep(X)
    keep(y)
    keep(fn(return_X_y=False, n=50))


# ---- further inputs


def test_lineargam_pandas_frame_and_integer_response():
    import pandas as pd

    X, y = gauss()
    fitted(LinearGAM(s(0, n_splines=8) + l(1)), pd.DataFrame(X, columns=list("abc")), np.round(3 * y).astype(int))


def test_lineargam_large_response_scale_and_offset():
    X, y = gauss()
    fitted(LinearGAM(s(0, n_splines=8) + l(1)), X, y * 1e6 + 1e9)


def test_lineargam_unscaled_large_features():
    X, y = gauss()
    X = X * np.array([1e5, 1e-4, 1.0]) + np.array([1e7, 0.0, 0.0])
    fitted(LinearGAM(s(0) + l(1) + f(2)), X, y, new=X[:5])


def test_gridsearch_skips_invalid_candidates():
    X, y = gauss()
    scores = LinearGAM(s(0)).gridsearch(X, y, n_splines=[3, 6, 10], return_scores=True, progress=False)
    keep(list(scores.values()))


def test_gridsearch_ubre_known_scale_weights_unfitted():
    X, y = gauss()
    w = np.linspace(0.5, 2, len(y))
    g = LinearGAM(s(0, n_splines=8), scale=0.2)
    scores = g.gridsearch(X, y, weights=w, lam=[0.01, 1, 100], objective="UBRE", return_scores=True, progress=False)
    keep(list(scores.values()))
    keep(g.coef_)


@pytest.mark.parametrize("cls", [GammaGAM, InvGaussGAM])
def test_confidence_intervals_positive_families(cls):
    g = cls(s(0, n_splines=8)).fit(*positive())
    keep(g.confidence_intervals(NEW, width=0.8))
    keep(g.partial_dependence(0, X=NEW, width=0.8)[1])


def test_expectilegam_confidence_intervals_and_residuals():
    X, y = gauss()
    g = ExpectileGAM(s(0, n_splines=8), expectile=0.8).fit(X, y)
    keep(g.confidence_intervals(NEW))
    keep(g.deviance_residuals(X, y))
    keep(g.score(X, y))


def test_predict_factor_at_unseen_intermediate_level():
    g, X, y = model()
    new = NEW.copy()
    new[:, 2] = [0.5, 1.5, 2.49, 3.4, -0.4]
    keep(g.predict(new))


def test_partial_dependence_poisson_tensor_quantiles():
    X, y = counts()
    g = PoissonGAM(te(0, 1, n_splines=5)).fit(X, y)
    pd_, ci = g.partial_dependence(0, X=NEW, quantiles=[0.2, 0.8])
    keep(pd_)
    keep(ci)
