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



from pygam import GAM, ExpectileGAM, GammaGAM, InvGaussGAM, LinearGAM, LogisticGAM, PoissonGAM, l, s
from pygam.distributions import GammaDist, InvGaussDist, NormalDist


def _xy(kind="normal", seed=1, n=80, noise=3.0):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(0, 1, n))[:, None]
    f = np.sin(6 * X[:, 0])
    if kind == "normal":
        y = 2 * f + rng.normal(0, noise, n)
    elif kind == "gamma":
        y = rng.gamma(4.0, np.exp(1 + f) / 4.0)
    elif kind == "invgauss":
        y = rng.wald(np.exp(0.5 * f), 5.0)
    elif kind == "poisson":
        y = rng.poisson(np.exp(1 + f)).astype(float)
    else:
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-2 * f))).astype(float)
    return X, y


def _stats(gam):
    st = gam.statistics_
    for key in ("edof", "scale", "se", "AIC", "AICc", "GCV", "UBRE", "loglikelihood", "deviance", "p_values"):
        if st[key] is not None:
            keep(st[key])
    keep(list(st["pseudo_r2"].values()))
    keep(st["cov"][:4, :4])


def _use(gam, X, y):
    Xn = X[::16]
    keep(gam.predict(Xn))
    keep(gam.confidence_intervals(Xn))
    keep(gam.loglikelihood(X, y))
    keep(gam.score(X, y))
    keep(gam.deviance_residuals(X, y)[:6])
    keep(gam.deviance_residuals(X, y, scaled=True)[:6])


def test_lineargam_estimated_scale_fit_intervals():
    X, y = _xy()
    gam = LinearGAM(s(0)).fit(X, y)
    _stats(gam)
    _use(gam, X, y)
    keep(gam.prediction_intervals(X[::16]))


def test_lineargam_known_scale_3():
    X, y = _xy()
    gam = LinearGAM(s(0), scale=3.0).fit(X, y)
    _stats(gam)
    _use(gam, X, y)
    keep(gam.prediction_intervals(X[::16], width=0.8))


def test_lineargam_known_scale_quarter_linear_term():
    X, y = _xy(noise=0.3)
    gam = LinearGAM(l(0), scale=0.25).fit(X, y)
    _stats(gam)
    keep(gam.prediction_intervals(X[::16], quantiles=[0.1, 0.5, 0.9]))


def test_lineargam_known_scale_1():
    X, y = _xy(noise=1.0)
    gam = LinearGAM(s(0), scale=1.0).fit(X, y)
    _stats(gam)
    keep(gam.prediction_intervals(X[::16]))


def test_gammagam_estimated_scale():
    X, y = _xy("gamma")
    gam = GammaGAM(s(0)).fit(X, y)
    _stats(gam)
    _use(gam, X, y)


def test_gammagam_known_scale_half():
    X, y = _xy("gamma")
    gam = GammaGAM(s(0), scale=0.5).fit(X, y)
    _stats(gam)
    _use(gam, X, y)


def test_invgaussgam_estimated_scale():
    X, y = _xy("invgauss")
    gam = InvGaussGAM(s(0)).fit(X, y)
    _stats(gam)
    _use(gam, X, y)


def test_invgaussgam_known_scale_2():
    X, y = _xy("invgauss")
    gam = InvGaussGAM(s(0), scale=2.0).fit(X, y)
    _stats(gam)
    _use(gam, X, y)


def test_expectilegam_estimated_and_known_scale():
    X, y = _xy()
    for scale in (None, 2.0):
        gam = ExpectileGAM(s(0), expectile=0.8, scale=scale).fit(X, y)
        _stats(gam)
        keep(gam.confidence_intervals(X[::16]))


def test_poisson_and_logistic_gam_ordinary():
    for cls, kind in ((PoissonGAM, "poisson"), (LogisticGAM, "binary")):
        X, y = _xy(kind)
        gam = cls(s(0)).fit(X, y)
        _stats(gam)
        keep(gam.predict_mu(X[::16]))
        keep(gam.confidence_intervals(X[::16]))


def test_gam_normal_identity_refit_twice():
    X, y = _xy()
    gam = GAM(s(0), distribution="normal", link="identity")
    gam.fit(X, y)
    keep(gam.statistics_["scale"])
    gam.fit(X, 5 * y)
    _stats(gam)


def test_lineargam_gridsearch_aic_and_gcv():
    X, y = _xy(noise=0.2)
    for objective in ("AIC", "GCV"):
        gam = LinearGAM(s(0)).gridsearch(X, y, lam=np.logspace(-2, 3, 5), objective=objective, progress=False)
        keep(gam.lam[0])
        keep(gam.statistics_[objective])


def test_gammagam_gridsearch_aic():
    X, y = _xy("gamma")
    gam = GammaGAM(s(0)).gridsearch(X, y, lam=np.logspace(-2, 3, 5), objective="AIC", progress=False)
    keep(gam.lam[0])
    keep(gam.statistics_["AIC"])
    keep(gam.predict(X[::16]))


def test_lineargam_sample_y_estimated_and_known_scale():
    X, y = _xy()
    for scale in (None, 3.0):
        gam = LinearGAM(s(0), scale=scale).fit(X, y)
        np.random.seed(4)
        keep(gam.sample(X, y, quantity="y", sample_at_X=X[::16], n_draws=4, n_bootstraps=1))
        np.random.seed(4)
        keep(gam.sample(X, y, quantity="coef", n_draws=3, n_bootstraps=2)[:, :5])


def test_gammagam_sample_y():
    X, y = _xy("gamma")
    gam = GammaGAM(s(0)).fit(X, y)
    np.random.seed(4)
    keep(gam.sample(X, y, quantity="y", sample_at_X=X[::16], n_draws=4, n_bootstraps=1))


def test_invgaussgam_sample_y():
    X, y = _xy("invgauss")
    gam = InvGaussGAM(s(0)).fit(X, y)
    np.random.seed(4)
    keep(gam.sample(X, y, quantity="y", sample_at_X=X[::16], n_draws=4, n_bootstraps=1))


def test_distribution_methods_with_given_scale():
    y = np.array([0.5, 1.0, 2.0, 4.0])
    mu = np.array([1.0, 1.0, 2.5, 3.0])
    for dist in (NormalDist(scale=2.0), GammaDist(scale=2.0), InvGaussDist(scale=2.0)):
        keep(dist.phi(y, mu, 1.0, np.ones(4)))
        keep(dist.deviance(y, mu))
        keep(dist.deviance(y, mu, scaled=False))
        keep(dist.log_pdf(y, mu))
        np.random.seed(5)
        keep(dist.sample(mu))


def test_lineargam_weighted_fit():
    X, y = _xy()
    w = np.linspace(0.5, 2.0, len(y))
    gam = LinearGAM(s(0)).fit(X, y, weights=w)
    _stats(gam)
    keep(gam.loglikelihood(X, y, weights=w))
    keep(gam.prediction_intervals(X[::16]))
