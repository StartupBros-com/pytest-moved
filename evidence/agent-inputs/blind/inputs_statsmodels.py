"""Inputs for statsmodels, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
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




# ---------------------------------------------------------------- helpers

import pandas as pd

import statsmodels.api as sm
import statsmodels.formula.api as smf


def kk(*objs):
    """keep() each numeric leaf of nested tuples, lists and dicts."""
    for o in objs:
        if o is None or isinstance(o, str):
            continue
        if isinstance(o, dict):
            for key in sorted(o, key=str):
                kk(o[key])
        elif isinstance(o, (tuple, list)):
            kk(*o)
        else:
            keep(o)


def ka(obj, names):
    for n in names.split():
        v = getattr(obj, n)
        kk(v() if callable(v) else v)


def rng(seed=1):
    return np.random.default_rng(seed)


def regdata(n=60, k=2, seed=1):
    r = rng(seed)
    x = sm.add_constant(r.normal(size=(n, k)))
    y = x @ np.arange(1, k + 2) * 0.5 + r.normal(size=n) * (1 + 0.5 * np.abs(x[:, 1]))
    return y, x


def frame(n=80, seed=2):
    r = rng(seed)
    d = pd.DataFrame({
        "x": r.normal(size=n), "z": r.uniform(1, 3, size=n),
        "g": np.array(list("abc"))[r.integers(0, 3, size=n)],
        "h": np.array(list("uv"))[r.integers(0, 2, size=n)],
    })
    d["y"] = 1 + d.x - 0.5 * d.z + (d.g == "b") + r.normal(size=n)
    d["c"] = r.poisson(np.exp(0.3 + 0.4 * d.x))
    d["b"] = (d.y + r.logistic(size=n) > 0).astype(int)
    return d


def arseries(n=120, seed=3, trend=0.0, season=0, amp=0.0):
    r = rng(seed)
    e = r.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.6 * y[t - 1] + e[t] + 0.3 * e[t - 1]
    t = np.arange(n)
    y = y + 10 + trend * t
    if season:
        y = y + amp * np.sin(2 * np.pi * t / season)
    return y


def monthly(y):
    return pd.Series(y, index=pd.date_range("2000-01-31", periods=len(y), freq="ME"))


FIT = "params bse tvalues pvalues llf aic bic"


# ---------------------------------------------------------------- linear models
def test_ols_results_statistics():
    res = sm.OLS(*regdata()).fit()
    ka(res, FIT + " rsquared rsquared_adj fvalue f_pvalue condition_number eigenvals mse_model mse_resid scale conf_int")
    ka(res, "HC0_se HC1_se HC2_se HC3_se resid_pearson")
    kk(res.info_criteria("aicc"), res.info_criteria("hqic"))


def test_ols_pinv_and_qr_no_constant_rank_deficient():
    y, x = regdata()
    for m in ("pinv", "qr"):
        ka(sm.OLS(y, x[:, 1:]).fit(method=m), FIT + " rsquared fvalue ssr centered_tss uncentered_tss")
    x2 = np.column_stack([x, x[:, 1] + x[:, 2]])
    ka(sm.OLS(y, x2).fit(), "params bse df_model df_resid fvalue condition_number aic bic")


def test_ols_missing_drop_and_hasconst_false():
    y, x = regdata()
    y, x = y.copy(), x.copy()
    y[3] = np.nan
    x[7, 1] = np.nan
    ka(sm.OLS(y, x, missing="drop").fit(), FIT + " nobs rsquared")
    ka(sm.OLS(y[10:], x[10:], hasconst=False).fit(), "rsquared fvalue df_model")


def test_ols_robust_covariances():
    y, x = regdata()
    base = sm.OLS(y, x).fit()
    groups = np.arange(60) % 6
    for ct, kw in [("HC2", {}), ("HAC", {"maxlags": 3}), ("HAC", {"maxlags": 2, "kernel": "uniform", "use_correction": True}),
                   ("cluster", {"groups": groups}), ("cluster", {"groups": groups, "use_correction": False, "df_correction": False})]:
        ka(base.get_robustcov_results(ct, use_t=True, **kw), "bse pvalues fvalue f_pvalue")
    y, x = regdata()
    g = np.column_stack([np.arange(60) % 6, np.arange(60) % 5])
    ka(sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": g}), "bse pvalues fvalue")
    ka(sm.OLS(y, x).fit(cov_type="hac-panel", cov_kwds={"maxlags": 2, "groups": np.repeat(np.arange(6), 10)}), "bse")
    ka(sm.OLS(y, x).fit(cov_type="hac-groupsum", cov_kwds={"maxlags": 2, "time": np.tile(np.arange(10), 6)}), "bse")


def test_ols_t_f_wald_and_pairwise():
    res = sm.OLS(*regdata(k=3)).fit()
    ka(res.t_test("x1 = x2, x3 = 1"), "effect sd tvalue pvalue conf_int summary_frame")
    ka(res.f_test(np.eye(4)[1:]), "fvalue pvalue df_num df_denom")
    ka(res.wald_test(np.eye(4)[2:], use_f=False, scalar=True), "statistic pvalue")
    ka(res.f_test("x1 = x3"), "fvalue pvalue")
    res = smf.ols("y ~ x + C(g)", data=frame()).fit()
    kk(res.wald_test_terms(scalar=True).table)
    kk(res.t_test_pairwise("C(g)", method="sidak").result_frame)
    kk(res.predict(pd.DataFrame({"x": [0.0, 2.0], "g": ["c", "a"]})))


def test_ols_get_prediction_weights():
    y, x = regdata()
    res = sm.OLS(y, x).fit()
    new = np.array([[1, 0, 0], [1, 3, -3]])
    pr = res.get_prediction(new, weights=np.array([1.0, 2.0]))
    kk(pr.predicted_mean, pr.se_mean, pr.se_obs, pr.conf_int(alpha=0.1), pr.conf_int(obs=True))
    kk(pr.summary_frame(alpha=0.2), res.predict(new))


def test_ols_compare_tests_and_el():
    y, x = regdata(k=3)
    full = sm.OLS(y, x).fit()
    small = sm.OLS(y, x[:, :2]).fit()
    kk(full.compare_f_test(small), full.compare_lr_test(small), full.compare_lm_test(small))
    kk(full.compare_lm_test(small, use_lr=True))
    kk(full.el_test([0.5], [0]), full.conf_int_el(1))


def test_anova_lm_types_and_formula():
    res = smf.ols("y ~ x * C(g) + C(h) + np.log(z)", data=frame()).fit()
    ka(res, "params bse rsquared")
    for typ in (1, 2, 3):
        kk(sm.stats.anova_lm(res, typ=typ))
    kk(sm.stats.anova_lm(res, typ=2, robust="hc3"))
    kk(sm.stats.anova_lm(smf.ols("y ~ x", data=frame()).fit(), res))


def test_ols_fit_regularized():
    y, x = regdata(k=3)
    m = sm.OLS(y, x)
    kk(m.fit_regularized(alpha=0.1, L1_wt=1.0).params, m.fit_regularized(alpha=0.2, L1_wt=0.0).params)
    kk(m.fit_regularized(alpha=[0, 0.1, 0.3, 0.5], L1_wt=0.5, refit=True).params)
    kk(m.fit_regularized(alpha=5.0).params)


def test_wls_and_gls():
    y, x = regdata()
    w = rng(5).uniform(0.1, 3, 60)
    ka(sm.WLS(y, x, weights=w).fit(), FIT + " rsquared fvalue resid_pearson")
    w[:3] = 0
    ka(sm.WLS(y, x, weights=w).fit(cov_type="HC3"), "params bse llf nobs df_resid")
    y, x = regdata(n=30)
    s = 0.5 ** np.abs(np.subtract.outer(np.arange(30), np.arange(30)))
    ka(sm.GLS(y, x, sigma=s).fit(), FIT + " rsquared")
    ka(sm.GLS(y, x, sigma=np.linspace(1, 3, 30)).fit(), FIT)
    ka(sm.GLS(y, x, sigma=2.5).fit(), "params bse llf")


def test_glsar_yule_walker_burg():
    m = sm.GLSAR(arseries(80), sm.add_constant(rng(6).normal(size=80)), rho=2)
    ka(m.iterative_fit(maxiter=4), "params bse llf")
    kk(m.rho)
    y = arseries(60)
    for method in ("adjusted", "mle"):
        kk(sm.regression.yule_walker(y, order=3, method=method, inv=True))
    kk(sm.regression.linear_model.burg(y, order=3))
    kk(sm.regression.yule_walker(y, order=2, df=30, demean=False))


def test_quantreg_kernels_and_bandwidths():
    m = sm.QuantReg(*regdata())
    for q, kw in [(0.5, {}), (0.1, {"vcov": "iid", "kernel": "gau", "bandwidth": "bofinger"}),
                  (0.9, {"kernel": "biw", "bandwidth": "chamberlain"}), (0.25, {"kernel": "par"}), (0.5, {"kernel": "cos"})]:
        ka(m.fit(q=q, **kw), "params bse prsquared sparsity bandwidth")


def test_rolling_ols_and_wls():
    from statsmodels.regression.rolling import RollingOLS
    y, x = regdata(n=40)
    y = y.copy()
    y[12] = np.nan
    res = RollingOLS(y, x, window=15, min_nobs=8, expanding=True, missing="drop").fit()
    ka(res, "params bse rsquared fvalue aic llf")
    from statsmodels.regression.rolling import RollingWLS
    y, x = regdata(n=40)
    res = RollingWLS(y, x, window=12, weights=np.linspace(1, 2, 40)).fit(method="pinv", cov_type="HC0")
    ka(res, "params bse pvalues mse_resid")
    kk(res.cov_params()[-3:])


def test_recursive_ls_with_constraints():
    y, x = regdata()
    res = sm.RecursiveLS(y, x).fit()
    ka(res, "params bse llf_obs cusum cusum_squares resid_recursive")
    kk(res.recursive_coefficients.filtered[:, -5:])
    d = pd.DataFrame(x, columns=["const", "x1", "x2"])
    ka(sm.RecursiveLS(pd.Series(y), d, constraints="x1 + x2 = 1").fit(), "params bse llf")


def _grouped():
    d = frame(n=120)
    d["id"] = np.arange(120) % 12
    d["y"] += rng(7).normal(size=12)[d.id] * 1.5
    return d


def test_mixedlm_slope_and_variance_components():
    res = smf.mixedlm("y ~ x", _grouped(), groups="id", re_formula="~z").fit(reml=True)
    ka(res, "fe_params cov_re scale llf bse")
    kk(res.random_effects[0], res.fittedvalues[:8])
    res = smf.mixedlm("y ~ x", _grouped(), groups="id", vc_formula={"h": "0 + C(h)"}).fit(reml=False)
    ka(res, "params bse vcomp llf aic bic")


def test_process_mle():
    from statsmodels.regression.process_regression import ProcessMLE
    r = rng(9)
    d = pd.DataFrame({"y": r.normal(size=60) + np.repeat(r.normal(size=15), 4), "x": r.normal(size=60),
                      "g": np.repeat(np.arange(15), 4), "t": np.tile(np.arange(4.0), 15)})
    m = ProcessMLE.from_formula("y ~ x", data=d, scale_formula="1", smooth_formula="1", noise_formula="1", time="t", groups="g")
    ka(m.fit(maxiter=30), "params llf")


def test_dimred_sir_phd_save():
    from statsmodels.regression.dimred import PHD, SIR, SAVE
    r = rng(10)
    x = r.normal(size=(100, 4))
    y = x[:, 0] + x[:, 1] ** 2 + 0.3 * r.normal(size=100)
    for cls in (SIR, PHD, SAVE):
        res = cls(y, x).fit()
        kk(np.abs(res.params[:, :2]), res.eigs)
    kk(np.abs(SIR(y, x).fit(slice_n=10).params[:, 0]))


# ---------------------------------------------------------------- GLM
def _glm(family, y, x, fit_kw=None, **kw):
    res = sm.GLM(y, x, family=family, **kw).fit(**(fit_kw or {}))
    ka(res, "params bse llf deviance pearson_chi2 scale null_deviance aic bic_llf")
    kk(res.resid_deviance[:6], res.resid_anscombe[:6], res.resid_working[:6], res.pseudo_rsquared("cs"), res.pseudo_rsquared("mcf"))


def _xpos(seed=11, n=60):
    r = rng(seed)
    x = sm.add_constant(r.uniform(0, 1, size=(n, 2)))
    return r, x, np.exp(x @ [0.2, 0.7, -0.4])


def _pois():
    r, x, mu = _xpos()
    return r, x, r.poisson(mu * 2)


def test_glm_gaussian_and_inverse_gaussian_log():
    r, x, mu = _xpos()
    _glm(sm.families.Gaussian(sm.families.links.Log()), mu + r.normal(0, 0.2, 60), x)
    r, x, mu = _xpos()
    _glm(sm.families.InverseGaussian(sm.families.links.Log()), r.wald(mu, 4.0), x)


def test_glm_poisson_offset_exposure():
    r, x, y = _pois()
    _glm(sm.families.Poisson(), y, x, exposure=np.linspace(1, 3, 60), offset=np.linspace(0, 0.5, 60))


def test_glm_poisson_freq_and_var_weights():
    r, x, y = _pois()
    w = r.integers(1, 4, 60)
    _glm(sm.families.Poisson(), y, x, freq_weights=w)
    _glm(sm.families.Poisson(), y, x, var_weights=w / 2)
    _glm(sm.families.Poisson(), y, x, freq_weights=w, fit_kw={"cov_type": "HC1"})


def test_glm_binomial_links_and_proportions():
    r, x, mu = _xpos()
    n = r.integers(1, 10, 60)
    s = r.binomial(n, 0.4)
    L = sm.families.links
    for link in (L.Logit(), L.Probit(), L.CLogLog(), L.Cauchy(), L.LogLog()):
        _glm(sm.families.Binomial(link), np.column_stack([s, n - s]), x)
    r, x, mu = _xpos()
    n = r.integers(1, 10, 60)
    _glm(sm.families.Binomial(), r.binomial(n, 0.6) / n, x, var_weights=n)


def test_glm_gamma_links_and_dev_scale():
    r, x, mu = _xpos()
    y = r.gamma(3, mu / 3)
    L = sm.families.links
    for link in (None, L.Log(), L.Identity()):
        _glm(sm.families.Gamma(link), y, x)
    _glm(sm.families.Gamma(L.Log()), y, x, fit_kw={"scale": "dev"})


def test_glm_negativebinomial():
    r, x, mu = _xpos()
    y = r.negative_binomial(2, 2 / (2 + mu * 2))
    _glm(sm.families.NegativeBinomial(alpha=0.5), y, x)
    _glm(sm.families.NegativeBinomial(alpha=2.0, link=sm.families.links.Identity()), y + 1, x)


def test_glm_tweedie_powers_eql():
    r, x, mu = _xpos()
    y = r.poisson(mu) * r.gamma(2, 1, 60)
    L = sm.families.links
    _glm(sm.families.Tweedie(var_power=1.5, link=L.Log()), y, x)
    _glm(sm.families.Tweedie(var_power=1.3, eql=True, link=L.Log()), y, x)
    _glm(sm.families.Tweedie(var_power=3, link=L.Log()), y + 0.1, x)


def test_glm_bfgs_and_x2_scale():
    r, x, y = _pois()
    _glm(sm.families.Poisson(), y, x, fit_kw={"method": "bfgs", "disp": False})
    _glm(sm.families.Poisson(), y, x, fit_kw={"scale": "x2"})


def test_glm_fit_constrained_and_regularized():
    r, x, y = _pois()
    m = sm.GLM(y, x, family=sm.families.Poisson())
    ka(m.fit_constrained("x1 + x2 = 0.5"), "params bse llf")
    kk(m.fit_regularized(alpha=0.05, L1_wt=0.7).params, m.fit_regularized(alpha=0.1, L1_wt=0.0).params)


def test_glm_influence_prediction_score():
    r, x, y = _pois()
    infl = sm.GLM(y, x, family=sm.families.Poisson()).fit().get_influence()
    kk(infl.hat_matrix_diag[:8], infl.cooks_distance[0][:8], infl.resid_studentized[:8], infl.d_params[:5])
    kk(infl.d_fittedvalues_scaled[:8])
    r, x, y = _pois()
    res = sm.GLM(y, x, family=sm.families.Poisson()).fit()
    for which in ("mean", "linear"):
        kk(res.get_prediction(x[:4], which=which).summary_frame())
    kk(res.get_prediction(x[:3], exposure=[1, 2, 3]).predicted)
    res = sm.GLM(y, x[:, :2], family=sm.families.Poisson()).fit()
    kk(res.score_test(exog_extra=x[:, 2:]), res.wald_test("x1 = 0", scalar=True).statistic)


def test_families_and_links():
    mu = np.array([0.2, 0.5, 0.9])
    y = np.array([0.0, 1.0, 1.0])
    F = sm.families
    for fam, yy in ((F.Poisson(), y), (F.Binomial(), y), (F.NegativeBinomial(alpha=1.0), y), (F.Gaussian(), y + 0.5),
                    (F.Gamma(), y + 0.5), (F.InverseGaussian(), y + 0.5), (F.Tweedie(var_power=1.5), y)):
        kk(fam.deviance(yy, mu), fam.resid_dev(yy, mu), fam.loglike_obs(yy, mu, scale=0.8), fam.weights(mu), fam.variance(mu), fam.starting_mu(yy))
    L = sm.families.links
    p = np.array([1e-12, 0.1, 0.5, 0.99, 1.0])
    for link in (L.Logit(), L.Power(2), L.InverseSquared(), L.Sqrt(), L.InversePower(), L.Log(), L.Probit(),
                 L.Cauchy(), L.CLogLog(), L.LogLog(), L.LogC(), L.NegativeBinomial(0.7), L.Identity()):
        z = link(np.array([0.3, 0.7]))
        kk(link(p), link.deriv(p), link.deriv2(p), link.inverse(z), link.inverse_deriv(z))


def test_bayes_mixed_glm_map_and_vb():
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM, PoissonBayesMixedGLM
    d = frame(n=60)
    d["id"] = np.arange(60) % 8
    for cls, dv in ((BinomialBayesMixedGLM, "b"), (PoissonBayesMixedGLM, "c")):
        m = cls.from_formula(f"{dv} ~ x", {"a": "0 + C(id)"}, d)
        r1 = m.fit_map()
        kk(r1.params, np.asarray(r1.cov_params()).diagonal())
        r2 = m.fit_vb(fit_method="BFGS")
        kk(r2.params, r2.random_effects())


# ---------------------------------------------------------------- GEE
def _gee(cov_struct, family=None, dv="y", time=False):
    d = frame(n=80)
    d["id"] = np.repeat(np.arange(20), 4)
    d[dv] = d[dv] + np.repeat(rng(12).integers(0, 2, 20), 4)
    kw = {"time": np.tile(np.arange(4), 20)} if time else {}
    res = smf.gee(f"{dv} ~ x + z", "id", d, cov_struct=cov_struct, family=family or sm.families.Gaussian(), **kw).fit()
    ka(res, "params bse scale")
    return res


def test_gee_exchangeable_cov_types_qic():
    res = _gee(sm.cov_struct.Exchangeable())
    kk(res.standard_errors("naive"), res.cov_struct.dep_params, res.qic())


def test_gee_autoregressive_stationary_unstructured():
    kk(_gee(sm.cov_struct.Autoregressive(grid=False), time=True).cov_struct.dep_params)
    kk(_gee(sm.cov_struct.Stationary(max_lag=2, grid=True), time=True).cov_struct.dep_params)
    kk(_gee(sm.cov_struct.Unstructured(), time=True).cov_struct.dep_params)


def test_gee_independence_poisson_margins():
    res = _gee(sm.cov_struct.Independence(), family=sm.families.Poisson(), dv="c")
    mg = res.get_margeff()
    kk(mg.margeff, mg.margeff_se, res.resid_split[0], res.resid_centered[:6], res.resid_pearson[:6])


def test_gee_nested_ordinal_nominal():
    d = frame(n=80)
    d["id"] = np.repeat(np.arange(20), 4)
    d["sub"] = np.tile([0, 0, 1, 1], 20)
    res = sm.GEE.from_formula("y ~ x", "id", d, cov_struct=sm.cov_struct.Nested(), dep_data="0 + sub").fit()
    ka(res, "params bse")
    kk(res.cov_struct.dep_params)
    r = rng(13)
    d = pd.DataFrame({"x": r.normal(size=90), "g": np.repeat(np.arange(30), 3)})
    d["y"] = np.clip(np.round(d.x + r.normal(size=90)) + 1, 0, 2)
    ka(sm.OrdinalGEE.from_formula("y ~ 0 + x", "g", d, cov_struct=sm.cov_struct.GlobalOddsRatio("ordinal")).fit(), "params bse")
    ka(sm.NominalGEE.from_formula("y ~ x", "g", d).fit(), "params bse")


def test_qif_cov_structs():
    from statsmodels.genmod.qif import QIF, QIFIndependence, QIFExchangeable, QIFAutoregressive
    y, x = regdata(n=80)
    for cs in (QIFIndependence(), QIFExchangeable(), QIFAutoregressive()):
        ka(QIF(y, x, groups=np.repeat(np.arange(20), 4), cov_struct=cs).fit(), "params bse")


def test_betamodel():
    from statsmodels.othermod.betareg import BetaModel
    r, x, mu = _xpos(14)
    res = BetaModel(r.beta(3 * mu, 3, 60), x[:, :2], exog_precision=x[:, [0, 2]]).fit(disp=False)
    ka(res, FIT + " prsquared")
    for which in ("mean", "precision", "var"):
        kk(res.predict(x[:4, :2], exog_precision=x[:4, [0, 2]], which=which))
    kk(res.resid_pearson[:6], res.get_influence().hat_matrix_diag[:6])


# ---------------------------------------------------------------- discrete
def test_logit_stats_influence_prediction():
    res = smf.logit("b ~ x + z", frame()).fit(disp=False)
    ka(res, FIT + " prsquared llnull llr llr_pvalue")
    kk(res.pred_table(0.3), res.resid_dev[:8], res.resid_generalized[:8], res.resid_pearson[:8])
    res = smf.logit("b ~ x", frame()).fit(disp=False)
    infl = res.get_influence()
    kk(infl.hat_matrix_diag[:6], infl.resid_studentized[:6], infl.cooks_distance[0][:6])
    kk(res.get_prediction(pd.DataFrame({"x": [-1, 0, 4]})).summary_frame())


def test_logit_get_margeff_options():
    d = frame()
    d["d"] = (d.z > 2).astype(int)
    res = smf.logit("b ~ x + d", d).fit(disp=False)
    for at, method, dummy in [("overall", "dydx", False), ("mean", "eyex", False), ("median", "dyex", False), ("overall", "dydx", True), ("overall", "eydx", True)]:
        m = res.get_margeff(at=at, method=method, dummy=dummy)
        kk(m.margeff, m.margeff_se)
    kk(res.get_margeff(atexog={1: 0.5}).summary_frame())


def test_probit_optimizers_and_l1():
    m = smf.probit("b ~ x + z", frame())
    for meth in ("bfgs", "cg", "ncg", "powell", "nm", "lbfgs"):
        kk(m.fit(method=meth, disp=False, maxiter=200, warn_convergence=False).params)
    kk(m.fit_regularized(alpha=1.0, disp=False).params)


def test_mnlogit():
    d = frame()
    res = sm.MNLogit(pd.factorize(d.g, sort=True)[0], sm.add_constant(d[["x", "z"]])).fit(disp=False)
    ka(res, FIT + " prsquared")
    kk(res.pred_table(), res.predict()[:4], res.resid_misclassified[:10])
    m = res.get_margeff(at="mean")
    kk(m.margeff, m.margeff_se)


def _counts(seed=15, n=150):
    r = rng(seed)
    x = sm.add_constant(r.normal(size=n))
    mu = np.exp(0.5 + 0.5 * x[:, 1])
    y = r.negative_binomial(2, 2 / (2 + mu))
    return r, x, y


def test_poisson_exposure_predict_which():
    r, x, y = _counts()
    res = sm.Poisson(y, x, exposure=np.linspace(1, 2, 150)).fit(disp=False)
    ka(res, FIT + " prsquared")
    for which in ("mean", "linear", "var", "prob"):
        kk(res.predict(x[:3], which=which))
    m = res.get_margeff(method="eyex")
    kk(m.margeff, m.margeff_se)


def test_poisson_fit_constrained_and_hc0():
    r, x, y = _counts()
    m = sm.Poisson(y, np.column_stack([x, r.normal(size=150)]))
    ka(m.fit_constrained("x1 = x2 + 0.2"), "params bse")
    ka(m.fit(cov_type="HC0", disp=False), "bse llr")


def test_poisson_get_diagnostic():
    r, x, y = _counts()
    dia = sm.Poisson(y, x).fit(disp=False).get_diagnostic()
    kk(dia.test_dispersion().summary_frame())
    t = dia.test_poisson_zeroinflation()
    kk(t.statistic, t.pvalue)
    t = dia.test_chisquare_prob(bin_edges=np.array([0, 1, 2, 3, 4, 100]))
    kk(t.statistic, t.pvalue, dia.probs_predicted.mean(0)[:5])


def test_negativebinomial_loglike_methods():
    r, x, y = _counts()
    for lm in ("nb2", "nb1", "geometric"):
        res = sm.NegativeBinomial(y, x, loglike_method=lm).fit(disp=False, maxiter=200)
        ka(res, FIT)
        kk(res.predict(x[:3]), res.predict(x[:3], which="var"))


def test_negativebinomialp_and_generalized_poisson():
    r, x, y = _counts()
    for cls, p in ((sm.NegativeBinomialP, 1.5), (sm.NegativeBinomialP, 1), (sm.GeneralizedPoisson, 1), (sm.GeneralizedPoisson, 2)):
        res = cls(y, x, p=p).fit(disp=False, method="bfgs", maxiter=200)
        ka(res, "params bse llf")
        kk(res.predict(x[:2], which="prob")[:, :5], res.predict(x[:2], which="var"))


def test_zero_inflated_models():
    from statsmodels.discrete.count_model import (
        ZeroInflatedPoisson, ZeroInflatedNegativeBinomialP, ZeroInflatedGeneralizedPoisson)
    r, x, y = _counts(16)
    y = y * (r.uniform(size=150) > 0.3)
    for cls, kw, infl in ((ZeroInflatedPoisson, {}, np.ones((3, 1))), (ZeroInflatedNegativeBinomialP, {"p": 2}, np.ones((3, 1))),
                          (ZeroInflatedGeneralizedPoisson, {"p": 1}, np.ones((3, 1))),
                          (ZeroInflatedPoisson, {"exog_infl": x, "inflation": "probit"}, x[:3])):
        res = cls(y, x, **kw).fit(disp=False, method="bfgs", maxiter=200)
        ka(res, "params bse llf aic")
        for which in ("mean", "prob-zero"):
            kk(res.predict(x[:3], exog_infl=infl, which=which))


def test_truncated_and_hurdle_models():
    from statsmodels.discrete.truncated_model import (
        TruncatedLFPoisson, TruncatedLFNegativeBinomialP, HurdleCountModel)
    r, x, y = _counts(17)
    pos = y > 0
    for cls in (TruncatedLFPoisson, TruncatedLFNegativeBinomialP):
        res = cls(y[pos], x[pos], truncation=0).fit(disp=False, method="bfgs", maxiter=200)
        ka(res, "params bse llf")
        kk(res.predict(x[:3]), res.predict(x[:3], which="mean-main"))
    for dist in ("poisson", "negbin"):
        res = HurdleCountModel(y, x, dist=dist, zerodist=dist).fit(disp=False, maxiter=200)
        ka(res, "params bse llf")
        kk(res.predict(x[:3]), res.predict(x[:3], which="prob-main"))


def test_conditional_models():
    from statsmodels.discrete.conditional_models import ConditionalLogit, ConditionalPoisson, ConditionalMNLogit
    r = rng(18)
    g = np.repeat(np.arange(20), 4)
    x = r.normal(size=(80, 2))
    y = (x[:, 0] + r.logistic(size=80) > 0).astype(int)
    ka(ConditionalLogit(y, x, groups=g).fit(disp=False), "params bse llf")
    ka(ConditionalPoisson(r.poisson(np.exp(0.3 * x[:, 0])), x, groups=g).fit(disp=False), "params bse llf")
    ka(ConditionalMNLogit(r.integers(0, 3, 80), x, groups=g).fit(disp=False), "params bse")


def test_ordered_model():
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    d = frame()
    cat = pd.Series(pd.cut(d.y, [-99, -1, 0.5, 99], labels=["lo", "mid", "hi"]))
    for distr in ("probit", "logit"):
        res = OrderedModel(cat, d[["x", "z"]], distr=distr).fit(method="bfgs", disp=False)
        ka(res, FIT + " prsquared llnull")
        kk(res.predict(d[["x", "z"]][:3]), res.model.transform_threshold_params(res.params))
        kk(res.resid_prob[:6], res.pred_table())


def test_miscmodels_t_poisson_nonlinear():
    from statsmodels.miscmodels.tmodel import TLinearModel
    from statsmodels.miscmodels.count import PoissonGMLE
    y, x = regdata()
    ka(TLinearModel(y, x).fit(method="bfgs", disp=False), "params bse llf")
    ka(TLinearModel(y, x, fix_df=5).fit(method="bfgs", disp=False), "params llf")
    r, x, y = _counts()
    ka(PoissonGMLE(y, x).fit(method="bfgs", disp=False), "params bse llf")
    from statsmodels.miscmodels.nonlinls import NonlinearLS

    class Expo(NonlinearLS):
        def _predict(self, params):
            return params[0] * np.exp(params[1] * self.exog[:, 0])

        def start_value(self):
            return np.array([1.0, 0.1])

    x = np.linspace(0, 2, 30)[:, None]
    res = Expo(2 * np.exp(0.7 * x[:, 0]) + rng(19).normal(0, 0.1, 30), x).fit()
    ka(res, "params normalized_cov_params")
    kk(res.fitres.pcov, res.model.errorsumsquares(res.params), res.model.jac_predict(res.params)[:5])


# ---------------------------------------------------------------- robust
def _outl():
    y, x = regdata()
    y = y.copy()
    y[:4] += 15
    return y, x


def test_rlm_norms_cov_and_scale():
    N = sm.robust.norms
    y, x = _outl()
    for norm in (N.HuberT(), N.TukeyBiweight(), N.Hampel(), N.AndrewWave(), N.RamsayE(), N.TrimmedMean(), N.LeastSquares()):
        ka(sm.RLM(y, x, M=norm).fit(), "params bse scale")
    y, x = _outl()
    for cov in ("H1", "H2", "H3"):
        kk(sm.RLM(y, x).fit(cov=cov, update_scale=False).bse)
    ka(sm.RLM(y, x).fit(scale_est=sm.robust.scale.HuberScale(), conv="coefs"), "params bse scale weights sresid chisq")


def test_norm_rho_psi_weights():
    N = sm.robust.norms
    z = np.array([-10, -4.0, -1.5, -0.2, 0, 0.7, 2.5, 3.5, 9])
    for n in (N.HuberT(1.0), N.Hampel(1.5, 3.5, 8), N.TukeyBiweight(3), N.AndrewWave(), N.RamsayE(0.5), N.TrimmedMean(2), N.LeastSquares()):
        kk(n.rho(z), n.psi(z), n.weights(z), n.psi_deriv(z))


def test_robust_scale_and_covariance():
    S = sm.robust.scale
    a = rng(20).standard_t(3, size=(31, 3))
    kk(S.mad(a), S.mad(a, center=0, axis=1), S.mad(a, center=np.mean), S.iqr(a), S.qn_scale(a), S.huber(a[:, 0]))
    kk(S.Huber(c=1.0, maxiter=60)(a), S.HuberScale(d=2.0)(25, 30, a[:, 0]))
    from statsmodels.robust import covariance as C
    a = rng(21).standard_t(3, size=(60, 3))
    a[:3] += 8
    for f in (C.cov_gk, C.cov_ogk, C.cov_tyler):
        out = f(a)
        kk(out if isinstance(out, np.ndarray) else out.cov)
    kk(C.mahalanobis(a, cov=np.cov(a.T))[:8])


# ---------------------------------------------------------------- nonparametric
def test_lowess_options_ties_nan():
    r = rng(22)
    x = r.uniform(0, 6, 50)
    y = np.sin(x) + r.normal(0, 0.3, 50)
    y[4] += 5
    lw = sm.nonparametric.lowess
    kk(lw(y, x), lw(y, x, frac=0.3, it=0), lw(y, x, delta=0.5, return_sorted=False))
    kk(lw(y, x, xvals=np.array([-1.0, 0, 3, 7])))
    x = np.repeat(np.arange(8.0), 3)
    y = rng(23).normal(size=24) + x
    y[5] = np.nan
    lw = sm.nonparametric.lowess
    kk(lw(y, x, frac=0.1), lw(y, x, frac=1.0, it=1), lw(y, x, return_sorted=False))


def test_kde_univariate():
    a = rng(24).normal(size=60)
    for kern in ("gau", "epa", "uni", "tri", "biw", "triw", "cos", "cos2"):
        k = sm.nonparametric.KDEUnivariate(a)
        k.fit(kernel=kern, fft=False, gridsize=12)
        kk(k.support, k.density, k.bw)
    k = sm.nonparametric.KDEUnivariate(rng(25).gamma(2, size=80))
    k.fit(gridsize=64, bw="silverman", clip=(0, 6))
    kk(k.density[::8], k.cdf[::8], k.sf[::8], k.icdf[5:-5:8], k.cumhazard[:40:8], k.entropy, k.evaluate(np.array([0.5, 2, 9])))
    k.fit(kernel="epa", fft=False, weights=np.linspace(1, 2, 80), gridsize=20, adjust=0.5, cut=1)
    kk(k.density, k.support)


def test_kernel_functions_and_bandwidths():
    from statsmodels.nonparametric import bandwidths as B
    a = rng(26).standard_t(4, size=100)
    kk(B.bw_scott(a), B.bw_silverman(a), B.bw_normal_reference(a))
    from statsmodels.sandbox.nonparametric import kernels
    for m in ("scott", "silverman", "normal_reference"):
        kk(B.select_bandwidth(a, m, kernels.Epanechnikov()))
    from statsmodels.sandbox.nonparametric import kernels as K
    r = rng(32)
    xs = np.sort(r.uniform(0, 1, 40))
    ys = xs ** 2 + r.normal(0, 0.05, 40)
    for cls in (K.Uniform, K.Triangular, K.Epanechnikov, K.Biweight, K.Triweight, K.Gaussian, K.Cosine, K.Cosine2, K.Tricube):
        k = cls(h=0.3)
        pt = np.float64(0.5)
        kk(k.smooth(xs, ys, pt), k.density(xs, pt), k.norm_const, k.L2Norm, k.kernel_var)
        if cls in (K.Epanechnikov, K.Biweight, K.Triweight, K.Gaussian):
            kk(k.smoothvar(xs, ys, pt), k.smoothconf(xs, ys, pt))


def test_kdemultivariate_unconditional_and_conditional():
    r = rng(27)
    a, d = r.normal(size=30), r.integers(0, 3, 30)
    for bw in ("normal_reference", "cv_ml", "cv_ls"):
        k = sm.nonparametric.KDEMultivariate([a, d], var_type="cu", bw=bw)
        kk(k.bw, k.pdf()[:5], k.cdf()[:5])
    k = sm.nonparametric.KDEMultivariate([a, d], var_type="co", bw=[0.5, 0.3])
    kk(k.pdf([[0.0, 1]]), k.cdf([[0.0, 1]]), k.imse(np.array([0.5, 0.3])))
    r = rng(28)
    x = r.normal(size=30)
    y = x + r.normal(size=30)
    for bw in ("normal_reference", "cv_ml"):
        k = sm.nonparametric.KDEMultivariateConditional(y, x, dep_type="c", indep_type="c", bw=bw)
        kk(k.bw, k.pdf()[:6], k.cdf()[:6])


def test_kernel_regression_lc_ll():
    r = rng(29)
    x = r.uniform(0, 3, 35)
    y = np.sin(2 * x) + r.normal(0, 0.2, 35)
    for reg in ("lc", "ll"):
        for bw in ("cv_ls", "aic"):
            k = sm.nonparametric.KernelReg(y, x, var_type="c", reg_type=reg, bw=bw)
            kk(k.bw, k.fit(x[:5]), k.r_squared())


def test_asymmetric_kernels():
    from statsmodels.nonparametric import kernels_asymmetric as A
    a = rng(31).gamma(2, size=50)
    x = np.array([0.05, 0.5, 2.0, 5.0])
    for kt in ("beta", "beta2", "gamma", "gamma2", "bs", "invgamma", "invgauss", "lognorm", "recipinvgauss", "weibull"):
        data, pts = (a / (1 + a), x / 6) if kt.startswith("beta") else (a, x)
        kk(A.pdf_kernel_asym(pts, data, 0.1, kt), A.cdf_kernel_asym(pts, data, 0.1, kt))


# ---------------------------------------------------------------- distributions
def test_ecdf_and_grid_tools():
    from statsmodels.distributions.empirical_distribution import ECDF, ECDFDiscrete, StepFunction, monotone_fn_inverter
    for side in ("left", "right"):
        kk(ECDF([3, 1, 2, 2, 5], side=side)([0, 1, 2, 4.5, 5, 6]))
    kk(ECDFDiscrete([1, 2, 3], freq_weights=[5, 1, 4])([0.5, 1, 2.5, 3]))
    kk(StepFunction([1, 2, 3], [10, 30, 20], ival=-1, sorted=False)([0, 1, 2.5, 8]))
    kk(monotone_fn_inverter(np.exp, np.linspace(0, 2, 9))([1.5, 3.0]))
    from statsmodels.distributions.bernstein import BernsteinDistribution
    from statsmodels.distributions.edgeworth import ExpandedNormal
    from statsmodels.distributions import tools as T
    b = BernsteinDistribution.from_data(rng(37).beta(2, 3, size=(200, 2)), 4)
    pts = np.array([[0.2, 0.3], [0.7, 0.9]])
    kk(b.cdf(pts), b.pdf(pts), b.get_marginal(0).cdf(np.array([0.3, 0.6])))
    e = ExpandedNormal([0.5, 2.0, 0.8, 1.0])
    x = np.array([-2.0, 0, 1, 3])
    kk(e.pdf(x), e.cdf(x))
    g = np.linspace(0, 1, 5)
    cdf = np.outer(g, g)
    kk(T.prob2cdf_grid(T.cdf2prob_grid(cdf)), T.cdf2prob_grid(cdf), T.average_grid(cdf))
    kk(T.frequencies_fromdata(rng(38).uniform(size=(40, 2)), 4))


def test_discrete_and_discretized_distributions():
    from statsmodels.distributions.discrete import (
        genpoisson_p, zipoisson, zigenpoisson, zinegbin, truncatedpoisson, truncatednegbin)
    x = np.arange(0, 7)
    for d, args in ((genpoisson_p, (2.0, 0.3, 1)), (genpoisson_p, (2.0, 0.3, 2)), (zipoisson, (2.0, 0.2)),
                    (zigenpoisson, (2.0, 0.3, 2, 0.2)), (zinegbin, (2.0, 0.5, 2, 0.2)),
                    (truncatedpoisson, (2.0, 1)), (truncatednegbin, (2.0, 0.5, 2, 0))):
        kk(d.pmf(x, *args), d.logpmf(x, *args), d.cdf(x, *args), d.ppf([0.1, 0.5, 0.95], *args))
    from scipy import stats
    from statsmodels.distributions.discrete import DiscretizedCount, DiscretizedModel
    d = DiscretizedCount(stats.gamma)
    x = np.arange(6)
    kk(d.pmf(x, 2.0, 1.5), d.cdf(x, 2.0, 1.5), d.sf(x, 2.0, 1.5), d.ppf([0.2, 0.9], 2.0, 1.5))
    res = DiscretizedModel(rng(33).poisson(3, 60), distr=DiscretizedCount(stats.gamma)).fit(start_params=[2, 1.5], disp=False)
    ka(res, "params bse llf")
    kk(res.model.predict(res.params, which="probs")[:6])


def test_copula_pdf_cdf_rvs_tau():
    from statsmodels.distributions.copula.api import (
        ClaytonCopula, FrankCopula, GumbelCopula, GaussianCopula, StudentTCopula, IndependenceCopula)
    u = np.array([[0.2, 0.3], [0.5, 0.5], [0.9, 0.1], [0.99, 0.98]])
    for c in (ClaytonCopula(2.0), FrankCopula(3.0), FrankCopula(-3.0), GumbelCopula(1.7), GaussianCopula(0.6), IndependenceCopula()):
        kk(c.pdf(u), c.logpdf(u), c.cdf(u))
        if getattr(c, "theta", 0) != -3.0:
            kk(c.rvs(4, random_state=rng(34)))
    for c in (ClaytonCopula(2.0), FrankCopula(3.0), GumbelCopula(1.7), GaussianCopula(0.6), StudentTCopula(0.4, df=4)):
        kk(c.tau())
    c = StudentTCopula(0.4, df=4)
    kk(c.pdf(u), c.logpdf(u), c.rvs(4, random_state=rng(34)))


def test_copula_fit_corr_param_and_from_tau():
    from statsmodels.distributions.copula.api import ClaytonCopula, FrankCopula, GumbelCopula, GaussianCopula
    u = GaussianCopula(0.5).rvs(100, random_state=rng(35))
    for c in (ClaytonCopula(), FrankCopula(), GumbelCopula(), GaussianCopula()):
        kk(c.fit_corr_param(u))
    kk(ClaytonCopula().theta_from_tau(0.4), GumbelCopula().theta_from_tau(0.4), FrankCopula().theta_from_tau(0.4), GaussianCopula().corr_from_tau(0.4))


def test_copula_distribution_archimedean_extreme_value():
    from scipy import stats
    from statsmodels.distributions.copula.api import (
        CopulaDistribution, ExtremeValueCopula, ArchimedeanCopula, ClaytonCopula)
    from statsmodels.distributions.copula import transforms
    from statsmodels.distributions.copula import depfunc_ev as dep
    u = np.array([[0.2, 0.3], [0.5, 0.8]])
    j = CopulaDistribution(ClaytonCopula(1.5), [stats.norm(), stats.expon()])
    pts = np.array([[0.0, 1.0], [-1, 0.2]])
    kk(j.cdf(pts), j.pdf(pts), j.logpdf(pts), j.rvs(3, random_state=rng(36)))
    for tr, args in ((transforms.TransfFrank(), (2.0,)), (transforms.TransfGumbel(), (1.5,)), (transforms.TransfIndep(), ())):
        c = ArchimedeanCopula(tr)
        kk(c.cdf(u, args=args), c.pdf(u, args=args))
    for tr, args in ((dep.AsymLogistic(), (0.7, 0.8, 1.5)), (dep.HR(), (1.2,)), (dep.TEV(), (0.5, 4))):
        c = ExtremeValueCopula(tr)
        kk(c.cdf(u, args=args))
        if not isinstance(tr, dep.TEV):
            kk(c.pdf(u, args=args))


# ---------------------------------------------------------------- weightstats
def test_descrstatsw_weighted():
    from statsmodels.stats.weightstats import DescrStatsW
    d = DescrStatsW(rng(39).normal(1, 2, size=(25, 2)), weights=np.arange(25) % 4, ddof=1)
    ka(d, "mean var std std_mean corrcoef cov sum_weights sumsquares demeaned")
    kk(d.quantile([0, 0.1, 0.5, 0.9, 1], return_pandas=False))
    kk(d.tconfint_mean(0.1, "larger"), d.zconfint_mean(alternative="smaller"), d.ttest_mean(1, "larger"), d.ztest_mean(0.5))
    kk(d.ttost_mean(0, 2), d.ztost_mean(0, 2), d.asrepeats()[:6])


def test_comparemeans_pooled_unequal():
    from statsmodels.stats.weightstats import DescrStatsW, CompareMeans
    r = rng(40)
    cm = CompareMeans(DescrStatsW(r.normal(0, 1, 20)), DescrStatsW(r.normal(0.5, 3, 35)))
    for uv in ("pooled", "unequal"):
        for alt in ("two-sided", "larger", "smaller"):
            kk(cm.ttest_ind(alternative=alt, usevar=uv), cm.ztest_ind(alternative=alt, usevar=uv, value=0.2))
        kk(cm.tconfint_diff(usevar=uv), cm.zconfint_diff(usevar=uv, alternative="larger"))
        kk(cm.ttost_ind(-1, 1, usevar=uv), cm.ztost_ind(-1, 1, usevar=uv))
    kk(cm.dof_satt())


def test_weightstats_ttest_tost_ztest_functions():
    from statsmodels.stats import weightstats as W
    r = rng(41)
    a, b = r.normal(size=20), r.normal(0.3, 2, 15)
    kk(W.ttest_ind(a, b, weights=(np.arange(20) % 3 + 1, None)), W.ttost_ind(a, b, -1, 1, usevar="unequal"))
    kk(W.ttost_paired(a[:15], b, -1, 1), W.ttost_paired(np.abs(a[:15]) + 1, np.abs(b) + 1, 0.5, 2, transform=np.log))
    kk(W.ztest(a, value=0.1), W.ztest(a, b, alternative="smaller"), W.zconfint(a), W.zconfint(a, b, usevar="pooled"), W.ztost(a, -1, 1, b))


# ---------------------------------------------------------------- proportions and rates
def test_binomial_and_multinomial_confint():
    from statsmodels.stats.proportion import proportion_confint
    for m in ("normal", "agresti_coull", "beta", "wilson", "jeffreys", "binom_test"):
        for c, n in ((0, 10), (10, 10), (3, 37)):
            kk(proportion_confint(c, n, alpha=0.1, method=m))
    kk(proportion_confint(np.array([1, 5]), np.array([9, 20]), method="wilson", alternative="larger"))
    from statsmodels.stats.proportion import multinomial_proportions_confint as m
    for meth in ("goodman", "sison-glaz"):
        kk(m([12, 3, 0, 25, 7], method=meth), m([50, 60, 70], alpha=0.2, method=meth))


def test_proportions_binom_and_ztests():
    from statsmodels.stats import proportion as P
    for alt in ("two-sided", "larger", "smaller"):
        kk(P.binom_test(7, 30, 0.4, alt), P.binom_test_reject_interval(0.4, 30, alternative=alt))
    kk(P.binom_tost(12, 30, 0.2, 0.6), P.binom_tost_reject_interval(0.3, 0.7, 50))
    kk(P.power_binom_tost(0.3, 0.7, 50, p_alt=0.5), P.power_binom_tost(0.3, 0.7, np.array([20, 100])))
    kk(P.power_ztost_prop(0.3, 0.7, 80, 0.5, dist="norm", continuity=1), P.power_ztost_prop(0.3, 0.7, 80, 0.5, dist="norm", variance_prop=0.4))
    kk(P.power_ztost_prop(0.3, 0.7, 40, 0.45, dist="binom"))
    from statsmodels.stats import proportion as P
    c, n = np.array([12, 25, 9, 18]), np.array([50, 60, 30, 70])
    kk(P.proportions_ztest(12, 50, 0.3), P.proportions_ztest(c[:2], n[:2], alternative="larger"))
    kk(P.proportions_ztest(5, 40, 0.2, prop_var=0.2), P.proportions_ztost(12, 50, 0.1, 0.4))
    kk(P.proportions_chisquare(c, n), P.proportions_chisquare(c, n, value=0.3))
    for f in (P.proportions_chisquare_allpairs, P.proportions_chisquare_pairscontrol):
        r = f(c, n)
        kk(r.pvals_raw, r.pval_corrected())


def test_confint_and_test_proportions_2indep():
    from statsmodels.stats import proportion as P
    for cmp, methods in (("diff", ("wald", "agresti-caffo", "newcomb", "score")),
                         ("ratio", ("log", "log-adjusted", "score")),
                         ("odds-ratio", ("logit", "logit-adjusted", "logit-smoothed", "score"))):
        for m in methods:
            kk(P.confint_proportions_2indep(7, 34, 1, 34, method=m, compare=cmp))
            if m != "newcomb":
                r = P.test_proportions_2indep(7, 34, 1, 34, method=m, compare=cmp)
                kk(r.statistic, r.pvalue)


def test_proportions_2indep_boundary_tost_power():
    from statsmodels.stats import proportion as P
    kk(P.confint_proportions_2indep(0, 20, 3, 25, method="newcomb", compare="diff"))
    kk(P.confint_proportions_2indep(20, 20, 3, 25, method="newcomb", compare="diff"))
    r = P.tost_proportions_2indep(15, 40, 18, 45, -0.2, 0.2, method="wald")
    kk(r.statistic, r.pvalue)
    kk(P.tost_proportions_2indep(15, 40, 18, 45, 0.5, 2, compare="ratio", method="score").pvalue)
    kk(P.score_test_proportions_2indep(15, 40, 18, 45, return_results=False))
    kk(P.power_proportions_2indep(0.2, 0.4, 100, ratio=1.5, return_results=False))
    kk(P.samplesize_proportions_2indep_onetail(0.2, 0.4, 0.8, ratio=0.5, value=0, alternative="two-sided"))
    kk(P.proportion_effectsize(0.3, [0.1, 0.3, 0.9]), P.samplesize_confint_proportion(np.array([0.1, 0.5]), 0.05, alpha=0.1), P.std_prop(0.3, 50))


def test_poisson_onesample_tolerance_quantile():
    from statsmodels.stats import rates as R
    for m in ("waldccv", "score", "exact-c", "midp-c", "sqrt", "wald"):
        r = R.test_poisson(13, 7.5, value=1.2, method=m)
        kk(r.pvalue)
    for m in ("wald", "waldccv", "score", "midp-c", "jeff", "sqrt-cent", "sqrt-a", "sqrt-v", "sqrt", "exact-c"):
        kk(R.confint_poisson(13, 7.5, method=m), R.confint_poisson(0, 3.0, method=m))
    from statsmodels.stats import rates as R
    for alt in ("two-sided", "larger", "smaller"):
        kk(R.tolerance_int_poisson(np.array([0, 4, 30]), 2.0, prob=0.9, exposure_new=1.5, method="jeff", alternative=alt))
        kk(R.confint_quantile_poisson(17, 3.0, 0.8, exposure_new=2, method="score", alternative=alt))


def test_poisson_2indep_test_methods():
    from statsmodels.stats import rates as R
    for m in ("wald", "score", "wald-log", "score-log", "etest", "etest-wald", "exact-cond", "cond-midp", "sqrt"):
        kk(R.test_poisson_2indep(12, 10.0, 25, 14.0, method=m, compare="ratio").pvalue)
    for m in ("wald", "score", "waldccv", "etest", "etest-wald"):
        kk(R.test_poisson_2indep(12, 10.0, 25, 14.0, method=m, compare="diff", value=0.1, alternative="smaller").pvalue)
    kk(R.etest_poisson_2indep(3, 5.0, 9, 4.0, method="score")[:2])


def test_rates_power_and_2indep_confint():
    from statsmodels.stats import rates as R
    for mv in ("alt", "score"):
        kk(R.power_poisson_ratio_2indep(0.6, 0.9, 80, nobs_ratio=1.5, method_var=mv, return_results=False))
    kk(R.power_equivalence_poisson_2indep(1.0, 1.0, 200, 0.8, 1.25, exposure=2, return_results=False))
    kk(R.power_poisson_diff_2indep(0.6, 0.9, 80, value=0.1, alternative="larger", return_results=False))
    kk(R.power_negbin_ratio_2indep(0.6, 0.9, 80, dispersion=0.7, method_var="score", return_results=False))
    kk(R.power_equivalence_neginb_2indep(1.0, 1.1, 200, 0.7, 1.4, dispersion=0.5, return_results=False))
    from statsmodels.stats import rates as R
    for cmp, methods in (("ratio", ("waldcc", "score", "score-log", "wald-log", "sqrtcc", "mover")),
                         ("diff", ("wald", "score", "waldccv", "mover"))):
        for m in methods:
            kk(R.confint_poisson_2indep(12, 10.0, 25, 14.0, method=m, compare=cmp))
    r = R.tost_poisson_2indep(20, 10.0, 25, 14.0, 0.6, 1.8, method="score")
    kk(r.pvalue, r.statistic)
    kk(R.nonequivalence_poisson_2indep(20, 10.0, 25, 14.0, 0.9, 1.1).pvalue)


# ---------------------------------------------------------------- power
def test_ttest_and_two_sample_power():
    from statsmodels.stats import power as P
    t = P.TTestPower()
    for alt in ("two-sided", "larger", "smaller"):
        kk(t.power(0.4, 30, 0.05, alternative=alt))
    kk(t.solve_power(effect_size=0.5, power=0.8, alpha=0.05), t.solve_power(nobs=40, power=0.8, alpha=0.05))
    kk(t.solve_power(effect_size=0.5, nobs=40, power=0.8, alpha=None))
    from statsmodels.stats import power as P
    kk(P.tt_ind_solve_power(effect_size=0.5, power=0.9, alpha=0.01, ratio=2.0))
    kk(P.tt_ind_solve_power(effect_size=0.5, nobs1=50, power=0.8, alpha=0.05, ratio=None))
    kk(P.zt_ind_solve_power(effect_size=-0.3, power=0.8, alpha=0.05, alternative="smaller"))
    kk(P.NormalIndPower(ddof=1).power(0.3, 40, 0.05, ratio=0))
    kk(P.TTestIndPower().power(np.array([0.2, 0.8]), 25, 0.05, ratio=0.5, df=20))
    kk(P.tt_solve_power(effect_size=0.05, power=0.99, alpha=0.001))


def test_anova_f_chisquare_power():
    from statsmodels.stats import power as P
    a = P.FTestAnovaPower()
    kk(a.power(0.25, 120, 0.05, k_groups=4), a.solve_power(effect_size=0.3, alpha=0.05, power=0.8, k_groups=3))
    f = P.FTestPower()
    kk(f.power(0.3, 3, 60, 0.05, ncc=1), f.solve_power(effect_size=0.4, df_num=2, df_denom=None, alpha=0.05, power=0.8))
    g = P.GofChisquarePower()
    kk(g.power(0.3, 100, 0.05, n_bins=5), g.solve_power(effect_size=0.2, alpha=0.05, power=0.9, n_bins=4))
    f2 = P.FTestPowerF2()
    kk(f2.power(0.15, df_num=3, df_denom=60, alpha=0.05), f2.solve_power(effect_size=0.15, df_num=3, alpha=0.05, power=0.8))
    kk(P.normal_power_het(0.4, 60, 0.05, std_null=1.0, std_alternative=1.4))
    kk(P.normal_sample_size_one_tail(0.5, 0.8, 0.025, std_null=1.0, std_alternative=1.5))


# ---------------------------------------------------------------- oneway, robust_compare, rank tests
def _groups(seed=42):
    r = rng(seed)
    return [r.normal(0, 1, 15), r.normal(0.5, 2, 20), r.normal(1, 0.5, 12)]


def test_anova_oneway_and_scale():
    from statsmodels.stats.oneway import anova_oneway
    g = _groups()
    for kw in ({"use_var": "unequal"}, {"use_var": "equal"}, {"use_var": "bf"}, {"welch_correction": False}, {"trim_frac": 0.2}):
        r = anova_oneway(g, **kw)
        kk(r.statistic, r.pvalue, r.df)
    kk(anova_oneway(np.concatenate(g), groups=np.repeat([2, 0, 1], [15, 20, 12]), use_var="bf").pvalue)
    from statsmodels.stats import oneway as O
    g = _groups(43)
    for method, center, transform in (("bf", "median", "abs"), ("equal", "mean", "square"), ("unequal", "trimmed", "abs"), ("bf", 0.3, "identity")):
        r = O.test_scale_oneway(g, method=method, center=center, transform=transform, trim_frac_mean=0.1)
        kk(r.statistic, r.pvalue)
    r = O.equivalence_scale_oneway(g, 0.8, method="unequal", trim_frac_anova=0.1)
    kk(r.statistic, r.pvalue)


def test_oneway_equivalence_effectsize_confint_power():
    from statsmodels.stats import oneway as O
    g = _groups()
    for uv in ("unequal", "equal", "bf"):
        r = O.equivalence_oneway(g, 0.5, use_var=uv)
        kk(r.statistic, r.pvalue, r.crit_f, O.effectsize_oneway(np.array([0, 0.5, 1]), np.array([1, 4, 0.25]), np.array([15, 20, 12]), use_var=uv))
    kk(O.convert_effectsize_fsqu(f2=0.2).eta2, O.convert_effectsize_fsqu(eta2=0.3).f2)
    kk(O.wellek_to_f2(0.5, 3), O.f2_to_wellek(0.1, 4), O.fstat_to_wellek(3.0, 3, 20), O.confint_noncentrality(5.0, (3, 40)))
    r = O.confint_effectsize_oneway(5.0, (3, 40), nobs=50)
    kk(r.ci_f, r.ci_eta, r.ci_omega2, r.ci_f_corrected)
    kk(O.power_equivalence_oneway(0.02, 0.5, 100, n_groups=3), O.power_equivalence_oneway(0.02, 0.1, 100, n_groups=3, df=(2, 97), margin_type="wellek"))
    r = O.simulate_power_equivalence_oneway(np.array([0, 0.1, 0.2, 0.1]), np.array([30, 30, 30, 25]), 0.6, vars_=np.array([1.0, 2, 3, 1]), k_mc=100)
    kk({k: v for k, v in vars(r).items() if isinstance(v, np.ndarray)})


def test_trimmed_mean_and_trimboth():
    from statsmodels.stats import robust_compare as RC
    a = rng(44).standard_cauchy((17, 2))
    t = RC.TrimmedMean(a, 0.2)
    ka(t, "mean_trimmed mean_winsorized var_winsorized std_mean_trimmed std_mean_winsorized data_trimmed data_winsorized")
    kk(t.ttest_mean(0.5, transform="winsorized", alternative="larger"))
    kk(t.reset_fraction(0.05).mean_trimmed, RC.trim_mean(a, 0.3, axis=1), RC.trimboth(a, 0.1))
    kk(RC.scale_transform(a, center="trimmed", transform="square", trim_frac=0.1))


def test_rank_compare_2indep_ordinal_samplesize():
    from scipy import stats
    from statsmodels.stats import nonparametric as N
    r = rng(45)
    a, b = r.integers(0, 8, 18), r.integers(2, 11, 25)
    for use_t in (True, False):
        res = N.rank_compare_2indep(a, b, use_t=use_t)
        kk(res.statistic, res.pvalue, res.prob1, res.var, res.df, res.conf_int(0.1), res.effectsize_normal(), res.effectsize_normal(0.7))
        for alt in ("two-sided", "larger", "smaller"):
            kk(res.test_prob_superior(0.6, alt), res.confint_lintransf(2, -1, alternative=alt))
    kk(res.tost_prob_superior(0.2, 0.95).pvalue)
    res = N.rank_compare_2ordinal([5, 12, 20, 3], [15, 9, 8, 8])
    kk(res.statistic, res.pvalue, res.prob1, res.var_prob, res.conf_int())
    kk(N.cohensd2problarger(np.array([0, 0.5, -2])), N.prob_larger_continuous(stats.norm(0, 1), stats.norm(1, 2)))
    res = N.samplesize_rank_compare_onetail(r.normal(size=40), r.normal(0.7, size=40), 0.01, 0.8, nobs_ratio=1.5)
    kk(res.nobs_total, res.nobs_treat, res.nobs_ref, res.relative_effect)


# ---------------------------------------------------------------- multiple testing, meta, tables
def test_multipletests_all_methods():
    from statsmodels.stats.multitest import multipletests
    p = [0.001, 0.04, 0.8, 0.012, 0.012, 0.3, 1.0, 0.0, 0.051]
    for m in ("bonferroni", "sidak", "holm-sidak", "holm", "simes-hochberg", "hommel", "fdr_bh", "fdr_by", "fdr_tsbh", "fdr_tsbky", "fdr_gbs"):
        kk(multipletests(p, alpha=0.1, method=m))


def test_fdrcorrection_local_fdr_nulldistribution():
    from statsmodels.stats import multitest as M
    p = rng(47).uniform(size=30) ** 3
    kk(M.fdrcorrection(p, method="negcorr"))
    kk(M.fdrcorrection_twostage(p, method="bh", iter=True), M.fdrcorrection_twostage(p, method="bky", iter=3))
    z = rng(48).normal(size=400)
    z[:40] += 3
    kk(M.local_fdr(z)[:12], M.local_fdr(z, null_proportion=0.9, deg=5, nbins=20)[:12])
    nd = M.NullDistribution(z, estimate_mean=True, estimate_scale=True, estimate_null_proportion=True)
    kk(nd.mean, nd.sd, nd.null_proportion, nd.pdf(np.array([0.0, 2])))


def test_regression_fdr_knockoff_effects():
    from statsmodels.stats.knockoff_regeffects import CorrelationEffects, ForwardEffects, OLSEffects
    r = rng(49)
    x = r.normal(size=(60, 6))
    y = x[:, 0] * 3 + x[:, 1] * 2 + r.normal(size=60)
    for eff in (CorrelationEffects(), ForwardEffects(pursuit=False), ForwardEffects(pursuit=True), OLSEffects()):
        np.random.seed(0)
        k = sm.stats.RegressionFDR(y, x, eff, design_method="equi")
        kk(k.fdr, k.stats, k.threshold(0.2))


def test_effectsize_2proportions_and_combine():
    from statsmodels.stats import meta_analysis as M
    e = np.array([0.1, 0.5, 0.35, 0.9, -0.2])
    v = np.array([0.04, 0.09, 0.02, 0.1, 0.05])
    for m in ("iterated", "chi2"):
        for use_t in (True, False):
            r = M.combine_effects(e, v, method_re=m, use_t=use_t)
            kk(r.summary_frame(), r.tau2, r.i2, r.h2, r.q, r.conf_int(), r.conf_int(use_t=not use_t), r.test_homogeneity().pvalue)
    kk(M.effectsize_smd(np.array([1.0, 2]), 1.0, 10, 0.5, 2.0, 25))
    from statsmodels.stats.meta_analysis import effectsize_2proportions
    c1, n1, c2, n2 = np.array([0, 5, 10]), np.array([10, 20, 10]), np.array([2, 0, 4]), np.array([12, 15, 4])
    for stat in ("diff", "odds-ratio", "risk-ratio", "arcsine"):
        for zc in (None, 0.5, "tac", "clip"):
            if zc == "tac" and stat == "arcsine":
                continue
            zkw = {"clip_bounds": (0.01, 0.99)} if zc == "clip" else None
            kk(effectsize_2proportions(c1, n1, c2, n2, statistic=stat, zero_correction=zc, zero_kwds=zkw))


def test_contingency_table_rxc_and_square():
    t = sm.stats.Table([[12, 5, 0], [3, 9, 14], [7, 7, 2]])
    ka(t, "fittedvalues resid_pearson standardized_resids chi2_contribs local_oddsratios cumulative_oddsratios marginal_probabilities independence_probabilities")
    r = t.test_nominal_association()
    kk(r.statistic, r.pvalue)
    r = t.test_ordinal_association(row_scores=np.array([0, 1, 4]), col_scores=np.array([0, 2, 3]))
    kk(r.statistic, r.null_mean, r.null_sd, r.zscore, r.pvalue)
    s = sm.stats.SquareTable(np.array([[20, 10, 5], [3, 30, 15], [0, 5, 40]]))
    r = s.symmetry()
    kk(r.statistic, r.pvalue, r.df)
    for m in ("stuart_maxwell", "bhapkar"):
        r = s.homogeneity(method=m)
        kk(r.statistic, r.pvalue)


def test_table2x2_and_stratified():
    for tab in ([[10, 3], [4, 12]], [[0, 7], [5, 9]]):
        t = sm.stats.Table2x2(tab)
        ka(t, "oddsratio log_oddsratio log_oddsratio_se riskratio log_riskratio_se")
        kk(t.oddsratio_confint(0.1), t.riskratio_confint(method="normal"), t.oddsratio_pvalue(1.5), t.riskratio_pvalue(0.8))
        kk(t.log_oddsratio_confint(), t.log_riskratio_confint(), t.log_oddsratio_pvalue(0.1))
    tabs = [[[10, 5], [4, 12]], [[7, 8], [2, 9]], [[0, 6], [5, 5]]]
    for shift in (False, True):
        st = sm.stats.StratifiedTable(tabs, shift_zeros=shift)
        ka(st, "oddsratio_pooled riskratio_pooled logodds_pooled logodds_pooled_se")
        kk(st.logodds_pooled_confint(), st.oddsratio_pooled_confint(0.2, "smaller"))
        for r in (st.test_null_odds(True), st.test_null_odds(False), st.test_equal_odds(False), st.test_equal_odds(True)):
            kk(r.statistic, r.pvalue)


def test_mcnemar_cochrans_q_inter_rater():
    from statsmodels.stats.contingency_tables import mcnemar, cochrans_q
    from statsmodels.stats import inter_rater as I
    for ex, corr in ((True, True), (False, True), (False, False)):
        r = mcnemar([[10, 3], [12, 20]], exact=ex, correction=corr)
        kk(r.statistic, r.pvalue)
    r = cochrans_q(rng(50).integers(0, 2, (20, 4)))
    kk(r.statistic, r.pvalue, r.df)
    data = rng(51).integers(0, 4, (30, 3))
    agg, cats = I.aggregate_raters(data)
    kk(agg[:8], cats, I.fleiss_kappa(agg, method="fleiss"), I.fleiss_kappa(agg, method="randolph"))
    tab = I.to_table(data[:, :2], bins=4)[0]
    for wt, kw in ((None, {}), ("linear", {}), ("quadratic", {}), ("toeplitz", {"weights": np.array([0, 0.5, 0.8, 1.0])})):
        res = I.cohens_kappa(tab, wt=wt, **kw)
        kk(res.kappa, res.var_kappa, res.var_kappa0, res.kappa_low, res.pvalue_two_sided)


def test_tukeyhsd_and_studentized_range():
    from statsmodels.stats.multicomp import pairwise_tukeyhsd, MultiComparison
    from statsmodels.stats.libqsturng import qsturng, psturng
    r = rng(52)
    y = np.concatenate([r.normal(0, 1, 10), r.normal(1, 1, 14), r.normal(0.3, 2, 8)])
    g = np.repeat(["b", "a", "c"], [10, 14, 8])
    for uv in ("equal", "unequal"):
        res = pairwise_tukeyhsd(y, g, alpha=0.1, use_var=uv)
        kk(res.meandiffs, res.confint, res.pvalues, res.reject, res.q_crit, res.std_pairs)
    kk(MultiComparison(y, g, group_order=["c", "a", "b"]).tukeyhsd().meandiffs)
    kk(qsturng(0.95, 3, 10), qsturng([0.9, 0.99], [2, 8], [5, 200]), psturng(3.5, 4, 20), psturng([0.5, 6], 3, 12))


# ---------------------------------------------------------------- diagnostics
def test_hetero_and_autocorrelation_tests():
    from statsmodels.stats import diagnostic as D
    y, x = regdata()
    res = sm.OLS(y, x).fit()
    kk(D.het_breuschpagan(res.resid, x), D.het_breuschpagan(res.resid, x, robust=False), D.het_white(res.resid, x))
    for alt in ("increasing", "decreasing", "two-sided"):
        kk(D.het_goldfeldquandt(y, x, alternative=alt, idx=1, split=0.4, drop=0.2)[:2])
    kk(D.het_arch(res.resid, nlags=3, ddof=2))
    from statsmodels.stats import diagnostic as D
    y = arseries(70)
    kk(D.acorr_ljungbox(y, lags=[1, 5, 12], boxpierce=True, model_df=2))
    kk(D.acorr_ljungbox(y, period=4), D.acorr_ljungbox(y, auto_lag=True))
    kk(D.acorr_lm(y, nlags=4)[:4], D.acorr_lm(y, nlags=3, cov_type="HC1")[:4])
    kk(D.acorr_breusch_godfrey(sm.OLS(y[1:], sm.add_constant(y[:-1])).fit(), nlags=3))
    kk(sm.stats.durbin_watson(np.column_stack([y, y ** 2])))


def test_linearity_stability_nonnested():
    from statsmodels.stats import diagnostic as D
    y, x = regdata()
    res = sm.OLS(y, x).fit()
    kk(D.linear_harvey_collier(res), D.linear_harvey_collier(res, order_by=np.argsort(x[:, 1])))
    kk(D.linear_rainbow(res, frac=0.6), D.linear_rainbow(res, order_by=np.argsort(x[:, 2]), center=0.3))
    for tt, uf in (("fitted", True), ("exog", False), ("princomp", True)):
        r = D.linear_reset(res, power=3, test_type=tt, use_f=uf)
        kk(r.statistic, r.pvalue)
    lm = D.linear_lm(res.resid, x)
    kk(lm[:2], lm[2].fvalue, lm[2].pvalue, D.breaks_cusumolsresid(res.resid, ddof=3)[:2], D.breaks_hansen(res)[0])
    rr = D.recursive_olsresiduals(res, skip=8, alpha=0.9)
    kk(rr[0][-5:], rr[1][-3:], rr[3][-5:], rr[5][-5:])
    a, b = smf.ols("y ~ 0 + x", frame()).fit(), smf.ols("y ~ 0 + z", frame()).fit()
    for f in (D.compare_cox, D.compare_j, D.compare_encompassing):
        kk(f(a, b))


def test_normality_and_robust_moments():
    from statsmodels.stats import diagnostic as D
    from statsmodels.stats.stattools import jarque_bera, omni_normtest, medcouple, robust_skewness, robust_kurtosis, expected_robust_kurtosis
    a = rng(54).gamma(3, size=60)
    kk(D.normal_ad(a), D.lilliefors(a), D.lilliefors(a, dist="exp", pvalmethod="table"), D.lilliefors(a, pvalmethod="approx"))
    kk(jarque_bera(a.reshape(30, 2)), omni_normtest(a), medcouple(a), robust_skewness(a), robust_kurtosis(a), expected_robust_kurtosis())
    kk(D.normal_ad(a.reshape(20, 3), axis=0))


def test_gof_powerdiscrepancy_runs():
    from scipy import stats
    from statsmodels.stats import gof as G
    from statsmodels.sandbox.stats.runs import runstest_1samp, runstest_2samp, Runs, TotalRunsProb
    obs, exp = np.array([12, 18, 25, 15, 10]), np.full(5, 16.0)
    for lam in (1, 0, -0.5, "freeman_tukey", "pearson", "modified_loglikeratio", "cressie_read", "loglikeratio"):
        kk(G.powerdiscrepancy(obs, exp, lambd=lam))
    kk(G.chisquare(obs, exp, value=0.1), G.chisquare_power(0.3, 100, 5), G.chisquare_effectsize([0.25] * 4, [0.1, 0.2, 0.3, 0.4], correction=(100, 3)))
    a, b = rng(56).normal(size=30), rng(57).normal(1, size=40)
    kk(runstest_1samp(a), runstest_1samp(a, cutoff="median", correction=False), runstest_2samp(a, b))
    kk(Runs(np.array([0, 0, 1, 1, 1, 0, 1])).runs_test(), TotalRunsProb(10, 8).cdf(5), TotalRunsProb(10, 8).cdf(10))


def test_ols_influence_and_sandwich():
    from statsmodels.stats.outliers_influence import variance_inflation_factor, reset_ramsey
    y, x = regdata(n=30, k=3)
    y = y.copy()
    y[2] += 10
    res = sm.OLS(y, x).fit()
    infl = res.get_influence()
    kk(infl.summary_frame(), infl.resid_press, infl.ess_press)
    kk(res.outlier_test(), res.outlier_test(method="fdr_bh"))
    kk([variance_inflation_factor(x, i) for i in range(4)])
    r = reset_ramsey(res, degree=4)
    kk(r.statistic, r.pvalue)
    from statsmodels.stats import sandwich_covariance as S
    y, x = regdata()
    res = sm.OLS(y, x).fit()
    g = np.arange(60) % 5
    kk(S.cov_hac(res, nlags=4), S.cov_hac(res, weights_func=S.weights_uniform), S.cov_white_simple(res, use_correction=False))
    kk(S.cov_cluster(res, g), S.cov_cluster_2groups(res, g, np.arange(60) % 4)[0])
    kk(S.cov_nw_panel(res, 2, [(0, 30), (30, 60)]), S.cov_nw_groupsum(res, 2, np.tile(np.arange(10), 6)))
    kk(S.se_cov(S.cov_hc0(res)), S.cov_hc1(res), S.cov_hc3(res))


def test_count_dispersion_lm_and_binning_tests():
    from statsmodels.stats._diagnostic_other import lm_test_glm
    from statsmodels.stats.diagnostic_gen import test_chisquare_binning as binning
    r, x, y = _counts()
    t = lm_test_glm(sm.GLM(y, x, family=sm.families.Poisson()).fit(), x[:, 1:] ** 2)
    kk({k: v for k, v in vars(t).items() if k != "results"})
    res = sm.Poisson(y, x).fit(disp=False)
    probs = res.predict(which="prob")[:, :6]
    probs = np.column_stack([probs, 1 - probs.sum(1)])
    t = binning(np.eye(7)[np.minimum(y, 6).astype(int)], probs, sort_var=res.predict(), bins=5)
    kk(t.statistic, t.pvalue, t.freqs)


# ---------------------------------------------------------------- covariance and multivariate statistics
def test_corr_nearest_and_transforms():
    from statsmodels.stats import correlation_tools as C
    a = np.array([[1, 0.9, 0.7, 0.1], [0.9, 1, -0.9, 0], [0.7, -0.9, 1, 0.2], [0.1, 0, 0.2, 1.0]])
    kk(C.corr_nearest(a, threshold=1e-7, n_fact=200), C.corr_clipped(a, threshold=0.01))
    cov = a * np.outer([1, 2, 3, 4], [1, 2, 3, 4])
    kk(C.cov_nearest(cov), C.cov_nearest(cov, method="nearest", return_all=True))
    kk(C.corr_nearest_factor(a, 1).corr.to_matrix())
    kk(C.corr_thresholded(rng(58).normal(size=(10, 40)), minabs=0.4).toarray())
    f = C.cov_nearest_factor_homog(np.cov(rng(59).normal(size=(4, 30))), 2)
    kk(f.to_matrix(), f.diag, f.logdet(), f.solve(np.arange(4.0)), f.decorrelate(np.arange(4.0)))
    from statsmodels.stats.covariance import transform_corr_normal, corr_normal_scores, corr_quadrant, corr_rank
    from statsmodels.stats import moment_helpers as M
    x = rng(60).normal(size=(40, 3))
    x[:, 1] += x[:, 0]
    for method in ("pearson", "spearman", "kendal", "quadrant"):
        kk(transform_corr_normal(np.array([-0.5, 0.2, 0.9]), method, return_var=False))
    kk(corr_rank(x), corr_normal_scores(x), corr_quadrant(x, normalize=True))
    mnc = [1.0, 3.0, 8.0, 30.0]
    kk(M.mnc2mc(mnc), M.mnc2cum(mnc), M.mc2mnc([1.0, 2, 0.5, 9]), M.cum2mc([1.0, 2, 0.5, 1]), M.mc2cum([1.0, 2, 0.5, 9]))
    kk(M.mvsk2mc((1, 4, 0.5, 1)), M.mc2mvsk((1, 4, 4, 60)), M.mvsk2mnc((1, 4, 0.5, 1)), M.mnc2mvsk((1, 5, 17, 80)))
    corr, std = M.cov2corr([[4.0, 1], [1, 9]], return_std=True)
    kk(corr, std, M.corr2cov(corr, std))


def test_multivariate_tests_and_distance_covariance():
    from statsmodels.stats import multivariate as M
    r = rng(61)
    a, b = r.normal(size=(30, 3)), r.normal(0.4, 1.3, size=(25, 3))
    t = M.test_mvmean(a, [0, 0.1, 0.2])
    kk(t.statistic, t.pvalue, t.t2, M.test_mvmean_2indep(a, b).pvalue)
    kk(M.confint_mvmean(a, alpha=0.1), M.confint_mvmean(a, simult=True, lin_transf=[[1, -1, 0]]))
    s = np.cov(a.T)
    for t in (M.test_cov(s, 30, np.eye(3)), M.test_cov_spherical(s, 30), M.test_cov_diagonal(s, 30), M.test_cov_blockdiagonal(s, 30, [2, 1]),
              M.test_cov_oneway([s, np.cov(b.T)], [30, 25])):
        kk(t.statistic, t.pvalue)
    from statsmodels.stats import dist_dependence_measures as D
    r = rng(62)
    x = r.normal(size=(40, 2))
    y = x[:, :1] ** 2 + r.normal(size=(40, 1)) * 0.3
    kk(D.distance_statistics(x, y), D.distance_covariance(x, y), D.distance_variance(x), D.distance_correlation(x, y))
    kk(D.distance_covariance_test(x, y, method="asym")[:2])
    np.random.seed(1)
    kk(D.distance_covariance_test(x, y, method="emp", B=50)[:2])


def test_mediation_and_oaxaca():
    from statsmodels.stats.mediation import Mediation
    from statsmodels.stats.oaxaca import OaxacaBlinder
    d = frame()
    d["t"] = (d.z > 2).astype(int)
    d["m"] = d.t * 0.8 + d.x
    for method in ("parametric", "bootstrap"):
        np.random.seed(2)
        med = Mediation(sm.GLM.from_formula("y ~ t + m", data=d), sm.OLS.from_formula("m ~ t", data=d), "t", "m")
        kk(med.fit(method=method, n_rep=15).summary())
    r = rng(63)
    g = np.repeat([0, 1], [40, 30])
    x = np.column_stack([r.normal(g, 1), g])
    m = OaxacaBlinder(1 + 2 * x[:, 0] + g + r.normal(size=70), x, 1, hasconst=False)
    kk(m.two_fold().params, m.three_fold().params)
    for wt, kw in (("nuemark", {}), ("cotton", {}), ("reimers", {}), ("self_submitted", {"submitted_weight": 0.3})):
        kk(m.two_fold(two_fold_type=wt, **kw).params)


def test_describe_and_sign_test():
    from statsmodels.stats.descriptivestats import Description, describe, sign_test
    d = frame(n=40)
    d.loc[3, "x"] = np.nan
    kk(Description(d, percentiles=(10, 90), ntop=2).frame.apply(pd.to_numeric, errors="coerce"))
    kk(describe(d[["x", "z"]], stats=["mean", "std", "mad", "mode", "iqr_normal", "jarque_bera", "ci"], use_t=True).apply(pd.to_numeric, errors="coerce"))
    kk(sign_test(d.z, mu0=2))


# ---------------------------------------------------------------- duration and empirical likelihood
def _surv(seed=64, n=60):
    r = rng(seed)
    x = r.normal(size=(n, 2))
    t = np.ceil(r.exponential(np.exp(-0.5 * x[:, 0])) * 8)
    s = (r.uniform(size=n) > 0.25).astype(int)
    return t, s, x, r


def test_survfunc_quantiles_and_bands():
    t, s, x, r = _surv()
    sf = sm.SurvfuncRight(t, s)
    kk(sf.surv_times, sf.surv_prob, sf.surv_prob_se, sf.n_risk, sf.n_events)
    for p in (0.25, 0.5, 0.9):
        kk(sf.quantile(p), sf.quantile_ci(p, method="cloglog"))
    for m in ("linear", "log", "logit", "asinsqrt"):
        kk(sf.quantile_ci(0.5, method=m))
    kk(sf.simultaneous_cb(method="hw", transform="log"), sf.simultaneous_cb(method="hw", transform="arcsin"))


def test_survdiff_and_survfunc_options():
    from statsmodels.duration.survfunc import CumIncidenceRight
    t, s, x, r = _surv()
    for kw in ({"entry": np.maximum(t - 10, 0) * 0.5}, {"freq_weights": r.integers(1, 4, 60)}, {"exog": x, "bw_factor": 1.5}):
        sf = sm.SurvfuncRight(t, s, **kw)
        kk(sf.surv_prob, sf.surv_prob_se if "exog" not in kw else 0)
    ci = CumIncidenceRight(t, s * r.integers(1, 3, 60))
    kk(ci.times, ci.cinc, ci.cinc_se)
    from statsmodels.duration.survfunc import survdiff
    t, s, x, r = _surv()
    g = r.integers(0, 3, 60)
    for w in (None, "gb", "tw"):
        kk(survdiff(t, s, g, weight_type=w))
    kk(survdiff(t, s, g, weight_type="fh", fh_p=0.5), survdiff(t, s, g, strata=r.integers(0, 2, 60)))


def test_phreg_all_options():
    t, s, x, r = _surv()
    for ties in ("breslow", "efron"):
        res = sm.PHReg(t, x, status=s, ties=ties).fit()
        ka(res, "params bse llf martingale_residuals")
        kk(res.schoenfeld_residuals[:8], res.score_residuals[:6], res.weighted_covariate_averages[0][0][:4])
    for pt in ("lhr", "hr", "surv", "cumhaz"):
        kk(res.predict(pred_type=pt).predicted_values[:6])
    bh = res.baseline_cumulative_hazard[0]
    kk(bh[0], bh[1], res.baseline_cumulative_hazard_function[0](np.array([1.0, 5, 20])))
    t, s, x, r = _surv()
    ka(sm.PHReg(t, x, status=s, strata=r.integers(0, 2, 60), offset=r.normal(size=60) * 0.2).fit(), "params bse llf")
    ka(sm.PHReg(t, x, status=s, entry=t * 0.2).fit(groups=np.arange(60) % 10), "params bse")
    kk(sm.PHReg(t, x, status=s).fit_regularized(alpha=0.05).params)


def test_emplike_all():
    d = sm.emplike.DescStat(rng(65).standard_normal(50) + 3)
    kk(d.test_mean(2.5), d.ci_mean(), d.test_var(3.0), d.ci_var(), d.test_skew(1.0), d.test_kurt(1.0))
    a = rng(66).normal(size=(30, 2))
    a[:, 1] += 0.5 * a[:, 0]
    mv = sm.emplike.DescStat(a)
    kk(mv.mv_test_mean(np.array([0.2, 0.1]), return_weights=True), mv.test_corr(0.3), mv.ci_corr())
    r = rng(67)
    an = sm.emplike.ANOVA([r.normal(0, 1, 20), r.normal(0.3, 1, 25), r.normal(0.1, 2, 15)])
    kk(an.compute_ANOVA(), an.compute_ANOVA(mu=0.2, return_weights=True))
    x = r.uniform(1, 3, 30)
    res = sm.emplike.ELOriginRegress(2 * x + r.normal(size=30), x).fit()
    kk(res.params, res.llf_el, res.el_test([2.0], [1]), res.conf_int_el(1))
    t = np.exp(0.5 * x + r.normal(0, 0.3, 30))
    aft = sm.emplike.emplikeAFT(t, sm.add_constant(x), (r.uniform(size=30) > 0.2).astype(int)).fit()
    kk(aft.params(), aft.test_beta([0.5], [1]))


# ---------------------------------------------------------------- multivariate
def _mvdata(seed=68, n=50, k=5):
    r = rng(seed)
    f = r.normal(size=(n, 2))
    load = r.uniform(-1, 1, size=(2, k))
    return f @ load + r.normal(size=(n, k)) * 0.6


def test_pca_options_weights_missing():
    from statsmodels.multivariate.pca import PCA
    a = _mvdata()
    for kw in ({}, {"standardize": False}, {"demean": False, "standardize": False}, {"normalize": False, "method": "eig"}, {"method": "nipals", "ncomp": 3}):
        p = PCA(a, **kw)
        kk(p.eigenvals, np.abs(p.loadings[:, :2]), np.abs(p.scores[:5, :2]), p.rsquare, p.ic)
    from statsmodels.multivariate.pca import PCA
    a = _mvdata()
    kk(PCA(a, ncomp=2, weights=np.array([1, 2, 1, 0.5, 1])).projection[:5], PCA(a, ncomp=2, gls=True).projection[:5])
    b = a.copy()
    b[3, 1] = np.nan
    b[10, 4] = np.nan
    for m in ("fill-em", "drop-row", "drop-col"):
        p = PCA(b, ncomp=2, missing=m)
        kk(p.eigenvals, p.projection[:4])


def test_factor_analysis_and_rotation():
    from statsmodels.multivariate.factor import Factor
    a = _mvdata(n=80)
    for method, rot in (("pa", "varimax"), ("ml", "quartimax")):
        res = Factor(a, n_factor=2, method=method).fit()
        ka(res, "uniqueness communality eigenvals" if method == "pa" else "uniqueness communality")
        kk(np.abs(res.loadings), np.abs(res.fitted_cov))
        res.rotate(rot)
        kk(np.abs(res.loadings), res.uniq_stderr if method == "ml" else 0)
        kk(np.abs(res.factor_score_params("bartlett")), np.abs(res.factor_scoring(method="regression")[:4]))
    from statsmodels.multivariate.factor_rotation import rotate_factors
    a = rng(69).normal(size=(6, 2))
    for method, args in (("varimax", ()), ("quartimin", ("orthogonal",)), ("quartimin", ("oblique",)), ("oblimin", (0.5, "oblique")),
                         ("equamax", ()), ("parsimax", ()), ("parsimony", ()), ("biquartimax", ())):
        L, T = rotate_factors(a, method, *args)
        kk(np.abs(L), np.abs(T))


def test_cancorr_manova_multivariate_ols():
    from statsmodels.multivariate.cancorr import CanCorr
    from statsmodels.multivariate.manova import MANOVA
    from statsmodels.multivariate.multivariate_ols import _MultivariateOLS
    d = frame()
    d["y2"] = d.y * 0.5 + d.x + rng(70).normal(size=80)
    c = CanCorr(d[["y", "y2"]], d[["x", "z"]])
    kk(c.cancorr, np.abs(c.x_cancoef), np.abs(c.y_cancoef), c.corr_test().stats)
    res = MANOVA.from_formula("y + y2 ~ x + C(g)", d).mv_test()
    for key in res.results:
        kk(res.results[key]["stat"])
    L = np.array([[0, 1, 0], [0, 0, 1]])
    out = _MultivariateOLS.from_formula("y + y2 ~ x + z", d).fit().mv_test([("both", L), ("one", L[:1], np.array([[1], [-1]]))])
    for key in out.results:
        kk(out.results[key]["stat"])


def test_anova_rm_within_and_aggregate():
    r = rng(72)
    d = pd.DataFrame({"s": np.repeat(np.arange(8), 6), "a": np.tile(np.repeat([0, 1], 3), 8), "b": np.tile([0, 1, 2], 16)})
    d["y"] = r.normal(size=48) + d.a + 0.3 * d.b
    kk(sm.stats.AnovaRM(d, "y", "s", within=["a", "b"]).fit().anova_table)
    d2 = pd.concat([d, d.assign(y=d.y + r.normal(size=48))])
    kk(sm.stats.AnovaRM(d2, "y", "s", within=["a"], aggregate_func="mean").fit().anova_table)


# ---------------------------------------------------------------- gam, imputation, treatment
def test_glmgam_all():
    from statsmodels.gam.api import GLMGam, BSplines
    x = rng(73).uniform(0, 5, size=(80, 2))
    y = np.sin(x[:, 0]) + 0.2 * x[:, 1] + rng(74).normal(0, 0.2, 80)
    m = GLMGam(y, exog=np.ones((80, 1)), smoother=BSplines(x, df=[8, 6], degree=[3, 2]), alpha=[1.0, 0.5])
    res = m.fit()
    ka(res, "params bse edf aic gcv cv")
    kk(res.predict(np.ones((3, 1)), exog_smooth=x[:3]), res.partial_values(0)[0][:8])
    t = res.test_significance(1)
    kk(t.statistic, t.pvalue)
    from statsmodels.gam.api import GLMGam, CyclicCubicSplines
    from statsmodels.gam.smooth_basis import PolynomialSmoother, BSplines
    r = rng(74)
    x = r.uniform(0, 1, 60)
    cc = CyclicCubicSplines(x, df=[6])
    m = GLMGam(r.poisson(np.exp(np.sin(2 * np.pi * x))), smoother=cc, alpha=0.1, family=sm.families.Poisson())
    ka(m.fit(), "params bse deviance")
    kk(np.round(m.select_penweight(method="nm")[0], 3), cc.transform(np.array([[0.1], [0.9]])))
    g = np.linspace(0, 1, 9)[:, None]
    p = PolynomialSmoother(g, degrees=[3])
    kk(p.basis, p.smoothers[0].cov_der2)
    b = BSplines(g, df=[7], degree=[3], include_intercept=True, knot_kwds=[{"spacing": "equal"}])
    kk(b.basis, b.smoothers[0].cov_der2, b.transform(np.array([[0.25], [0.8]])))


def test_mice_and_bayes_mi():
    from statsmodels.imputation.mice import MICE, MICEData
    d = frame(n=60)[["y", "x", "z"]].copy()
    d.iloc[::7, 1] = np.nan
    d.iloc[3::9, 2] = np.nan
    np.random.seed(4)
    imp = MICEData(d, k_pmm=5)
    imp.update_all(2)
    kk(imp.data)
    np.random.seed(5)
    imp = MICEData(d, perturbation_method="boot")
    imp.set_imputer("x", formula="y + z", k_pmm=3)
    res = MICE("y ~ x + z", sm.OLS, imp).fit(n_burnin=2, n_imputations=3)
    kk(res.params, res.bse, res.frac_miss_info)
    from statsmodels.imputation.bayes_mi import BayesGaussMI, MI
    a = rng(75).normal(size=(40, 3))
    a[::5, 0] = np.nan
    a[1::7, 2] = np.nan
    np.random.seed(6)
    g = BayesGaussMI(a)
    g.update()
    g.update()
    kk(g.data[:10], g.mean, g.cov)
    np.random.seed(7)
    res = MI(BayesGaussMI(a), sm.OLS, lambda x: (x[:, 0], x[:, 1:]), nrep=4, burn=3, skip=1).fit()
    kk(res.params, res.bse, res.fmi)


def test_impute_ros():
    from statsmodels.imputation.ros import impute_ros
    d = pd.DataFrame({"v": [1, 1, 2, 3, 4, 5, 5, 7, 9, 12, 15, 20.0], "c": [True, False, True, False, False, True, False, False, False, False, False, False]})
    kk(impute_ros("v", "c", df=d, max_fraction_censored=0.2))
    kk(impute_ros(d.v.values, d.c.values, max_fraction_censored=0.1, substitution_fraction=0.3))
    kk(impute_ros(d.v.values[::-1], d.c.values[::-1], min_uncensored=20))


def test_treatment_effect_estimators():
    from statsmodels.treatment.treatment_effects import TreatmentEffect
    r = rng(76)
    x = sm.add_constant(r.normal(size=(150, 1)))
    t = (x[:, 1] + r.logistic(size=150) > 0).astype(int)
    y = 1 + x[:, 1] + 2 * t + r.normal(size=150)
    te = TreatmentEffect(sm.OLS(y, x), t, results_select=sm.Logit(t, x).fit(disp=False))
    for name in ("ipw", "aipw"):
        res = getattr(te, name)(return_results=True)
        kk(res.results_gmm.params, res.results_gmm.bse)
    kk(te.ra(return_results=False), te.aipw_wls(return_results=False), te.ipw_ra(return_results=False))
    kk(te.ipw(effect_group=1, return_results=False))


# ---------------------------------------------------------------- tsa: statistics
def test_acf_pacf():
    from statsmodels.tsa.stattools import acovf, acf
    y = arseries(50)
    for adj in (False, True):
        for fft in (False, True):
            kk(acovf(y, adjusted=adj, fft=fft, nlag=5))
    kk(acovf(y, demean=False, nlag=3))
    z = y.copy()
    z[[4, 20]] = np.nan
    for m in ("conservative", "drop"):
        kk(acf(z, nlags=5, missing=m, qstat=True, alpha=0.1))
    kk(acf(y, nlags=6, bartlett_confint=False, alpha=0.05))
    from statsmodels.tsa.stattools import pacf
    y = arseries(50)
    for m in ("yw", "ywm", "ols", "ols-inefficient", "ols-adjusted", "ld", "ldb", "burg"):
        kk(pacf(y, nlags=5, method=m, alpha=0.05))


def test_ccf_qstat_levinson_innovations():
    from statsmodels.tsa import stattools as S
    a, b = arseries(40, 1), arseries(40, 2)
    kk(S.ccovf(a, b, adjusted=False, fft=False, demean=False)[:6], S.ccf(a, b, adjusted=False, nlags=5, alpha=0.1))
    kk(S.q_stat(np.array([0.5, 0.2, -0.1]), 40))
    s = S.acovf(a, fft=False)[:5]
    kk(S.levinson_durbin(s, nlags=4, isacov=True), S.levinson_durbin(a, nlags=3))
    kk(S.levinson_durbin_pacf(np.array([1, 0.5, 0.2, 0.1])), S.pacf_burg(a, nlags=4, demean=False))
    th, sig = S.innovations_algo(s)
    kk(th, sig, S.innovations_filter(a[:5], th))


def test_unit_root_tests():
    from statsmodels.tsa.stattools import adfuller
    y = np.cumsum(rng(77).normal(size=80))
    for reg in ("c", "ct", "ctt", "n"):
        kk(adfuller(y, regression=reg)[:5])
    for al in ("BIC", "t-stat", None):
        kk(adfuller(y, autolag=al, maxlag=6)[:4])
    r = adfuller(arseries(60), regresults=True, maxlag=4, autolag=None)
    kk(r[0], r[1], r[3].usedlag, r[3].resols.params)
    from statsmodels.tsa import stattools as S
    y = np.cumsum(rng(78).normal(size=80))
    for reg, nl in (("c", "auto"), ("ct", "legacy"), ("c", 5)):
        kk(S.kpss(y, regression=reg, nlags=nl)[:3])
    kk(S.kpss(arseries(80), nlags=2)[:3])
    kk(S.zivot_andrews(y, maxlag=3, regression="ct", autolag=None)[:5], S.zivot_andrews(y, regression="t", trim=0.2, maxlag=4)[:5])
    kk(S.range_unit_root_test(y)[:2])
    kk(S.leybourne(y, arlags=2)[:3], S.leybourne(y, regression="ct", method="mle", varest="var99")[:2])


def test_coint_bds_granger():
    from statsmodels.tsa import stattools as S
    r = rng(79)
    x = np.cumsum(r.normal(size=80))
    y = x + r.normal(size=80)
    for trend in ("c", "ct", "n"):
        kk(S.coint(y, x, trend=trend, maxlag=3, autolag=None))
    kk(S.coint(y, np.column_stack([x, x ** 2])))
    kk(S.bds(r.normal(size=60), max_dim=4), S.bds(y, distance=0.8))
    res = S.grangercausalitytests(np.column_stack([y, x]), maxlag=[1, 3])
    for lag in res:
        kk({k: v[:2] for k, v in res[lag][0].items()})


def test_breakvar_and_arma_order_select_ic():
    from statsmodels.tsa import stattools as S
    y = arseries(60)
    for alt in ("two-sided", "increasing", "decreasing"):
        kk(S.breakvar_heteroskedasticity_test(y, subset_length=0.25, alternative=alt))
    kk(S.breakvar_heteroskedasticity_test(y, subset_length=12, use_f=False))
    r = S.arma_order_select_ic(y, max_ar=1, max_ma=1, ic=["aic", "bic"])
    kk(r.aic, r.bic, r.aic_min_order, r.bic_min_order)


# ---------------------------------------------------------------- tsa: tools, filters, decomposition
def test_tsatools_functions():
    from statsmodels.tsa import tsatools as T
    a = np.arange(1.0, 13).reshape(6, 2)
    for trend in ("c", "t", "ct", "ctt"):
        for prep in (True, False):
            kk(T.add_trend(a, trend=trend, prepend=prep))
    for trim in ("forward", "backward", "both", "none"):
        for orig in ("ex", "in", "sep"):
            kk(T.lagmat(a, 2, trim=trim, original=orig))
    kk(T.lagmat2ds(a, 3, maxlagex=1, dropex=1, trim="both"), T.detrend(a, order=2), T.detrend(a, order=0, axis=1))
    kk(T.add_lag(a, col=1, lags=2, drop=True))
    from statsmodels.tsa import tsatools as T
    kk([T.freq_to_period(f) for f in ("YE", "QE", "ME", "W", "D", "B", "h")])
    x = np.array([2.0, 3, 7, 6, 11, 20, 18])
    kk(T.unintegrate(np.diff(x, 2), T.unintegrate_levels(x, 2)))
    a = rng(81).normal(size=(2, 2))
    v, tm = T.vec(a), T.vech(a + a.T)
    kk(v, tm, T.unvec(v), T.unvech(tm), T.duplication_matrix(3), T.elimination_matrix(3), T.commutation_matrix(2, 3))


def test_bk_hp_cf_convolution_recursive_filters():
    from statsmodels.tsa.filters.api import bkfilter, hpfilter, cffilter, convolution_filter, recursive_filter
    y = arseries(60, trend=0.1)
    kk(bkfilter(y), bkfilter(y, low=4, high=20, K=5), hpfilter(y, 100), cffilter(y), cffilter(y, low=2, high=8, drift=False))
    two = np.column_stack([y, y[::-1]])
    kk(bkfilter(two, K=4), cffilter(two)[0][:8])
    for nsides in (1, 2):
        kk(convolution_filter(y[:15], np.array([0.25, 0.5, 0.25, 0.1]), nsides=nsides))
    kk(recursive_filter(y[:12], np.array([0.5, -0.2])), recursive_filter(y[:12], 0.7, init=np.array([2.0])))


def test_seasonal_decompose_options():
    from statsmodels.tsa.seasonal import seasonal_decompose
    y = arseries(48, season=12, amp=3, trend=0.2)
    for kw in ({"model": "additive"}, {"model": "multiplicative"}, {"two_sided": False}, {"extrapolate_trend": "freq"}, {"filt": np.array([1 / 3] * 3)}):
        r = seasonal_decompose(y, period=12, **kw)
        kk(r.trend, r.seasonal, r.resid)
    kk(seasonal_decompose(monthly(y)[:42]).seasonal.values[:14])
    kk(seasonal_decompose(np.column_stack([y, y * 2]), period=7).seasonal[:10])


def test_stl_mstl_stlforecast():
    from statsmodels.tsa.seasonal import STL, MSTL
    from statsmodels.tsa.forecasting.stl import STLForecast
    from statsmodels.tsa.ar_model import AutoReg
    y = arseries(72, season=12, amp=3, trend=0.1)
    y[30] += 12
    for kw in ({}, {"robust": True}, {"seasonal": 13, "trend": 25, "low_pass": 13, "seasonal_deg": 0, "trend_deg": 0},
               {"seasonal_jump": 3, "trend_jump": 4, "low_pass_jump": 2}):
        r = STL(y, period=12, **kw).fit()
        kk(r.trend[::5], r.seasonal[::5], r.weights[28:33])
    r = MSTL(y, periods=(7, 12), iterate=2).fit()
    kk(r.seasonal[::6], r.trend[::6])
    r = MSTL(np.abs(y) + 1, periods=12, lmbda="auto", windows=11).fit()
    kk(r.seasonal[::6], r.resid[::6])
    kk(STLForecast(monthly(y), AutoReg, model_kwargs={"lags": 2}).fit().forecast(15))


def test_theta_model_and_dentonm():
    from statsmodels.tsa.forecasting.theta import ThetaModel
    from statsmodels.tsa.interp.denton import dentonm
    y = monthly(arseries(60, season=12, amp=3, trend=0.2))
    for kw, mle in (({}, False), ({}, True), ({"method": "additive"}, False), ({"deseasonalize": False}, False), ({"use_test": False, "method": "mul"}, False)):
        res = ThetaModel(y, **kw).fit(use_mle=mle)
        kk(res.params, res.sigma2, res.forecast(6, theta=2), res.forecast(3, theta=1.2))
    kk(res.prediction_intervals(4, alpha=0.1), res.forecast_components(3))
    ind = np.array([98.2, 100.8, 102.2, 100.8, 99, 101.6, 102.7, 101.5, 100.5, 103, 103.5, 101.5])
    kk(dentonm(ind, np.array([4000.0, 4161.4, 4100]), freq="aq"), dentonm(ind, np.array([4000.0, 4161.4, 4100]), freq="other", k=4))


def test_arma_process_properties():
    from statsmodels.tsa.arima_process import ArmaProcess, arma_pacf, lpol_fiar, lpol_fima, lpol2index, index2lpol, deconvolve, arma_generate_sample
    p = ArmaProcess.from_coeffs(np.array([0.6, -0.2]), np.array([0.4]), nobs=20)
    kk(p.acf(6), p.pacf(6), p.acovf(4), p.isstationary, p.isinvertible, p.arroots, p.maroots, p.arma2ma(8), p.arma2ar(8), p.impulse_response(6))
    q = ArmaProcess([1, -1.2], [1, 2.0])
    kk(q.isstationary, q.isinvertible, q.invertroots(retnew=True).ma)
    kk((p * ArmaProcess([1, -0.3])).ar, p.periodogram(5))
    kk(lpol_fiar(0.3, 8), lpol_fima(-0.2, 8), lpol2index(np.array([1, 0, -0.5])), index2lpol([1, 0.3], [0, 3]))
    kk(arma_pacf([1, -0.5], [1, 0.3], 5), deconvolve([1, 3, 5, 3], [1, 1]))
    kk(arma_generate_sample([1, -0.7], [1, 0.2], 20, scale=2, distrvs=rng(82).standard_normal, burnin=10))


def test_deterministic_process_terms():
    from statsmodels.tsa.deterministic import DeterministicProcess, Seasonality, Fourier, TimeTrend, CalendarFourier, CalendarSeasonality, CalendarTimeTrend
    idx = pd.date_range("2000-01-31", periods=18, freq="ME")
    dp = DeterministicProcess(idx, constant=True, order=2, seasonal=True, drop=True)
    kk(dp.in_sample(), dp.out_of_sample(5), dp.range(10, 22))
    dp = DeterministicProcess(idx, additional_terms=[Fourier(12, 2)])
    kk(dp.in_sample().iloc[:6], dp.out_of_sample(3))
    dp = DeterministicProcess(pd.date_range("2001-03-05", periods=12, freq="D"),
                              additional_terms=[CalendarFourier("W", 2), CalendarSeasonality("D", "W"), CalendarTimeTrend("D", constant=True, order=2)])
    kk(dp.in_sample(), dp.out_of_sample(4))
    kk(Seasonality(4, initial_period=3).in_sample(pd.RangeIndex(7)), TimeTrend.from_string("ct").in_sample(pd.RangeIndex(4)))


# ---------------------------------------------------------------- tsa: AR, ARDL, VAR
def test_autoreg_lags_trend_seasonal():
    from statsmodels.tsa.ar_model import AutoReg
    y = monthly(arseries(72, season=12, amp=2, trend=0.05))
    for kw in ({"lags": 3}, {"lags": [1, 12], "trend": "ct"}, {"lags": 1, "seasonal": True}, {"lags": 2, "trend": "n", "hold_back": 6}):
        res = AutoReg(y, **kw).fit()
        ka(res, FIT + " sigma2 hqic fpe roots")
        kk(res.forecast(4))


def test_autoreg_exog_predict_diagnostics_order_select():
    from statsmodels.tsa.ar_model import AutoReg, ar_select_order
    y = arseries(70)
    x = rng(85).normal(size=(75, 1))
    res = AutoReg(y, 2, exog=x[:70]).fit(cov_type="HC0")
    ka(res, "params bse")
    kk(res.predict(start=65, end=74, exog_oos=x[70:]), res.predict(start=10, end=20, dynamic=5))
    kk(res.get_prediction(start=68, end=72, exog_oos=x[70:]).summary_frame())
    kk(res.test_serial_correlation(lags=3), res.test_heteroskedasticity(lags=2), res.test_normality())
    kk(res.append(y[:3], exog=x[:3]).params, res.apply(y[:30], exog=x[:30]).resid)
    for ic in ("aic", "bic", "hqic"):
        sel = ar_select_order(y, 4, ic=ic)
        kk(sel.ar_lags or [0], list(getattr(sel, ic).values()))
    sel = ar_select_order(y, 3, glob=True, trend="ct")
    kk(sel.ar_lags or [0], list(sel.aic.values()))


def test_ardl_and_uecm():
    from statsmodels.tsa.ardl import ARDL, ardl_select_order
    x = pd.DataFrame(np.cumsum(rng(86).normal(size=(70, 2)), axis=0), columns=["a", "b"])
    y = pd.Series(0.5 * x.a + arseries(70) * 0.5, name="y")
    res = ARDL(y, 2, x, {"a": 1, "b": [0, 2]}, trend="ct").fit()
    ka(res, "params bse llf aic")
    kk(res.forecast(3, exog=x.iloc[:3]))
    ka(ARDL(y, [2], x, 1, causal=True).fit(), "params bse")
    kk(ardl_select_order(y, 2, x, 2, ic="bic", trend="c").model.fit().params)
    from statsmodels.tsa.ardl import UECM
    x = pd.DataFrame(np.cumsum(rng(87).normal(size=(100, 2)), axis=0), columns=["a", "b"])
    y = pd.Series(x.a - 0.5 * x.b + arseries(100) * 0.5, name="y")
    for case, trend in ((1, "n"), (2, "c"), (3, "c"), (4, "ct"), (5, "ct")):
        res = UECM(y, 2, x, 1, trend=trend).fit()
        bt = res.bounds_test(case=case)
        kk(bt.stat, bt.crit_vals, bt.p_values)
    ka(res, "params bse ci_params ci_bse ci_pvalues")


def _var_data(n=80, k=3, seed=88):
    r = rng(seed)
    y = np.zeros((n, k))
    A = 0.4 * np.eye(k) + 0.1
    for t in range(1, n):
        y[t] = A @ y[t - 1] + r.normal(size=k)
    return pd.DataFrame(y, columns=list("abc")[:k])


def test_var_fit_order_forecast():
    d = _var_data()
    for trend in ("c", "ct", "n", "ctt"):
        res = sm.tsa.VAR(d).fit(2, trend=trend)
        ka(res, "params stderr tvalues sigma_u llf aic bic hqic fpe detomega roots")
        kk(res.is_stable())
    d = _var_data()
    m = sm.tsa.VAR(d)
    s = m.select_order(4)
    kk(s.selected_orders, s.ics)
    res = m.fit(1)
    kk(res.forecast_interval(d.values[-1:], 3, alpha=0.1), res.mse(3), res.forecast_cov(3))
    x = rng(89).normal(size=(80, 1))
    res = sm.tsa.VAR(d, exog=x).fit(1)
    ka(res, "params stderr")
    kk(res.forecast(d.values[-1:], 3, exog_future=x[:3]))


def test_var_irf_and_hypothesis_tests():
    res = sm.tsa.VAR(_var_data()).fit(2)
    irf = res.irf(5)
    kk(irf.irfs, irf.orth_irfs, irf.cum_effects, irf.orth_cum_effects, irf.stderr(orth=False), irf.stderr(orth=True))
    kk(irf.cum_effect_stderr(orth=True), irf.lr_effects, irf.lr_effect_stderr(orth=False), res.fevd(4).decomp)
    kk(res.ma_rep(3), res.orth_ma_rep(3), res.long_run_effects(), res.acf(3), res.acorr(2), res.sample_acov(2), res.sample_acorr(1))
    res = sm.tsa.VAR(_var_data()).fit(2)
    for t in (res.test_causality("a", ["b", "c"]), res.test_causality("a", "b", kind="wald"), res.test_inst_causality("a"),
              res.test_normality(), res.test_whiteness(8), res.test_whiteness(8, adjusted=True)):
        kk(t.test_statistic, t.pvalue, t.crit_value)
    kk(res.reorder(["c", "a", "b"]).params)


def test_varprocess_and_svar():
    from statsmodels.tsa.vector_ar import var_model as V, util as U
    from statsmodels.tsa.vector_ar.svar_model import SVAR
    coefs = np.array([[[0.5, 0.1], [0.0, 0.3]]])
    p = V.VARProcess(coefs, np.array([1.0, 2.0]), np.eye(2))
    kk(p.mean(), p.acf(3), p.mse(3), p.long_run_effects())
    kk(p.simulate_var(10, seed=1), U.varsim(coefs, np.zeros(2), np.eye(2), steps=8, seed=2), U.comp_matrix(coefs))
    A = np.array([[1, 0], ["E", 1]])
    B = np.array([["E", 0], [0, "E"]])
    res = SVAR(_var_data(k=2), svar_type="AB", A=A, B=B).fit(maxlags=1, maxiter=200)
    kk(res.A, res.B, res.irf(4).svar_irfs)


def test_vecm_all():
    from statsmodels.tsa.vector_ar import vecm as V
    r = rng(90)
    x = np.cumsum(r.normal(size=100))
    d = np.column_stack([x + r.normal(size=100), 0.5 * x + r.normal(size=100), np.cumsum(r.normal(size=100))])
    for det in ("n", "ci", "co", "li", "lo"):
        res = V.VECM(d, k_ar_diff=1, coint_rank=1, deterministic=det).fit()
        ka(res, "alpha beta gamma sigma_u llf stderr_params tvalues_alpha")
        kk(res.predict(steps=3))
    from statsmodels.tsa.vector_ar import vecm as V
    r = rng(91)
    x = np.cumsum(r.normal(size=100))
    d = np.column_stack([x + r.normal(size=100), 0.5 * x + r.normal(size=100)])
    j = V.coint_johansen(d, det_order=0, k_ar_diff=2)
    kk(j.lr1, j.lr2, j.cvt, j.cvm, j.eig)
    for m in ("trace", "maxeig"):
        s = V.select_coint_rank(d, det_order=1, k_ar_diff=1, method=m, signif=0.1)
        kk(s.rank, s.test_stats, s.crit_vals)
    kk(V.select_order(d, maxlags=3, deterministic="ci").selected_orders)
    res = V.VECM(d, k_ar_diff=1, seasons=4, first_season=1).fit()
    kk(res.det_coef, res.predict(steps=4, alpha=0.1), res.irf(3).irfs, res.var_rep)
    for t in (res.test_normality(), res.test_whiteness(6), res.test_granger_causality(0, 1), res.test_inst_causality(0)):
        kk(t.test_statistic, t.pvalue)


# ---------------------------------------------------------------- tsa: ARIMA and state space
def _fit(m, **kw):
    return m.fit(disp=False, **kw)


def _ss(res):
    ka(res, "params bse llf aic bic hqic")
    kk(res.forecast(4))


def test_arima_fit_methods():
    from statsmodels.tsa.arima.model import ARIMA
    y = arseries(80)
    for method, order in (("statespace", (1, 0, 1)), ("innovations_mle", (1, 0, 1)), ("hannan_rissanen", (1, 0, 1)),
                          ("yule_walker", (2, 0, 0)), ("burg", (2, 0, 0)), ("innovations", (0, 0, 2))):
        res = ARIMA(y, order=order).fit(method=method)
        kk(res.params, res.llf, res.forecast(3))


def test_arima_integrated_seasonal_trend_exog():
    from statsmodels.tsa.arima.model import ARIMA
    y = monthly(arseries(72, season=12, amp=2, trend=0.1))
    _ss(ARIMA(y, order=(1, 1, 0), trend="t", seasonal_order=(1, 0, 0, 12)).fit())
    _ss(ARIMA(y, order=([0, 1], 0, 0), trend="ct").fit(cov_type="robust"))
    x = rng(92).normal(size=(80, 1))
    y = arseries(80) + 2 * x[:, 0]
    res = ARIMA(y, exog=x, order=(1, 0, 0)).fit()
    ka(res, "params bse llf")
    kk(res.forecast(3, exog=x[:3]))
    res = ARIMA(y, exog=x, order=(1, 0, 0)).fit(method="hannan_rissanen")
    kk(res.params, res.bse)


def test_arima_estimators_and_specification():
    from statsmodels.tsa.arima.estimators.yule_walker import yule_walker
    from statsmodels.tsa.arima.estimators.burg import burg
    from statsmodels.tsa.arima.estimators.hannan_rissanen import hannan_rissanen
    from statsmodels.tsa.arima.estimators.durbin_levinson import durbin_levinson
    from statsmodels.tsa.arima.estimators.innovations import innovations, innovations_mle
    from statsmodels.tsa.arima.estimators.gls import gls
    y = arseries(90) - 10
    for out in (yule_walker(y, 2), burg(y, 2), hannan_rissanen(y, 1, 1, unbiased=True), hannan_rissanen(y, [0, 1], 0)):
        p = out[0]
        kk(p.ar_params, p.ma_params, p.sigma2)
    kk([p.ar_params for p in durbin_levinson(y, 3)[0]], [p.ma_params for p in innovations(y, 2)[0]])
    kk(innovations_mle(y, order=(1, 0, 1))[0].params)
    x = rng(93).normal(size=90)
    kk(gls(y + x, exog=x, order=(1, 0, 0), include_constant=True)[0].params)
    from statsmodels.tsa.arima.specification import SARIMAXSpecification
    from statsmodels.tsa.arima.params import SARIMAXParams
    s = SARIMAXSpecification(order=(2, 1, 1), seasonal_order=(1, 0, 1, 4))
    kk(s.max_ar_order, s.max_reduced_ar_order, s.max_reduced_ma_order, s.k_params)
    p = SARIMAXParams(s)
    p.params = [0.5, -0.2, 0.3, 0.4, 0.1, 2.0]
    kk(p.reduced_ar_poly.coef, p.reduced_ma_poly.coef, p.is_stationary, p.is_invertible, p.is_valid)
    c = s.constrain_params(np.array([1.0, -2, 0.5, 3, 0.2, 1.5]))
    kk(c, s.unconstrain_params(c))


def test_innovations_and_statespace_tools():
    from statsmodels.tsa.innovations.arma_innovations import arma_innovations, arma_loglike, arma_loglikeobs, arma_score, arma_scoreobs
    y = arseries(30) - 10
    kk(arma_innovations(y, [0.5], [0.3], sigma2=1.5))
    kk(arma_loglike(y, [0.5, -0.1], [], sigma2=2), arma_loglikeobs(y, [], [0.4, 0.2])[:8])
    kk(arma_score(y, [0.5], [0.3]), arma_scoreobs(y, [0.5])[:5])
    from statsmodels.tsa.statespace import tools as T
    c = T.constrain_stationary_univariate(np.array([2.0, -0.5, 1.5]))
    kk(c, T.unconstrain_stationary_univariate(c), T.companion_matrix([1, -0.5, 0.2]), T.is_invertible([1, -1.1]))
    y = np.arange(20.0) ** 2
    kk(T.diff(y, 2, 1, 4), T.diff(y, 0, 2, 3))
    mats, v = T.constrain_stationary_multivariate(np.array([[1.0, 0.2], [0.1, -2.0]]), np.eye(2))
    kk(mats, v, T.unconstrain_stationary_multivariate(mats, np.eye(2))[0])


def test_sarimax_model_options():
    y = arseries(70, season=4, amp=2, trend=0.1)
    for kw in ({"order": (1, 1, 1), "seasonal_order": (0, 1, 1, 4)},
               {"order": (1, 0, 0), "trend": "ct", "enforce_stationarity": False},
               {"order": (2, 1, 0), "simple_differencing": True},
               {"order": (1, 0, 1), "measurement_error": True, "trend": "c"},
               {"order": (1, 0, 0), "concentrate_scale": True, "trend": [1, 0, 1]},
               {"order": (1, 1, 0), "use_exact_diffuse": True, "enforce_invertibility": False}):
        _ss(_fit(sm.tsa.SARIMAX(y, **kw), maxiter=40))


def test_sarimax_missing_exog_regression_modes():
    y = arseries(70)
    x = rng(94).normal(size=(74, 2))
    y = y + x[:70, 0]
    y[[5, 6, 40]] = np.nan
    res = _fit(sm.tsa.SARIMAX(y, exog=x[:70], order=(1, 0, 0)), maxiter=50)
    ka(res, "params bse llf")
    kk(res.forecast(4, exog=x[70:]), res.fittedvalues[3:9])
    ka(_fit(sm.tsa.SARIMAX(y, exog=x[:70], order=(1, 0, 0), mle_regression=False), maxiter=50), "params llf")
    ka(_fit(sm.tsa.SARIMAX(y, exog=x[:70], order=(1, 0, 0), time_varying_regression=True, mle_regression=False), maxiter=30), "params llf")


def test_sarimax_smoothing_and_news():
    m = sm.tsa.SARIMAX(arseries(60), order=(1, 0, 1), trend="c")
    for ct in ("opg", "oim", "approx", "robust", "robust_oim", "robust_approx"):
        kk(m.smooth([3.0, 0.6, 0.3, 1.0], cov_type=ct).bse)
    res = m.smooth([3.0, 0.6, 0.3, 1.0])
    kk(res.get_prediction(start=50, end=65, dynamic=5).summary_frame(alpha=0.1))
    kk(res.get_prediction(start=55, information_set="smoothed", signal_only=True).predicted_mean)
    y = arseries(60)
    res = sm.tsa.SARIMAX(y[:55], order=(1, 0, 1), trend="c").smooth([4.0, 0.6, 0.3, 1.0])
    upd = res.apply(y[:58])
    news = upd.news(res, impact_date=59)
    kk(news.total_impacts, news.update_impacts, news.weights, news.update_forecasts, news.update_realized)
    d = res.get_smoothed_decomposition(decomposition_of="smoothed_state")
    kk(d[0].iloc[-6:], d[1].iloc[-6:])


def test_statespace_results_append_irf_tests_simulate():
    y = arseries(60)
    res = sm.tsa.SARIMAX(y, order=(1, 0, 0), trend="c").smooth([4.0, 0.6, 1.0])
    for other in (res.append(y[:5]), res.extend(y[:5]), res.apply(y[:30])):
        kk(other.llf, other.forecast(2))
    kk(res.impulse_responses(4), res.impulse_responses(3, orthogonalized=True, cumulative=True))
    kk(res.smoothed_state[:, :5], res.smoother_results.smoothed_state_cov[..., :4])
    kk(res.test_normality("jarquebera"), res.test_heteroskedasticity("breakvar"), res.test_serial_correlation("ljungbox", lags=4))
    kk(res.test_serial_correlation("boxpierce", lags=3), res.info_criteria("aic", method="lutkepohl"))
    kk(res.simulate(6, anchor="end", measurement_shocks=np.zeros(6), state_shocks=np.arange(6.0) / 5, initial_state=[0.5]))


def test_unobserved_components_specs():
    y = arseries(60, season=4, amp=3, trend=0.1)
    for kw in ({"level": "local level"}, {"level": "local linear trend", "seasonal": 4},
               {"level": "smooth trend", "autoregressive": 1}, {"level": "random walk with drift", "cycle": True, "stochastic_cycle": True, "damped_cycle": True},
               {"level": "fixed intercept", "freq_seasonal": [{"period": 4, "harmonics": 2}], "irregular": True}):
        res = _fit(sm.tsa.UnobservedComponents(y, **kw), maxiter=30)
        _ss(res)
        kk(res.level.smoothed[-5:] if res.level is not None else 0)


def test_dynamic_factor_varmax_mq():
    d = _var_data(n=60, k=2)
    res = _fit(sm.tsa.DynamicFactor(d, k_factors=1, factor_order=1), maxiter=20)
    ka(res, "params llf")
    kk(res.forecast(3), res.factors.smoothed[:, -4:], res.coefficients_of_determination)
    for kw in ({"order": (1, 0)}, {"order": (0, 1), "error_cov_type": "diagonal", "trend": "n"}):
        res = _fit(sm.tsa.VARMAX(d, **kw), maxiter=20)
        ka(res, "params llf")
        kk(res.forecast(3), res.impulse_responses(3))
    from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ
    d = _var_data(n=48, k=3)
    d.index = pd.period_range("2000-01", periods=48, freq="M")
    q = pd.DataFrame({"q": rng(95).normal(size=16)}, index=pd.period_range("2000Q1", periods=16, freq="Q"))
    d.iloc[-2:, 0] = np.nan
    res = DynamicFactorMQ(d, endog_quarterly=q, factors=1, factor_orders=1).fit(disp=False, maxiter=8)
    ka(res, "params llf")
    kk(res.forecast(3), res.factors.smoothed.iloc[-4:], res.get_coefficients_of_determination(method="individual"))


def test_statespace_exponential_smoothing():
    from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
    y = arseries(48, season=4, amp=3, trend=0.1)
    for kw in ({}, {"trend": True, "damped_trend": True}, {"trend": True, "seasonal": 4, "initialization_method": "concentrated"},
               {"seasonal": 4, "initialization_method": "heuristic", "concentrate_scale": False}):
        _ss(_fit(ExponentialSmoothing(y, **kw), maxiter=30))


def test_custom_mlemodel_smoother_and_simulation():
    y = arseries(40)
    m = sm.tsa.statespace.MLEModel(y, k_states=1, initialization="approximate_diffuse")
    m["design", 0, 0] = 1
    m["transition", 0, 0] = 1
    m["selection", 0, 0] = 1
    m["state_cov", 0, 0] = 0.5
    m["obs_cov", 0, 0] = 1.0
    res = m.ssm.smooth()
    kk(res.llf_obs, res.smoothed_state, res.smoothed_state_disturbance[:, :6], res.filtered_state_cov[..., -4:], res.kalman_gain[..., -4:])
    sim = m.ssm.simulation_smoother()
    sim.simulate(measurement_disturbance_variates=np.zeros(40), state_disturbance_variates=np.ones(40) * 0.1, initial_state_variates=np.zeros(1))
    kk(sim.simulated_state[:, :8], sim.simulated_measurement_disturbance[:, :5])
    cfa = m.simulation_smoother(method="cfa")
    cfa.simulate(variates=np.zeros((1, 40)))
    kk(cfa.simulated_state[:, :8])


def test_etsmodel_all():
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    y = monthly(arseries(48, season=4, amp=3, trend=0.2) + 10)
    for kw in ({"error": "add"}, {"error": "mul", "trend": "add", "damped_trend": True},
               {"error": "add", "trend": "add", "seasonal": "add", "seasonal_periods": 4},
               {"error": "mul", "trend": "mul", "seasonal": "mul", "seasonal_periods": 4, "initialization_method": "heuristic"}):
        res = ETSModel(y, **kw).fit(disp=False, maxiter=50)
        ka(res, "params llf aic aicc mse sse")
        kk(res.forecast(5), res.states.iloc[-3:])
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    y = monthly(arseries(40) + 5)
    m = ETSModel(y, trend="add", initialization_method="known", initial_level=15, initial_trend=0.1)
    res = m.smooth([0.4, 0.1])
    kk(res.get_prediction(start=35, end=45).summary_frame())
    kk(res.get_prediction(start=38, end=44, dynamic=2, method="simulated", simulate_repetitions=20, random_state=3).summary_frame())
    kk(res.simulate(4, repetitions=3, random_errors=np.arange(12.0).reshape(4, 3) / 10, anchor=10))


def test_exp_smoothing_holtwinters():
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt
    y = arseries(48, season=4, amp=3, trend=0.2) + 10
    for res in (SimpleExpSmoothing(y, initialization_method="estimated").fit(),
                SimpleExpSmoothing(y, initialization_method="heuristic").fit(smoothing_level=0.3, optimized=False),
                Holt(y, exponential=True, initialization_method="estimated").fit(),
                Holt(y, damped_trend=True, initialization_method="legacy-heuristic").fit(damping_trend=0.9)):
        kk(np.round(res.sse, 4), np.round(res.forecast(3), 3), np.round(res.aic, 3), np.round(res.level[-3:], 3), np.round(res.trend[-3:], 3))
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y = arseries(48, season=4, amp=3, trend=0.2) + 10
    for kw, fk in (({"trend": "add", "seasonal": "add"}, {}), ({"trend": "mul", "seasonal": "mul"}, {}),
                   ({"seasonal": "add"}, {"remove_bias": True}), ({"trend": "add", "seasonal": "mul", "use_boxcox": True}, {}),
                   ({"trend": "add", "damped_trend": True, "seasonal": "add", "use_boxcox": 0.5}, {})):
        res = ExponentialSmoothing(y, seasonal_periods=4, initialization_method="estimated", **kw).fit(**fk)
        kk(np.round(res.sse, 4), np.round(res.forecast(6), 3))
    res = ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=4, initialization_method="known",
                               initial_level=12, initial_trend=0.2, initial_seasonal=[0, 3, 0, -3]).fit(
        smoothing_level=0.3, smoothing_trend=0.1, smoothing_seasonal=0.2, optimized=False)
    kk(res.fittedvalues, res.season[-4:], res.bic, res.simulate(4, repetitions=2, random_errors=np.ones((4, 2))))


def test_markov_regression_autoregression_tvtp():
    r = rng(96)
    y = np.concatenate([r.normal(0, 1, 30), r.normal(4, 2, 30), r.normal(0, 1, 30)])
    m = sm.tsa.MarkovRegression(y, k_regimes=2, switching_variance=True)
    res = m.smooth([0.95, 0.05, 0.0, 4.0, 1.0, 4.0])
    ka(res, "llf bse expected_durations")
    kk(res.filtered_marginal_probabilities[25:35], res.smoothed_marginal_probabilities[55:65], res.predict()[:6])
    np.random.seed(8)
    res = m.fit(disp=False, maxiter=20)
    kk(res.params, res.llf)
    res = sm.tsa.MarkovAutoregression(y, k_regimes=2, order=1, switching_ar=False).smooth([0.9, 0.1, 0.0, 4.0, 1.5, 0.3])
    kk(res.llf, res.smoothed_marginal_probabilities[28:34])
    m = sm.tsa.MarkovRegression(y, k_regimes=2, exog_tvtp=np.column_stack([np.ones(90), np.linspace(0, 1, 90)]))
    res = m.smooth([2.0, -2, 0.5, 0.5, 0.0, 4.0, 2.0])
    kk(res.llf, res.regime_transition[..., :3])


# ---------------------------------------------------------------- tools, iolib, base
def test_tools_add_constant_fullrank_pinv():
    from statsmodels.tools import tools as T
    a = np.array([[1.0, 2], [1, 3], [1, 5]])
    kk(T.add_constant(a), T.add_constant(a, has_constant="add", prepend=False), T.add_constant(a[:, 1]))
    f = T.fullrank(np.column_stack([a, a.sum(1)]))
    kk(f @ f.T, T.pinv_extended(a)[1], T.recipr(np.array([0.0, 2, -1])), T.recipr0(np.array([0.0, 2, -1])), T.isestimable([0, 1], a))
    kk(T.nan_dot(np.array([[1, np.nan]]), np.array([[0.0], [1]])))


def test_eval_measures_and_numdiff():
    from statsmodels.tools import eval_measures as E, numdiff as N
    a, b = rng(97).uniform(1, 2, (6, 2)), rng(98).uniform(1, 2, (6, 2))
    for f in (E.mse, E.rmse, E.rmspe, E.maxabs, E.meanabs, E.medianabs, E.bias, E.medianbias, E.vare, E.iqr):
        kk(f(a, b), f(a, b, axis=1))
    kk(E.stde(a, b, ddof=1))
    for f in (E.aic, E.aicc, E.bic, E.hqic):
        kk(f(-20.0, 30, 3))
    for f in (E.aic_sigma, E.aicc_sigma, E.bic_sigma, E.hqic_sigma):
        kk(f(2.0, 30, 3), f(2.0, 30, 3, islog=True))

    def g(p, s=1.0):
        return s * np.sum(np.exp(p) * np.arange(1, len(p) + 1)) + p[0] * p[-1]

    x = np.array([0.1, -0.5, 2.0])
    kk(np.round(N.approx_fprime(x, g), 4), np.round(N.approx_fprime(x, g, centered=True), 6), N.approx_fprime_cs(x, g, args=(2.0,)))
    kk(N.approx_hess_cs(x, g), np.round(N.approx_hess1(x, g), 2), np.round(N.approx_hess2(x, g), 2), np.round(N.approx_hess3(x, g), 2))


def test_linalg_grouputils_sequences_rootfinding():
    from statsmodels.tools import linalg as L, sequences as S, rootfinding as R
    from statsmodels.tools.grouputils import Group, Grouping, combine_indices, group_sums, dummy_sparse
    a = np.array([[4.0, 1], [1, 3]])
    kk(L.stationary_solve(np.array([0.5, 0.2]), np.array([1.0, 2, 3])), L.transf_constraints(np.array([[1.0, 1, 0]])), L.matrix_sqrt(a), L.matrix_sqrt(a, inverse=True), L.logdet_symm(a))
    kk(S.discrepancy(rng(99).uniform(size=(10, 2))), S.primes_from_2_to(40), S.van_der_corput(6), S.halton(3, 5))
    g = Group(np.array([2, 0, 2, 1, 0]))
    kk(g.group_int, g.counts(), g.group_sums(np.arange(5.0)))
    kk(combine_indices(np.array([[1, 0], [0, 1], [1, 0]]))[0], group_sums(np.arange(10.0).reshape(5, 2), np.array([0, 1, 0, 1, 1])), dummy_sparse(np.array([0, 2, 1])).toarray())
    gp = Grouping(pd.MultiIndex.from_product([["a", "b"], [1, 2, 3]], names=["i", "t"]))
    kk(gp.transform_array(np.arange(12.0).reshape(6, 2), lambda x: x - x.mean(), level=0))
    kk(R.brentq_expanding(lambda x: x - 37.0, full_output=True)[0], R.brentq_expanding(lambda x: -x - 5.0, increasing=False), R.brentq_expanding(lambda x: x ** 3 - 2, low=0))


def test_summary_col_and_save_load_remove_data():
    import io
    from statsmodels.iolib.summary2 import summary_col
    d = frame()
    a = smf.ols("y ~ x", d).fit()
    b = smf.ols("y ~ x + C(g)", d).fit()
    s = summary_col([a, b], stars=True, info_dict={"N": lambda r: str(int(r.nobs))})
    kk(s.tables[0].shape, b.summary2().tables[1], len(b.summary().tables[1].data))
    buf = io.BytesIO()
    b.save(buf, remove_data=True)
    buf.seek(0)
    r2 = sm.load(buf)
    kk(r2.params, r2.bse, r2.predict(pd.DataFrame({"x": [1.0], "g": ["b"]})))


def test_generic_likelihood_model():
    from statsmodels.base.model import GenericLikelihoodModel

    class Expo(GenericLikelihoodModel):
        def loglikeobs(self, params):
            lam = np.exp(self.exog @ params)
            return np.log(lam) - lam * self.endog

    r, x, mu = _xpos()
    res = Expo(r.exponential(1 / mu), x).fit(start_params=np.zeros(3), method="bfgs", disp=False)
    ka(res, FIT + " bsejac bsejhj df_modelwc")
    kk(res.t_test(np.eye(3)).effect, res.cov_params())


def test_global_optimizers_and_distributed_model():
    from statsmodels.base.distributed_estimation import DistributedModel
    res = smf.logit("b ~ x", frame()).fit(disp=False)
    for meth, kw in (("basinhopping", {"niter": 2}), ("minimize", {"min_method": "trust-ncg"})):
        np.random.seed(9)
        kk(np.round(res.model.fit(method=meth, disp=False, **kw).params, 4))
    y, x = regdata(n=80)
    kk(DistributedModel(4).fit(((y[i::4], x[i::4]) for i in range(4)), fit_kwds={"alpha": 0.1}).params)


def test_penalized_poisson_and_screening():
    from statsmodels.base._penalties import L2, SCADSmoothed
    from statsmodels.discrete.discrete_model import Poisson
    from statsmodels.base._penalized import PenalizedMixin
    from statsmodels.base._screening import VariableScreening

    class PP(PenalizedMixin, Poisson):
        pass

    r = rng(100)
    x = r.normal(size=(80, 12))
    y = r.poisson(np.exp(0.5 * x[:, 1]))
    for pen in (L2(), SCADSmoothed(0.1, c0=0.05)):
        kk(PP(y, x, penal=pen).fit(method="bfgs", disp=False, trim=False).params)
    m = sm.GLM(y, np.ones((80, 1)), family=sm.families.Poisson())
    s = VariableScreening(m, k_add=2, k_max_add=3).screen_exog(x, maxiter=3)
    kk(s.idx_nonzero, s.results_final.params)
