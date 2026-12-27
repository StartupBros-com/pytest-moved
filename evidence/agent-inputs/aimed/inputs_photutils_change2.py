"""Inputs for photutils, written by an AI agent. No expected answers: pytest-moved keeps what comes back, to compare between versions."""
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




import astropy.units as u

from photutils.profiles import (CurveOfGrowth, EllipticalCurveOfGrowth,
                                EnsquaredCurveOfGrowth, RadialProfile)


def star(shape=(41, 41), xc=20.0, yc=20.0, sig=3.0, amp=100.0, noise=1.0,
         bkg=0.0, seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    data = amp * np.exp(-((xx - xc)**2 + (yy - yc)**2) / (2 * sig**2))
    return data + bkg + rng.normal(0, noise, shape)


def state(p):
    keep(p.radius)
    keep(p.profile)
    keep(p.profile_error)
    keep(p.area)
    keep(p.normalization_value)


def fits(p):
    for fit in (p.gaussian_fit, p.moffat_fit):
        keep(fit.parameters)
    keep(p.gaussian_profile)
    keep(p.moffat_profile)
    keep(p.gaussian_fwhm)
    keep(p.moffat_fwhm)


def data_prof(p):
    keep(p.data_radius)
    keep(p.data_profile)


def test_RadialProfile_normalize_max_then_fits_and_data_profile():
    data = star()
    p = RadialProfile(data, (20, 20), np.arange(0, 13),
                      error=np.ones(data.shape))
    state(p)
    fits(p)
    p.normalize()
    state(p)
    fits(p)
    data_prof(p)
    p.unnormalize()
    state(p)
    fits(p)
    data_prof(p)


def test_RadialProfile_data_profile_read_before_normalize_sum_and_max():
    p = RadialProfile(star(xc=19.6, yc=20.3), (19.6, 20.3), np.arange(0, 11))
    data_prof(p)
    p.normalize(method='sum')
    data_prof(p)
    p.normalize(method='max')
    data_prof(p)
    state(p)
    p.unnormalize()
    data_prof(p)
    state(p)


def test_RadialProfile_normalize_first_then_fits_faint_and_bright_flux():
    for amp in (1e-9, 1e-4, 1e7):
        data = star(amp=amp, noise=amp * 0.02)
        p = RadialProfile(data, (20, 20), np.arange(0, 12))
        p.normalize(method='sum')
        fits(p)
        state(p)


def test_RadialProfile_all_negative_data_normalize_twice():
    data = -star(noise=0.0) - 5.0
    for methods in (('max', 'max'), ('max', 'sum'), ('sum', 'max'),
                    ('sum', 'sum')):
        p = RadialProfile(data, (20, 20), np.arange(0, 8),
                          error=np.ones(data.shape))
        for m in methods:
            p.normalize(method=m)
            state(p)
        data_prof(p)
        p.unnormalize()
        state(p)


def test_CurveOfGrowth_negative_total_normalize_twice():
    data = star(amp=5.0, noise=0.1, bkg=-6.0)
    p = CurveOfGrowth(data, (20, 20), np.arange(1, 12))
    for m in ('max', 'max', 'sum', 'max'):
        p.normalize(method=m)
        state(p)


def test_RadialProfile_data_profile_integer_center_and_radius_on_edge():
    data = star()
    for xy, rmax in (((20, 20), 5), ((20, 20), 10), ((12.0, 25.0), 13),
                     ((20.5, 20), 4.5), ((3, 38), 6), ((20, 20), 20)):
        p = RadialProfile(data, xy, [0, 1, 2, rmax])
        data_prof(p)
        state(p)


def test_RadialProfile_nan_mask_error_partly_off_image():
    data = star(xc=2.0, yc=3.0)
    data[4, 4] = np.nan
    data[2, 6] = np.inf
    err = np.sqrt(np.abs(data))
    err[7, 7] = np.nan
    mask = np.zeros(data.shape, dtype=bool)
    mask[0:3, 0:3] = True
    for method in ('exact', 'center', 'subpixel'):
        p = RadialProfile(data, (2.0, 3.0), np.arange(0, 15), error=err,
                          mask=mask, method=method)
        state(p)
        data_prof(p)
        p.normalize()
        state(p)
        data_prof(p)


def test_CurveOfGrowth_center_off_image_small_radii():
    data = star()
    for xy in ((-6.0, 20.0), (44.0, 44.0), (-100.0, -100.0)):
        p = CurveOfGrowth(data, xy, [1, 3, 5, 8, 12], error=np.ones(data.shape))
        state(p)
        r = RadialProfile(data, xy, [1, 3, 5, 8, 12])
        keep(r.profile)
        keep(r.area)


def test_CurveOfGrowth_center_method_tiny_radii_and_fully_masked_core():
    data = star()
    mask = np.zeros(data.shape, dtype=bool)
    mask[17:24, 17:24] = True
    for method in ('exact', 'center'):
        p = CurveOfGrowth(data, (20.5, 20.5), [0.1, 0.5, 1, 2, 6],
                          mask=mask, method=method)
        state(p)
        p = CurveOfGrowth(data, (20.5, 20.5), [0.1, 0.5, 1, 2, 6],
                          method=method)
        state(p)


def test_CurveOfGrowth_ordinary_ee_and_normalize_with_units():
    data = star() * u.Jy
    p = CurveOfGrowth(data, (20, 20), np.arange(1, 16), error=0.5 * data)
    state(p)
    p.normalize()
    p.normalize(method='sum')
    p.normalize()
    state(p)
    keep(p.calc_ee_at_radius(np.array([2.5, 4.0, 7.3])))
    keep(p.calc_radius_at_ee(np.array([0.3, 0.5, 0.8])))
    p.unnormalize()
    state(p)


def test_RadialProfile_units_data_profile_and_fits_after_normalize():
    data = star() * u.electron
    p = RadialProfile(data, (20, 20), np.arange(0, 12))
    data_prof(p)
    p.normalize()
    data_prof(p)
    state(p)
    fits(p)


def test_EnsquaredCurveOfGrowth_normalize_and_ee():
    data = star(xc=20.3, yc=19.8)
    p = EnsquaredCurveOfGrowth(data, (20.3, 19.8), np.arange(1, 14),
                               error=np.ones(data.shape))
    state(p)
    p.normalize()
    state(p)
    keep(p.calc_ee_at_half_size(np.array([2.5, 6.0])))
    keep(p.calc_half_size_at_ee(np.array([0.4, 0.7])))
    p.unnormalize()
    state(p)


def test_EllipticalCurveOfGrowth_normalize_and_ee():
    data = star()
    p = EllipticalCurveOfGrowth(data, (20, 20), np.arange(1, 14), 0.5,
                                theta=0.6, error=np.ones(data.shape))
    state(p)
    p.normalize(method='sum')
    p.normalize(method='max')
    state(p)
    keep(p.calc_ee_at_radius(np.array([2.5, 6.0])))
    keep(p.calc_radius_at_ee(np.array([0.4, 0.7])))


def test_RadialProfile_broad_source_fits_after_max_normalize():
    data = star(sig=12.0, amp=3000.0, noise=20.0, bkg=200.0)
    p = RadialProfile(data, (20, 20), np.arange(2, 18, 2))
    p.normalize()
    fits(p)
    state(p)
