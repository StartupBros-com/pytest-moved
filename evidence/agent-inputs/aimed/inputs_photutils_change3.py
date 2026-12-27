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




import gc

import astropy.units as u
from astropy.nddata import NDData
from astropy.table import Table

from photutils.psf import (CircularGaussianPRF, CircularGaussianPSF,
                           GaussianPSF, GriddedPSFModel, ImagePSF,
                           IterativePSFPhotometry, MoffatPSF, PSFPhotometry,
                           SourceGrouper)
from photutils.detection import DAOStarFinder


@pytest.fixture(autouse=True)
def _stable_gc():
    gc.collect()
    gc.disable()
    yield
    gc.enable()
    gc.collect()


XY = [(12.3, 14.1), (16.2, 15.4), (31.0, 30.2), (33.8, 27.5), (37.1, 31.9)]
FLUX = [900.0, 500.0, 700.0, 400.0, 250.0]


def scene(model=None, xy=XY, flux=FLUX, noise=0.5, shape=(45, 45), seed=5):
    model = model or CircularGaussianPRF(fwhm=3.2)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    data = rng.normal(0, noise, shape)
    for (x, y), f in zip(xy, flux):
        m = model.copy()
        m.x_0, m.y_0, m.flux = x, y, f
        data += m(xx, yy)
    return data


def init(xy=XY, flux=FLUX, **extra):
    t = Table()
    t['x'] = [p[0] + 0.3 for p in xy]
    t['y'] = [p[1] - 0.25 for p in xy]
    t['flux'] = [f * 0.8 for f in flux]
    for key, value in extra.items():
        t[key] = value
    return t


def run(phot, data, **kwargs):
    res = phot(data, **kwargs)
    for name in res.colnames:
        col = res[name]
        if col.dtype.kind in 'fiub':
            keep(col)
    return res


def grouped(model, **kwargs):
    kwargs.setdefault('grouper', SourceGrouper(min_separation=8))
    return PSFPhotometry(model, (7, 7), **kwargs)


def test_PSFPhotometry_grouped_fixed_fwhm_no_bounds_ordinary():
    data = scene()
    phot = grouped(CircularGaussianPRF(fwhm=3.2))
    run(phot, data, init_params=init(), error=np.full(data.shape, 0.5))
    keep(phot.make_model_image(data.shape))
    keep(phot.make_residual_image(data))


def test_PSFPhotometry_ungrouped_free_fwhm():
    model = CircularGaussianPRF(fwhm=3.0)
    model.fwhm.fixed = False
    run(PSFPhotometry(model, (7, 7)), scene(), init_params=init())


def test_PSFPhotometry_grouped_free_fwhm_default_bounds():
    for cls in (CircularGaussianPRF, CircularGaussianPSF):
        model = cls(fwhm=4.5)
        model.fwhm.fixed = False
        data = scene()
        phot = grouped(model)
        run(phot, data, init_params=init())
        keep(phot.make_model_image(data.shape))


def test_PSFPhotometry_grouped_flux_bounds_active():
    model = CircularGaussianPRF(fwhm=3.2)
    model.flux.bounds = (300.0, 600.0)
    data = scene()
    phot = grouped(model)
    run(phot, data, init_params=init(flux=[500, 500, 500, 400, 350]),
        error=np.full(data.shape, 0.5))
    keep(phot.make_model_image(data.shape))


def test_PSFPhotometry_grouped_nonnegative_flux_bound_on_absent_source():
    model = CircularGaussianPRF(fwhm=3.2)
    model.flux.bounds = (0.0, None)
    data = scene(flux=[900, -200, 700, 0, -50], noise=1.0)
    run(grouped(model), data, init_params=init(flux=[900, 100, 700, 100, 50]))


def test_PSFPhotometry_grouped_xy_model_bounds_and_xy_bounds_flags():
    model = CircularGaussianPRF(fwhm=3.2)
    model.flux.bounds = (0.0, 650.0)
    data = scene()
    run(grouped(model, xy_bounds=0.2), data, init_params=init())
    run(grouped(model, xy_bounds=(2.0, None)), data, init_params=init())


def test_PSFPhotometry_grouped_free_GaussianPSF_and_Moffat_shapes():
    model = GaussianPSF(x_fwhm=3.5, y_fwhm=3.0)
    model.x_fwhm.fixed = False
    model.y_fwhm.fixed = False
    run(grouped(model), scene(), init_params=init())
    moffat = MoffatPSF(alpha=3.0, beta=2.5)
    moffat.alpha.fixed = False
    moffat.beta.fixed = False
    truth = MoffatPSF(alpha=2.6, beta=3.0)
    run(grouped(moffat), scene(model=truth), init_params=init())


def test_PSFPhotometry_two_grouped_GaussianPSFs_different_free_fwhm():
    data = scene(model=GaussianPSF(x_fwhm=4.0, y_fwhm=2.8))
    for free in ('x_fwhm', 'y_fwhm'):
        model = GaussianPSF(x_fwhm=3.3, y_fwhm=3.3)
        getattr(model, free).fixed = False
        phot = grouped(model)
        run(phot, data, init_params=init())
        if free == 'x_fwhm':
            first = phot  # keep the first instance alive


def image_psf(sigma):
    yy, xx = np.mgrid[-10:11, -10:11] / 1.0
    psf = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return ImagePSF(psf / psf.sum())


def test_PSFPhotometry_two_grouped_ImagePSFs_with_different_data():
    data = scene()
    first = grouped(image_psf(2.4))
    run(first, data, init_params=init())
    second = grouped(image_psf(1.36))
    run(second, data, init_params=init())
    keep(second.make_model_image(data.shape))


def test_PSFPhotometry_two_grouped_GriddedPSFModels():
    def gridded(sigma):
        yy, xx = np.mgrid[-12:13, -12:13] / 2.0
        planes = []
        for i in range(4):
            psf = np.exp(-(xx**2 + yy**2) / (2 * (sigma + 0.1 * i)**2))
            planes.append(psf / psf.sum() * 4)
        meta = {'grid_xypos': [(0, 0), (44, 0), (0, 44), (44, 44)],
                'oversampling': 2}
        return GriddedPSFModel(NDData(np.array(planes), meta=meta))

    data = scene()
    first = grouped(gridded(2.0))
    run(first, data, init_params=init())
    second = grouped(gridded(1.36))
    run(second, data, init_params=init())


def test_PSFPhotometry_unit_columns_in_plain_Table_unitless_data():
    data = scene()
    table = init()
    table['flux'].unit = u.mJy
    run(grouped(CircularGaussianPRF(fwhm=3.2)), data, init_params=table)


def test_PSFPhotometry_local_bkg_column_grouped():
    data = scene() + 20.0
    run(grouped(CircularGaussianPRF(fwhm=3.2)), data,
        init_params=init(local_bkg=[20, 20, 19, 21, 20]))


def test_IterativePSFPhotometry_grouped_free_fwhm():
    model = CircularGaussianPRF(fwhm=3.6)
    model.fwhm.fixed = False
    data = scene(noise=0.3)
    phot = IterativePSFPhotometry(model, (7, 7),
                                  DAOStarFinder(3.0, 3.0),
                                  grouper=SourceGrouper(8), mode='all',
                                  aperture_radius=4, maxiters=2)
    run(phot, data)
    keep(phot.make_model_image(data.shape))
