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
from astropy.io import fits
from astropy.modeling.fitting import TRFLSQFitter
from astropy.nddata import NDData
from astropy.table import QTable

from photutils.datasets import make_model_image
from photutils.psf import (AiryDiskPSF, CircularGaussianPRF,
                           CircularGaussianPSF, CircularGaussianSigmaPRF,
                           GaussianPRF, GaussianPSF, GriddedPSFModel, ImagePSF,
                           MoffatPSF, PSFPhotometry, STDPSFGrid,
                           stdpsf_reader, webbpsf_reader)


def params():
    return QTable({'x_0': [15.2, 28.7], 'y_0': [16.6, 29.1],
                   'flux': [100.0, 250.0]})


@pytest.mark.parametrize('cls', [GaussianPSF, GaussianPRF])
def test_Gaussian_bounding_box_and_make_model_image_rotated(cls):
    for theta in (0.0, 30.0, 90.0, 137.0, -45.0, 180.0, 1.2):
        model = cls(flux=100, x_0=20.3, y_0=19.6, x_fwhm=9.0, y_fwhm=2.0,
                    theta=theta)
        keep(model.bounding_box.bounding_box())
        keep(make_model_image((45, 45), model, params()))


def test_Gaussian_bounding_box_theta_quantity():
    for cls in (GaussianPSF, GaussianPRF):
        model = cls(x_0=20, y_0=20, x_fwhm=9.0, y_fwhm=2.0,
                    theta=30 * u.deg)
        keep(model.bounding_box.bounding_box())


def test_PSFPhotometry_rotated_GaussianPRF_model_and_residual_image():
    yy, xx = np.mgrid[:41, :41]
    truth = GaussianPRF(flux=500, x_0=20.2, y_0=19.7, x_fwhm=7.0,
                        y_fwhm=2.5, theta=70)
    rng = np.random.default_rng(2)
    data = truth(xx, yy) + rng.normal(0, 0.05, xx.shape)
    phot = PSFPhotometry(GaussianPRF(x_fwhm=7.0, y_fwhm=2.5, theta=70),
                         (11, 11), aperture_radius=5)
    tbl = phot(data, init_params=QTable(
        {'x': [20.0], 'y': [20.0]}))
    keep(tbl['flux_fit'])
    keep(tbl['x_fit'])
    keep(phot.make_model_image(data.shape))
    keep(phot.make_residual_image(data))


def test_GaussianPSF_fit_deriv_at_zero_tiny_and_ordinary_flux():
    yy, xx = np.mgrid[:7, :7].astype(float)
    for flux in (0.0, 1e-320, 1.0, 1234.567, -3.3):
        derivs = GaussianPSF.fit_deriv(xx, yy, flux, 3.2, 2.9, 3.0, 2.0,
                                       25.0)
        for d in derivs:
            keep(d)


def test_GaussianPSF_TRF_fit_starting_at_zero_flux():
    yy, xx = np.mgrid[:11, :11].astype(float)
    data = GaussianPSF(flux=50, x_0=5.3, y_0=4.8, x_fwhm=3.0,
                       y_fwhm=2.0, theta=20)(xx, yy)
    for flux0 in (1.0, 40.0):
        init = GaussianPSF(flux=flux0, x_0=5, y_0=5, x_fwhm=3.0, y_fwhm=2.0,
                           theta=20)
        fit = TRFLSQFitter()(init, xx, yy, data)
        keep(fit.parameters)


def test_MoffatPSF_beta_bounds_and_fit_of_very_broad_wings():
    keep(MoffatPSF().beta.bounds)
    yy, xx = np.mgrid[:15, :15].astype(float)
    data = 10.0 / (1 + ((xx - 7)**2 + (yy - 7)**2) / 4.0)**0.8
    model = MoffatPSF(flux=100, x_0=7, y_0=7, alpha=2.0, beta=1.5)
    model.beta.fixed = False
    fit = TRFLSQFitter()(model, xx, yy, data)
    keep(fit.parameters)


def test_AiryDiskPSF_with_nan_and_inf_coordinates():
    model = AiryDiskPSF(flux=10, x_0=1, y_0=1, radius=3)
    x = np.array([0.0, 1.0, np.nan, 4.0, 2.0])
    y = np.array([0.0, 1.0, 1.0, np.nan, 2.0])
    keep(model(x, y))
    keep(model.evaluate(np.nan, 1.0, 10.0, 1.0, 1.0, 3.0))
    keep(AiryDiskPSF(flux=10, x_0=np.nan, radius=3)(x, y))


def test_ordinary_evaluate_of_functional_models():
    yy, xx = np.mgrid[:9, :9].astype(float)
    at = {'flux': 10, 'x_0': 4.1, 'y_0': 3.9}
    for model in (GaussianPSF(**at, x_fwhm=3, y_fwhm=2, theta=33),
                  CircularGaussianPSF(**at, fwhm=3),
                  GaussianPRF(**at, x_fwhm=3, y_fwhm=2, theta=33),
                  CircularGaussianPRF(**at, fwhm=3),
                  CircularGaussianSigmaPRF(**at, sigma=1.3),
                  MoffatPSF(**at, alpha=2, beta=2.5),
                  AiryDiskPSF(**at, radius=3)):
        keep(model(xx, yy))
        keep(model.bounding_box.bounding_box())


def planes(n=4):
    yy, xx = np.mgrid[-10:11, -10:11] / 2.0
    out = []
    for i in range(n):
        psf = np.exp(-(xx**2 + yy**2) / (2 * (1.2 + 0.2 * i)**2))
        out.append(psf / psf.sum() * 4)
    return np.array(out)


POS = [(0, 0), (40, 0), (0, 40), (40, 40)]


def gridded(data=None, pos=POS, **extra):
    meta = {'grid_xypos': pos, 'oversampling': 2, **extra}
    return GriddedPSFModel(NDData(planes() if data is None else data,
                                  meta=meta))


def test_GriddedPSFModel_copy_then_set_oversampling():
    model = gridded()
    other = model.copy()
    other.oversampling = 4
    keep(model.oversampling)
    keep(model.meta['oversampling'])
    keep(other.meta['oversampling'])


def test_GriddedPSFModel_stale_grid_shape_in_meta():
    model = gridded(grid_shape=(7, 9))
    keep(model.grid_shape)
    keep(model.meta.get('grid_shape', (-1, -1)))


def test_GriddedPSFModel_duplicate_grid_position():
    model = gridded(data=planes(5), pos=POS + [(0, 0)])
    yy, xx = np.mgrid[:21, :21].astype(float)
    for x0, y0 in ((10.0, 10.0), (1.0, 1.0), (30.0, 35.0)):
        keep(model.evaluate(xx, yy, 100.0, x0, y0))
    keep(model.grid_shape)


def test_GriddedPSFModel_and_ImagePSF_evaluate_scalar_and_array():
    for model in (gridded(), ImagePSF(planes(1)[0], oversampling=2),
                  ImagePSF(planes(1)[0], oversampling=2, fill_value=None)):
        keep(model(10.0, 11.0))
        keep(model(np.array([1.0, 30.0]), np.array([2.0, 3.0])))
        value = model.evaluate(np.float64(10.5), np.float64(11.0), 5.0,
                               10.0, 10.0)
        keep(value)
        keep(np.ndim(value))


def test_webbpsf_reader_and_GriddedPSFModel_read(tmp_path):
    hdu = fits.PrimaryHDU(planes())
    for i, (x, y) in enumerate(POS):
        hdu.header[f'DET_YX{i}'] = f'({y}, {x})'
    hdu.header['OVERSAMP'] = 2
    path = str(tmp_path / 'webbpsf.fits')
    hdu.writeto(path)
    for model in (webbpsf_reader(path), GriddedPSFModel.read(path)):
        keep(model.data)
        keep(model.grid_xypos)
        keep(model.oversampling)


def test_stdpsf_reader_and_STDPSFGrid(tmp_path):
    hdu = fits.PrimaryHDU(planes())
    hdu.header['NXPSFS'] = 2
    hdu.header['NYPSFS'] = 2
    for i, v in enumerate((1, 41), start=1):
        hdu.header[f'IPSFX{i:02d}'] = v
        hdu.header[f'JPSFY{i:02d}'] = v
    path = str(tmp_path / 'STDPSF_NRCA1_F150W.fits')
    hdu.writeto(path)
    for model in (stdpsf_reader(path), GriddedPSFModel.read(path),
                  STDPSFGrid(path)):
        keep(model.data)
        keep(model.grid_xypos)
        keep(model.oversampling)
