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
from astropy.modeling.fitting import LMLSQFitter, TRFLSQFitter
from astropy.nddata import NDData
from astropy.table import QTable

from photutils.psf import (AiryDiskPSF, CircularGaussianPSF,
                           CircularGaussianSigmaPRF, GriddedPSFModel, ImagePSF,
                           PSFPhotometry, SourceGrouper, STDPSFGrid,
                           webbpsf_reader)


def stars(fwhm=3.0, noise=0.3, seed=4):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:31, :31].astype(float)
    data = rng.normal(0, noise, xx.shape)
    for x, y, f in ((9.3, 10.2, 300.0), (20.6, 19.4, 500.0)):
        data += CircularGaussianPSF(flux=f, x_0=x, y_0=y, fwhm=fwhm)(xx, yy)
    return data


def test_CircularGaussianPSF_fit_deriv():
    yy, xx = np.mgrid[:7, :7].astype(float)
    for flux, fwhm in ((1.0, 1.0), (100.0, 2.7), (0.0, 3.0), (-5.0, 6.0)):
        for d in CircularGaussianPSF.fit_deriv(xx, yy, flux, 3.2, 2.9, fwhm):
            keep(d)


def test_CircularGaussianPSF_free_fwhm_TRF_and_LM_fits():
    data = stars(fwhm=3.4)[2:19, 2:19]
    yy, xx = np.mgrid[:17, :17].astype(float)
    for fitter in (TRFLSQFitter(), LMLSQFitter()):
        for fwhm0 in (1.5, 6.0):
            model = CircularGaussianPSF(flux=200, x_0=7, y_0=8, fwhm=fwhm0)
            model.fwhm.fixed = False
            fit = fitter(model, xx, yy, data, maxiter=200)
            keep(fit.parameters)
            keep(fitter.fit_info['param_cov'])


def test_PSFPhotometry_free_fwhm_CircularGaussianPSF_errors():
    data = stars(fwhm=3.4)
    model = CircularGaussianPSF(fwhm=2.2)
    model.fwhm.fixed = False
    phot = PSFPhotometry(model, (9, 9), aperture_radius=4)
    tbl = phot(data, init_params=QTable({'x': [9.0, 21.0],
                                         'y': [10.0, 19.0]}),
               error=np.full(data.shape, 0.3))
    for name in ('x_fit', 'y_fit', 'flux_fit', 'fwhm_fit', 'x_err',
                 'flux_err', 'fwhm_err', 'qfit', 'cfit'):
        keep(tbl[name])


def test_AiryDiskPSF_float32_and_float64_coordinates():
    model = AiryDiskPSF(flux=100.0, x_0=4.3, y_0=3.7, radius=2.5)
    yy, xx = np.mgrid[:9, :9]
    keep(model(xx.astype(np.float32), yy.astype(np.float32)))
    keep(model(xx, yy))
    keep(model.fwhm)
    keep(model.evaluate(np.float32(1.5), np.float32(2.5), 100.0, 4.3, 3.7,
                        2.5))


def test_CircularGaussianSigmaPRF_plain_and_quantity_evaluate():
    yy, xx = np.mgrid[:9, :9].astype(float)
    model = CircularGaussianSigmaPRF(flux=10, x_0=4.1, y_0=3.9, sigma=1.3)
    keep(model(xx, yy))
    qmodel = CircularGaussianSigmaPRF(flux=10 * u.Jy, x_0=4.1 * u.pix,
                                      y_0=3.9 * u.pix, sigma=1.3 * u.pix)
    keep(qmodel(xx * u.pix, yy * u.pix).value)


@pytest.mark.parametrize('sep', [0.0, -5.0, np.inf, np.nan, 12.0])
def test_SourceGrouper_min_separation(sep):
    x = np.array([1.0, 1.0, 5.0, 30.0, 33.0])
    y = np.array([1.0, 1.0, 1.0, 30.0, 30.0])
    keep(SourceGrouper(sep)(x, y))


def psf_image(sigma, shape=(17, 17)):
    yy, xx = np.indices(shape).astype(float)
    xx -= (shape[1] - 1) / 2
    yy -= (shape[0] - 1) / 2
    psf = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return psf / psf.sum()


def test_ImagePSF_replace_data_after_evaluation():
    yy, xx = np.mgrid[:17, :17]
    model = ImagePSF(psf_image(2.0), x_0=8.2, y_0=7.7, flux=100)
    keep(model(xx, yy))
    model.data = psf_image(3.5)
    keep(model(xx, yy))
    model.data = psf_image(1.2, shape=(21, 19))
    keep(model(xx, yy))
    other = model.copy()
    other.data = psf_image(4.0, shape=(21, 19))
    keep(other(xx, yy))


def test_ImagePSF_set_oversampling_and_data_after_construction():
    yy, xx = np.mgrid[:17, :17]
    model = ImagePSF(psf_image(2.0), x_0=8, y_0=8)
    model.oversampling = (1.5, 2.5)
    keep(model.oversampling)
    keep(model(xx, yy))
    model.oversampling = np.array([2, 3])
    keep(model.oversampling)
    keep(model.bounding_box.bounding_box())
    bad = psf_image(2.0)
    bad[0, 0] = np.nan
    model.data = bad
    keep(model(xx, yy))


def planes(n=4, ny=11, nx=13):
    return np.array([psf_image(1.0 + 0.3 * i, (ny, nx)) for i in range(n)])


def gridded(n=4, pos=((0, 0), (40, 0), (0, 40), (40, 40))):
    meta = {'grid_xypos': list(pos), 'oversampling': 1}
    return GriddedPSFModel(NDData(planes(n), meta=meta))


def test_GriddedPSFModel_origin_and_evaluate():
    yy, xx = np.mgrid[:25, :25]
    for model in (gridded(), gridded(1, pos=[(3, 3)])):
        keep(model.origin)
        model.x_0, model.y_0, model.flux = 12.3, 11.6, 50.0
        keep(model(xx, yy))
        keep(model.bounding_box.bounding_box())


def write_webbpsf(path, yx, order=None):
    hdu = fits.PrimaryHDU(planes(len(yx)))
    for i in order or range(len(yx)):
        hdu.header[f'DET_YX{i}'] = f'({yx[i][0]}, {yx[i][1]})'
    hdu.header['OVERSAMP'] = 1
    hdu.writeto(path)


def check_grid(model):
    keep(model.grid_xypos)
    keep(model.data)
    yy, xx = np.mgrid[:25, :25]
    for x0, y0 in ((5.0, 30.0), (30.0, 5.0), (12.0, 12.0)):
        keep(model.evaluate(xx + x0 - 12, yy + y0 - 12, 100.0, x0, y0))


def test_webbpsf_reader_non_square_detector_positions(tmp_path):
    path = str(tmp_path / 'webbpsf.fits')
    write_webbpsf(path, [(0, 0), (0, 100), (40, 0), (40, 100)])
    check_grid(webbpsf_reader(path))
    check_grid(GriddedPSFModel.read(path))


def test_webbpsf_reader_header_keys_out_of_order(tmp_path):
    path = str(tmp_path / 'webbpsf.fits')
    write_webbpsf(path, [(0, 0), (0, 40), (40, 0), (40, 40)],
                  order=[2, 0, 3, 1])
    check_grid(webbpsf_reader(path))


def test_STDPSFGrid_read(tmp_path):
    hdu = fits.PrimaryHDU(planes(6))
    hdu.header['NXPSFS'] = 3
    hdu.header['NYPSFS'] = 2
    for i, v in enumerate((1, 21, 41), start=1):
        hdu.header[f'IPSFX{i:02d}'] = v
    for i, v in enumerate((1, 101), start=1):
        hdu.header[f'JPSFY{i:02d}'] = v
    path = str(tmp_path / 'STDPSF_NRCA1_F150W.fits')
    hdu.writeto(path)
    model = STDPSFGrid(path)
    keep(model.data)
    keep(model.grid_xypos)
    keep(model.oversampling)
