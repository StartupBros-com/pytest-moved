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




# ---------------------------------------------------------------- helpers
import functools
import inspect

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.modeling.models import Gaussian2D, Moffat2D
from astropy.nddata import NDData, StdDevUncertainty
from astropy.stats import SigmaClip
from astropy.table import QTable, Table

import photutils.aperture as ap
import photutils.background as bk
import photutils.centroids as ce
import photutils.datasets as ds
import photutils.detection as det
import photutils.geometry as geo
import photutils.isophote as iso
import photutils.morphology as mo
import photutils.profiles as pr
import photutils.psf as psf
import photutils.psf_matching as pm
import photutils.segmentation as sg
import photutils.utils as ut


def each(names, values):
    """Run every case inside one test, so the file stays at 150 tests or fewer."""
    names = names.split(',')

    def deco(func):
        sig = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(**fixtures):
            for value in values:
                case = value if len(names) > 1 else (value,)
                func(**dict(zip(names, case)), **fixtures)

        wrapper.__signature__ = sig.replace(
            parameters=[p for n, p in sig.parameters.items() if n not in names])
        return wrapper
    return deco


def kt(obj, cols=None):
    """Keep every numeric thing in a table or a list of columns."""
    names = cols or obj.colnames
    for name in names:
        kv(obj[name])


def kv(val):
    if val is None:
        keep(np.nan)
    elif isinstance(val, SkyCoord):
        sph = val.spherical
        keep(sph.lon.deg)
        keep(sph.lat.deg)
    elif isinstance(val, str):
        return
    elif isinstance(val, np.ndarray) and val.dtype.kind in 'SU':
        return
    elif isinstance(val, np.ma.MaskedArray) and val.dtype.kind in 'iub':
        keep(val.astype(float))
    elif isinstance(val, dict):
        kv(list(val.items()))
    elif isinstance(val, (list, tuple)):
        for item in val:
            kv(item)
    elif isinstance(val, np.ndarray) and val.dtype == object:
        for item in val:
            kv(item)
    elif isinstance(val, slice):
        keep([val.start, val.stop])
    elif isinstance(val, ap.BoundingBox):
        keep([val.ixmin, val.ixmax, val.iymin, val.iymax])
    elif isinstance(val, ap.Aperture):
        for name in val._params:
            kv(getattr(val, name))
    else:
        keep(val)


def star_image(shape=(51, 61), stars=((100, 15.3, 14.8, 2.0), (60, 42.6, 33.2, 2.0),
                                      (30, 30.1, 40.7, 2.0)), noise=0.5, seed=1):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    img = np.zeros(shape)
    for amp, x0, y0, sig in stars:
        img += amp * np.exp(-((xx - x0)**2 + (yy - y0)**2) / (2 * sig**2))
    return img + np.random.default_rng(seed).normal(0, noise, shape)


def blob(shape=(25, 27), x=12.4, y=11.7, sx=3.0, sy=2.0, theta=0.6, amp=50.0, noise=0.0):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    img = Gaussian2D(amp, x, y, sx, sy, theta)(xx, yy)
    if noise:
        img = img + np.random.default_rng(3).normal(0, noise, shape)
    return img


def blended():
    img = star_image((50, 50), ((100, 20, 25, 3), (60, 29, 25, 3), (40, 8, 8, 2),
                                (25, 42, 40, 2.5)), noise=0.3)
    return img, sg.detect_sources(img, 3.0, 5)


# ---------------------------------------------------------------- geometry
@each('use_exact,sub', [(1, 1), (0, 1), (0, 4)])
def test_circular_overlap_grid(use_exact, sub):
    keep(geo.circular_overlap_grid(-3.3, 2.7, -2.5, 3.5, 6, 6, 2.2, use_exact, sub))


@each('use_exact,sub', [(1, 1), (0, 3)])
def test_elliptical_and_rectangular_overlap_grid(use_exact, sub):
    keep(geo.elliptical_overlap_grid(-3, 3, -3, 3, 7, 5, 2.8, 0.9, 1.1, use_exact, sub))
    keep(geo.rectangular_overlap_grid(-3, 3, -3, 3, 7, 5, 4.1, 1.7, 0.4, 0, sub))


# ---------------------------------------------------------------- aperture
def test_bounding_box_from_float_union_intersection_slices():
    a = ap.BoundingBox.from_float(1.2, 6.5, -2.5, 3.5)
    b = ap.BoundingBox(4, 10, 2, 9)
    for box in (a, b, a.union(b), a.intersection(b)):
        kv(box)
        kv([box.center, box.shape, box.extent])
    kv(a.get_overlap_slices((5, 5)))
    kv(ap.BoundingBox(20, 30, 20, 30).get_overlap_slices((5, 5)))
    kv(a.intersection(ap.BoundingBox(50, 60, 50, 60)))
    kv(a.to_aperture())


@each('method,sub', [('exact', 5), ('center', 5), ('subpixel', 3)])
def test_circular_aperture_do_photometry_methods(method, sub):
    data = star_image()
    aper = ap.CircularAperture([(15.3, 14.8), (0.2, 50.1), (200, 200)], r=4.3)
    keep(aper.do_photometry(data, error=np.sqrt(np.abs(data)), method=method, subpixels=sub))
    keep(aper.area)
    keep(aper.area_overlap(data, method=method, subpixels=sub))


def test_circular_annulus_photometry_with_mask_and_nan():
    data = star_image()
    data[14, 20] = np.nan
    data[15, 21] = np.inf
    mask = np.zeros(data.shape, bool)
    mask[10:13, :] = True
    aper = ap.CircularAnnulus((15.3, 14.8), 3, 7)
    keep(aper.do_photometry(data, mask=mask)[0])
    keep(aper.area_overlap(data, mask=mask))


@each('cls,args', [
    ('EllipticalAperture', (6, 3, 0.7)),
    ('EllipticalAnnulus', (3, 7, 5, None, 1.1)),
    ('EllipticalAnnulus', (3, 7, 5, 1.0, -0.4)),
    ('RectangularAperture', (7, 3, 0.5)),
    ('RectangularAnnulus', (3, 8, 6, None, 2.0)),
    ('RectangularAnnulus', (3, 8, 6, 1.5, 0.3)),
])
def test_shaped_aperture_photometry(cls, args):
    data = star_image()
    aper = getattr(ap, cls)([(15.3, 14.8), (42.6, 33.2)], *args)
    keep(aper.area)
    kv(aper.bbox)
    for method in ('exact', 'subpixel', 'center'):
        keep(aper.do_photometry(data, method=method)[0])


def test_aperture_to_mask_cutout_multiply_values():
    data = star_image()
    m = ap.EllipticalAperture((1.5, 2.5), 4, 2, theta=30 * u.deg).to_mask()
    keep(m.data)
    kv(m.bbox)
    keep(m.to_image(data.shape))
    keep(m.cutout(data, fill_value=-1))
    keep(m.multiply(data, fill_value=-7))
    keep(m.get_values(data))
    keep(m.get_values(data, mask=data < 0))
    kv(m.get_overlap_slices(data.shape))


def test_aperture_mask_no_overlap_and_int_data():
    data = np.arange(100).reshape(10, 10)
    m = ap.CircularAperture((40, 40), 2).to_mask(method='center')
    kv(m.to_image(data.shape))
    kv(m.cutout(data))
    kv(m.multiply(data))
    keep(m.get_values(data))
    m2 = ap.RectangularAperture((0, 0), 4, 4).to_mask()
    keep(m2.cutout(data, copy=True))


def test_aperture_photometry_multiple_apertures_units():
    data = star_image() * u.Jy
    error = np.ones(data.shape) * u.Jy
    apers = [ap.CircularAperture([(15.3, 14.8), (42.6, 33.2)], r) for r in (2, 5)]
    kt(ap.aperture_photometry(data, apers, error=error))


def test_aperture_photometry_nddata_uncertainty_mask():
    data = star_image()
    mask = data > 50
    nd = NDData(data, uncertainty=StdDevUncertainty(np.full(data.shape, 0.5)), mask=mask,
                unit='adu')
    kt(ap.aperture_photometry(nd, ap.CircularAperture((15.3, 14.8), 5), method='subpixel'))


def test_aperture_photometry_sky_aperture_with_wcs():
    data = star_image()
    wcs = ds.make_wcs(data.shape)
    sky = ap.CircularAperture([(15.3, 14.8), (42.6, 33.2)], 4).to_sky(wcs)
    kt(ap.aperture_photometry(data, sky, wcs=wcs))


@each('galactic', [False, True])
def test_pixel_to_sky_and_back_all_shapes(galactic):
    wcs = ds.make_wcs((51, 61), galactic=galactic)
    pos = [(15.3, 14.8), (42.6, 33.2)]
    for aper in (ap.CircularAperture(pos, 3), ap.CircularAnnulus(pos, 3, 5),
                 ap.EllipticalAperture(pos, 5, 2, 0.4), ap.EllipticalAnnulus(pos, 2, 5, 3, theta=0.4),
                 ap.RectangularAperture(pos, 5, 2, 0.4),
                 ap.RectangularAnnulus(pos, 2, 5, 3, theta=0.4)):
        sky = aper.to_sky(wcs)
        kv(sky)
        kv(sky.to_pixel(wcs))


def test_sky_apertures_to_pixel_with_gwcs_and_anisotropic_wcs():
    from astropy.wcs import WCS
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = [30, 60]
    wcs.wcs.crpix = [20, 20]
    wcs.wcs.cd = [[-1e-4, 3e-5], [2e-5, 2e-4]]
    pos = SkyCoord([30.001, 29.999], [60.0005, 59.999], unit='deg')
    gw = ds.make_gwcs((51, 61))
    for w, pos in ((wcs, pos), (gw, gw.pixel_to_world([10.0, 30.0], [20.0, 40.0]))):
        kv(ap.SkyEllipticalAperture(pos, 2 * u.arcsec, 1 * u.arcsec, 20 * u.deg).to_pixel(w))
        kv(ap.SkyRectangularAnnulus(pos, 1 * u.arcsec, 3 * u.arcsec, 2 * u.arcsec).to_pixel(w))
        kv(ap.SkyCircularAnnulus(pos, 1 * u.arcsec, 2 * u.arcsec).to_pixel(w))


def test_aperture_region_roundtrip():
    for aper in (ap.CircularAperture((3, 4), 2), ap.CircularAnnulus((3, 4), 2, 3),
                 ap.EllipticalAperture((3, 4), 3, 2, 0.3),
                 ap.RectangularAnnulus((3, 4), 2, 4, 3, theta=0.3)):
        region = ap.aperture_to_region(aper)
        kv(ap.region_to_aperture(region))


def test_sky_aperture_region_roundtrip():
    pos = SkyCoord(10, 20, unit='deg')
    for aper in (ap.SkyCircularAperture(pos, 3 * u.arcsec),
                 ap.SkyEllipticalAnnulus(pos, 1 * u.arcsec, 3 * u.arcsec, 2 * u.arcsec),
                 ap.SkyRectangularAperture(pos, 3 * u.arcsec, 2 * u.arcsec, 15 * u.deg)):
        kv(ap.region_to_aperture(ap.aperture_to_region(aper)))


def test_aperture_indexing_copy_len():
    aper = ap.EllipticalAperture([(1, 2), (3, 4), (5, 6)], 3, 2)
    kv(aper[1])
    kv(aper[1:])
    kv(aper.copy())
    keep(len(aper))
    keep(aper == aper.copy())
    keep(aper[0] == aper[1])


STAT_COLS = ['id', 'xcentroid', 'ycentroid', 'sum', 'sum_err', 'min', 'max', 'mean', 'median',
             'mode', 'std', 'mad_std', 'var', 'biweight_location', 'biweight_midvariance',
             'fwhm', 'semimajor_sigma', 'semiminor_sigma', 'orientation', 'eccentricity',
             'elongation', 'ellipticity', 'cxx', 'cyy', 'cxy', 'gini', 'sum_aper_area',
             'center_aper_area', 'covar_sigx2', 'covar_sigxy', 'covar_sigy2']


def stats_dump(st, cols=STAT_COLS):
    for name in cols:
        kv(getattr(st, name))


def test_aperture_stats_all_columns_with_error():
    data = star_image()
    st = ap.ApertureStats(data, ap.CircularAperture([(15.3, 14.8), (42.6, 33.2)], 6),
                          error=np.sqrt(np.abs(data) + 1))
    stats_dump(st)


def test_aperture_stats_sigma_clip_local_bkg_center_sum():
    data = star_image() + 10
    data[15, 18] = 1000
    st = ap.ApertureStats(data, ap.CircularAperture([(15.3, 14.8), (30.1, 40.7)], 6),
                          sigma_clip=SigmaClip(3.0), local_bkg=[10, 9.5], sum_method='center')
    stats_dump(st)


def test_aperture_stats_off_image_and_edge_sources():
    data = star_image()
    st = ap.ApertureStats(data, ap.CircularAperture([(0.0, 0.0), (500, 500)], 5),
                          sum_method='subpixel', subpixels=3)
    stats_dump(st)
    kv(st.bbox_xmin)
    kv(st.moments)
    kv(st.covariance_eigvals)


def test_aperture_stats_scalar_annulus_units_wcs():
    data = (star_image() + 5) * u.nJy
    wcs = ds.make_wcs(data.shape)
    st = ap.ApertureStats(data, ap.CircularAnnulus((15.3, 14.8), 4, 9), wcs=wcs,
                          local_bkg=5 * u.nJy)
    stats_dump(st)
    kv(st.sky_centroid)
    kv(st.inertia_tensor)


def test_aperture_stats_negative_data_and_single_pixel():
    data = -np.abs(star_image())
    st = ap.ApertureStats(data, ap.CircularAperture((15, 15), 3))
    stats_dump(st)
    st = ap.ApertureStats(data, ap.RectangularAperture((15, 15), 1, 1))
    stats_dump(st)


def test_aperture_stats_sky_aperture_table_and_get_id():
    data = star_image()
    wcs = ds.make_wcs(data.shape)
    sky = ap.EllipticalAperture([(15.3, 14.8), (42.6, 33.2), (30.1, 40.7)], 6, 4, 0.5).to_sky(wcs)
    st = ap.ApertureStats(data, sky, wcs=wcs)
    kt(st.to_table(['id', 'xcentroid', 'sum', 'fwhm']))
    stats_dump(st.get_id(2), ['sum', 'mean', 'xcentroid'])
    stats_dump(st.get_ids([3, 1]), ['sum', 'id'])
    stats_dump(st[1:], ['ids', 'max'])
    keep(st.n_apertures)


# ---------------------------------------------------------------- background
def bkg_data():
    yy, xx = np.mgrid[:64, :80]
    data = 10 + 0.05 * xx + 0.1 * yy + np.random.default_rng(5).normal(0, 1, (64, 80))
    data[20:24, 30:34] += 100
    return data


@each('name', ['MeanBackground', 'MedianBackground', 'MMMBackground',
                                  'SExtractorBackground', 'ModeEstimatorBackground',
                                  'BiweightLocationBackground'])
def test_background_estimators_axes(name):
    data = bkg_data()
    data[0, :] = np.nan
    est = getattr(bk, name)()
    keep(est(data))
    keep(est.calc_background(data, axis=0))
    keep(est(data, axis=1, masked=True))
    keep(getattr(bk, name)(sigma_clip=None)(data))


@each('name', ['StdBackgroundRMS', 'MADStdBackgroundRMS',
                                  'BiweightScaleBackgroundRMS'])
def test_background_rms_estimators_axes(name):
    data = bkg_data()
    data[0, :] = np.nan
    est = getattr(bk, name)()
    keep(est(data))
    keep(est(data, axis=0))
    keep(est.calc_background_rms(data, axis=1, masked=True))
    keep(getattr(bk, name)(sigma_clip=None)(data))


def test_background_estimators_options():
    data = bkg_data()
    keep(bk.ModeEstimatorBackground(median_factor=2.5, mean_factor=1.5)(data))
    keep(bk.BiweightLocationBackground(c=4.0)(data))
    keep(bk.BiweightLocationBackground(M=12.0)(data, axis=0))
    keep(bk.BiweightScaleBackgroundRMS(c=6.0, M=12.0)(data))
    skew = np.array([1.0, 1, 1, 1, 2, 3, 30, 40])
    keep(bk.SExtractorBackground(sigma_clip=None)(skew))
    keep(bk.SExtractorBackground(sigma_clip=None)(np.full(9, 3.0)))


def dump_bkg(b):
    for name in ('background_mesh', 'background_rms_mesh', 'npixels_mesh', 'background_median',
                 'background_rms_median', 'background', 'background_rms', 'npixels_map'):
        keep(getattr(b, name))


def test_background2d_defaults_exact_boxes():
    dump_bkg(bk.Background2D(bkg_data(), 16))


def test_background2d_padded_boxes_rectangular_no_filter():
    dump_bkg(bk.Background2D(bkg_data(), (15, 23), filter_size=1,
                             bkg_estimator=bk.MedianBackground(),
                             bkgrms_estimator=bk.MADStdBackgroundRMS(), sigma_clip=None))


def test_background2d_filter_threshold_and_units():
    data = bkg_data()
    data[32:48, 32:48] += 50
    dump_bkg(bk.Background2D(data * u.adu, 16, filter_size=(3, 5), filter_threshold=20))


def test_background2d_mask_coverage_fill_value():
    data = bkg_data()
    mask = np.zeros(data.shape, bool)
    mask[0:16, 0:12] = True
    cov = np.zeros(data.shape, bool)
    cov[:, 60:] = True
    data[50, 5] = np.nan
    dump_bkg(bk.Background2D(data, 16, mask=mask, coverage_mask=cov, fill_value=-99,
                             exclude_percentile=50))


def test_background2d_idw_interpolator():
    dump_bkg(bk.Background2D(bkg_data(), 16, interpolator=bk.BkgIDWInterpolator(n_neighbors=4,
                                                                               power=2)))


def test_background2d_box_larger_than_image_and_int_data():
    data = bkg_data().astype(int)
    dump_bkg(bk.Background2D(data, (100, 40), exclude_percentile=100))


def test_bkg_interpolators_direct():
    mesh = np.random.default_rng(2).normal(10, 2, (4, 5))
    kwargs = {'box_size': (8, 6), 'shape': (30, 28), 'dtype': float}
    keep(bk.BkgZoomInterpolator(order=1, mode='nearest', clip=False)(mesh, **kwargs))
    keep(bk.BkgZoomInterpolator()(mesh, **kwargs))
    keep(bk.BkgZoomInterpolator()(np.full((3, 3), 4.0), **kwargs))


@each('est', [None, 'mean'])
def test_local_background(est):
    lb = bk.LocalBackground(4, 9, bkg_estimator=bk.MeanBackground() if est else None)
    data = bkg_data()
    mask = data > 50
    keep(lb(data, 30.5, 20.5))
    keep(lb(data, [31, 0, 79.4], [22, 0, 63], mask=mask))
    keep(lb(data, 500, 500))
    kv(lb.to_aperture([1, 2], [3, 4]))


# ---------------------------------------------------------------- centroids
@each('name', ['centroid_com', 'centroid_quadratic', 'centroid_1dg',
                                  'centroid_2dg'])
def test_centroids_plain_masked_nan(name):
    func = getattr(ce, name)
    data = blob(noise=0.5)
    keep(func(data))
    mask = np.zeros(data.shape, bool)
    mask[10:13, 14:17] = True
    keep(func(data, mask=mask))
    data[5, 5] = np.nan
    keep(func(data))


def test_centroid_1dg_2dg_with_error_and_edge_source():
    data = blob(x=1.5, y=23.0, noise=0.2)
    error = np.random.default_rng(4).uniform(0.5, 2, data.shape)
    keep(ce.centroid_1dg(data, error=error))
    keep(ce.centroid_2dg(data, error=error))


def test_centroid_com_nd_and_zero_sum():
    cube = np.random.default_rng(1).uniform(0, 1, (4, 5, 6))
    keep(ce.centroid_com(cube))
    keep(ce.centroid_com(np.arange(10.0)))
    keep(ce.centroid_com(np.array([[1.0, -1.0], [-1.0, 1.0]])))


def test_centroid_quadratic_peak_search_options():
    data = star_image()
    keep(ce.centroid_quadratic(data, xpeak=40, ypeak=31, search_boxsize=7, fit_boxsize=3))
    keep(ce.centroid_quadratic(data, xpeak=15, ypeak=15, fit_boxsize=(7, 5)))
    keep(ce.CentroidQuadratic(fit_boxsize=7)(data))


def test_centroid_quadratic_edge_and_no_maximum():
    data = blob(x=0.2, y=0.3)
    keep(ce.centroid_quadratic(data))
    yy, xx = np.mgrid[:11, :11]
    keep(ce.centroid_quadratic((xx - 5.0)**2 + (yy - 5.0)**2, xpeak=5, ypeak=5))


@each('name', ['centroid_com', 'centroid_quadratic', 'centroid_1dg',
                                  'centroid_2dg'])
def test_centroid_sources_funcs(name):
    data = star_image()
    keep(ce.centroid_sources(data, [15, 43, 30], [15, 33, 41], box_size=11,
                             centroid_func=getattr(ce, name)))


def test_centroid_sources_footprint_mask_error_edges():
    data = star_image()
    fp = ut.circular_footprint(5).astype(bool)
    mask = data > 90
    keep(ce.centroid_sources(data, [15, 1], [15, 1], footprint=fp, mask=mask))
    keep(ce.centroid_sources(data, 42.4, 33.1, box_size=(9, 13),
                             centroid_func=ce.centroid_2dg, error=np.ones(data.shape)))


# ---------------------------------------------------------------- detection
def kernel():
    return sg.make_2dgaussian_kernel(4.0, 9).array


def field():
    return star_image((64, 64), ((100, 15.3, 14.8, 1.8), (60, 42.6, 33.2, 1.8),
                                 (30, 30.1, 50.7, 1.8), (80, 2.0, 40.0, 1.8),
                                 (50, 50.0, 12.0, 3.0), (45, 46.0, 33.0, 1.8)), noise=1.0)


def dump_finder(finder, data, mask=None):
    tbl = finder(data, mask=mask)
    if tbl is None:
        keep(np.nan)
    else:
        kt(tbl)


@each('kw', [
    {}, {'ratio': 0.6, 'theta': 40.0}, {'exclude_border': True, 'sigma_radius': 2.5},
    {'brightest': 3, 'peakmax': 90}, {'sharplo': 0.0, 'sharphi': 2.0, 'roundlo': -0.2,
                                      'roundhi': 0.2},
    {'min_separation': 12.0},
    {'xycoords': np.array([[15, 15], [43, 33], [2, 40], [32, 32]])},
])
def test_dao_star_finder_options(kw):
    dump_finder(det.DAOStarFinder(8.0, 4.0, **kw), field())


def test_dao_star_finder_mask_units_threshold_array():
    data = field()
    mask = np.zeros(data.shape, bool)
    mask[:20, :20] = True
    dump_finder(det.DAOStarFinder(8.0 * u.Jy, 3.5), data * u.Jy, mask=mask)
    dump_finder(det.DAOStarFinder(12.0, 3.5, ratio=0.2), data)
    dump_finder(det.DAOStarFinder(1e6, 3.5), data)


@each('kw', [
    {}, {'minsep_fwhm': 0.5, 'roundhi': 1.0, 'sharplo': 0.0}, {'exclude_border': True},
    {'brightest': 2, 'peakmax': 90}, {'min_separation': 20.0},
    {'xycoords': np.array([[15, 15], [43, 33], [50, 12]]), 'sigma_radius': 2.0},
])
def test_iraf_star_finder_options(kw):
    dump_finder(det.IRAFStarFinder(8.0, 4.0, **kw), field())


@each('kw', [
    {}, {'min_separation': 0.0, 'exclude_border': True}, {'brightest': 3, 'peakmax': 90},
])
def test_star_finder_options(kw):
    data = field()
    dump_finder(det.StarFinder(8.0, kernel(), **kw), data, mask=data > 99)


def test_find_peaks_basic_and_npeaks_border():
    data = field()
    kt(det.find_peaks(data, 10.0))
    kt(det.find_peaks(data, 10.0, box_size=(11, 7), npeaks=2, border_width=(3, 5)))


def test_find_peaks_footprint_mask_centroid_error_wcs():
    data = field()
    tbl = det.find_peaks(data, np.full(data.shape, 15.0), footprint=ut.circular_footprint(4),
                         mask=data > 95, centroid_func=ce.centroid_com, error=np.sqrt(np.abs(data)),
                         wcs=ds.make_wcs(data.shape))
    for name in tbl.colnames:
        kv(tbl[name])


def test_find_peaks_plateau_and_nan():
    data = np.zeros((12, 12))
    data[3:5, 3:6] = 5
    data[8, 8] = 7
    data[8, 9] = np.nan
    kt(det.find_peaks(data, 1.0, box_size=3))


# ---------------------------------------------------------------- segmentation
@each('kw', [{}, {'background': 2.0, 'error': 0.5},
                                {'sigma_clip': SigmaClip(2.0, maxiters=2)}])
def test_detect_threshold(kw):
    keep(sg.detect_threshold(star_image(), 2.5, **kw))


@each('connectivity', [4, 8])
def test_detect_sources_connectivity_and_mask(connectivity):
    data = field()
    mask = np.zeros(data.shape, bool)
    mask[30:36, 40:50] = True
    seg = sg.detect_sources(data, 3.0, 3, connectivity=connectivity, mask=mask)
    keep(seg.data)
    keep(seg.areas)


def test_make_2dgaussian_kernel_modes():
    for mode in ('oversample', 'center', 'linear_interp', 'integrate'):
        keep(sg.make_2dgaussian_kernel(2.5, 5, mode=mode).array)


@each('mode', ['exponential', 'linear', 'sinh'])
def test_deblend_sources_modes(mode):
    data, seg = blended()
    out = sg.deblend_sources(data, seg, 5, mode=mode, progress_bar=False)
    keep(out.data)
    keep(out.deblended_labels)


def test_deblend_sources_labels_contrast_norelabel_negative():
    data, seg = blended()
    for kw in ({'contrast': 1.0}, {'contrast': 0.3, 'nlevels': 8}, {'relabel': False},
               {'labels': int(seg.data[25, 20]), 'connectivity': 4}):
        keep(sg.deblend_sources(data, seg, 5, progress_bar=False, **kw).data)
    keep(sg.deblend_sources(data - 5, seg, 5, progress_bar=False).data)


@each('deblend', [True, False])
def test_source_finder(deblend):
    data, _ = blended()
    finder = sg.SourceFinder(5, deblend=deblend, progress_bar=False, nlevels=16)
    keep(finder(data, 3.0).data)


def segm():
    data = np.zeros((10, 12), int)
    data[0:3, 0:2] = 1
    data[2:5, 4:8] = 3
    data[6:9, 1:4] = 4
    data[7:10, 9:12] = 7
    data[3, 5] = 0
    return sg.SegmentationImage(data)


def dump_seg(s):
    keep(s.data)
    keep(s.labels)
    keep(s.areas)
    keep(s.nlabels)
    keep(s.max_label)


def test_segmentation_image_properties():
    s = segm()
    dump_seg(s)
    keep(s.background_area)
    keep(s.is_consecutive)
    keep(s.missing_labels)
    keep(s.get_index(4))
    keep(s.get_indices([7, 1]))
    keep(s.get_area(3))
    keep(s.get_areas([7, 3]))
    kv([list(sl) for sl in s.slices])
    kv(s.bbox)


@each('relabel', [False, True])
def test_segmentation_reassign_keep_remove(relabel):
    for op, args in (('reassign_label', (3, 9)), ('reassign_labels', ([1, 7], 4)),
                     ('keep_labels', ([7, 3],)), ('keep_label', (4,)),
                     ('remove_label', (3,)), ('remove_labels', ([1, 4],))):
        s = segm()
        getattr(s, op)(*args, relabel=relabel)
        dump_seg(s)


@each('partial', [True, False])
def test_segmentation_remove_border_and_masked(partial):
    s = segm()
    s.remove_border_labels(2, partial_overlap=partial, relabel=True)
    dump_seg(s)
    s = segm()
    mask = np.zeros(s.shape, bool)
    mask[:4, :5] = True
    s.remove_masked_labels(mask, partial_overlap=partial)
    dump_seg(s)


def test_segmentation_relabel_source_mask_copy_cutout():
    s = segm()
    s2 = s.copy()
    s2.relabel_consecutive(start_label=5)
    dump_seg(s2)
    keep(s.make_source_mask())
    keep(s.make_source_mask(size=3))
    keep(s.make_source_mask(footprint=ut.circular_footprint(2)))
    seg = s.segments[1]
    keep([seg.label, seg.area])
    keep(seg.data)
    keep(seg.data_ma.compressed())
    keep(seg.make_cutout(np.arange(120).reshape(10, 12), masked_array=True).compressed())


def test_segmentation_polygons_patches_regions_cmap():
    s = segm()
    for poly in s.polygons:
        keep(np.asarray(poly.exterior.coords) if poly.geom_type == 'Polygon'
             else [g.area for g in poly.geoms])
    for patch in s.to_patches(origin=(1, 2), scale=2.0):
        keep(patch.get_path().vertices)
    for region in s.to_regions():
        keep(region.vertices.x)
        keep(region.vertices.y)
    keep(s.make_cmap(background_color='#ff0000ff', seed=3).colors)


def catalog(**kw):
    data, seg = blended()
    seg = sg.deblend_sources(data, seg, 5, progress_bar=False)
    return data, seg, sg.SourceCatalog(data, seg, **kw)


def dump_cat(cat, names):
    for name in names:
        kv(getattr(cat, name))


SHAPE_COLS = ['label', 'xcentroid', 'ycentroid', 'area', 'semimajor_sigma', 'semiminor_sigma',
              'fwhm', 'orientation', 'eccentricity', 'elongation', 'ellipticity', 'cxx', 'cxy',
              'cyy', 'covar_sigx2', 'covar_sigxy', 'covar_sigy2', 'equivalent_radius',
              'perimeter', 'gini']
PHOT_COLS = ['segment_flux', 'segment_fluxerr', 'kron_radius', 'kron_flux', 'kron_fluxerr',
             'background_sum', 'background_mean', 'background_centroid', 'local_background',
             'min_value', 'max_value', 'minval_xindex', 'maxval_yindex']


def test_source_catalog_shapes():
    _, _, cat = catalog()
    dump_cat(cat, SHAPE_COLS)
    dump_cat(cat, ['inertia_tensor', 'covariance_eigvals', 'moments_central'])


def test_source_catalog_windowed_and_quad_centroids():
    _, _, cat = catalog()
    dump_cat(cat, ['xcentroid_win', 'ycentroid_win', 'xcentroid_quad', 'ycentroid_quad'])


def test_source_catalog_photometry_error_background_localbkg():
    data, _ = blended()
    _, _, cat = catalog(error=np.sqrt(np.abs(data) + 1), background=np.full(data.shape, 0.7),
                        localbkg_width=6)
    dump_cat(cat, PHOT_COLS)


@each('method', ['correct', 'mask', 'none'])
def test_source_catalog_apermask_method(method):
    _, _, cat = catalog(apermask_method=method)
    dump_cat(cat, ['kron_radius', 'kron_flux'])
    kv(cat.circular_photometry(6.0))
    kv(cat.fluxfrac_radius(0.5))


def test_source_catalog_mask_convolved_kron_params():
    data, _ = blended()
    mask = np.zeros(data.shape, bool)
    mask[24:27, 18:21] = True
    conv = sg.make_2dgaussian_kernel(2.0, 5).array
    from scipy.ndimage import convolve
    _, _, cat = catalog(mask=mask, convolved_data=convolve(data, conv),
                        kron_params=(2.0, 3.0, 5.0))
    dump_cat(cat, SHAPE_COLS[:8] + ['kron_radius', 'kron_flux', 'segment_flux'])


def test_source_catalog_wcs_units_sky_columns():
    data, seg = blended()
    cat = sg.SourceCatalog(data * u.Jy, seg, wcs=ds.make_wcs(data.shape))
    dump_cat(cat, ['sky_centroid', 'sky_centroid_win', 'sky_bbox_ll', 'sky_bbox_ur',
                   'segment_flux', 'kron_flux'])


def test_source_catalog_detection_cat():
    data, seg = blended()
    det_cat = sg.SourceCatalog(data, seg)
    cat = sg.SourceCatalog(data * 0.5 + 1, seg, detection_cat=det_cat)
    dump_cat(cat, ['xcentroid', 'kron_radius', 'kron_flux', 'segment_flux', 'max_value'])


def test_source_catalog_fully_masked_and_tiny_sources():
    data = star_image((20, 20), ((50, 5, 5, 1.5),))
    seg = np.zeros((20, 20), int)
    seg[3:8, 3:8] = 1
    seg[15, 15] = 2
    seg[10:12, 2:9] = 5
    mask = seg == 5
    cat = sg.SourceCatalog(data, sg.SegmentationImage(seg), mask=mask)
    dump_cat(cat, SHAPE_COLS)
    dump_cat(cat, ['kron_radius', 'kron_flux', 'segment_flux', 'xcentroid_win', 'xcentroid_quad'])


def test_source_catalog_table_get_labels_extra_properties():
    _, _, cat = catalog()
    cat.add_extra_property('double', cat.area.value * 2)
    cat.rename_extra_property('double', 'twice')
    cat.circular_photometry(3, name='c3')
    cat.kron_photometry((1.0, 1.0), name='k1')
    cat.fluxfrac_radius(0.8, name='r80')
    sub = cat.get_labels([3, 1])
    kt(sub.to_table(['label', 'twice', 'c3_flux', 'c3_fluxerr', 'k1_flux', 'r80']))
    kt(cat.get_label(2).to_table())


def test_source_catalog_apertures_and_cutouts():
    _, _, cat = catalog()
    for a in cat.make_circular_apertures(3.0):
        kv(a)
    for a in cat.make_kron_apertures((1.5, 1.0)):
        kv(a)
    for c in cat.make_cutouts((7, 9), mode='partial', fill_value=-1):
        keep(c.data)
    kv(list(cat.data_ma))


# ---------------------------------------------------------------- morphology
def test_data_properties_mask_background_wcs():
    data = blob(noise=0.3) + 5
    cat = mo.data_properties(data, mask=data > 50, background=5.0, wcs=ds.make_wcs(data.shape))
    dump_cat(cat, SHAPE_COLS[1:] + ['sky_centroid', 'segment_flux'])


@each('data', [np.arange(20.0).reshape(4, 5), np.zeros((3, 3)),
                                  np.array([[-3.0, 1, 2], [np.nan, 4, 5]]), np.array([7.0])])
def test_gini_inputs(data):
    keep(mo.gini(data))
    keep(mo.gini(data, mask=data > 3))


# ---------------------------------------------------------------- profiles
@each('method', ['exact', 'center', 'subpixel'])
def test_radial_profile(method):
    data = star_image()
    rp = pr.RadialProfile(data, (15.3, 14.8), np.arange(0, 11), error=np.ones(data.shape),
                          method=method)
    dump_cat(rp, ['radius', 'area', 'profile', 'profile_error', 'data_radius', 'data_profile'])


def test_radial_profile_gaussian_and_moffat_fits():
    rp = pr.RadialProfile(star_image(noise=0.2), (15.3, 14.8), np.arange(0, 12, 0.8))
    keep(rp.gaussian_fit.parameters)
    keep(rp.gaussian_profile)
    keep(rp.gaussian_fwhm)
    keep(rp.moffat_fit.parameters)
    keep(rp.moffat_profile)
    keep(rp.moffat_fwhm)


@each('method', ['max', 'sum'])
def test_radial_profile_normalize_edge_mask_nan(method):
    data = star_image()
    data[2, 3] = np.nan
    mask = np.zeros(data.shape, bool)
    mask[0:3, 0:2] = True
    rp = pr.RadialProfile(data, (2, 2), [1, 3, 4, 8, 40], error=np.ones(data.shape), mask=mask)
    dump_cat(rp, ['profile', 'profile_error', 'area'])
    rp.normalize(method=method)
    dump_cat(rp, ['profile', 'profile_error'])
    rp.unnormalize()
    keep(rp.profile)


def test_curve_of_growth_interpolation():
    data = star_image(noise=0.01)
    cog = pr.CurveOfGrowth(data, (15.3, 14.8), np.arange(1, 11), error=np.ones(data.shape))
    dump_cat(cog, ['profile', 'profile_error', 'area'])
    cog.normalize(method='sum')
    keep(cog.profile)
    cog.normalize()
    keep(cog.calc_ee_at_radius([0.5, 2.5, 7.3, 20]))
    keep(cog.calc_radius_at_ee([0.1, 0.5, 0.9, 2.0]))


def test_curve_of_growth_non_monotonic():
    data = star_image(noise=0.1) - 1.0
    cog = pr.CurveOfGrowth(data, (15.3, 14.8), np.arange(1, 14))
    keep(cog.profile)
    keep(cog.calc_radius_at_ee([100, 1000, 2000]))


def test_ensquared_curve_of_growth():
    cog = pr.EnsquaredCurveOfGrowth(star_image(noise=0.01), (15.3, 14.8), np.arange(1, 9))
    cog.normalize()
    dump_cat(cog, ['profile', 'area'])
    keep(cog.calc_ee_at_half_size([1.5, 4.4]))
    keep(cog.calc_half_size_at_ee([0.3, 0.8]))


def test_elliptical_curve_of_growth():
    cog = pr.EllipticalCurveOfGrowth(blob(noise=0.01), (12.4, 11.7), np.arange(1, 10), 0.6,
                                     theta=35 * u.deg, method='subpixel')
    dump_cat(cog, ['profile', 'area'])
    cog.normalize()
    keep(cog.calc_ee_at_radius(3.3))
    keep(cog.calc_radius_at_ee(0.5))


# ---------------------------------------------------------------- psf models
def grid():
    yy, xx = np.mgrid[-4:5, -4:5]
    return np.stack([xx, yy]), xx + 0.3, yy - 0.2


@each('cls,kw', [
    ('GaussianPSF', {'x_fwhm': 2.5, 'y_fwhm': 4.0, 'theta': 30}),
    ('CircularGaussianPSF', {'fwhm': 3.0}),
    ('GaussianPRF', {'x_fwhm': 2.5, 'y_fwhm': 4.0, 'theta': 30}),
    ('CircularGaussianPRF', {'fwhm': 0.8}),
    ('CircularGaussianSigmaPRF', {'sigma': 1.7}),
    ('MoffatPSF', {'alpha': 2.5, 'beta': 2.2}),
    ('AiryDiskPSF', {'radius': 3.0}),
])
def test_analytic_psf_models(cls, kw):
    m = getattr(psf, cls)(flux=100, x_0=0.4, y_0=-0.7, **kw)
    _, x, y = grid()
    keep(m(x, y))
    kv(list(m.bounding_box.bounding_box()))
    for name in ('amplitude', 'x_sigma', 'y_sigma', 'sigma', 'fwhm'):
        if hasattr(type(m), name):
            val = getattr(m, name)
            keep(getattr(val, 'value', val))
    if m.fit_deriv is not None:
        kv(list(m.fit_deriv(x, y, *m.parameters)))


def test_psf_models_with_units():
    x = np.arange(-2, 3) * u.pix
    for m in (psf.GaussianPSF(flux=5 * u.Jy, x_0=0 * u.pix, y_0=0 * u.pix, x_fwhm=2 * u.pix,
                              y_fwhm=3 * u.pix, theta=10 * u.deg),
              psf.MoffatPSF(flux=5 * u.Jy, x_0=0 * u.pix, y_0=0 * u.pix, alpha=2 * u.pix),
              psf.AiryDiskPSF(flux=5 * u.Jy, x_0=0 * u.pix, y_0=0 * u.pix, radius=2 * u.pix)):
        keep(m(x, x).value)


def epsf_data():
    yy, xx = np.mgrid[:25, :25]
    return np.exp(-((xx - 12)**2 + (yy - 12)**2) / (2 * 5.0**2)) / (2 * np.pi * 25) * 16


@each('kw', [{}, {'oversampling': 4}, {'oversampling': (2, 4)},
                                {'origin': (10, 14), 'fill_value': None},
                                {'fill_value': -1.0, 'oversampling': 2}])
def test_image_psf(kw):
    m = psf.ImagePSF(epsf_data(), flux=50, x_0=1.3, y_0=-0.6, **kw)
    yy, xx = np.mgrid[-14:15:2, -14:15:2]
    keep(m(xx, yy))
    keep(m.origin)
    kv(list(m.bounding_box.bounding_box()))
    keep(m.deepcopy()(0.5, 0.5))


def gridded(n=(2, 3), oversampling=2):
    yy, xx = np.mgrid[:15, :15]
    xs = np.linspace(0, 100, n[1])
    ys = np.linspace(0, 80, n[0])
    data, pos = [], []
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            sig = 2.0 + 0.4 * i + 0.3 * j
            data.append(np.exp(-((xx - 7)**2 + (yy - 7)**2) / (2 * sig**2)) / (2 * np.pi * sig**2) * 4)
            pos.append((x, y))
    meta = {'grid_xypos': pos, 'oversampling': oversampling}
    return psf.GriddedPSFModel(NDData(np.array(data), meta=meta))


@each('x0,y0', [(25, 40), (50, 0), (-30, 120), (100, 80)])
def test_gridded_psf_model_positions(x0, y0):
    m = gridded()
    yy, xx = np.mgrid[-3:4, -3:4]
    keep(m.evaluate(x0 + xx, y0 + yy, 10, x0, y0))
    m.x_0, m.y_0, m.flux = x0, y0, 7
    keep(m(x0 + 0.5, y0 - 1.5))
    kv(list(m.bounding_box.bounding_box()))


def test_gridded_psf_model_single_psf_and_copy():
    m = gridded((1, 1), oversampling=(2, 3))
    yy, xx = np.mgrid[-5:6, -5:6]
    keep(m(xx, yy))
    c = m.copy()
    c.oversampling = 4
    keep(c(xx, yy))
    keep(c.origin)
    keep(c.grid_xypos)
    keep(c.data.shape)


def test_gridded_psf_model_read_stdpsf(tmp_path):
    hdr = fits.Header({'NXPSFS': 2, 'NYPSFS': 2, 'IPSFX01': 1, 'IPSFX02': 101,
                       'JPSFY01': 1, 'JPSFY02': 101})
    data = np.stack([gridded((2, 2)).data[i] for i in range(4)])
    path = tmp_path / 'STDPSF_NIRCA1_F150W.fits'
    fits.writeto(path, data, hdr)
    m = psf.GriddedPSFModel.read(str(path), format='stdpsf')
    keep(m.grid_xypos)
    keep(m.oversampling)
    keep(m.evaluate(np.arange(48, 53.0), np.full(5, 50.0), 3, 50, 50))


@each('name,npsfs,nx,ny,det_id', [
    ('WFC3UV', 56, 7, 4, 2), ('WFPC2', 36, 6, 6, 1), ('NRCSW', 200, 20, 10, 6)])
def test_stdpsf_reader_multi_detector(tmp_path, name, npsfs, nx, ny, det_id):
    ny_total = npsfs // nx
    hdr = fits.Header({'NXPSFS': nx, 'NYPSFS': ny_total})
    for i in range(nx):
        hdr[f'IPSFX{i + 1:02d}'] = 1 + 400 * i
    for j in range(ny_total):
        hdr[f'JPSFY{j + 1:02d}'] = 1 + 500 * j
    data = np.arange(npsfs)[:, None, None] * np.ones((npsfs, 5, 5))
    path = tmp_path / f'STDPSF_{name}_F200W.fits'
    fits.writeto(path, data, hdr)
    m = psf.stdpsf_reader(str(path), detector_id=det_id)
    keep(m.grid_xypos)
    keep(m.data[:, 0, 0])


def test_webbpsf_reader(tmp_path):
    hdr = fits.Header({'OVERSAMP': 2})
    for i, yx in enumerate([(0, 0), (0, 100), (100, 0), (100, 100)]):
        hdr[f'DET_YX{i}'] = str(yx)
    path = tmp_path / 'webb.fits'
    fits.writeto(path, gridded((2, 2)).data, hdr)
    m = psf.GriddedPSFModel.read(str(path), format='webbpsf')
    keep(m.grid_xypos)
    keep(m.evaluate(np.arange(28, 33.0), np.full(5, 60.0), 3, 30, 60))


@each('kw', [{}, {'normalize': False}, {'use_dblquad': True}])
def test_make_psf_model_from_gaussian(kw):
    g = Gaussian2D(1, 0, 0, 2, 2)
    m = psf.make_psf_model(g, x_name='x_mean', y_name='y_mean', **kw)
    x = np.arange(-3, 4.0)
    keep(m(x, x[::-1]))
    keep(m.parameters)


def test_make_psf_model_with_flux_name_and_moffat():
    m = psf.make_psf_model(Moffat2D(3, 0, 0, 2, 2.5), x_name='x_0', y_name='y_0',
                           flux_name='amplitude', dx=21, dy=21, subsample=10)
    x = np.arange(-3, 4.0)
    keep(m(x, x))
    keep(m.parameters)
    m2 = psf.make_psf_model(Gaussian2D(1, 0, 0, 1, 1))
    keep(m2(x, x))


def test_grid_from_epsfs():
    a = psf.ImagePSF(epsf_data(), x_0=10, y_0=10, oversampling=2)
    b = psf.ImagePSF(epsf_data() * 0.5, x_0=60, y_0=10, oversampling=2)
    c = psf.ImagePSF(epsf_data() * 0.7, x_0=10, y_0=60, oversampling=2)
    d = psf.ImagePSF(epsf_data() * 0.9, x_0=60, y_0=60, oversampling=2)
    m = psf.grid_from_epsfs([a, b, c, d])
    keep(m.grid_xypos)
    keep(m.evaluate(np.arange(33, 38.0), np.full(5, 35.0), 2, 35, 35))


def test_make_psf_model_image():
    model = psf.CircularGaussianPRF(fwhm=2.7)
    img, params = psf.make_psf_model_image((50, 60), model, 5, model_shape=(9, 9),
                                           flux=(100, 200), min_separation=10,
                                           border_size=(8, 6), seed=4, fwhm=(2, 3))
    keep(img)
    kt(params)


def test_decode_psf_flags_and_definitions():
    for flags in (0, 1, 5, 2047, [3, 0, 512]):
        for item in psf.decode_psf_flags(flags, return_bit_values=True) if np.ndim(flags) == 0 \
                else sum(psf.decode_psf_flags(flags, return_bit_values=True), []):
            keep(item)
    keep(len(psf.decode_psf_flags(2047)))


@each('sep', [3.0, 12.0])
def test_source_grouper(sep):
    rng = np.random.default_rng(8)
    x, y = rng.uniform(0, 50, 15), rng.uniform(0, 50, 15)
    grouper = psf.SourceGrouper(sep)
    keep(grouper(x, y))
    g = grouper(x, y, return_groups_object=True)
    keep(g.sizes)
    kv(g.group_centers)
    kv(list(g.size_map.items()))
    kv(list(g.get_group_sources(int(g.groups[0]))))


def test_source_grouper_single_source():
    keep(psf.SourceGrouper(5)([3.0], [4.0]))


@each('kw', [{'fit_shape': 7}, {'fix_fwhm': False, 'fit_shape': 11},
                                {'fwhm': 3.0, 'fit_shape': 9}])
def test_fit_2dgaussian(kw):
    res = psf.fit_2dgaussian(star_image(), xypos=[(15, 15), (43, 33)], **kw)
    kt(res.results)


def test_fit_2dgaussian_no_xypos_mask_error_nan():
    data = blob(sx=2, sy=2, noise=0.5)
    error = np.full(data.shape, 0.5)
    data[11, 14] = np.nan
    kt(psf.fit_2dgaussian(data, error=error).results)
    mask = np.zeros(data.shape, bool)
    mask[10, 10] = True
    mask[11, 14] = True
    kt(psf.fit_2dgaussian(data, mask=mask, error=error).results)


def test_fit_fwhm():
    data = star_image()
    keep(psf.fit_fwhm(data, xypos=[(15, 15), (43, 33), (30, 41)], fit_shape=7,
                      error=np.ones(data.shape)))
    keep(psf.fit_fwhm(blob(sx=2.3, sy=2.3)))


def psf_setup():
    data = star_image((51, 61), ((100, 15.3, 14.8, 1.5), (60, 22.0, 17.0, 1.5),
                                 (80, 42.6, 33.2, 1.5)), noise=0.5)
    init = QTable({'x_init': [15.0, 22.0, 43.0], 'y_init': [15.0, 17.0, 33.0]})
    return data, psf.CircularGaussianPRF(fwhm=3.5), init


def dump_phot(phot, data, **kw):
    tbl = phot(data, **kw)
    if tbl is None:
        keep(np.nan)
    else:
        kt(tbl)
    return tbl


def test_psf_photometry_init_params_error():
    data, model, init = psf_setup()
    dump_phot(psf.PSFPhotometry(model, 7, aperture_radius=4), data, init_params=init,
              error=np.full(data.shape, 0.5))


def test_psf_photometry_finder_grouper_localbkg():
    data, model, _ = psf_setup()
    phot = psf.PSFPhotometry(model, (7, 9), finder=det.DAOStarFinder(10, 3.5),
                             grouper=psf.SourceGrouper(9), aperture_radius=4,
                             localbkg_estimator=bk.LocalBackground(6, 12))
    dump_phot(phot, data + 5)


def test_psf_photometry_xy_bounds_flux_init_and_mask():
    data, model, init = psf_setup()
    init['flux'] = [1000.0, 10.0, 500.0]
    init['local_bkg'] = [0.1, -0.1, 0.0]
    init['id'] = [10, 20, 30]
    mask = np.zeros(data.shape, bool)
    mask[33, 43] = True
    mask[14, 14] = True
    mask[34, 42] = True
    data[34, 42] = np.nan
    phot = psf.PSFPhotometry(model, 7, xy_bounds=(0.2, None), fitter_maxiters=200)
    dump_phot(phot, data, init_params=init, mask=mask)


def test_psf_photometry_free_fwhm():
    data, model, init = psf_setup()
    model.fwhm.fixed = False
    init['flux'] = [800.0, 500.0, 700.0]
    init['fwhm'] = [3.0, 3.0, 4.0]
    dump_phot(psf.PSFPhotometry(model, 9), data, init_params=init)


def test_psf_photometry_bad_sources_flags():
    data, model, _ = psf_setup()
    init = QTable({'x': [-20.0, 0.0, 60.4, 30.0], 'y': [5.0, 0.0, 50.2, 5.0],
                   'flux': [10.0, 10.0, 10.0, 10.0]})
    mask = np.zeros(data.shape, bool)
    mask[0:12, 26:36] = True
    phot = psf.PSFPhotometry(model, 5, aperture_radius=3)
    dump_phot(phot, data, init_params=init, mask=mask)
    for item in phot.decode_flags(return_bit_values=True):
        kv(item)


def test_psf_photometry_model_residual_and_results_to_params():
    data, model, init = psf_setup()
    phot = psf.PSFPhotometry(model, 7, aperture_radius=4,
                             localbkg_estimator=bk.LocalBackground(6, 12))
    phot(data + 3, init_params=init)
    keep(phot.make_model_image(data.shape, psf_shape=9))
    keep(phot.make_model_image(data.shape, psf_shape=(5, 7), include_localbkg=True))
    keep(phot.make_residual_image(data + 3, include_localbkg=True))
    kt(phot.results_to_init_params())
    kt(phot.results_to_model_params(remove_invalid=False, reset_ids=False))


def test_psf_photometry_units_and_no_detections():
    data, model, init = psf_setup()
    dump_phot(psf.PSFPhotometry(model, 7, aperture_radius=4), data * u.Jy, init_params=init,
              error=np.ones(data.shape) * u.Jy)
    dump_phot(psf.PSFPhotometry(model, 7, finder=det.DAOStarFinder(1e5, 3.5),
                                aperture_radius=4), data)


def test_psf_photometry_image_psf():
    data, _, init = psf_setup()
    model = psf.ImagePSF(epsf_data(), oversampling=4)
    dump_phot(psf.PSFPhotometry(model, 7, aperture_radius=4), data, init_params=init)


@each('mode,kw', [('new', {}), ('all', {'sub_shape': 9})])
def test_iterative_psf_photometry(mode, kw):
    data = star_image((51, 61), ((200, 15.3, 14.8, 1.5), (40, 19.5, 16.0, 1.5),
                                 (80, 42.6, 33.2, 1.5)), noise=0.5)
    grouper = psf.SourceGrouper(8) if mode == 'all' else None
    phot = psf.IterativePSFPhotometry(psf.CircularGaussianPRF(fwhm=3.5), 7,
                                      det.DAOStarFinder(8, 3.5, sharphi=2, roundlo=-2, roundhi=2),
                                      mode=mode, grouper=grouper, aperture_radius=4, **kw)
    dump_phot(phot, data)
    keep(phot.make_residual_image(data))
    keep(phot.make_model_image(data.shape, psf_shape=7))
    kt(phot.results_to_init_params())


def test_iterative_psf_photometry_init_params_maxiters_one():
    data, model, init = psf_setup()
    phot = psf.IterativePSFPhotometry(model, 7, det.DAOStarFinder(10, 3.5), maxiters=1,
                                      aperture_radius=4)
    dump_phot(phot, data, init_params=init, error=np.ones(data.shape))


def star_nddata(noise=0.05):
    pos = [(15.3, 14.8), (45.6, 15.2), (15.1, 44.7), (44.5, 45.4), (30.2, 30.6)]
    data = star_image((60, 60), tuple((100 + 10 * i, x, y, 1.8) for i, (x, y) in enumerate(pos)),
                      noise=noise)
    tbl = Table({'x': [p[0] for p in pos], 'y': [p[1] for p in pos]})
    return data, tbl


def dump_stars(stars):
    keep(stars.n_stars)
    keep(stars.n_good_stars)
    keep(stars.cutout_center_flat)
    keep(stars.center_flat)


def test_extract_stars_edges_and_uncertainty():
    data, tbl = star_nddata()
    tbl.add_row((2.0, 2.0))
    nd = NDData(data, uncertainty=StdDevUncertainty(np.full(data.shape, 0.5)))
    stars = psf.extract_stars(nd, tbl, size=(11, 9))
    dump_stars(stars)
    for s in stars:
        keep(s.data)
        keep(s.weights)
        keep(s.flux)
        keep(s.origin)
        keep(s.center)
        kv(list(s.slices))
        kv(s.bbox)


def test_extract_stars_two_images_linked_by_skycoord():
    data, tbl = star_nddata()
    wcs = ds.make_wcs(data.shape)
    cat = Table({'skycoord': wcs.pixel_to_world(tbl['x'], tbl['y'])})
    stars = psf.extract_stars([NDData(data, wcs=wcs), NDData(data * 2, wcs=wcs)], cat, size=11)
    dump_stars(stars)
    keep(stars.n_all_stars)
    linked = stars[0]
    linked.constrain_centers()
    keep(linked.center_flat)


def test_epsf_star_direct_register_residual():
    data = blob((15, 17), x=8.3, y=6.8, sx=2, sy=2)
    data[0, 0] = np.nan
    weights = np.ones(data.shape)
    weights[3, 3] = 0
    s = psf.EPSFStar(data, weights=weights, origin=(5, 6), id_label=3)
    keep(s.cutout_center)
    keep(s.flux)
    keep(s.estimate_flux())
    model = psf.ImagePSF(epsf_data(), oversampling=4)
    keep(s.register_epsf(model))
    keep(s.compute_residual_image(model))


@each('kw', [
    {'oversampling': 2}, {'oversampling': 1, 'smoothing_kernel': 'quadratic'},
    {'oversampling': 2, 'smoothing_kernel': None, 'sigma_clip': SigmaClip(2.0, maxiters=1),
     'shape': 25},
    {'oversampling': (2, 3), 'recentering_func': ce.centroid_quadratic, 'fit_shape': 7},
])
def test_epsf_builder(kw):
    data, tbl = star_nddata()
    stars = psf.extract_stars(NDData(data), tbl, size=11)
    builder = psf.EPSFBuilder(maxiters=3, progress_bar=False, **kw)
    res = builder(stars)
    epsf, fitted = res
    keep(epsf.data)
    keep(epsf.origin)
    dump_stars(fitted)
    keep(fitted.all_good_stars[0].flux)
    for name in ('iterations', 'converged', 'final_center_accuracy', 'n_excluded_stars'):
        kv(getattr(res, name, None))


def test_epsf_fitter_on_existing_psf():
    data, tbl = star_nddata()
    stars = psf.extract_stars(NDData(data), tbl, size=13)
    model = psf.ImagePSF(epsf_data(), oversampling=4)
    fitted = psf.EPSFFitter(fit_boxsize=7)(model, stars)
    keep(fitted.center_flat)
    keep([s.flux for s in fitted])


# ---------------------------------------------------------------- psf matching
def psfs():
    yy, xx = np.mgrid[-12:13, -12:13]
    a = np.exp(-(xx**2 + yy**2) / (2 * 1.5**2))
    b = np.exp(-(xx**2 + yy**2) / (2 * 3.0**2))
    return a, b


@each('name,args', [('HanningWindow', ()), ('TukeyWindow', (0.5,)),
                                       ('CosineBellWindow', (0.3,)), ('TopHatWindow', (0.4,)),
                                       ('SplitCosineBellWindow', (0.3, 0.2)),
                                       ('TukeyWindow', (0.0,)), ('TukeyWindow', (1.0,))])
def test_windows(name, args):
    w = getattr(pm, name)(*args)
    keep(w((11, 11)))
    keep(w((8, 13)))


@each('reg,window', [(1e-4, None), (0.0, 'tukey'), (0.1, 'hann')])
def test_make_kernel(reg, window):
    a, b = psfs()
    win = {'tukey': pm.TukeyWindow(0.5), 'hann': pm.HanningWindow(), None: None}[window]
    keep(pm.make_kernel(a, b, window=win, regularization=reg))


@each('penalty', [None, 'laplacian', 'biharmonic', 'array'])
def test_make_wiener_kernel(penalty):
    a, b = psfs()
    if penalty == 'array':
        penalty = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0.0]])
    keep(pm.make_wiener_kernel(a, b, penalty=penalty, window=pm.TopHatWindow(0.6)))


@each('order,scales', [(3, (0.1, 0.05)), (1, (0.05, 0.11))])
def test_resize_psf(order, scales):
    keep(pm.resize_psf(psfs()[0], *scales, order=order))


# ---------------------------------------------------------------- datasets
def test_make_model_params_and_random_table():
    kt(ds.make_model_params((60, 80), 8, flux=(10, 20), sigma=(1, 2), min_separation=9,
                            border_size=(5, 10), seed=3))
    kt(ds.make_model_params((30, 30), 100, x_name='x_mean', y_name='y_mean', min_separation=8,
                            seed=1))
    kt(ds.make_random_models_table(6, {'flux': (1, 5), 'x_0': (0, 10)}, seed=2))


def test_params_table_to_models():
    tbl = Table({'x_0': [1.0, 2.0], 'y_0': [3.0, 4.0], 'flux': [5.0, 6.0], 'extra': [0, 1]})
    for m in ds.params_table_to_models(tbl, psf.CircularGaussianPSF(fwhm=2.5)):
        keep(m.parameters)


@each('method', ['center', 'interp', 'oversample', 'integrate'])
def test_make_model_image_discretize(method):
    tbl = Table({'x_0': [5.3, 0.0, 100.0], 'y_0': [6.7, 14.0, 100.0], 'flux': [10.0, 20, 30]})
    keep(ds.make_model_image((15, 17), psf.CircularGaussianPSF(fwhm=2.0), tbl, model_shape=(7, 7),
                             discretize_method=method, discretize_oversample=3))


def test_make_model_image_columns_local_bkg_bbox_map():
    tbl = QTable({'xx': [8.2, 15.0], 'yy': [7.1, 12.0], 'f': [10.0, 20.0] * u.Jy,
                  'local_bkg': [1.0, 2.0] * u.Jy, 'model_shape': [5, 9]})
    keep(ds.make_model_image((20, 22), psf.CircularGaussianPRF(fwhm=2.0), tbl, params_map={'x_0': 'xx', 'y_0': 'yy', 'flux': 'f'}).value)
    tbl.remove_column('model_shape')
    keep(ds.make_model_image((20, 22), psf.CircularGaussianPRF(fwhm=2.0), tbl, params_map={'x_0': 'xx', 'y_0': 'yy', 'flux': 'f'},
                             bbox_factor=2.0).value)


@each('dist', ['gaussian', 'poisson'])
def test_make_noise_image_and_poisson(dist):
    keep(ds.make_noise_image((7, 9), distribution=dist, mean=20, stddev=3, seed=6))
    keep(ds.apply_poisson_noise(np.linspace(0, 50, 20), seed=6))


@each('galactic', [False, True])
def test_make_wcs_and_gwcs(galactic):
    for w in (ds.make_wcs((40, 50), galactic=galactic), ds.make_gwcs((40, 50), galactic=galactic)):
        kv(w.pixel_to_world([0, 25.5], [0, 20]))


def test_example_images():
    keep(ds.make_4gaussians_image(noise=True)[::7, ::9])
    keep(ds.make_4gaussians_image(noise=False)[::5, ::5])
    keep(ds.make_100gaussians_image()[::17, ::23])


# ---------------------------------------------------------------- utils
def test_cutout_image_modes():
    data = np.arange(56).reshape(7, 8)
    for mode, pos, fill in (('trim', (0, 1), np.nan), ('partial', (6.4, 7.6), -1),
                            ('strict', (3, 3), 0)):
        c = ut.CutoutImage(data.astype(float), pos, (5, 4), mode=mode, fill_value=fill)
        keep(c.data)
        kv(list(c.slices_original) + list(c.slices_cutout))
        kv([c.bbox_original, c.bbox_cutout])
        keep(c.xyorigin)


@each('kw', [{}, {'overlap': False}, {'mask_pad': 3, 'zeropoint': 23.9},
                                {'sigma_clip': None, 'nsigma': 3}])
def test_image_depth(kw):
    data = bkg_data()
    mask = data > 30
    depth = ut.ImageDepth(3.0, napers=50, niters=3, seed=7, progress_bar=False, **kw)
    keep(depth(data, mask))
    keep(depth.fluxes)
    keep(depth.flux_limits)
    keep(depth.mag_limits)
    keep(depth.napers_used)


@each('gain', ['scalar', 'array', 'zero', 'units'])
def test_calc_total_error(gain):
    data = np.array([[-5.0, 0, 10], [100, 1000, 3]])
    bkg = np.full(data.shape, 2.0)
    if gain == 'units':
        keep(ut.calc_total_error(data * u.adu, bkg * u.adu, 2.0 * u.electron / u.adu).value)
    else:
        g = {'scalar': 2.5, 'array': np.array([[1.0, 2, 0], [3, 4, 5]]), 'zero': 0}[gain]
        keep(ut.calc_total_error(data, bkg, g))


def test_circular_footprint_radii():
    for r in (1, 2, 4):
        keep(ut.circular_footprint(r))
    keep(ut.circular_footprint(2, dtype=float))


@each('kw', [{}, {'n_neighbors': 1}, {'n_neighbors': 100, 'power': 2.0},
                                {'reg': 0.5, 'eps': 0.1}, {'conf_dist': None, 'reg': 0.1}])
def test_shepard_idw_interpolator(kw):
    rng = np.random.default_rng(12)
    coords = rng.uniform(0, 1, (30, 2))
    vals = np.sin(coords[:, 0] * 5) + coords[:, 1]
    f = ut.ShepardIDWInterpolator(coords, vals, weights=np.linspace(0.5, 2, 30))
    keep(f(np.vstack([rng.uniform(0, 1, (6, 2)), coords[:2]]), **kw))
    keep(f([0.5, 0.5], **kw))


def test_shepard_idw_interpolator_1d():
    f = ut.ShepardIDWInterpolator([0.0, 1.0, 3.0, 7.0], [1.0, 2.0, 0.0, 5.0])
    keep(f([-1.0, 0.0, 2.0, 10.0]))
    keep(f(2.5, dtype=np.float32))


def test_make_random_cmap_and_xycoords():
    keep(ut.make_random_cmap(8, seed=5).colors)
    from photutils.utils._coords import make_random_xycoords
    keep(make_random_xycoords(10, (0, 20), (5, 30), min_separation=4, seed=2))


# ---------------------------------------------------------------- isophote
def galaxy(eps=0.3, pa=0.6, noise=0.05, x0=32.0, y0=31.0):
    yy, xx = np.mgrid[:64, :64]
    xr = (xx - x0) * np.cos(pa) + (yy - y0) * np.sin(pa)
    yr = -(xx - x0) * np.sin(pa) + (yy - y0) * np.cos(pa)
    r = np.hypot(xr, yr / (1 - eps))
    return 100 * np.exp(-r / 8) + np.random.default_rng(9).normal(0, noise, xx.shape)


def geom(**kw):
    args = {'x0': 32, 'y0': 31, 'sma': 10, 'eps': 0.25, 'pa': 0.5}
    args.update(kw)
    return iso.EllipseGeometry(**args)


ISO_COLS = ['sma', 'intens', 'int_err', 'eps', 'ellip_err', 'pa', 'pa_err', 'x0', 'y0', 'rms',
            'pix_stddev', 'grad', 'grad_error', 'sarea', 'ndata', 'nflag', 'niter', 'stop_code',
            'tflux_e', 'tflux_c', 'npix_e', 'npix_c', 'a3', 'b3', 'a4', 'b4']


def test_harmonics():
    phi = np.linspace(0, 2 * np.pi, 25)
    y = 3 + np.sin(phi) - 0.5 * np.cos(2 * phi) + 0.2 * np.cos(3 * phi)
    keep(iso.first_and_second_harmonic_function(phi, [1, 2, 3, 4, 5]))
    kv(list(iso.fit_first_and_second_harmonics(phi, y)))
    for order in (3, 4):
        kv(list(iso.fit_upper_harmonic(phi, y, order)))


@each('linear', [False, True])
def test_ellipse_geometry_methods(linear):
    g = geom(linear_growth=linear, astep=0.2 if linear is False else 1.5)
    keep(g.radius(np.array([0, 0.5, 2.0, 4.0])))
    kv(list(g.initialize_sector_geometry(0.7)))
    keep(g.sector_angular_width)
    keep(g.sector_area)
    kv(list(g.bounding_ellipses()))
    kv(list(g.polar_angle_sector_limits()))
    kv(list(g.to_polar(40.0, 25.0)))
    kv(list(g.to_polar(np.array([32.0, 20, 40]), np.array([40.0, 31, 20]))))
    keep(g.update_sma(0.3))
    kv(list(g.reset_sma(0.3)))


def test_ellipse_geometry_find_center():
    g = geom(x0=34, y0=29)
    g.find_center(galaxy(), verbose=False)
    keep([g.x0, g.y0])
    g = geom(x0=34, y0=29)
    g.find_center(galaxy(), threshold=1e6, verbose=False)
    keep([g.x0, g.y0])


@each('mode,sma,linear', [('bilinear', 12, False), ('nearest_neighbor', 12, False),
                                             ('mean', 25, False), ('median', 25, True),
                                             ('mean', 4, False)])
def test_ellipse_sample_extract_update(mode, sma, linear):
    s = iso.EllipseSample(galaxy(), sma, geometry=geom(sma=sma, linear_growth=linear),
                          integrmode=mode)
    keep(s.extract())
    keep([s.total_points, s.actual_points, s.sector_area])
    s.update()
    keep([s.mean, s.gradient, s.gradient_error or 0, s.gradient_relative_error or 0])
    keep(s.coordinates())


def test_ellipse_sample_sigma_clip_and_off_image():
    img = galaxy()
    img[31, 40:45] = 1000
    s = iso.EllipseSample(img, 10, x0=32, y0=31, eps=0.3, position_angle=0.6, sclip=2.0, nclip=3)
    keep(s.extract())
    s = iso.EllipseSample(img, 45, x0=5, y0=5)
    keep(s.extract())
    keep([s.total_points, s.actual_points])


def test_ellipse_fitter_and_isophote():
    s = iso.EllipseSample(galaxy(), 10, geometry=geom())
    res = iso.EllipseFitter(s).fit()
    dump_cat(res, ISO_COLS)
    kv(list(res.sampled_coordinates()))
    kt(res.to_table())


def test_central_ellipse_fitter_and_central_pixel():
    s = iso.sample.CentralEllipseSample(galaxy(), 0.0, geometry=geom(sma=0.0))
    from photutils.isophote.fitter import CentralEllipseFitter
    res = CentralEllipseFitter(s).fit()
    dump_cat(res, ['intens', 'x0', 'y0', 'eps', 'pa', 'stop_code'])


@each('kw', [
    {}, {'linear': True, 'step': 3.0}, {'integrmode': 'median', 'sclip': 2.0, 'nclip': 2},
    {'fix_center': True, 'fix_pa': True}, {'fix_eps': True, 'maxrit': 9.0},
])
def test_ellipse_fit_image_options(kw):
    ell = iso.Ellipse(galaxy(), geom())
    args = {'maxsma': 24, 'step': 0.4}
    args.update(kw)
    dump_cat(ell.fit_image(**args), ISO_COLS)


def test_ellipse_fit_image_minsma_positive_and_noisy():
    ell = iso.Ellipse(galaxy(noise=3.0), geom(), threshold=0.5)
    ell.set_threshold(0.2)
    dump_cat(ell.fit_image(sma0=8, minsma=5, maxsma=30, step=0.5, maxgerr=1.0), ISO_COLS)


def test_ellipse_fit_isophote_single_noniterate():
    ell = iso.Ellipse(galaxy(), geom())
    dump_cat(ell.fit_isophote(14), ISO_COLS)
    dump_cat(ell.fit_isophote(14, noniterate=True, integrmode='nearest_neighbor'), ISO_COLS)
    dump_cat(ell.fit_isophote(0.0), ['intens', 'x0', 'y0'])


def isolist():
    return iso.Ellipse(galaxy(), geom()).fit_image(maxsma=22, step=0.4)


def test_isophote_list_methods():
    lst = isolist()
    for cols in ('main', 'all'):
        kt(lst.to_table(columns=cols))
    kt(lst.to_table(columns=['sma', 'eps']))
    c = lst.get_closest(9.3)
    keep([c.sma, c.intens])
    keep(lst[2:5].sma)
    keep((lst[:3] + lst[-2:]).sma)


@each('kw', [{}, {'fill': -1.0, 'high_harmonics': True},
                                {'sma_interval': 0.5}])
def test_build_ellipse_model(kw):
    keep(iso.build_ellipse_model((64, 64), isolist(), **kw)[::2, ::2])


# ---------------------------------------------------------------- more paths
def test_aperture_photometry_nan_data_masked_and_unmasked_zero_overlap():
    data = star_image()
    data[14, 15] = np.nan
    error = np.ones(data.shape)
    aper = ap.CircularAperture([(15, 14), (-20, -20), (60.5, 50.5)], 4)
    kt(ap.aperture_photometry(data, aper, error=error))
    kt(ap.aperture_photometry(data, aper, error=error, mask=np.isnan(data)))
    kt(ap.aperture_photometry(data.astype(np.float32), ap.RectangularAperture((15, 14), 3, 3)))


def test_aperture_stats_cutouts_and_moments():
    data = star_image()
    data[14, 16] = np.nan
    mask = np.zeros(data.shape, bool)
    mask[13, 15] = True
    st = ap.ApertureStats(data, ap.CircularAperture((15.3, 14.8), 4), mask=mask,
                          error=np.ones(data.shape))
    for name in ('data_cutout', 'data_sumcutout', 'error_sumcutout', 'moments',
                 'moments_central', 'cutout_centroid'):
        kv(getattr(st, name))


def test_source_catalog_cutout_properties_and_indices():
    data, seg = blended()
    cat = sg.SourceCatalog(data, seg, error=np.ones(data.shape),
                           background=np.full(data.shape, 1.5))
    dump_cat(cat, ['segment', 'segment_ma', 'data', 'error', 'background', 'convdata',
                   'cutout_minval_index', 'cutout_maxval_index', 'minval_index',
                   'maxval_index', 'cutout_centroid', 'cutout_centroid_win',
                   'cutout_centroid_quad', 'moments', 'bbox_xmin', 'bbox_ymax',
                   'segment_area', 'slices'])


def test_segmentation_image_data_setter_resets_and_large_labels():
    s = segm()
    keep(s.areas)
    new = np.zeros((6, 6), np.int32)
    new[0:2, 0:2] = 1000
    new[4:6, 4:6] = 5
    s.data = new
    dump_seg(s)
    keep(s.missing_labels[:10])
    s.relabel_consecutive()
    dump_seg(s)


def test_stdpsfgrid_from_file(tmp_path):
    hdr = fits.Header({'NXPSFS': 2, 'NYPSFS': 2, 'IPSFX01': 1, 'IPSFX02': 101,
                       'JPSFY01': 1, 'JPSFY02': 201})
    path = tmp_path / 'STDPSF_NIRCA1_F150W.fits'
    fits.writeto(path, gridded((2, 2)).data, hdr)
    g = psf.STDPSFGrid(str(path))
    keep(g.grid_xypos)
    keep(g.oversampling)
    keep(g.data.sum(axis=(1, 2)))


def test_psf_flag_definitions_lookup():
    from photutils.psf.flags import PSF_FLAGS
    keep(PSF_FLAGS.bit_values)
    for name in PSF_FLAGS.names:
        keep(PSF_FLAGS.get_bit_value(name))
        keep(PSF_FLAGS.get_definition(name).bit_value)


def test_isophote_list_sort_append_extend_attributes():
    lst = isolist()
    part = lst[5:]
    part.extend(lst[:5])
    part.sort()
    keep(part.sma)
    part.append(lst[3])
    keep(part.intens)
    part.insert(0, lst[-1])
    for name in ('pa_err', 'x0_err', 'y0_err', 'grad_r_error', 'valid', 'a3_err', 'b4_err'):
        keep(getattr(part, name))


def test_isophote_fix_geometry_and_fitter_options():
    img = galaxy(noise=1.0)
    first = iso.EllipseFitter(iso.EllipseSample(img, 8, geometry=geom(sma=8))).fit()
    s = iso.EllipseSample(img, 20, geometry=geom(sma=20))
    res = iso.EllipseFitter(s).fit(conver=0.001, minit=3, maxit=5, fflag=0.9, maxgerr=0.1,
                                   going_inwards=True)
    dump_cat(res, ['eps', 'pa', 'x0', 'y0', 'stop_code', 'niter'])
    res.fix_geometry(first)
    dump_cat(res, ['eps', 'pa', 'x0', 'y0'])


def test_ellipse_fit_on_flat_noise_fails_gracefully():
    img = np.random.default_rng(13).normal(10, 1, (64, 64))
    lst = iso.Ellipse(img, geom()).fit_image(maxsma=20, step=0.5)
    keep(len(lst))
    if len(lst):
        dump_cat(lst, ['sma', 'eps', 'pa', 'intens', 'stop_code'])


def test_make_model_params_with_shape_parameters_then_model_image():
    tbl = ds.make_model_params((10, 10), 3, x_fwhm=(1, 2), theta=(0, 90), min_separation=0,
                               seed=5)
    kt(tbl)
    keep(ds.make_model_image((10, 10), psf.GaussianPRF(), tbl, discretize_method='center'))
    keep(ds.apply_poisson_noise(np.zeros((3, 3)), seed=1))
