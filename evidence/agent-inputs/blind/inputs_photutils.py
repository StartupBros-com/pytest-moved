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
import warnings

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.modeling.models import Gaussian2D, Moffat2D, Sersic2D
from astropy.nddata import NDData, StdDevUncertainty
from astropy.stats import SigmaClip
from astropy.table import QTable, Table

from photutils import aperture as ap
from photutils import background as bg
from photutils import centroids as cen
from photutils import datasets as ds
from photutils import detection as det
from photutils import isophote as iso
from photutils import morphology as morph
from photutils import profiles as prof
from photutils import psf
from photutils import psf_matching as pm
from photutils import segmentation as seg
from photutils import utils as ut


def keep_table(tbl, cols=None):
    """Keep every numeric column of an astropy table."""
    if tbl is None:
        keep(-1)
        return
    keep(len(tbl))
    for name in (cols or tbl.colnames):
        col = tbl[name]
        if isinstance(col, SkyCoord):
            keep(col.spherical.lon.deg)
            keep(col.spherical.lat.deg)
        elif col.dtype.kind in "fiub":
            keep(col.value if isinstance(col, u.Quantity) else col)


def keep_attrs(obj, names):
    for name in names:
        value = getattr(obj, name)
        if isinstance(value, SkyCoord):
            keep(value.spherical.lon.deg)
            keep(value.spherical.lat.deg)
        else:
            keep(value)


def stars(shape=(64, 64), noise=1.0, seed=1, sources=None):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:shape[0], :shape[1]]
    if sources is None:
        sources = [(100, 15.3, 14.7, 2.0, 2.0, 0), (60, 45.6, 20.2, 2.5, 1.5, 0.5),
                   (150, 30.1, 44.8, 1.8, 1.8, 0), (40, 52.0, 51.5, 3.0, 2.0, 1.2)]
    data = np.zeros(shape)
    for amp, x0, y0, sx, sy, th in sources:
        data += Gaussian2D(amp, x0, y0, sx, sy, th)(x, y)
    return data + rng.normal(0, noise, shape)


def noise_field(shape=(60, 70), seed=2):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:shape[0], :shape[1]]
    data = 10 + 0.05 * x + 0.02 * y + rng.normal(0, 2, shape)
    data[rng.integers(0, shape[0], 30), rng.integers(0, shape[1], 30)] += 100
    return data


POS = [(15.3, 14.7), (45.6, 20.2), (1.0, 62.0)]


# ---------------------------------------------------------------- aperture
def _apertures():
    return [ap.CircularAperture(POS, 4.3),
            ap.CircularAnnulus(POS, 3.0, 7.5),
            ap.EllipticalAperture(POS, 6.0, 2.5, theta=0.7),
            ap.EllipticalAnnulus(POS, 3.0, 7.0, 4.0, theta=2.1),
            ap.EllipticalAnnulus(POS, 3.0, 7.0, 4.0, b_in=0.5, theta=35 * u.deg),
            ap.RectangularAperture(POS, 6.0, 3.0, theta=0.4),
            ap.RectangularAnnulus(POS, 3.0, 8.0, 6.0),
            ap.RectangularAnnulus(POS, 3.0, 8.0, 6.0, h_in=1.0, theta=-1.0)]


@pytest.mark.parametrize("index", range(2))
def test_do_photometry_exact_circles_ellipses_then_rectangles_with_error_and_mask(index):
    data = stars()
    mask = np.zeros(data.shape, bool)
    mask[13:16, 16:18] = True
    for aper in _apertures()[[0, 5][index]:[5, 8][index]]:
        total, err = aper.do_photometry(data, error=np.sqrt(np.abs(data) + 1), mask=mask)
        keep(total)
        keep(err)
        keep(aper.area)
        keep(aper.area_overlap(data, mask=mask))


def test_aperture_photometry_list_of_all_shapes_by_method():
    for method, subpixels in [("center", 5), ("subpixel", 1), ("subpixel", 7)]:
        keep_table(ap.aperture_photometry(stars(), _apertures(), method=method, subpixels=subpixels))


def test_aperture_photometry_nddata_with_units_uncertainty_mask():
    data = stars()
    mask = data > 90
    nd = NDData(data, unit="Jy", uncertainty=StdDevUncertainty(np.full(data.shape, 2.0)), mask=mask)
    keep_table(ap.aperture_photometry(nd, ap.CircularAperture(POS, 5)))


def test_aperture_photometry_integer_data_nan_and_offimage_positions():
    data = stars().astype(int)
    keep_table(ap.aperture_photometry(data, ap.CircularAperture([(-20, -20), (-2, 5), (63.5, 63.5)], 4)))
    fdata = stars()
    fdata[14, 15] = np.nan
    keep_table(ap.aperture_photometry(fdata, ap.CircularAperture((15, 14), 4), error=fdata * 0 + 1))


def test_aperture_photometry_sky_aperture_with_wcs():
    data = stars()
    wcs = ds.make_wcs(data.shape)
    sky = wcs.pixel_to_world([15.3, 45.6], [14.7, 20.2])
    for aper in [ap.SkyCircularAperture(sky, 0.4 * u.arcsec),
                 ap.SkyEllipticalAnnulus(sky, 0.2 * u.arcsec, 0.6 * u.arcsec, 0.4 * u.arcsec, theta=30 * u.deg),
                 ap.SkyRectangularAperture(sky, 0.6 * u.arcsec, 0.3 * u.arcsec, theta=70 * u.deg)]:
        keep_table(ap.aperture_photometry(data, aper, wcs=wcs))


@pytest.mark.parametrize("maker", ["make_wcs", "make_gwcs"])
def test_to_sky_and_back_each_shape(maker):
    wcs = getattr(ds, maker)((64, 64), galactic=(maker == "make_wcs"))
    for aper in _apertures():
        sky = aper.to_sky(wcs)
        back = sky.to_pixel(wcs)
        keep(back.positions)
        for name in aper._params[1:]:
            value = getattr(sky, name)
            keep(value.value)
            keep(getattr(back, name) if name != "theta" else back.theta.to_value(u.rad))


def test_to_mask_small_and_offset_apertures():
    for method in ["exact", "center", "subpixel"]:
        for aper in [ap.CircularAperture((2.5, 2.5), 0.3), ap.EllipticalAperture((3.2, 4.1), 3, 0.4, theta=1.0),
                     ap.RectangularAperture((3.5, 4.5), 2.0, 2.0), ap.CircularAnnulus((3.0, 3.0), 1.0, 1.2)]:
            mask = aper.to_mask(method=method, subpixels=4)
            keep(mask.data)
            keep(aper.bbox.extent)


def test_aperture_mask_to_image_cutout_multiply_get_values_partial_overlap():
    data = stars()
    mask = ap.CircularAperture((1.2, 62.1), 4).to_mask()
    keep(mask.to_image(data.shape))
    keep(mask.cutout(data, fill_value=np.nan))
    keep(mask.multiply(data, fill_value=-1))
    keep(mask.get_values(data))
    keep(mask.get_values(data, mask=data > 0))
    inner = ap.CircularAperture((20, 20), 2).to_mask()
    keep(inner.cutout(data * u.Jy, copy=True).value)
    outside = ap.CircularAperture((-30, -30), 2).to_mask()
    keep(outside.cutout(data) is None)
    keep(outside.get_values(data).size)


def test_bounding_box_from_float_union_intersection():
    a = ap.BoundingBox.from_float(-1.5, 4.49, 2.5, 8.5)
    b = ap.BoundingBox(3, 9, 0, 4)
    for box in [a, b, a | b, a & b]:
        keep(box.shape)
        keep(box.center)
        keep(box.extent)
    keep((a & ap.BoundingBox(20, 25, 20, 25)) is None)
    large, small = a.get_overlap_slices((6, 3))
    keep([[s.start, s.stop] for s in large + small])
    r = a.to_aperture()
    keep(r.positions)
    keep([r.w, r.h])


def test_aperture_indexing_iteration_copy_equality():
    aper = ap.CircularAperture(POS, 3)
    keep(len(aper))
    keep(aper[1].positions)
    keep(aper[1:].positions)
    keep([a.positions for a in aper])
    keep(aper.copy() == aper)
    keep(aper != ap.CircularAperture(POS, 3.1))


def test_region_to_aperture_and_back():
    from regions import PixCoord, CirclePixelRegion, EllipseAnnulusPixelRegion, RectanglePixelRegion

    regs = [CirclePixelRegion(PixCoord(3, 4), 2.5),
            RectanglePixelRegion(PixCoord(3, 4), 5, 2, angle=20 * u.deg),
            EllipseAnnulusPixelRegion(PixCoord(5, 6), 2, 6, 3, 8, angle=50 * u.deg)]
    data = stars()
    for reg in regs:
        aper = ap.region_to_aperture(reg)
        keep(aper.do_photometry(data)[0])
        keep(aper.area)
        back = ap.aperture_to_region(aper)
        keep(back.area)
    keep_table(ap.aperture_photometry(data, regs[0]))


STAT_PROPS = ["sum", "sum_err", "min", "max", "mean", "median", "mode", "std", "mad_std", "var",
              "biweight_location", "biweight_midvariance", "center_aper_area", "sum_aper_area",
              "gini", "xcentroid", "ycentroid", "bbox_xmin", "bbox_xmax", "bbox_ymin", "bbox_ymax"]
SHAPE_PROPS = ["moments", "moments_central", "cutout_centroid", "covariance", "covariance_eigvals",
               "semimajor_sigma", "semiminor_sigma", "fwhm", "orientation", "eccentricity",
               "elongation", "ellipticity", "covar_sigx2", "covar_sigy2", "covar_sigxy", "cxx",
               "cyy", "cxy", "inertia_tensor"]


def test_aperture_stats_statistics_by_sum_method():
    for sum_method in ["exact", "center", "subpixel"]:
        data = stars()
        stats = ap.ApertureStats(data, ap.CircularAperture(POS, 6.2), error=np.full(data.shape, 1.5),
                                 sum_method=sum_method, subpixels=3)
        keep_attrs(stats, STAT_PROPS)


def test_aperture_stats_shape_properties_annulus_and_circle():
    data = stars(noise=0.3)
    keep_attrs(ap.ApertureStats(data, ap.CircularAperture(POS, 6)), SHAPE_PROPS)
    keep_attrs(ap.ApertureStats(data, ap.CircularAnnulus((15, 15), 3, 8)), SHAPE_PROPS)


def test_aperture_stats_sigma_clip_mask_local_bkg_units():
    data = noise_field() * u.adu
    mask = np.zeros(data.shape, bool)
    mask[10:20, 10:14] = True
    stats = ap.ApertureStats(data, ap.EllipticalAperture([(12, 15), (40, 30)], 9, 6, theta=0.3),
                             error=data * 0 + 2 * u.adu, mask=mask, sigma_clip=SigmaClip(2.5),
                             local_bkg=[10, 12] * u.adu)
    keep_attrs(stats, STAT_PROPS)


def test_aperture_stats_sky_aperture_wcs_fully_masked_and_outside():
    data = stars()
    wcs = ds.make_wcs(data.shape)
    mask = np.zeros(data.shape, bool)
    mask[35:55, 20:40] = True
    sky = wcs.pixel_to_world([15.3, 30.1, 300], [14.7, 44.8, 300])
    stats = ap.ApertureStats(data, ap.SkyCircularAperture(sky, 0.3 * u.arcsec), wcs=wcs, mask=mask)
    keep_attrs(stats, ["sum", "mean", "max", "xcentroid", "fwhm", "sky_centroid", "sky_centroid_icrs"])
    keep_table(stats.to_table(["id", "sum", "median", "sum_aper_area"]))


def test_aperture_stats_scalar_negative_and_constant_data():
    stats = ap.ApertureStats(-stars(), ap.RectangularAperture((15, 15), 7, 5, theta=1.1))
    keep_attrs(stats, STAT_PROPS + SHAPE_PROPS)
    flat = ap.ApertureStats(np.full((9, 9), 3.0), ap.CircularAperture((4, 4), 2.5))
    keep_attrs(flat, ["mean", "std", "gini", "mode", "biweight_midvariance", "fwhm", "eccentricity"])


def test_aperture_stats_single_pixel_and_line_source_covariance():
    data = np.zeros((11, 11))
    data[5, 5] = 10
    data2 = np.zeros((11, 11))
    data2[5, 2:9] = 3
    for d in (data, data2):
        keep_attrs(ap.ApertureStats(d, ap.CircularAperture((5, 5), 4)), SHAPE_PROPS)


def test_aperture_stats_get_ids_and_table():
    stats = ap.ApertureStats(stars(), ap.CircularAperture(POS, 4))
    keep(stats.get_id(2).sum)
    keep(stats.get_ids([3, 1]).mean)
    keep(stats[1:].id)
    keep_table(stats.to_table())


# ---------------------------------------------------------------- background
@pytest.mark.parametrize("name", ["MeanBackground", "MedianBackground", "ModeEstimatorBackground",
                                  "MMMBackground", "SExtractorBackground", "BiweightLocationBackground",
                                  "StdBackgroundRMS", "MADStdBackgroundRMS", "BiweightScaleBackgroundRMS"])
def test_background_estimator_default_axis_masked_noclip(name):
    data = noise_field((12, 15))
    data[0, :] = np.nan
    data[2, 3] = np.nan
    cls = getattr(bg, name)
    keep(cls()(data))
    keep(cls()(data, axis=0))
    keep(cls()(data, axis=1, masked=True))
    keep(cls(sigma_clip=None)(data[1:]))
    keep(cls(sigma_clip=SigmaClip(1.5, maxiters=2))(np.ma.masked_greater(data, 14)))


def test_background_estimators_with_custom_factors_and_skewed_data():
    data = np.random.default_rng(3).exponential(5, (20, 20))
    keep(bg.ModeEstimatorBackground(median_factor=2.5, mean_factor=1.5)(data))
    keep(bg.SExtractorBackground(sigma_clip=None)(data))
    keep(bg.SExtractorBackground()(np.full(5, 2.0)))
    keep(bg.BiweightLocationBackground(c=3.0, M=np.float64(4.0))(data))
    keep(bg.BiweightScaleBackgroundRMS(c=6.0, M=np.float64(4.0))(data))


def _keep_b2d(b, images=True):
    keep_attrs(b, ["background_mesh", "background_rms_mesh", "npixels_mesh", "background_median",
                   "background_rms_median"])
    if images:
        keep(b.background)
        keep(b.background_rms)


def test_background2d_default():
    _keep_b2d(bg.Background2D(noise_field(), 10))
    keep(bg.Background2D(noise_field(), 10).npixels_map)


def test_background2d_box_not_dividing_shape():
    _keep_b2d(bg.Background2D(noise_field((53, 67)), (12, 15)))


def test_background2d_only_extra_row_or_column():
    _keep_b2d(bg.Background2D(noise_field((55, 60)), 10, filter_size=1))
    _keep_b2d(bg.Background2D(noise_field((60, 55)), 10, filter_size=(1, 3)))


def test_background2d_mask_and_exclude_percentile():
    data = noise_field()
    mask = np.zeros(data.shape, bool)
    mask[5:33, 8:41] = True
    for pct in (20, 50, 100):
        _keep_b2d(bg.Background2D(data, 10, mask=mask, exclude_percentile=pct), images=(pct == 50))


def test_background2d_coverage_mask_fill_value():
    data = noise_field()
    cov = np.zeros(data.shape, bool)
    cov[:, :25] = True
    _keep_b2d(bg.Background2D(data, 10, coverage_mask=cov, fill_value=-7.0))


def test_background2d_filter_threshold():
    data = noise_field()
    data[20:30, 30:40] += 50
    for thresh in (0.0, 14.0, 1000.0):
        _keep_b2d(bg.Background2D(data, 10, filter_size=3, filter_threshold=thresh), images=False)


def test_background2d_estimators_and_sigma_clip_none():
    _keep_b2d(bg.Background2D(noise_field(), 15, sigma_clip=None, bkg_estimator=bg.MedianBackground(),
                              bkgrms_estimator=bg.MADStdBackgroundRMS(), filter_size=5))


def test_background2d_integer_data_with_units():
    data = noise_field().astype(int) * u.ct
    b = bg.Background2D(data, 20, bkg_estimator=bg.BiweightLocationBackground())
    _keep_b2d(b)


def test_background2d_nonfinite_data_and_constant_data():
    data = noise_field()
    data[3:9, 3:30] = np.nan
    data[40, 40] = np.inf
    _keep_b2d(bg.Background2D(data, 10))
    _keep_b2d(bg.Background2D(np.full((30, 30), 4.0), 7))


def test_background2d_idw_and_zoom_interpolators():
    for interp in (bg.BkgIDWInterpolator(n_neighbors=4, power=2.0, reg=0.1),
                   bg.BkgZoomInterpolator(order=1, clip=False, mode="nearest")):
        b = bg.Background2D(noise_field(), 12, interpolator=interp)
        keep(b.background)
        keep(b.background_rms)


def test_background2d_single_box():
    _keep_b2d(bg.Background2D(noise_field(), (60, 70)))


def test_local_background_scalar_array_mask_estimator():
    data = noise_field()
    local = bg.LocalBackground(4, 9)
    keep(local(data, 20, 20))
    keep(local(data, [2, 68, 35.5], [2, 58, 30.5], mask=data > 40))
    keep(bg.LocalBackground(3, 6, bg.MeanBackground(sigma_clip=None))(data, [10, 30], [10, 30]))


# ---------------------------------------------------------------- centroids
def _blob(seed=4, noise=0.5):
    return stars((21, 25), noise, seed, [(50, 13.4, 8.7, 2.5, 1.8, 0.6)])


def test_centroid_com_plain_mask_nan_3d_and_zero_sum():
    data = _blob()
    keep(cen.centroid_com(data))
    keep(cen.centroid_com(data, mask=data < 3))
    data[2, 2] = np.nan
    keep(cen.centroid_com(data))
    keep(cen.centroid_com(np.random.default_rng(1).random((3, 4, 5))))
    keep(cen.centroid_com(np.array([0, 1, 4, 2.0])))
    keep(cen.centroid_com(np.zeros((4, 4))))


def test_centroid_quadratic_boxsizes_mask_nan_and_edge():
    data = _blob()
    keep(cen.centroid_quadratic(data))
    keep(cen.centroid_quadratic(data, fit_boxsize=3))
    keep(cen.centroid_quadratic(data, fit_boxsize=(7, 3)))
    mask = np.zeros(data.shape, bool)
    mask[8, 12] = True
    keep(cen.centroid_quadratic(data, mask=mask))
    keep(cen.centroid_quadratic(data[:, 12:]))
    keep(cen.centroid_quadratic(data[7:, :]))
    keep(cen.CentroidQuadratic(fit_boxsize=9)(data))


def test_centroid_quadratic_peak_guess_and_search_box():
    data = stars()
    keep(cen.centroid_quadratic(data, xpeak=45, ypeak=21))
    keep(cen.centroid_quadratic(data, xpeak=42.6, ypeak=23.4, search_boxsize=11))


def test_centroid_quadratic_no_maximum_and_too_few_points():
    y, x = np.mgrid[:7, 7:14]
    saddle = (x - 10.0) ** 2 - (y - 3.0) ** 2
    saddle[3, 3] = 100
    keep(cen.centroid_quadratic(saddle))
    data = np.full((7, 7), np.nan)
    data[3, 3] = 5
    data[3, 4] = 2
    keep(cen.centroid_quadratic(data))


def test_centroid_1dg_and_2dg_plain_error_mask():
    data = _blob()
    error = np.sqrt(np.abs(data) + 1)
    mask = np.zeros(data.shape, bool)
    mask[:, 3] = True
    mask[9, 13] = True
    for func in (cen.centroid_1dg, cen.centroid_2dg):
        keep(np.round(func(data), 6))
        keep(np.round(func(data, error=error), 6))
        keep(np.round(func(data, mask=mask), 6))
        keep(np.round(func(data - 20), 6))


def test_centroid_sources_each_function_including_edge():
    for func in ["centroid_com", "centroid_quadratic", "centroid_1dg", "centroid_2dg"]:
        data = stars()
        x, y = cen.centroid_sources(data, [15, 46, 1, 62], [15, 20, 1, 60], box_size=9,
                                    centroid_func=getattr(cen, func))
        keep(np.round(x, 5))
        keep(np.round(y, 5))


def test_centroid_sources_footprint_mask_error_and_rect_box():
    data = stars()
    fp = np.array([[0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 0]])
    keep(cen.centroid_sources(data, [15, 30], [15, 45], footprint=fp))
    keep(cen.centroid_sources(data, [15, 30], [15, 45], box_size=(7, 13), mask=data > 100))
    keep(np.round(cen.centroid_sources(data, 30, 45, error=np.ones(data.shape), centroid_func=cen.centroid_2dg), 5))


# ---------------------------------------------------------------- detection
def test_find_peaks_default_npeaks_border():
    data = stars()
    keep_table(det.find_peaks(data, 5.0))
    keep_table(det.find_peaks(data, 5.0, npeaks=2))
    keep_table(det.find_peaks(data, 1.0, box_size=7, border_width=(16, 3)))


def test_find_peaks_footprint_mask_threshold_array_nan_units():
    data = stars()
    data[0, 0:5] = np.nan
    fp = ut.circular_footprint(4)
    keep_table(det.find_peaks(data, 8.0, footprint=fp, mask=data > 120))
    keep_table(det.find_peaks(data * u.Jy, np.full(data.shape, 20.0) * u.Jy, box_size=(5, 11)))


def test_find_peaks_centroid_func_and_wcs():
    data = stars()
    wcs = ds.make_wcs(data.shape)
    tbl = det.find_peaks(data, 10.0, box_size=9, centroid_func=cen.centroid_quadratic, wcs=wcs,
                         error=np.ones(data.shape))
    keep_table(tbl)


def test_find_peaks_plateau_negative_and_no_peaks():
    data = np.zeros((10, 10))
    data[4:6, 4:6] = 5
    keep_table(det.find_peaks(data, 1))
    keep_table(det.find_peaks(data - 10, -8))
    keep(det.find_peaks(data, 100) is None)
    keep(det.find_peaks(np.ones((5, 5)), 0) is None)


def _field():
    src = [(80, 12.3, 12.6, 1.6, 1.6, 0), (50, 40.4, 15.1, 2.0, 1.5, 0.8), (120, 25.2, 38.7, 1.7, 1.7, 0),
           (30, 50.5, 48.2, 1.5, 1.5, 0), (70, 3.0, 55.0, 1.6, 1.6, 0), (60, 29.0, 40.0, 1.6, 1.6, 0)]
    return stars(noise=1.0, seed=7, sources=src)


@pytest.mark.parametrize("part", range(3))
def test_dao_star_finder_options(part):
    for kwargs in [
    {}, {"ratio": 0.6, "theta": 30.0}, {"sigma_radius": 2.5}, {"exclude_border": True},
    {"brightest": 2}, {"peakmax": 75.0}, {"min_separation": 8.0},
    {"sharplo": 0.0, "sharphi": 2.0, "roundlo": -2.0, "roundhi": 2.0},
    {"xycoords": np.array([[12, 13], [40, 15], [33, 33], [2, 2]])},
][part::3]:
        keep_table(det.DAOStarFinder(8.0, 3.8, **kwargs)(_field()))


def test_dao_star_finder_mask_units_and_none():
    data = _field()
    finder = det.DAOStarFinder(10.0 * u.Jy, 4.0)
    keep_table(finder(data * u.Jy, mask=data > 100))
    keep(det.DAOStarFinder(1e6, 3.0)(data) is None)


@pytest.mark.parametrize("part", range(2))
def test_iraf_star_finder_options(part):
    for kwargs in [
    {}, {"minsep_fwhm": 0.5, "sharplo": 0.0, "sharphi": 3.0, "roundhi": 1.0},
    {"exclude_border": True, "brightest": 3}, {"peakmax": 75.0, "min_separation": 2.0},
    {"xycoords": np.array([[12, 13], [25, 39], [50, 48]]), "sigma_radius": 2.0},
][part::2]:
        keep_table(det.IRAFStarFinder(8.0, 3.8, **kwargs)(_field()))


def test_star_finder_kernel_options():
    kernel = np.asarray(seg.make_2dgaussian_kernel(3.5, 9).array)
    for kwargs in [{}, {"min_separation": 0, "exclude_border": True}, {"brightest": 2, "peakmax": 90}]:
        keep_table(det.StarFinder(8.0, kernel.copy(), **kwargs)(_field()))
    ell = Gaussian2D(1, 5, 3, 3, 1, 0.5)(*np.meshgrid(np.arange(11), np.arange(7)))
    data = _field()
    keep_table(det.StarFinder(8.0, ell)(data, mask=data > 100))


# ---------------------------------------------------------------- segmentation
def _segdata():
    src = [(100, 15, 15, 3, 3, 0), (70, 22, 17, 2.5, 2.5, 0), (60, 45, 20, 4, 2, 0.6),
           (80, 30, 45, 3, 2, 2.0), (50, 2, 55, 3, 3, 0)]
    return stars(noise=1.0, seed=11, sources=src)


def _segm():
    return seg.detect_sources(_segdata(), 5.0, 8)


def _keep_segm(s):
    keep(s.data)
    keep(s.labels)
    keep(s.areas)


def test_detect_threshold_defaults_and_inputs():
    data = noise_field((20, 20))
    keep(seg.detect_threshold(data, 2.0))
    keep(seg.detect_threshold(data, 3.0, mask=data > 50, sigma_clip=SigmaClip(2.0)))
    keep(seg.detect_threshold(data, 1.5, background=10.0))
    keep(seg.detect_threshold(data, 1.5, error=data * 0.1))
    keep(seg.detect_threshold(data * u.Jy, 1.5, background=data * u.Jy, error=1.0 * u.Jy).value)


def test_detect_sources_connectivity_npixels_mask():
    data = _segdata()
    _keep_segm(seg.detect_sources(data, 3.0, 5, connectivity=4))
    _keep_segm(seg.detect_sources(data, 3.0, 40))
    _keep_segm(seg.detect_sources(data, 5.0, 8, mask=data > 60))


def test_deblend_sources_modes():
    for mode in ["exponential", "linear", "sinh"]:
        data = _segdata()
        out = seg.deblend_sources(data, _segm(), 5, mode=mode, progress_bar=False)
        _keep_segm(out)
        keep(out.deblended_labels)


def test_deblend_sources_options_and_negative_data():
    data = _segdata()
    segm = _segm()
    _keep_segm(seg.deblend_sources(data, segm, 5, nlevels=4, contrast=0.3, progress_bar=False))
    _keep_segm(seg.deblend_sources(data, segm, 5, contrast=0, relabel=False, connectivity=4, progress_bar=False))
    _keep_segm(seg.deblend_sources(data, segm, 5, labels=[segm.labels[0]], contrast=1.0, progress_bar=False))
    _keep_segm(seg.deblend_sources(data - 30, segm, 5, progress_bar=False))


def test_source_finder_with_and_without_deblend():
    data = _segdata()
    for kwargs in [{}, {"deblend": False, "connectivity": 4}, {"nlevels": 8, "relabel": False}]:
        _keep_segm(seg.SourceFinder(8, progress_bar=False, **kwargs)(data, 5.0))
    keep(seg.SourceFinder(8, progress_bar=False)(data, 1e5) is None)


def test_make_2dgaussian_kernel_modes():
    for size in [(5, 5), (7, 11)]:
        for mode in ("oversample", "center", "integrate"):
            keep(seg.make_2dgaussian_kernel(2.7, size, mode=mode, oversampling=4).array)


def _labels_array():
    a = np.zeros((10, 12), int)
    a[0:3, 0:3] = 1
    a[2:5, 5:9] = 4
    a[4, 6] = 0
    a[7:10, 9:12] = 7
    a[6:8, 1:4] = 9
    a[8, 5] = 4
    return a


def test_segmentation_image_properties():
    s = seg.SegmentationImage(_labels_array())
    keep_attrs(s, ["labels", "nlabels", "max_label", "areas", "background_area", "is_consecutive",
                   "missing_labels"])
    keep([[b.ixmin, b.ixmax, b.iymin, b.iymax] for b in s.bbox])
    keep(s.get_index(7))
    keep(s.get_indices([9, 1]))
    keep(s.get_area(4))
    keep(s.get_areas([9, 1]))
    keep([p.area for p in s.polygons if p is not None])


def test_segmentation_segments_and_cutouts():
    s = seg.SegmentationImage(_labels_array())
    data = np.arange(120.0).reshape(10, 12)
    for segment in s.segments:
        keep(segment.area)
        keep(segment.data)
        keep(segment.make_cutout(data, masked_array=True))


def test_segmentation_keep_remove_reassign():
    for relabel in [False, True]:
        for method, args in [("keep_label", (4,)), ("keep_labels", ([9, 4],)), ("remove_label", (4,)),
                             ("remove_labels", ([1, 9],)), ("reassign_label", (9, 1)),
                             ("reassign_labels", ([1, 7], 20))]:
            s = seg.SegmentationImage(_labels_array())
            getattr(s, method)(*args, relabel=relabel)
            _keep_segm(s)


def test_segmentation_remove_border_and_masked_labels():
    for partial in [True, False]:
        s = seg.SegmentationImage(_labels_array())
        s.remove_border_labels(2, partial_overlap=partial)
        _keep_segm(s)
        s = seg.SegmentationImage(_labels_array())
        mask = np.zeros((10, 12), bool)
        mask[:4, :7] = True
        s.remove_masked_labels(mask, partial_overlap=partial, relabel=True)
        _keep_segm(s)


def test_segmentation_relabel_consecutive_and_source_mask():
    s = seg.SegmentationImage(_labels_array())
    keep(s.make_source_mask())
    keep(s.make_source_mask(size=3))
    keep(s.make_source_mask(footprint=ut.circular_footprint(2)))
    s.relabel_consecutive(start_label=5)
    _keep_segm(s)
    keep(s.missing_labels)


CAT_PROPS = ["label", "xcentroid", "ycentroid", "segment_flux", "segment_fluxerr", "area",
             "segment_area", "min_value", "max_value", "minval_xindex", "maxval_yindex",
             "bbox_xmin", "bbox_ymax", "perimeter", "equivalent_radius", "semimajor_sigma",
             "semiminor_sigma", "orientation", "eccentricity", "elongation", "ellipticity", "fwhm",
             "cxx", "cxy", "cyy", "gini", "kron_radius", "kron_flux", "kron_fluxerr",
             "background_sum", "background_mean", "background_centroid", "local_background"]


def test_source_catalog_basic():
    data = _segdata()
    cat = seg.SourceCatalog(data, _segm())
    keep_attrs(cat, CAT_PROPS)
    keep_attrs(cat, ["moments", "moments_central", "covariance", "covariance_eigvals", "inertia_tensor",
                     "covar_sigx2", "covar_sigy2", "covar_sigxy"])


def test_source_catalog_error_background_mask_convolved_localbkg():
    data = _segdata() + 3.0
    mask = np.zeros(data.shape, bool)
    mask[14:16, 15:18] = True
    data[45, 30] = np.nan
    conv = data.copy()
    conv[1:-1, 1:-1] = (data[1:-1, 1:-1] + data[:-2, 1:-1] + data[2:, 1:-1]) / 3
    cat = seg.SourceCatalog(data - 3.0, _segm(), convolved_data=conv, error=np.sqrt(np.abs(data)),
                            mask=mask, background=np.full(data.shape, 3.0), localbkg_width=6)
    keep_attrs(cat, CAT_PROPS)


def test_source_catalog_windowed_and_quadratic_centroids_with_wcs():
    data = _segdata()
    cat = seg.SourceCatalog(data, _segm(), wcs=ds.make_wcs(data.shape))
    keep_attrs(cat, ["centroid_win", "cutout_centroid_quad", "centroid_quad", "sky_centroid",
                     "sky_centroid_win", "sky_centroid_quad", "sky_bbox_ll", "sky_bbox_ur"])


def test_source_catalog_apermask_method_and_kron_params():
    for apermask in ["correct", "mask", "none"]:
        data = _segdata()
        cat = seg.SourceCatalog(data, _segm(), apermask_method=apermask, kron_params=(1.5, 1.0, 5.0))
        keep_attrs(cat, ["kron_radius", "kron_flux"])
        flux, err = cat.circular_photometry(5.0)
        keep(flux)
        keep(cat.fluxfrac_radius(0.5))


def test_source_catalog_circular_kron_photometry_fluxfrac_apertures():
    data = _segdata()
    cat = seg.SourceCatalog(data, _segm(), error=np.ones(data.shape))
    keep(cat.circular_photometry(3.0, name="c3"))
    keep(cat.kron_photometry((2.0, 2.0), name="k2"))
    keep(cat.kron_photometry((20.0, 1.0, 0.0)))
    keep(cat.fluxfrac_radius(0.9, name="r90"))
    keep(cat.fluxfrac_radius(1.0))
    keep([a.positions for a in cat.make_circular_apertures(2.0)])
    keep([a.a for a in cat.make_kron_apertures() if a is not None])
    keep(cat.c3_flux)
    keep_table(cat.to_table(["label", "c3_flux", "k2_flux", "r90"]))


def test_source_catalog_detection_cat():
    data = _segdata()
    segm = _segm()
    detcat = seg.SourceCatalog(data, segm)
    other = stars(noise=1.0, seed=12, sources=[(40, 16, 16, 4, 4, 0), (90, 46, 21, 3, 3, 0)])
    cat = seg.SourceCatalog(other, segm, detection_cat=detcat)
    keep_attrs(cat, ["xcentroid", "segment_flux", "kron_radius", "kron_flux", "semimajor_sigma", "max_value"])
    keep(cat.circular_photometry(4.0))


def test_source_catalog_units_labels_indexing_cutouts():
    data = _segdata() * u.nJy
    cat = seg.SourceCatalog(data, _segm())
    keep_table(cat.get_label(cat.labels[1]).to_table())
    keep(cat.get_labels(cat.labels[[2, 0]]).segment_flux.value)
    keep(len(cat[1:3]))
    for c in cat.make_cutouts((9, 9)):
        keep(c.data.value if hasattr(c.data, "value") else c.data)


def test_source_catalog_negative_and_tiny_sources():
    data = np.zeros((12, 12))
    data[2, 2] = 5.0
    data[6, 3:9] = 2.0
    data[9, 9] = -4.0
    data[9, 10] = -1.0
    segm = np.zeros((12, 12), int)
    segm[2, 2] = 1
    segm[6, 3:9] = 2
    segm[9, 9:11] = 3
    cat = seg.SourceCatalog(data, seg.SegmentationImage(segm))
    keep_attrs(cat, CAT_PROPS + ["centroid_win", "centroid_quad"])


# ---------------------------------------------------------------- morphology and utils
def test_data_properties_mask_background_wcs():
    data = _blob()
    for kwargs in [{}, {"mask": data < 2}, {"background": 1.5}, {"wcs": ds.make_wcs(data.shape)}]:
        p = morph.data_properties(data, **kwargs)
        keep_attrs(p, ["centroid", "semimajor_sigma", "semiminor_sigma", "orientation", "segment_flux", "gini"])


def test_gini_cases():
    data = np.random.default_rng(5).normal(1, 2, (8, 8))
    keep(morph.gini(data))
    keep(morph.gini(data, mask=data < 0))
    data[0, 0] = np.nan
    keep(morph.gini(data))
    for d in ([3.0], [0.0, 0.0], [np.nan], [0, 0, 0, 7]):
        keep(morph.gini(np.array(d)))


def test_calc_total_error_scalar_array_gain_and_units():
    data = noise_field((6, 7)) - 12
    err = np.full(data.shape, 1.3)
    keep(ut.calc_total_error(data, err, 2.5))
    gain = np.full(data.shape, 3.0)
    gain[0] = 0
    keep(ut.calc_total_error(data, err, gain))
    keep(ut.calc_total_error(data * u.adu, err * u.adu, 2.0 * u.electron / u.adu).value)


def test_image_depth_overlap_and_non_overlap():
    data = np.random.default_rng(6).normal(0, 1, (100, 100))
    mask = np.zeros(data.shape, bool)
    mask[20:50, 20:60] = True
    for kwargs in [{}, {"overlap": False, "mask_pad": 2, "sigma_clip": None}]:
        depth = ut.ImageDepth(3, napers=40, niters=3, seed=8, zeropoint=23.9, progress_bar=False, **kwargs)
        keep(depth(data, mask))
        keep(depth.flux_limits)
        keep(depth.mag_limits)
        keep(depth.napers_used)
    depth = ut.ImageDepth(2.5, nsigma=3, napers=20, niters=2, seed=1, progress_bar=False)
    keep(depth(data * u.Jy, None)[0].value)


def test_shepard_idw_interpolator():
    rng = np.random.default_rng(9)
    xy = rng.random((30, 2))
    vals = np.sin(5 * xy[:, 0]) + xy[:, 1]
    f = ut.ShepardIDWInterpolator(xy, vals)
    pos = rng.random((5, 2))
    keep(f(pos))
    keep(f(pos, n_neighbors=1))
    keep(f(pos, power=3, reg=0.2, eps=0.1))
    keep(f(xy[:3], conf_dist=None, reg=0.1))
    keep(f([0.5, 0.5]))
    keep(f(pos, n_neighbors=40))
    w = ut.ShepardIDWInterpolator(xy, vals, weights=rng.random(30))
    keep(w(pos))
    keep(ut.ShepardIDWInterpolator([0, 1, 3, 6], [1, 2, 0, 5])(2.0, n_neighbors=2))


def test_cutout_image_modes():
    for mode in ["trim", "partial", "strict"]:
        data = np.arange(80.0).reshape(8, 10)
        positions = [(4, 5)] if mode == "strict" else [(4, 5), (0, 9), (7.5, 0.5)]
        for pos in positions:
            c = ut.CutoutImage(data, pos, (5, 3), mode=mode, fill_value=-1)
            keep(c.data)
            keep(c.xyorigin)
            keep([c.bbox_original.ixmin, c.bbox_original.iymax, c.bbox_cutout.ixmin, c.bbox_cutout.iymax])


def test_circular_footprint_and_random_cmap():
    keep(ut.circular_footprint(5))
    keep(ut.circular_footprint(2, dtype=float))
    keep(ut.make_random_cmap(8, seed=3).colors)


# ---------------------------------------------------------------- datasets
def test_make_noise_image_and_poisson():
    keep(ds.make_noise_image((5, 6), mean=3, stddev=2, seed=1))
    keep(ds.make_noise_image((5, 6), distribution="poisson", mean=7, seed=1))
    keep(ds.apply_poisson_noise(np.arange(12.0).reshape(3, 4), seed=4))


def test_make_model_params_and_random_table_and_models():
    t = ds.make_model_params((60, 80), 8, min_separation=6, border_size=(5, 10), seed=3, flux=(100, 200), fwhm=(2, 4))
    keep_table(t)
    keep_table(ds.make_random_models_table(4, {"amplitude": (1, 2), "x_mean": (0, 9)}, seed=1))
    models = ds.params_table_to_models(t, psf.CircularGaussianPRF())
    keep([m(m.x_0.value, m.y_0.value) for m in models])


def test_make_model_image_discretize_methods():
    for discretize in ["center", "interp", "oversample", "integrate"]:
        t = QTable({"x_0": [5.3, 0.2, 40.0], "y_0": [6.7, 11.0, 40.0], "flux": [100.0, 50.0, 10.0]})
        model = psf.CircularGaussianPSF(fwhm=1.5)
        keep(ds.make_model_image((12, 14), model, t, model_shape=(5, 5), discretize_method=discretize,
                                 discretize_oversample=4))


def test_make_model_image_bbox_factor_local_bkg_shapes_nan_and_map():
    t = QTable({"xc": [5.3, 12.0, 8.0], "yc": [6.7, 3.0, np.nan], "f": [100.0, 50.0, 10.0],
                "local_bkg": [1.0, 2.0, 3.0]})
    model = psf.CircularGaussianPRF(fwhm=1.5)
    pmap = {"x_0": "xc", "y_0": "yc", "flux": "f"}
    keep(ds.make_model_image((15, 16), model, t, params_map=pmap, x_name="x_0", y_name="y_0"))
    keep(ds.make_model_image((15, 16), model, t, params_map=pmap, bbox_factor=2.0))
    t["model_shape"] = [3, 7, 5]
    keep(ds.make_model_image((15, 16), model, t, params_map=pmap))


def test_example_images_noiseless_and_noisy():
    keep(ds.make_4gaussians_image(noise=False)[::5, ::5])
    keep(ds.make_4gaussians_image()[::7, ::7])
    keep(ds.make_100gaussians_image()[::17, ::17])


# ---------------------------------------------------------------- psf models
def _grid():
    y, x = np.mgrid[0:9, 0:11]
    return x.astype(float), y.astype(float)


@pytest.mark.parametrize("name,kwargs", [
    ("GaussianPSF", {"x_fwhm": 3.0, "y_fwhm": 1.7, "theta": 33}),
    ("CircularGaussianPSF", {"fwhm": 2.3}),
    ("GaussianPRF", {"x_fwhm": 3.0, "y_fwhm": 1.7, "theta": 33}),
    ("CircularGaussianPRF", {"fwhm": 0.6}),
    ("CircularGaussianSigmaPRF", {"sigma": 1.4}),
    ("MoffatPSF", {"alpha": 2.0, "beta": 2.5}),
    ("AiryDiskPSF", {"radius": 3.0}),
])
def test_psf_model_evaluate_and_properties(name, kwargs):
    model = getattr(psf, name)(flux=250, x_0=5.3, y_0=4.1, **kwargs)
    x, y = _grid()
    keep(model(x, y))
    keep(model.bounding_box.bounding_box())
    for prop in ("amplitude", "fwhm", "x_sigma", "y_sigma", "sigma"):
        if hasattr(model, prop):
            value = getattr(model, prop)
            keep(getattr(value, "value", value))
    units = {k: (v * u.deg if k == "theta" else v if k == "beta" else v * u.pix) for k, v in kwargs.items()}
    q = getattr(psf, name)(flux=250 * u.Jy, x_0=5.3 * u.pix, y_0=4.1 * u.pix, **units)
    keep(q(x * u.pix, y * u.pix).value)


def test_gaussian_psf_fit_deriv():
    x, y = _grid()
    keep(psf.GaussianPSF.fit_deriv(x, y, 10, 4.5, 4.2, 3.0, 2.0, 25))
    keep(psf.CircularGaussianPSF.fit_deriv(x, y, 10, 4.5, 4.2, 3.0))


def _epsf_data():
    y, x = np.mgrid[0:25, 0:25]
    d = np.exp(-((x - 12) ** 2 / 18 + (y - 12) ** 2 / 10))
    return d / d.sum() * 4


def test_image_psf_origin_oversampling_fill():
    for kwargs in [{}, {"origin": (10, 14)}, {"oversampling": (4, 2), "fill_value": np.nan},
                                    {"fill_value": None}]:
        model = psf.ImagePSF(_epsf_data(), flux=30, x_0=6.3, y_0=7.8, oversampling=kwargs.pop("oversampling", 2), **kwargs)
        y, x = np.mgrid[-2:18:2, -2:18:2]
        keep(model(x, y))
        keep(model.origin)
        keep(model.bounding_box.bounding_box())


def _gridded():
    cube = np.array([Gaussian2D(1, 8, 8, s, s)(*np.meshgrid(np.arange(17), np.arange(17))) for s in (2.0, 3.0, 2.5, 4.0)])
    nd = NDData(cube, meta={"grid_xypos": [(0, 0), (40, 0), (0, 40), (40, 40)], "oversampling": 2})
    return psf.GriddedPSFModel(nd, flux=20)


def test_gridded_psf_model_interpolates_and_extrapolates():
    model = _gridded()
    y, x = np.mgrid[-3:4, -3:4]
    for x0, y0 in [(10.0, 12.0), (0.0, 0.0), (40.0, 17.0), (-9.0, 55.0)]:
        model.x_0 = x0
        model.y_0 = y0
        keep(model(x + x0, y + y0))
    keep(model.bounding_box.bounding_box())
    keep(model.origin)
    keep(model.copy()(10.0, 10.0))


def test_grid_from_epsfs_and_make_psf_model():
    epsfs = [psf.ImagePSF(_epsf_data() * f, oversampling=2) for f in (1.0, 2.0, 3.0, 4.0)]
    grid = psf.grid_from_epsfs(epsfs, grid_xypos=[(0, 0), (20, 0), (0, 20), (20, 20)])
    grid.x_0 = 7
    grid.y_0 = 13
    keep(grid(np.arange(4, 10.0), np.arange(10, 16.0)))
    model = psf.make_psf_model(Moffat2D(3, 0, 0, 2.0, 2.5), x_name="x_0", y_name="y_0", dx=20, dy=20, subsample=10)
    keep(model(np.arange(-3, 4.0), np.arange(-3, 4.0)))
    model2 = psf.make_psf_model(Sersic2D(1, 2, 1.5, 0, 0), x_name="x_0", y_name="y_0", flux_name="amplitude",
                                normalize=False)
    keep(model2(np.arange(-3, 4.0), np.zeros(7)))


def test_decode_psf_flags_and_definitions():
    for flag in range(0, 12, 1):
        keep(psf.decode_psf_flags(flag, return_bit_values=True))
    keep([len(x) for x in psf.decode_psf_flags([0, 7, 511, 2048])])
    keep(psf.PSF_FLAGS.bit_values)


def test_source_grouper_and_groups():
    rng = np.random.default_rng(10)
    x, y = rng.random(25) * 50, rng.random(25) * 50
    for sep in (3.0, 8.0):
        keep(psf.SourceGrouper(sep)(x, y))
    groups = psf.SourceGrouper(9)(x, y, return_groups_object=True)
    keep(groups.sizes)
    keep([v for c in groups.group_centers.values() for v in c])
    keep(groups.get_group_sources(int(groups.groups[0])))
    keep(psf.SourceGrouper(1)(3.0, 4.0))


def test_make_psf_model_image():
    for kwargs in [{"flux": (100, 500), "fwhm": (2, 4)}, {"model_shape": (7, 9), "border_size": 2, "min_separation": 8}]:
        data, params = psf.make_psf_model_image((40, 50), psf.CircularGaussianPRF(fwhm=2.5), 6, seed=4, **kwargs)
        keep(data)
        keep_table(params)


def test_fit_2dgaussian_and_fit_fwhm():
    data = _blob(noise=0.2)
    keep_table(psf.fit_2dgaussian(data).results, ["x_fit", "y_fit", "flux_fit"])
    keep(np.round(psf.fit_fwhm(data), 5))
    big = stars(noise=0.3)
    mask = big > 120
    keep(np.round(psf.fit_fwhm(big, xypos=[(15, 15), (30, 45)], fit_shape=9, mask=mask,
                              error=np.ones(big.shape)), 5))
    keep_table(psf.fit_2dgaussian(big, xypos=(45.6, 20.2), fit_shape=(9, 11), fwhm=3.0).results,
               ["x_fit", "y_fit", "flux_fit", "qfit"])


# ---------------------------------------------------------------- psf photometry
def _scene(noise=0.5, seed=13, bkg=0.0):
    model = psf.CircularGaussianPRF(fwhm=2.7)
    truth = QTable({"x_0": [10.2, 24.7, 28.1, 40.4, 1.2], "y_0": [11.8, 25.3, 27.0, 8.9, 30.0],
                    "flux": [600.0, 900.0, 500.0, 250.0, 400.0]})
    data = ds.make_model_image((40, 48), model, truth, model_shape=(13, 13))
    data += np.random.default_rng(seed).normal(0, noise, data.shape) + bkg
    init = QTable({"x_init": [10, 25, 28, 40, 1], "y_init": [12, 25, 27, 9, 30]})
    return data, init


FITCOLS = ["id", "group_id", "group_size", "local_bkg", "x_init", "y_init", "flux_init", "x_fit", "y_fit",
           "flux_fit", "x_err", "y_err", "flux_err", "npixfit", "qfit", "cfit", "reduced_chi2", "flags"]


def keep_phot(tbl):
    keep(tbl.colnames.__len__())
    for name in tbl.colnames:
        col = tbl[name]
        if col.dtype.kind in "fiub":
            keep(np.round(np.asarray(getattr(col, "value", col), dtype=float), 4))


def _phot(**kwargs):
    kwargs.setdefault("aperture_radius", 4)
    return psf.PSFPhotometry(psf.CircularGaussianPRF(fwhm=2.7), (7, 7), **kwargs)


def test_psf_photometry_init_params_with_error_and_images():
    data, init = _scene()
    phot = _phot()
    keep_phot(phot(data, init_params=init, error=np.full(data.shape, 0.5)))
    keep(np.round(phot.make_model_image(data.shape), 4))
    keep(np.round(phot.make_residual_image(data, psf_shape=(9, 9)), 4))
    keep_phot(phot.results_to_model_params())
    keep_phot(phot.results_to_init_params(remove_invalid=False, reset_ids=False))


def test_psf_photometry_grouped_with_local_background():
    data, init = _scene(bkg=5.0)
    phot = _phot(grouper=psf.SourceGrouper(8), localbkg_estimator=bg.LocalBackground(6, 11))
    keep_phot(phot(data, init_params=init))
    keep(np.round(phot.make_model_image(data.shape, include_localbkg=True), 4))


def test_psf_photometry_finder_mask_nan():
    data, _ = _scene()
    data[11, 11] = np.nan
    mask = np.zeros(data.shape, bool)
    mask[24:26, 23:25] = True
    phot = _phot(finder=det.DAOStarFinder(6.0, 2.7))
    keep_phot(phot(data, mask=mask))


def test_psf_photometry_xy_bounds_fixed_position_and_free_fwhm():
    data, init = _scene()
    init["x_init"][0] = 9
    init["flux"] = [500, 800, 400, 200, 300]
    model = psf.CircularGaussianPRF(fwhm=3.2)
    model.fwhm.fixed = False
    phot = psf.PSFPhotometry(model, 9, xy_bounds=(0.4, None), fitter_maxiters=50)
    keep_phot(phot(data, init_params=init))
    model = psf.CircularGaussianPRF(fwhm=2.7)
    model.x_0.fixed = True
    model.y_0.fixed = True
    keep_phot(psf.PSFPhotometry(model, 5, aperture_radius=3)(data, init_params=init))


def test_psf_photometry_off_image_masked_and_units():
    data, _ = _scene()
    init = QTable({"x": [200.0, 10.0, 40.0, 1.0], "y": [5.0, 12.0, 9.0, 30.0]})
    mask = np.zeros(data.shape, bool)
    mask[5:14, 36:45] = True
    phot = _phot()
    keep_phot(phot(data * u.Jy, mask=mask, init_params=init))
    keep(phot.decode_flags(return_bit_values=True)[0])
    keep(np.round(phot.make_residual_image(data * u.Jy).value, 4))


@pytest.mark.parametrize("mode", ["new", "all"])
def test_iterative_psf_photometry_modes(mode):
    data, _ = _scene()
    phot = psf.IterativePSFPhotometry(psf.CircularGaussianPRF(fwhm=2.7), 7, det.DAOStarFinder(8.0, 2.7),
                                      grouper=psf.SourceGrouper(7), aperture_radius=4, mode=mode, maxiters=3,
                                      sub_shape=11)
    keep_phot(phot(data))
    keep(np.round(phot.make_model_image(data.shape), 4))
    keep(np.round(phot.make_residual_image(data), 4))


def _star_cutouts():
    truth = [(12.3, 12.6), (37.7, 13.2), (13.1, 37.4), (38.4, 38.8), (25.5, 25.1), (1.0, 25.0)]
    model = psf.CircularGaussianPRF(fwhm=3.0)
    t = QTable({"x_0": [p[0] for p in truth], "y_0": [p[1] for p in truth], "flux": [1000.0] * 6})
    data = ds.make_model_image((51, 51), model, t, model_shape=(15, 15))
    data += np.random.default_rng(14).normal(0, 0.05, data.shape)
    cat = Table({"x": t["x_0"], "y": t["y_0"]})
    return data, cat


def test_extract_stars_properties_and_weights():
    data, cat = _star_cutouts()
    nd = NDData(data, uncertainty=StdDevUncertainty(np.full(data.shape, 2.0)))
    st = psf.extract_stars(nd, cat, size=(9, 11))
    keep(st.n_stars)
    keep(st.cutout_center_flat)
    keep(st.center_flat)
    keep(st.flux)
    s = st.all_stars[0]
    keep(s.weights)
    keep(s.data)
    keep([s.slices[0].start, s.slices[1].stop, s.bbox.ixmin, s.bbox.iymax])


def test_epsf_star_direct_nan_weights_and_residual():
    d = _blob(noise=0.1)
    d[1, 1] = np.nan
    w = np.ones(d.shape)
    w[0] = 0
    star = psf.EPSFStar(d, weights=w, cutout_center=(13, 9), origin=(100, 200))
    keep(star.flux)
    keep(star.center)
    keep(star.estimate_flux())
    model = psf.ImagePSF(_epsf_data(), oversampling=2)
    keep(star.register_epsf(model))
    keep(star.compute_residual_image(model))
    keep(psf.EPSFStar(d[2:, 2:]).cutout_center)


@pytest.mark.parametrize("kwargs", [
    {"oversampling": 2}, {"oversampling": 1, "smoothing_kernel": "quadratic", "sigma_clip": SigmaClip(2.0, maxiters=2)},
    {"oversampling": (2, 3), "smoothing_kernel": None, "recentering_func": cen.centroid_quadratic},
])
def test_epsf_builder_options(kwargs):
    data, cat = _star_cutouts()
    st = psf.extract_stars(NDData(data), cat, size=11)
    epsf, fitted = psf.EPSFBuilder(maxiters=3, progress_bar=False, **kwargs)(st)
    keep(np.round(epsf.data, 6))
    keep(np.round(fitted.center_flat, 5))
    keep(np.round(fitted.flux, 3))


# ---------------------------------------------------------------- psf matching
def _psfs():
    y, x = np.mgrid[0:25, 0:25]
    a = Gaussian2D(1, 12, 12, 2, 2)(x, y)
    b = Gaussian2D(1, 12, 12, 3.5, 3.0, 0.4)(x, y)
    return a, b


def test_matching_windows():
    for window in [pm.HanningWindow(), pm.TukeyWindow(0.4), pm.CosineBellWindow(0.6), pm.TopHatWindow(0.5),
                   pm.SplitCosineBellWindow(0.3, 0.4), pm.SplitCosineBellWindow(0.0, 0.0)]:
        keep(window((11, 11)))
        keep(window((8, 14)))


def test_make_kernel_options():
    for kwargs in [{}, {"window": pm.TukeyWindow(0.5)}, {"regularization": 0.0},
                                    {"regularization": 0.2}]:
        a, b = _psfs()
        keep(np.round(pm.make_kernel(a, b, **kwargs), 9))


def test_make_wiener_kernel_penalties():
    for penalty in [None, "laplacian", "biharmonic", np.array([[0, 1, 0], [0, -1, 0], [0, 0, 0.0]])]:
        a, b = _psfs()
        keep(np.round(pm.make_wiener_kernel(a, b, penalty=penalty, regularization=0.01), 9))
        keep(np.round(pm.make_wiener_kernel(a, b, penalty=penalty, window=pm.HanningWindow()), 9))


def test_resize_psf_up_and_down():
    b = _psfs()[1][3:22, 2:23]
    for scales, order in [((0.1, 0.05), 3), ((0.05, 0.13), 1), ((1.0, 1.3), 5), ((1.0, 100.0), 0)]:
        keep(pm.resize_psf(b, *scales, order=order))


# ---------------------------------------------------------------- profiles
XYCEN = (15.3, 14.7)


def _keep_profile(p):
    keep(p.radius)
    keep(p.profile)
    keep(p.profile_error)
    keep(p.area)


def test_radial_profile_with_error_mask_methods():
    for method in ["exact", "center", "subpixel"]:
        data = stars()
        data[14, 17] = np.nan
        mask = np.zeros(data.shape, bool)
        mask[15, 15] = True
        p = prof.RadialProfile(data, XYCEN, np.arange(0, 11), error=np.full(data.shape, 1.2), mask=mask, method=method)
        _keep_profile(p)
        keep(p.data_radius)
        keep(p.data_profile)


def test_radial_profile_fits_and_normalize():
    p = prof.RadialProfile(stars(noise=0.3), XYCEN, np.arange(0, 12, 1.5))
    keep(np.round(p.gaussian_fwhm, 5))
    keep(np.round(p.gaussian_profile, 5))
    keep(np.round(p.moffat_fwhm, 5))
    keep(np.round(p.moffat_profile, 4))
    keep(p.data_profile)
    p.normalize("sum")
    _keep_profile(p)
    keep(p.data_profile)
    keep(np.round(p.gaussian_profile, 5))
    p.unnormalize()
    keep(p.profile)


def test_radial_profile_off_edge_units_nonzero_inner_radius():
    p = prof.RadialProfile(stars() * u.Jy, (1.0, 2.0), [3, 4, 6, 9, 80], error=np.ones((64, 64)) * u.Jy)
    keep(p.profile.value)
    keep(p.profile_error.value)
    keep(p.area)
    keep(np.round(p.gaussian_fwhm, 4))


def test_curve_of_growth_ee_normalize():
    data = stars(noise=0.2)
    p = prof.CurveOfGrowth(data, XYCEN, np.arange(1, 12), error=np.ones(data.shape))
    _keep_profile(p)
    keep(p.calc_ee_at_radius(np.array([0.5, 2.5, 7.3, 20])))
    keep(p.calc_radius_at_ee(np.array([100, 1000, 2000, 1e9])))
    p.normalize()
    keep(p.profile)
    keep(p.profile_error)


def test_curve_of_growth_non_monotonic_radius_at_ee():
    data = stars(noise=0.2) - 2.0
    p = prof.CurveOfGrowth(data, XYCEN, np.arange(1, 25, 2))
    keep(p.profile)
    keep(p.calc_radius_at_ee([100, 1000, 2000]))


def test_ensquared_curve_of_growth():
    data = stars(noise=0.2)
    p = prof.EnsquaredCurveOfGrowth(data, XYCEN, np.arange(0.5, 10), mask=data > 90)
    _keep_profile(p)
    keep(p.calc_ee_at_half_size([1.2, 4.4]))
    keep(p.calc_half_size_at_ee([300, 1000]))
    p.normalize("sum")
    keep(p.profile)


def test_elliptical_curve_of_growth():
    data = stars(noise=0.2)
    p = prof.EllipticalCurveOfGrowth(data, (45.6, 20.2), np.arange(1, 10), 0.6, theta=0.5,
                                     error=np.ones(data.shape), method="subpixel", subpixels=3)
    _keep_profile(p)
    keep(p.calc_ee_at_radius([2.5, 6.5]))
    keep(p.calc_radius_at_ee([100, 500]))


# ---------------------------------------------------------------- isophote
def _galaxy(noise=0.5):
    y, x = np.mgrid[0:81, 0:81]
    model = Sersic2D(amplitude=100, r_eff=12, n=1.5, x_0=40.3, y_0=39.6, ellip=0.35, theta=0.6)
    return model(x, y) + np.random.default_rng(15).normal(0, noise, x.shape)


def _geom(**kwargs):
    return iso.EllipseGeometry(40, 40, 10, 0.3, 0.5, **kwargs)


ISOCOLS = ["sma", "intens", "int_err", "eps", "pa", "x0", "y0", "rms", "grad", "ndata", "nflag", "niter",
           "stop_code", "tflux_e", "tflux_c", "npix_e", "a3", "b3", "a4", "b4", "ellip_err", "pa_err"]


def keep_iso(isolist):
    keep(len(isolist))
    for name in ISOCOLS:
        keep(np.round(np.asarray(getattr(isolist, name), dtype=float), 5))


def test_ellipse_fit_image_default_range_and_model():
    ellipse = iso.Ellipse(_galaxy(), _geom())
    isolist = ellipse.fit_image(minsma=2, maxsma=30, step=0.25)
    keep_iso(isolist)
    keep(np.round(iso.build_ellipse_model((81, 81), isolist, fill=-1.0, sma_interval=0.5)[::4, ::4], 4))
    keep(np.round(iso.build_ellipse_model((81, 81), isolist, high_harmonics=True)[::4, ::4], 4))
    keep(isolist.get_closest(11.0).sma)


@pytest.mark.parametrize("kwargs", [
    {"linear": True, "step": 5.0}, {"integrmode": "nearest_neighbor", "nclip": 2, "sclip": 2.0},
    {"integrmode": "mean", "fix_center": True}, {"integrmode": "median", "fix_pa": True, "fix_eps": True},
    {"maxrit": 14.0, "fflag": 0.9},
])
def test_ellipse_fit_image_options(kwargs):
    ellipse = iso.Ellipse(_galaxy(), _geom())
    args = {"sma0": 8, "minsma": 4, "maxsma": 24, "step": 0.3}
    args.update(kwargs)
    keep_iso(ellipse.fit_image(**args))


def test_ellipse_fit_isophote_single_noniterate_and_central():
    ellipse = iso.Ellipse(_galaxy(), _geom())
    for sma, kwargs in [(12.0, {}), (20.0, {"noniterate": True}), (0.0, {}), (15.0, {"maxit": 3, "minit": 1})]:
        i = ellipse.fit_isophote(sma, **kwargs)
        keep([i.sma, i.intens, i.eps, i.pa, i.x0, i.y0, i.stop_code, i.niter])
        keep(np.round(i.sampled_coordinates(), 5))


def test_ellipse_masked_image_and_find_center():
    data = np.ma.masked_array(_galaxy(), mask=np.zeros((81, 81), bool))
    data[40:55, 50:60] = np.ma.masked
    geom = iso.EllipseGeometry(36, 44, 10, 0.3, 0.5)
    geom.find_center(data.data, verbose=False)
    keep([geom.x0, geom.y0])
    keep_iso(iso.Ellipse(data, geom, threshold=0.2).fit_image(maxsma=20, step=0.3, minsma=5))


def test_ellipse_geometry_methods():
    geom = iso.EllipseGeometry(20, 25, 12, 0.4, 2.0, astep=0.2)
    keep(geom.radius(np.linspace(0, 6, 7)))
    keep(geom.to_polar(np.array([25.0, 10.0, 20.0]), np.array([30.0, 5.0, 25.0])))
    keep(geom.to_polar(3.0, 40.0))
    keep(geom.initialize_sector_geometry(0.3))
    keep(geom.bounding_ellipses())
    keep(geom.polar_angle_sector_limits())
    keep([geom.sector_area, geom.sector_angular_width])
    keep(geom.update_sma(0.1))
    keep(geom.reset_sma(0.1))
    lin = iso.EllipseGeometry(20, 25, 12, 0.4, 0.0, linear_growth=True)
    keep([lin.update_sma(2.0), lin.reset_sma(2.0)[0], lin.reset_sma(2.0)[1]])


def test_ellipse_sample_extract_update_and_fitter():
    data = _galaxy()
    for mode in ("bilinear", "nearest_neighbor", "median"):
        sample = iso.EllipseSample(data, 14.0, x0=40, y0=40, eps=0.3, position_angle=0.6, integrmode=mode,
                                   sclip=2.0, nclip=1)
        sample.update()
        keep(np.round(sample.values, 6))
        keep([sample.mean, sample.gradient, sample.gradient_error, sample.sector_area, sample.total_points,
              sample.actual_points])
        keep(np.round(sample.coordinates(), 6))
    sample = iso.EllipseSample(data, 9.0, geometry=_geom())
    i = iso.EllipseFitter(sample).fit(conver=0.02, maxit=20)
    keep([i.intens, i.eps, i.pa, i.x0, i.y0, i.niter, i.stop_code])


def test_harmonics_fits():
    phi = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    y = 3 + np.sin(phi) - 0.5 * np.cos(2 * phi) + 0.2 * np.sin(3 * phi)
    y += np.random.default_rng(16).normal(0, 0.05, phi.size)
    c = iso.fit_first_and_second_harmonics(phi, y)[0]
    keep(np.round(c, 8))
    keep(iso.first_and_second_harmonic_function(phi, c))
    for order in (3, 4):
        keep(np.round(iso.fit_upper_harmonic(phi, y, order)[0], 8))


def test_aperture_stats_nddata_input_with_wcs_and_uncertainty():
    data = stars()
    nd = NDData(data, unit="Jy", uncertainty=StdDevUncertainty(np.full(data.shape, 2.0)), mask=data > 100,
                wcs=ds.make_wcs(data.shape))
    stats = ap.ApertureStats(nd, ap.CircularAnnulus(POS, 4, 8), local_bkg=1.5 * u.Jy, sum_method="center")
    keep_attrs(stats, ["sum", "sum_err", "mean", "max", "xcentroid", "sky_centroid", "sum_aper_area"])


def test_segmentation_polygons_patches_regions_cmap():
    s = seg.SegmentationImage(_labels_array())
    patches = s.to_patches(origin=(1, 2), scale=2.0)
    keep(len(patches))
    for patch in patches:
        keep(getattr(patch, "get_path")().vertices)
    regions = s.to_regions()
    for region in regions:
        for r in (region if hasattr(region, "regions") else [region]):
            keep(r.vertices.x)
            keep(r.vertices.y)
    keep(s.make_cmap(seed=4).colors)
    s.data = np.eye(4, dtype=int) * 3
    keep(s.labels)
    keep(s.areas)


def test_source_catalog_extra_properties_copy_and_background_units():
    data = _segdata() * u.Jy
    cat = seg.SourceCatalog(data, _segm(), background=data * 0 + 1 * u.Jy, error=data * 0 + 2 * u.Jy)
    cat.add_extra_property("twice", np.arange(cat.nlabels) * 2)
    cat.rename_extra_property("twice", "double")
    other = cat.copy()
    cat.remove_extra_property("double")
    keep(other.double)
    keep(len(cat.extra_properties))
    keep_attrs(other[0], ["segment_flux", "segment_fluxerr", "background_sum", "kron_flux", "kron_fluxerr",
                          "moments", "centroid_win"])
    keep(other[0].data.value)
    keep(other[0].error.value)


def test_extract_stars_linked_across_two_images_and_constrain():
    data, cat = _star_cutouts()
    wcs = ds.make_wcs(data.shape)
    sky = Table({"skycoord": wcs.pixel_to_world(np.array(cat["x"]), np.array(cat["y"]))})
    images = [NDData(data, wcs=wcs), NDData(data * 1.1, wcs=wcs)]
    st = psf.extract_stars(images, sky, size=11)
    keep(st.n_stars)
    keep(st.n_all_stars)
    keep(st.cutout_center_flat)
    linked = st[0]._data[0]
    linked.all_stars[1].cutout_center = linked.all_stars[1].cutout_center + 0.6
    linked.constrain_centers()
    keep(np.round(linked.cutout_center_flat, 6))
    keep(np.round(linked.center_flat, 6))


def _psf_cube():
    yy, xx = np.mgrid[0:17, 0:17]
    return np.array([Gaussian2D(1, 8, 8, s, s + 0.5)(xx, yy) for s in (2.0, 3.0, 2.5, 4.0)])


def test_gridded_psf_model_read_webbpsf_file(tmp_path):
    from astropy.io import fits

    header = fits.Header()
    header["NUM_PSFS"] = 4
    for i, yx in enumerate(["(0, 0)", "(0, 60)", "(60, 0)", "(60, 60)"]):
        header[f"DET_YX{i}"] = yx
    header["OVERSAMP"] = 2
    path = tmp_path / "grid.fits"
    fits.PrimaryHDU(_psf_cube(), header).writeto(path)
    model = psf.GriddedPSFModel.read(path, format="webbpsf")
    keep(model.grid_xypos)
    keep(model.oversampling)
    model.x_0 = 20
    model.y_0 = 45
    keep(model(np.arange(17, 24.0), np.arange(42, 49.0)))


def test_gridded_psf_model_read_stdpsf_file(tmp_path):
    from astropy.io import fits

    header = fits.Header()
    header["NXPSFS"] = 2
    header["NYPSFS"] = 2
    header["IPSFX01"] = 1
    header["IPSFX02"] = 101
    header["JPSFY01"] = 1
    header["JPSFY02"] = 201
    path = tmp_path / "STDPSF_WFC3UV_F606W.fits"
    fits.PrimaryHDU(_psf_cube().astype(np.float32), header).writeto(path)
    model = psf.GriddedPSFModel.read(path, format="stdpsf")
    keep(model.grid_xypos)
    keep(model.oversampling)
    model.x_0 = 50
    model.y_0 = 70
    keep(model(np.arange(48, 53.0), np.arange(68, 73.0)))


def test_epsf_fitter_with_model_and_fit_boxsize():
    data, cat = _star_cutouts()
    st = psf.extract_stars(NDData(data), cat, size=11)
    epsf, _ = psf.EPSFBuilder(oversampling=2, maxiters=2, progress_bar=False)(st)
    for boxsize in (5, None):
        fitted = psf.EPSFFitter(fit_boxsize=boxsize)(epsf, st)
        keep(np.round(fitted.center_flat, 5))
        keep(np.round(fitted.flux, 3))


def test_aperture_photometry_quantity_data_multiple_radii_single_position():
    data = stars() * u.MJy / u.sr
    apers = [ap.CircularAperture((15.3, 14.7), r) for r in (1, 2.5, 6, 40)]
    keep_table(ap.aperture_photometry(data, apers, error=0.1 * data))


def test_background2d_nddata_input_and_box_larger_than_remainder_mask():
    data = noise_field((47, 58))
    mask = np.zeros(data.shape, bool)
    mask[40:, :] = True
    mask[:, 50:] = True
    b = bg.Background2D(NDData(data, unit="adu"), (10, 10), mask=mask, exclude_percentile=90,
                        bkg_estimator=bg.MMMBackground())
    _keep_b2d(b)


def test_star_finder_input_data_and_kernel_after_call():
    data = _field()
    kernel = np.asarray(seg.make_2dgaussian_kernel(3.5, 9).array).copy()
    keep_table(det.StarFinder(8.0, kernel)(data))
    keep(data)
    keep(kernel)
