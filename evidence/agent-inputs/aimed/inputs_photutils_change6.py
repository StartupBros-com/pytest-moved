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

from photutils.segmentation import (Segment, SegmentationImage, SourceCatalog,
                                    SourceFinder, deblend_sources,
                                    detect_sources)

CENTERS = [(12.3, 8.7), (45.6, 14.2), (30.1, 25.8), (53.4, 31.5)]


def field(shape=(40, 60), centers=CENTERS, sig=2.0):
    rng = np.random.default_rng(8)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    data = rng.normal(0, 0.2, shape)
    for i, (x, y) in enumerate(centers):
        data += (40 + 10 * i) * np.exp(-((xx - x)**2 + (yy - y)**2)
                                       / (2 * sig**2))
    return data


def ramp(shape=(40, 60)):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return 1.0 + 0.5 * xx + 3.0 * yy + 0.01 * xx * yy


def test_SourceCatalog_background_centroid_non_square_gradient():
    data = field()
    segm = detect_sources(data, 2.0, 5)
    cat = SourceCatalog(data, segm, background=ramp())
    keep(cat.background_centroid)
    keep(cat.xcentroid)
    keep(cat.ycentroid)
    keep(cat.background_mean)
    keep(cat.segment_flux)


def test_SourceCatalog_background_centroid_tall_image_units_scalar_index():
    data = field(shape=(60, 40), centers=[(8.7, 12.3), (25.8, 50.1)])
    segm = detect_sources(data, 2.0, 5)
    cat = SourceCatalog(data * u.Jy, segm, background=ramp((60, 40)) * u.Jy)
    keep(cat.background_centroid.value)
    keep(cat[1].background_centroid.value)
    table = cat.to_table(columns=['label', 'background_centroid'])
    keep(table['background_centroid'].value)


def test_SourceCatalog_background_centroid_with_detection_cat():
    data = field()
    segm = detect_sources(data, 2.0, 5)
    detcat = SourceCatalog(data, segm)
    cat = SourceCatalog(data[::-1, ::-1].copy(), segm, detection_cat=detcat,
                        background=ramp())
    keep(cat.background_centroid)


def test_SourceCatalog_background_centroid_nan_centroid_and_no_background():
    data = field()
    segm = detect_sources(data, 2.0, 5)
    mask = segm.data == 2
    cat = SourceCatalog(data, segm, mask=mask, background=ramp())
    keep(cat.background_centroid)
    keep(SourceCatalog(data, segm).xcentroid)


@pytest.mark.parametrize('method', ['none', 'mask', 'correct'])
def test_SourceCatalog_apermask_methods_on_blended_sources(method):
    data = field(centers=[(18.0, 18.0), (24.0, 19.0), (3.0, 3.0)])
    segm = detect_sources(data, 2.0, 5)
    segm = deblend_sources(data, segm, 5, progress_bar=False)
    cat = SourceCatalog(data, segm, error=np.sqrt(np.abs(data)),
                        apermask_method=method, localbkg_width=6)
    keep(segm.data)
    keep(cat.kron_radius)
    keep(cat.kron_flux)
    keep(cat.kron_fluxerr)
    keep(cat.xcentroid_win)
    keep(cat.ycentroid_win)
    keep(cat.fluxfrac_radius(0.5))
    flux, err = cat.circular_photometry(6.0)
    keep(flux)
    keep(err)
    keep(cat.local_background)


def small_segm():
    data = np.zeros((10, 12), dtype=int)
    data[1:4, 1:5] = 1
    data[5:9, 6:11] = 2
    data[2:5, 3:8] = np.where(data[2:5, 3:8] == 0, 3, data[2:5, 3:8])
    return SegmentationImage(data)


def segment_values(seg, image):
    keep(seg.data)
    keep(seg.data_ma.data)
    keep(np.ma.getmaskarray(seg.data_ma))
    cut = seg.make_cutout(image, masked_array=True)
    keep(cut.data)
    keep(np.ma.getmaskarray(cut))
    keep(seg.make_cutout(image))


def test_SegmentationImage_segments_ordinary():
    segm = small_segm()
    image = np.arange(120.0).reshape(10, 12)
    for seg in segm.segments:
        segment_values(seg, image)


def test_SegmentationImage_segments_after_in_place_edit_of_data():
    segm = small_segm()
    image = np.arange(120.0).reshape(10, 12)
    segments = segm.segments
    segm.data[2, 2] = 0
    segm.data[6, 7] = 9
    for seg in segments:
        segment_values(seg, image)
    for seg in segm.segments:
        keep(seg.data)


def test_Segment_data_ma_write_reaches_segmentation_array():
    segm = small_segm()
    seg = segm.segments[0]
    view = seg.data_ma
    view.data[0, 0] = 7
    keep(segm.data)
    keep(seg.data)


def test_Segment_constructed_directly_then_array_changed():
    array = small_segm().data.copy()
    slc = (slice(5, 9), slice(6, 11))
    seg = Segment(array, 2, slc, None, 20)
    array[5:7, 6:8] = 0
    segment_values(seg, np.arange(120.0).reshape(10, 12))


def test_SegmentationImage_remove_relabel_then_segments():
    segm = small_segm()
    old = segm.segments
    segm.remove_label(1, relabel=True)
    for seg in [*old, *segm.segments]:
        keep(seg.data)


def test_SourceFinder_and_deblend_ordinary():
    data = field(centers=[(18.0, 18.0), (25.0, 19.0), (45.0, 30.0)])
    segm = SourceFinder(npixels=5, progress_bar=False)(data, 2.0)
    keep(segm.data)
    keep(segm.areas)
