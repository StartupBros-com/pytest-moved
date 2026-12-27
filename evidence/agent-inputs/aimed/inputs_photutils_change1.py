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




from photutils.aperture import (EllipticalAnnulus, EllipticalAperture,
                                aperture_photometry)
from photutils.geometry import elliptical_overlap_grid
from photutils.segmentation import SegmentationImage, SourceCatalog


def keep_table(tbl):
    for name in tbl.colnames:
        keep(tbl[name])


def grid(xmin, xmax, ymin, ymax, nx, ny, rx, ry, theta=0.0):
    frac = elliptical_overlap_grid(xmin, xmax, ymin, ymax, nx, ny, rx, ry,
                                   theta, 1, 1)
    keep(frac)
    keep(frac.sum() * (xmax - xmin) * (ymax - ymin) / (nx * ny))


def test_grid_one_pixel_one_corner_on_circle_others_outside():
    # corner (0.6, 0.8) on the unit circle, the other corners outside
    for sx in (1, -1):
        for sy in (1, -1):
            xs = sorted([0.6 * sx, 2.6 * sx])
            ys = sorted([0.8 * sy, -1.2 * sy])
            grid(*xs, *ys, 1, 1, 1.0, 1.0)
            grid(*ys, *xs, 1, 1, 1.0, 1.0)


def test_grid_one_pixel_corner_on_thin_ellipse_crossing_pixel():
    for theta in (0.0, 0.2, 0.7, np.pi / 2, 2.5):
        c, s = np.cos(theta), np.sin(theta)
        for t in (0.3, 1.2, 2.0, 2.8, 4.0, 5.5):
            x = 4.0 * np.cos(t) * c - 0.4 * np.sin(t) * s
            y = 4.0 * np.cos(t) * s + 0.4 * np.sin(t) * c
            for w, h in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0),
                         (6.0, 0.3), (-6.0, -0.3)):
                grid(*sorted([x, x + w]), *sorted([y, y + h]), 1, 1,
                     4.0, 0.4, theta)


def test_grid_radius5_center_on_pixel_corner_pythagorean_vertices():
    grid(-7, 7, -7, 7, 14, 14, 5.0, 5.0)
    grid(-7, 7, -7, 7, 14, 14, 5.0, 5.0, np.pi / 2)
    grid(-7, 7, -7, 7, 14, 14, 5.0, 5.0, 0.3)


def test_grid_corners_on_circle_radius_half_diagonals():
    for r in (np.sqrt(0.5), np.sqrt(2.5), np.sqrt(6.5), np.sqrt(12.5)):
        grid(-4.5, 4.5, -4.5, 4.5, 9, 9, r, r)
        grid(-4.5, 4.5, -4.5, 4.5, 9, 9, r, r, np.pi / 4)


def test_grid_circle_tangent_to_pixel_edges():
    for r in (0.5, 1.5, 2.5):
        grid(-3.5, 3.5, -3.5, 3.5, 7, 7, r, r)
        grid(-3.5, 3.5, -3.5, 3.5, 7, 7, r, r, 0.9)
    for r in (1.0, 2.0, 3.0):
        grid(-4, 4, -4, 4, 8, 8, r, r)


def test_grid_axis_aligned_ellipses_through_grid_vertices():
    for rx, ry in ((5.0, 2.5), (10.0, 5.0), (2.5, 0.5), (3.0, 1.0)):
        for theta in (0.0, np.pi / 2, np.pi):
            grid(-11, 11, -11, 11, 22, 22, rx, ry, theta)
            grid(-10.5, 10.5, -10.5, 10.5, 21, 21, rx, ry, theta)


def test_grid_aperture_smaller_than_pixel_centered_on_edge_and_near_it():
    for off in (0.0, 1e-12, 1e-9, 1e-6, 1e-3):
        grid(-1.5, 1.5, -1.0 + off, 1.0 + off, 3, 2, 0.3, 0.3)
        grid(-1.0 + off, 1.0 + off, -1.0, 1.0, 2, 2, 0.4, 0.2, 0.5)
        grid(-1.5, 1.5, -1.0 + off, 1.0 + off, 3, 2, 0.3, 0.1)


def test_grid_very_thin_and_very_small_ellipses():
    for theta in (0.0, 1e-8, np.pi / 4, 1.1):
        grid(-4, 4, -4, 4, 8, 8, 3.0, 1e-3, theta)
        grid(-4.5, 4.5, -4.5, 4.5, 9, 9, 3.0, 1e-6, theta)
        grid(-1.5, 1.5, -1.5, 1.5, 3, 3, 1e-4, 1e-4, theta)


def test_grid_large_ellipse_nearly_straight_arcs():
    grid(995, 1005, -5, 5, 10, 10, 1000.0, 1000.0)
    grid(-5, 5, 995, 1005, 10, 10, 2000.0, 1000.0)
    grid(99995, 100005, -5, 5, 10, 10, 1e5, 1e5)


def test_grid_coarse_pixels_bigger_than_ellipse():
    for theta in (0.0, 0.4, np.pi / 4):
        grid(-10, 10, -10, 10, 2, 2, 3.0, 1.0, theta)
        grid(-10, 10, -10, 10, 3, 3, 3.0, 1.0, theta)
        grid(-10, 10, -10, 10, 1, 1, 9.0, 2.0, theta)


def test_EllipticalAperture_photometry_ordinary_random_positions():
    rng = np.random.default_rng(1)
    data = rng.normal(10, 1, (50, 50))
    pos = rng.uniform(8, 42, (10, 2))
    for a, b, th in ((5, 3, 0.4), (2.3, 1.1, 2.0), (8, 8, 0.0)):
        aper = EllipticalAperture(pos, a, b, theta=th)
        tbl = aperture_photometry(data, aper, error=np.sqrt(data))
        keep_table(tbl)
        keep(aper.area_overlap(data))


def test_EllipticalAperture_to_mask_integer_positions_integer_axes():
    for pos in ((10, 10), (10.5, 10.5), (10.5, 10)):
        for a, b in ((5, 5), (5, 2.5), (2.5, 1.5), (1, 1)):
            keep(EllipticalAperture(pos, a, b, theta=0.0).to_mask().data)


def test_EllipticalAnnulus_photometry_on_pixel_grid():
    data = np.arange(900, dtype=float).reshape(30, 30)
    ann = EllipticalAnnulus((14.5, 14.5), a_in=5, a_out=10, b_out=8,
                            theta=0.0)
    keep_table(aperture_photometry(data, ann))
    keep(ann.to_mask().data)


def test_SourceCatalog_kron_photometry_of_elongated_gaussians():
    yy, xx = np.mgrid[:60, :60]
    data = (100 * np.exp(-((xx - 20)**2 / 18 + (yy - 20)**2 / 4))
            + 80 * np.exp(-((xx - 41)**2 / 2 + (yy - 40)**2 / 30)))
    segm = np.zeros(data.shape, dtype=int)
    segm[(data > 1) & (xx < 31)] = 1
    segm[(data > 1) & (xx >= 31)] = 2
    cat = SourceCatalog(data, SegmentationImage(segm))
    keep(cat.kron_radius)
    keep(cat.kron_flux)
    keep(cat.fluxfrac_radius(0.5))
