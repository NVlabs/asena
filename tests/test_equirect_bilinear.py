"""equirect_to_pinhole(interp="bilinear"): the close-up path. Nearest stays the
default so every view the model and the mapper see is unchanged."""
from __future__ import annotations

import numpy as np

from capra.nav.geometry.equirect import equirect_to_pinhole


def _gradient_pano(w=720, h=360):
    eq = np.zeros((h, w, 3), np.float64)
    eq[..., 0] = np.linspace(0, 255, w)[None, :]      # red ramps with longitude
    eq[..., 1] = np.linspace(0, 255, h)[:, None]      # green ramps with latitude
    return eq


def test_default_is_still_nearest_and_bilinear_is_smoother():
    eq = _gradient_pano()
    near = equirect_to_pinhole(eq, 0.0, 64, 48, hfov_deg=20.0)
    same = equirect_to_pinhole(eq, 0.0, 64, 48, hfov_deg=20.0, interp="nearest")
    assert np.array_equal(near, same)
    bil = equirect_to_pinhole(eq, 0.0, 64, 48, hfov_deg=20.0, interp="bilinear")
    assert bil.shape == near.shape
    # a 3x upsample of a smooth ramp: nearest has plateaus (zero steps), bilinear does not
    dn = np.diff(near[24, :, 0])
    db = np.diff(bil[24, :, 0])
    assert (dn == 0).sum() > (db == 0).sum()
    assert np.abs(bil - near).max() < 2.0, "the same picture, just no blocks"


def test_bilinear_keeps_dtype_and_wraps_the_seam():
    eq8 = _gradient_pano().astype(np.uint8)
    out = equirect_to_pinhole(eq8, 0.0, 32, 24, hfov_deg=30.0, interp="bilinear")
    assert out.dtype == np.uint8 and out.shape == (24, 32, 3)
    # looking straight BACK spans the panorama's seam (longitude +-180): sane values
    back = equirect_to_pinhole(eq8, np.pi, 32, 24, hfov_deg=30.0, interp="bilinear")
    assert back.shape == (24, 32, 3) and back.min() >= 0
