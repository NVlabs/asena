"""One reprojector: equirect_to_pinhole is the only equirect->pinhole
sampler, and at pitch 0 it is byte-identical to the independently written
reference sampler preserved VERBATIM below (the former second implementation).
The gate: byte-identical output at pitch 0 across the cardinal lons and the three
hfovs in live use, plus the pitch and pointing conventions.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from asena.nav.geometry.equirect import (
    equirect_to_pinhole,
    pinhole_ray_to_yaw_pitch,
)


def crop_axes(lon_rad: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(forward, right, up) of a crop centred at pano `lon`, camera FLU (+lon = image right)."""
    fwd = np.array([math.cos(lon_rad), -math.sin(lon_rad), 0.0])
    right = np.array([-math.sin(lon_rad), -math.cos(lon_rad), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    return fwd, right, up


def crop_fx(w: int, hfov_deg: float) -> float:
    return (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def render_crop(eq, lon_deg, w=768, h=576, hfov_deg=100.0, pitch_deg=0.0):
    """A crop centred at pano longitude `lon_deg` (+ = image right) through the one
    reprojector: yaw_rad = -radians(lon_deg), since equirect_to_pinhole's +yaw looks LEFT."""
    return equirect_to_pinhole(eq, yaw_rad=-math.radians(lon_deg), out_w=w, out_h=h,
                               hfov_deg=hfov_deg, pitch_rad=math.radians(pitch_deg))


def _legacy_render_crop(eq, lon_deg, w, h, hfov_deg):
    """The independently written reference sampler, byte-for-byte."""
    eh, ew = eq.shape[:2]
    fx = crop_fx(w, hfov_deg)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    u, v = np.meshgrid(np.arange(w, dtype=np.float64),
                       np.arange(h, dtype=np.float64))
    xc, yc = (u - cx) / fx, (v - cy) / fx
    fwd, right, up = crop_axes(math.radians(lon_deg))
    d = (xc[..., None] * right + yc[..., None] * (-up)
         + np.ones_like(xc)[..., None] * fwd)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    lon = np.arctan2(-d[..., 1], d[..., 0])
    lat = np.arcsin(np.clip(d[..., 2], -1.0, 1.0))
    eu = np.clip(np.rint((lon / (2 * math.pi) + 0.5) * (ew - 1)), 0, ew - 1)
    ev = np.clip(np.rint((0.5 - lat / math.pi) * (eh - 1)), 0, eh - 1)
    return eq[ev.astype(np.int64), eu.astype(np.int64)]


def _pano(seed: int, w: int = 1920, h: int = 960) -> np.ndarray:
    """Random RGB pano: every pixel distinct-ish, so ANY index flip shows."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize("lon", [0.0, 90.0, 180.0, 270.0])
@pytest.mark.parametrize("hfov", [90.0, 100.0, 120.0])
def test_byte_identity_at_pitch_zero(lon, hfov):
    """The acceptance gate: the reprojector's output IS the reference output."""
    eq = _pano(7)
    new = render_crop(eq, lon, w=768, h=576, hfov_deg=hfov)
    old = _legacy_render_crop(eq, lon, w=768, h=576, hfov_deg=hfov)
    assert new.shape == old.shape == (576, 768, 3)
    assert np.array_equal(new, old), (
        f"lon={lon} hfov={hfov}: {int((new != old).any(axis=-1).sum())} "
        "pixels differ — the two samplers diverged; do NOT land")


def test_byte_identity_at_view_geometry_too():
    """Same gate at the agent-view geometry (640x480@90) and a small pano —
    resolution must not be the thing hiding a divergence."""
    for seed, (pw, ph) in ((1, (1024, 512)), (2, (3840, 1920))):
        eq = _pano(seed, pw, ph)
        for lon in (0.0, 90.0, 180.0, 270.0):
            new = render_crop(eq, lon, w=640, h=480, hfov_deg=90.0)
            old = _legacy_render_crop(eq, lon, 640, 480, 90.0)
            assert np.array_equal(new, old)


def test_pitch_looks_at_the_floor_band():
    """pitch_deg=-35 must sample from BELOW the horizon: paint the pano's
    bottom band, and the pitched crop must be mostly that paint while the
    level crop has none of it."""
    eq = np.zeros((960, 1920, 3), np.uint8)
    eq[720:, :, :] = (0, 255, 0)                 # lat < ~-45 deg: floor paint
    level = render_crop(eq, 0.0, w=640, h=480, hfov_deg=90.0)
    down = render_crop(eq, 0.0, w=640, h=480, hfov_deg=90.0, pitch_deg=-35.0)
    assert not (level[:, :, 1] == 255).any(), "level view saw the floor band"
    frac = float((down[:, :, 1] == 255).mean())
    assert frac > 0.25, f"pitched view saw only {frac:.0%} floor band"


def test_pitch_matches_equirect_convention():
    """A crop at pitch_deg=p == equirect_to_pinhole(pitch_rad=rad(p)) — one convention
    (+ = up), no sign drift between degrees and radians."""
    eq = _pano(3)
    for lon, p in ((0.0, -35.0), (90.0, 10.0)):
        a = render_crop(eq, lon, w=320, h=240, hfov_deg=90.0, pitch_deg=p)
        b = equirect_to_pinhole(eq, -math.radians(lon), 320, 240, 90.0,
                                pitch_rad=math.radians(p))
        assert np.array_equal(a, b)


def test_ray_inverse_round_trips():
    """pinhole_ray_to_yaw_pitch is the analytic inverse of the sampler's
    ray construction: rebuild (x, y) from its output and recover the pixel."""
    hfov, w, h = 90.0, 640, 480
    fx = (w / 2.0) / math.tan(math.radians(hfov) / 2.0)
    for u, v in ((0.5, 0.5), (0.0, 0.0), (1.0, 1.0), (0.25, 0.7), (0.9, 0.1)):
        yaw, pitch = pinhole_ray_to_yaw_pitch(u, v, hfov, w, h,
                                              view_yaw_right_deg=0.0)
        yaw_signed = ((yaw + 180.0) % 360.0) - 180.0
        x = math.tan(math.radians(yaw_signed))
        y = -math.tan(math.radians(pitch)) * math.sqrt(1.0 + x * x)
        assert x * fx + (w - 1) / 2.0 == pytest.approx(u * (w - 1), abs=1e-6)
        assert y * fx + (h - 1) / 2.0 == pytest.approx(v * (h - 1), abs=1e-6)


def test_ray_inverse_carries_the_view_yaw():
    """Pointing in the 'right' cardinal (view yaw 90) at the image center
    must return yaw_right 90; center of any view has pitch 0."""
    yaw, pitch = pinhole_ray_to_yaw_pitch(0.5, 0.5, 90.0, 640, 480,
                                          view_yaw_right_deg=90.0)
    assert yaw == pytest.approx(90.0, abs=1e-9)
    assert pitch == pytest.approx(0.0, abs=1e-9)


def test_center_ray_lands_on_the_view_center_pixel():
    """End to end: re-rendering a 1-ish-degree crop at the ray returned for
    a pointed pixel shows the SAME pano content that pixel showed."""
    eq = _pano(11)
    view = render_crop(eq, 90.0, w=640, h=480, hfov_deg=90.0)
    u, v = 0.25, 0.7
    yaw, pitch = pinhole_ray_to_yaw_pitch(u, v, 90.0, 640, 480,
                                          view_yaw_right_deg=90.0)
    closeup = equirect_to_pinhole(eq, -math.radians(yaw), 33, 25,
                                  hfov_deg=1.0, pitch_rad=math.radians(pitch))
    px = view[round(v * 479), round(u * 639)]
    assert np.array_equal(closeup[12, 16], px)
