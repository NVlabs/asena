# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The egocentric minimap — one renderer, live and replayed.

This is the picture the operator reads: robot centred and heading up at a
fixed radius, floor plan under it, the walked track. The deck's
`/api/slammap` handler and the bag replayer both call it, so a recording
shows the way the session looked — one picture of one grid, never two to
translate between.

Everything it needs is on the wire and therefore in the bag: `pose` and
`path` ride in the slam_map meta, heading comes from slam_pose. So a replay
needs no extra recording, and the function takes its inputs instead of
reaching for globals.

Pure: dict + bytes in, PNG bytes out. No sockets, no FastAPI, no clock.
"""

from __future__ import annotations

import numpy as np

VIEW_M = 12.0

MEMORY_TINT = (170, 45, 190)

MEMORY_AGE_S = 1.5


def render(meta: dict, payload: bytes, *, yaw: float | None = None,
           blocked: tuple | None = None,
           range_m: float = 0.0, debug: int = 0) -> bytes | None:
    """PNG bytes for one slam_map frame, or None if the grid is unreadable.

    ``meta``/``payload`` are the slam_map wire (docs/WIRE.md). ``yaw`` is the
    robot's heading in the RAW frame — pass None and the map is drawn
    north-up, which is honest but not what the deck shows.

    ``blocked`` is ``(xy_body, age_s)`` from the facade's terrain map — what
    the PLANNER thinks is in the way, including cells it is only remembering.
    That memory is the one layer here an operator cannot check by looking: the
    lidar points show clear floor while A* refuses, and without this layer the
    two pictures disagree with nothing on screen to explain it.
    """
    """The SLAM lane's accumulated global map, rendered as a
    FLOOR PLAN: auto-cropped to the explored
    region, floor visible as a surface, walls (height-gated) bright and
    architectural, furniture mid-gray, TTF labels.
    404 while the lane is down — the card shows NO SIGNAL."""
    import io as _io

    from PIL import Image, ImageDraw
    n = int(meta.get("n", 0))
    if not n or not payload:
        return None
    planes = np.frombuffer(payload, np.uint8)
    if planes.size % (n * n):
        return None
    planes = planes.reshape(-1, n, n)
    hits = planes[0]
    seen = planes[1] if len(planes) > 1 else (hits > 0).astype(np.uint8)
    height = planes[2] if len(planes) > 2 else np.zeros_like(hits)
    base = planes[3] if len(planes) > 3 else None
    half, res = float(meta.get("half", 40.0)), float(meta.get("res", 0.1))

    view_m = float(range_m) if 2.0 <= range_m <= 60.0 else VIEW_M
    pose_m = meta.get("pose") or [0.0, 0.0]
    pi = int((pose_m[0] + half) / res)
    pj = int((pose_m[1] + half) / res)
    rad = int(view_m * 1.4143 / res) + 2
    win = 2 * rad
    ch = np.zeros((win, win), np.uint8)
    sh = np.zeros((win, win), np.uint8)
    gi0, gi1 = max(0, pi - rad), min(n, pi + rad)
    gj0, gj1 = max(0, pj - rad), min(n, pj + rad)
    if gi1 > gi0 and gj1 > gj0:
        di0, dj0 = gi0 - (pi - rad), gj0 - (pj - rad)
        ch[di0:di0 + (gi1 - gi0), dj0:dj0 + (gj1 - gj0)] = hits[gi0:gi1, gj0:gj1]
        sh[di0:di0 + (gi1 - gi0), dj0:dj0 + (gj1 - gj0)] = seen[gi0:gi1, gj0:gj1]
    i0, j0 = pi - rad, pj - rad
    cht = np.zeros((win, win), np.uint8)
    cbase = None if base is None else np.zeros((win, win), np.uint8)
    if gi1 > gi0 and gj1 > gj0:
        cht[di0:di0 + (gi1 - gi0), dj0:dj0 + (gj1 - gj0)] = height[gi0:gi1, gj0:gj1]
        if cbase is not None:
            cbase[di0:di0 + (gi1 - gi0), dj0:dj0 + (gj1 - gj0)] = base[gi0:gi1, gj0:gj1]
    cs = sh

    rgb = np.zeros((*ch.shape, 3), np.uint8)
    rgb[:] = (7, 8, 11)
    from scipy import ndimage as _ndi
    floor_disp = _ndi.binary_closing(cs > 0, structure=np.ones((5, 5)))
    rgb[floor_disp] = (66, 71, 82)
    _edge = floor_disp ^ _ndi.binary_erosion(floor_disp,
                                             structure=np.ones((3, 3)))
    rgb[_edge] = (96, 104, 122)

    def _solid(mask: np.ndarray) -> np.ndarray:
        nb = np.zeros(mask.shape, np.int32)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj:
                    nb += np.roll(np.roll(mask.astype(np.int32), di, 0),
                                  dj, 1)
        return mask & (nb >= 2)
    from asena.nav.map.walls import WALL_DRAW_DM, architecture, overhead
    _furn = _solid((ch >= 3) & (cht < WALL_DRAW_DM) & ~overhead(cht, cbase))
    _wall = _solid(architecture(cht, cbase, ch))
    rgb[_furn] = (110, 112, 122)
    rgb[_wall] = (232, 236, 244)
    import math as _m

    if debug:
        import math as _md0
        _y0 = float(yaw or 0.0)
        _ax = pose_m[0] + 3.0 * _md0.cos(_y0)
        _ay = pose_m[1] + 3.0 * _md0.sin(_y0)
        _ai = int((_ax + half) / res) - i0
        _aj = int((_ay + half) / res) - j0
        if 0 <= _ai < win and 0 <= _aj < win:
            rgb[max(0, _ai - 3):_ai + 4,
                max(0, _aj - 3):_aj + 4] = (255, 0, 255)

    from asena.nav.geometry.marks import body_frame as _body_frame
    out_px = 760
    big = Image.fromarray(rgb[::-1, :])
    if yaw is not None:
        big = big.rotate(_m.degrees(yaw), resample=Image.NEAREST,
                         center=(win / 2.0, win / 2.0))
    keep = int(view_m / res)
    c0 = int(win / 2.0 - keep)
    big = big.crop((c0, c0, c0 + 2 * keep, c0 + 2 * keep))
    f = out_px / (2.0 * keep)
    disp = big.resize((out_px, out_px), Image.NEAREST)
    draw = ImageDraw.Draw(disp)
    mid = out_px / 2.0
    ppm = f / res

    def px(x: float, y: float) -> tuple[float, float]:
        """RAW-frame metres -> display px, robot-centred and heading-up."""
        dx, dy = x - pose_m[0], y - pose_m[1]
        fwd, rgt = _body_frame(dx, dy, yaw or 0.0)
        return (mid + rgt * ppm, mid - fwd * ppm)

    from PIL import ImageFont
    font = None
    for cand in ("/System/Library/Fonts/Helvetica.ttc",
                 "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(cand, 26)
            break
        except OSError:
            continue

    path = meta.get("path") or []
    if len(path) > 1:
        pts = [px(x, y) for x, y in path]
        m_ = len(pts) - 1
        for k in range(m_):
            a = k / max(1, m_ - 1)
            col = (int(90 + 165 * a), int(40 + 200 * a), int(120 + 135 * a))
            draw.line([pts[k], pts[k + 1]], fill=col,
                      width=3 if a < 0.7 else 5)
        draw.ellipse([pts[0][0] - 5, pts[0][1] - 5,
                      pts[0][0] + 5, pts[0][1] + 5],
                     fill=(70, 30, 110), outline=(150, 120, 200))

    cx, cy = mid, mid
    cone = 55.0
    reach = min(3.6, view_m * 0.32) * ppm
    cone_layer = Image.new("RGBA", disp.size, (0, 0, 0, 0))
    _cd = ImageDraw.Draw(cone_layer)
    _box = [cx - reach, cy - reach, cx + reach, cy + reach]
    _cd.pieslice(_box, -90 - cone, -90 + cone, fill=(140, 255, 60, 40))
    _cd.pieslice(_box, -90 - cone, -90 + cone,
                 outline=(150, 255, 70, 150), width=2)
    disp = Image.alpha_composite(disp.convert("RGBA"),
                                 cone_layer).convert("RGB")
    draw = ImageDraw.Draw(disp)
    L, W, T = 22.0, 13.0, 7.0
    body = [(cx, cy - L),
            (cx - W, cy + L * 0.52),
            (cx, cy + L * 0.18),
            (cx + W, cy + L * 0.52)]
    draw.ellipse([cx - L * 1.06, cy - L * 1.06, cx + L * 1.06, cy + L * 1.06],
                 fill=(6, 10, 6), outline=(0, 0, 0), width=2)
    draw.ellipse([cx - L * 0.98, cy - L * 0.98, cx + L * 0.98, cy + L * 0.98],
                 outline=(150, 255, 70), width=2)
    draw.polygon(body, fill=(0, 0, 0))
    draw.polygon([(cx, cy - L + 2),
                  (cx - W + 2, cy + L * 0.52 - 2),
                  (cx, cy + L * 0.18 - 1),
                  (cx + W - 2, cy + L * 0.52 - 2)],
                 fill=(150, 255, 70), outline=(255, 255, 255))
    draw.line([body[0], body[2]], fill=(255, 255, 255), width=2)
    draw.ellipse([cx - T, cy - T, cx + T, cy + T], outline=(255, 255, 255))

    for ring_m in (view_m / 3.0, 2.0 * view_m / 3.0):
        rr = ring_m * ppm
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                     outline=(52, 56, 66))
        if font:
            draw.text((cx + 3, cy - rr - 14), f"{ring_m:.0f}m",
                      fill=(90, 96, 110), font=font)

    if debug:
        import math as _md
        c_, s_ = _md.cos(yaw or 0.0), _md.sin(yaw or 0.0)
        ahead = (pose_m[0] + 3.0 * c_, pose_m[1] + 3.0 * s_)
        right = (pose_m[0] - 3.0 * s_, pose_m[1] + 3.0 * c_)
        for pt, col in ((ahead, (0, 255, 0)), (right, (80, 140, 255))):
            dx_, dy_ = px(*pt)
            draw.ellipse([dx_ - 11, dy_ - 11, dx_ + 11, dy_ + 11],
                         outline=col, width=3)

    if blocked:
        try:
            _bxy, _bage = blocked
            for (_bx, _by), _ba in zip(_bxy, _bage):
                if float(_ba) < MEMORY_AGE_S:
                    continue
                _sx = mid - float(_by) * ppm
                _sy = mid - float(_bx) * ppm
                if not (0 <= _sx <= out_px and 0 <= _sy <= out_px):
                    continue
                if (int(_sx) + int(_sy)) % 3:
                    continue
                draw.rectangle([_sx - 1, _sy - 1, _sx + 1, _sy + 1],
                               fill=MEMORY_TINT)
        except (TypeError, ValueError):
            pass

    buf = _io.BytesIO()
    disp.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
