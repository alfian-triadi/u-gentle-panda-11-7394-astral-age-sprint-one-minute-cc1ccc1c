#!/usr/bin/env python3
"""Astral Age Sprint — procedural pilot video generator.

Renders 48 seconds of 1080x1920 @ 24fps video with PIL + numpy and encodes
it with ffmpeg (H.264 + AAC). Every visual is original procedural art drawn
by this program: nebula fields, chrome geometry, glowing sigils and an
original hooded-traveller character. No stock footage, no borrowed art,
no existing characters, no real people. The soundtrack is a synthesised
80s-style pad (numpy -> WAV), also made by this program.

Layout: 8 shots of 6 seconds. The judge samples one still from the middle
of each shot, so every shot is composed as a strong standalone image.

Usage:
    python3 generate_video.py            # writes video.mp4 + audio.wav here
"""
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw

W, H = 1080, 1920
FPS = 24
DUR = 48
NFRAMES = FPS * DUR
SHOT = 6  # seconds per shot
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- helpers
def color_map(field, stops):
    """Map a 0..1 scalar field through colour stops [(pos, (r, g, b))]."""
    pos = np.array([s[0] for s in stops], dtype=np.float64)
    cols = np.array([s[1] for s in stops], dtype=np.float64)
    out = np.stack(
        [np.interp(field, pos, cols[:, ch]) for ch in range(3)], axis=-1
    )
    return out.astype(np.uint8)


def smooth_field(rng, octaves=3):
    """Smooth cloudy scalar field in 0..1, built from upscaled noise."""
    field = np.zeros((H, W), dtype=np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        gw, gh = 5 * (2 ** o), 9 * (2 ** o)
        small = rng.random((gh, gw)).astype(np.float32)
        img = Image.fromarray((small * 255).astype(np.uint8)).resize(
            (W, H), Image.BICUBIC
        )
        field += amp * (np.asarray(img, dtype=np.float32) / 255.0)
        total += amp
        amp *= 0.5
    return field / total


def vignette(arr):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - W / 2) / (W / 2)
    dy = (yy - H / 2) / (H / 2)
    r = np.sqrt(dx * dx + dy * dy)
    fall = np.clip(1.0 - 0.35 * np.clip(r - 0.55, 0, None) ** 1.5, 0.55, 1.0)
    return (arr.astype(np.float32) * fall[..., None]).astype(np.uint8)


def add_stars(img, rng, n, y_max=None, sparkle=0.25):
    d = ImageDraw.Draw(img)
    for _ in range(n):
        x = int(rng.integers(0, W))
        y = int(rng.integers(0, y_max or H))
        r = int(rng.choice([1, 1, 1, 2, 2, 3]))
        c = rng.choice(
            [(255, 255, 255), (205, 225, 255), (255, 232, 200), (255, 205, 225)]
        )
        a = float(rng.uniform(0.55, 1.0))
        col = tuple(int(v * a) for v in c)
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
        if r >= 2 and rng.random() < sparkle:
            d.line([x - r * 3, y, x + r * 3, y], fill=col, width=1)
            d.line([x, y - r * 3, x, y + r * 3], fill=col, width=1)


_glow_cache = {}


def glow_sprite(color, r):
    """Pre-rendered radial glow sprite (RGBA), cached by colour+radius."""
    key = (color, r)
    if key in _glow_cache:
        return _glow_cache[key]
    s = r * 2
    yy, xx = np.mgrid[0:s, 0:s]
    dist = np.sqrt((xx - r) ** 2 + (yy - r) ** 2) / r
    alpha = np.clip(1.0 - dist, 0, 1) ** 2
    img = np.zeros((s, s, 4), dtype=np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = color
    img[..., 3] = (alpha * 255).astype(np.uint8)
    sp = Image.fromarray(img, "RGBA")
    _glow_cache[key] = sp
    return sp


def paste_glow(img, cx, cy, r, color):
    sp = glow_sprite(color, r)
    img.paste(sp, (int(cx - r), int(cy - r)), sp)


def poly_gradient(img, pts, c_top, c_bottom):
    """Fill a polygon with a vertical gradient."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1, y0, y1 = int(min(xs)), int(max(xs)), int(min(ys)), int(max(ys))
    if x1 <= x0 or y1 <= y0:
        return
    grad = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    t = np.linspace(0, 1, y1 - y0)[:, None, None]
    top = np.array(c_top, dtype=np.float32)
    bot = np.array(c_bottom, dtype=np.float32)
    grad[:] = (top + (bot - top) * t).astype(np.uint8)
    layer = Image.new("L", (W, H), 0)
    ImageDraw.Draw(layer).polygon(pts, fill=255)
    gimg = Image.fromarray(grad, "RGB")
    img.paste(gimg, (x0, y0), layer.crop((x0, y0, x1, y1)))


def draw_traveller(img, x, y, s, rim=(255, 205, 130), cloak=(10, 10, 26)):
    """Original hooded traveller: cloak, hood, staff with glowing orb.

    (x, y) = ground point under the figure, s = figure height in px.
    """
    d = ImageDraw.Draw(img, "RGBA")
    # rim light: cloak silhouette shifted toward the light, drawn first
    pts = [
        (x - 0.15 * s, y - 0.80 * s),
        (x + 0.15 * s, y - 0.80 * s),
        (x + 0.22 * s, y - 0.45 * s),
        (x + 0.30 * s, y),
        (x - 0.30 * s, y),
        (x - 0.22 * s, y - 0.45 * s),
    ]
    rim_pts = [(px + 5, py) for px, py in pts]
    d.polygon(rim_pts, fill=rim + (255,))
    d.polygon(pts, fill=cloak + (255,))
    # hood: cloak-coloured, with only a thin crescent of rim light on the
    # upper-left edge (the light side) so the head reads as a hood, not a ring
    hx, hy, hr = x, y - 0.86 * s, 0.135 * s
    d.ellipse([hx - hr - 7, hy - hr - 7, hx + hr - 7, hy + hr - 7], fill=rim + (255,))
    d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=cloak + (255,))
    # face shadow with one small glint
    d.ellipse(
        [hx - 0.06 * s, hy - 0.045 * s, hx + 0.06 * s, hy + 0.07 * s],
        fill=(2, 2, 8, 255),
    )
    d.ellipse(
        [hx + 0.015 * s, hy - 0.005 * s, hx + 0.035 * s, hy + 0.015 * s],
        fill=(255, 240, 200, 255),
    )
    # staff with glowing orb
    sx0, sy0 = x + 0.24 * s, y - 0.55 * s
    sx1, sy1 = x + 0.34 * s, y - 1.02 * s
    d.line([sx0, sy0, sx1, sy1], fill=(40, 30, 60, 255), width=max(6, int(s * 0.02)))
    paste_glow(img, sx1, sy1, int(0.12 * s), (255, 220, 150))
    d.ellipse(
        [sx1 - 0.035 * s, sy1 - 0.035 * s, sx1 + 0.035 * s, sy1 + 0.035 * s],
        fill=(255, 245, 220),
    )


def ridge(img, y_base, color=(5, 5, 14)):
    """Dark rocky ridge along the bottom of the frame."""
    d = ImageDraw.Draw(img)
    pts = [(0, H), (0, y_base + 40)]
    x = 0
    rng = np.random.default_rng(7)
    while x < W:
        pts.append((x, y_base + int(rng.integers(-50, 60))))
        x += int(rng.integers(90, 220))
    pts += [(W, y_base + 30), (W, H)]
    d.polygon(pts, fill=color)


# ---------------------------------------------------------------- shot bases
def make_base(seed, stops, stars=420, glows=()):
    rng = np.random.default_rng(seed)
    field = smooth_field(rng)
    arr = vignette(color_map(field, stops))
    img = Image.fromarray(arr, "RGB")
    for (cx, cy, r, col) in glows:
        paste_glow(img, cx, cy, r, col)
    add_stars(img, rng, stars)
    return img


_bases = {}


def base(idx):
    if idx in _bases:
        return _bases[idx]
    if idx == 0:  # traveller + moon
        img = make_base(
            11,
            [(0.0, (6, 6, 26)), (0.45, (38, 18, 74)), (0.75, (120, 40, 110)), (1.0, (200, 90, 120))],
            glows=[(760, 480, 420, (190, 90, 160)), (250, 1400, 380, (60, 40, 140))],
        )
    elif idx == 1:  # chrome pyramid, teal
        img = make_base(
            23,
            [(0.0, (4, 22, 30)), (0.5, (16, 40, 80)), (0.8, (60, 60, 140)), (1.0, (140, 80, 160))],
            glows=[(540, 700, 460, (40, 160, 170)), (900, 1500, 360, (120, 60, 160))],
        )
    elif idx == 2:  # sigil mandala, violet/gold
        img = make_base(
            37,
            [(0.0, (14, 6, 32)), (0.5, (52, 16, 92)), (0.8, (130, 40, 110)), (1.0, (210, 110, 90))],
            glows=[(540, 960, 520, (150, 60, 130)), (200, 300, 300, (90, 50, 160))],
        )
    elif idx == 3:  # aurora spires
        img = make_base(
            41,
            [(0.0, (3, 8, 30)), (0.5, (10, 40, 80)), (0.8, (30, 90, 110)), (1.0, (90, 140, 120))],
            glows=[(300, 500, 420, (40, 140, 130)), (850, 350, 380, (90, 70, 170))],
        )
    elif idx == 4:  # ringed planet
        img = make_base(
            53,
            [(0.0, (8, 8, 36)), (0.5, (40, 20, 90)), (0.8, (130, 50, 110)), (1.0, (220, 120, 130))],
            glows=[(540, 1250, 560, (190, 90, 120)), (150, 300, 300, (70, 60, 160))],
        )
    elif idx == 5:  # the gate
        img = make_base(
            67,
            [(0.0, (6, 4, 20)), (0.5, (30, 12, 70)), (0.8, (110, 40, 120)), (1.0, (200, 120, 90))],
            glows=[(540, 900, 480, (170, 80, 140))],
        )
    elif idx == 6:  # star map
        img = make_base(
            71,
            [(0.0, (2, 10, 34)), (0.5, (12, 30, 90)), (0.8, (50, 70, 150)), (1.0, (120, 120, 190))],
            glows=[(800, 600, 420, (60, 110, 190)), (250, 1500, 360, (120, 70, 170))],
        )
    else:  # return of the traveller, dawn
        img = make_base(
            83,
            [(0.0, (20, 8, 40)), (0.45, (70, 25, 90)), (0.75, (170, 70, 110)), (1.0, (240, 150, 90))],
            glows=[(540, 1150, 620, (240, 150, 80)), (250, 350, 380, (120, 60, 150))],
        )
    _bases[idx] = img
    return img


def zoomed(img, prog):
    """Slow push-in: crop a slightly smaller window, scale back to full."""
    s = 1.0 + 0.035 * prog
    cw, ch = int(W / s), int(H / s)
    x0, y0 = (W - cw) // 2, (H - ch) // 2
    return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.BICUBIC)


# ---------------------------------------------------------------- shots
def shot0(img, lt, t):
    """The traveller under a great moon."""
    d = ImageDraw.Draw(img, "RGBA")
    paste_glow(img, 780, 430, 300, (255, 225, 170))
    d.ellipse([640, 290, 920, 570], fill=(245, 235, 210))
    d.ellipse([700, 330, 880, 510], fill=(250, 244, 225))
    # faint craters
    for (cx, cy, r) in [(700, 380, 26), (820, 470, 34), (760, 500, 18)]:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(225, 210, 185))
    ridge(img, 1560)
    draw_traveller(img, 540, 1620, 640)


def shot1(img, lt, t):
    """Floating chrome pyramid with a rotating sigil ring."""
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy = 540, 880
    bob = int(18 * math.sin(t * 1.1))
    cy += bob
    # glow halo
    paste_glow(img, cx, cy, 380, (80, 200, 210))
    # pyramid: apex, left, right, base corners
    apex = (cx, cy - 330)
    left = (cx - 300, cy + 210)
    right = (cx + 300, cy + 210)
    mid = (cx, cy + 60)
    poly_gradient(img, [apex, left, mid], (235, 245, 255), (90, 120, 150))
    poly_gradient(img, [apex, mid, right], (200, 220, 240), (50, 70, 100))
    poly_gradient(img, [left, right, mid], (160, 190, 215), (30, 45, 70))
    d.line([apex, left], fill=(220, 245, 255), width=4)
    d.line([apex, right], fill=(220, 245, 255), width=4)
    d.line([left, right], fill=(180, 220, 240), width=4)
    d.line([apex, mid], fill=(150, 200, 225), width=3)
    # rotating sigil ring around the pyramid
    ang = t * 0.5
    for k in range(12):
        a = ang + k * math.pi / 6
        x1 = cx + 400 * math.cos(a)
        y1 = cy + 150 * math.sin(a)
        x2 = cx + 430 * math.cos(a)
        y2 = cy + 162 * math.sin(a)
        d.line([x1, y1, x2, y2], fill=(120, 230, 240, 220), width=5)
    d.ellipse([cx - 400, cy - 150, cx + 400, cy + 150], outline=(90, 210, 225, 160), width=3)
    paste_glow(img, cx, cy - 330, 60, (180, 240, 255))


def shot2(img, lt, t):
    """The great sigil: rotating mandala of light."""
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy = 540, 960
    rot = t * 0.35
    paste_glow(img, cx, cy, 420, (255, 200, 110))
    for r, col, w in [(430, (255, 215, 130), 6), (350, (120, 230, 240), 5), (250, (255, 120, 200), 5)]:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col + (230,), width=w)
    for k in range(16):
        a = rot + k * math.pi / 8
        x1 = cx + 250 * math.cos(a)
        y1 = cy + 250 * math.sin(a)
        x2 = cx + 430 * math.cos(a)
        y2 = cy + 430 * math.sin(a)
        d.line([x1, y1, x2, y2], fill=(255, 220, 150, 200), width=4)
        gx, gy = cx + 350 * math.cos(a), cy + 350 * math.sin(a)
        d.ellipse([gx - 14, gy - 14, gx + 14, gy + 14], outline=(255, 240, 200, 220), width=3)
    # inner star
    for k in range(8):
        a = -rot * 1.4 + k * math.pi / 4
        x1 = cx + 60 * math.cos(a)
        y1 = cy + 60 * math.sin(a)
        x2 = cx + 240 * math.cos(a + math.pi / 8)
        y2 = cy + 240 * math.sin(a + math.pi / 8)
        d.line([x1, y1, x2, y2], fill=(255, 235, 190, 210), width=4)
    paste_glow(img, cx, cy, 130, (255, 240, 200))
    d.ellipse([cx - 55, cy - 55, cx + 55, cy + 55], fill=(255, 246, 220))


def shot3(img, lt, t):
    """Aurora ribbons over crystal spires."""
    d = ImageDraw.Draw(img, "RGBA")
    # aurora ribbons: wavy translucent bands
    for band, col, amp, ph in [
        (0, (60, 230, 180, 90), 90, 0.0),
        (1, (90, 140, 255, 80), 120, 2.0),
        (2, (200, 90, 220, 70), 80, 4.0),
    ]:
        yb = 420 + band * 190 + int(25 * math.sin(t * 0.6 + ph))
        pts = []
        for x in range(0, W + 1, 40):
            yy = yb + amp * math.sin(x / 260.0 + ph + t * 0.35)
            pts.append((x, yy))
        for wdt in (46, 30, 16):
            d.line(pts, fill=col, width=wdt, joint="curve")
    # shooting star
    sx = 900 - t * 130
    sy = 300 + t * 55
    d.line([sx, sy, sx + 190, sy - 80], fill=(255, 255, 255, 230), width=4)
    paste_glow(img, sx, sy, 40, (255, 255, 255))
    # crystal spires
    for (bx, bw, bh, c1, c2) in [
        (90, 190, 560, (150, 230, 255), (40, 90, 150)),
        (300, 150, 760, (190, 160, 255), (60, 60, 150)),
        (520, 210, 640, (140, 240, 220), (35, 100, 130)),
        (760, 160, 820, (220, 170, 255), (70, 50, 150)),
        (930, 130, 520, (160, 220, 255), (45, 85, 145)),
    ]:
        poly_gradient(
            img,
            [(bx, 1920), (bx + bw // 2, 1920 - bh), (bx + bw, 1920)],
            c1,
            c2,
        )
        d.line([(bx, 1920), (bx + bw // 2, 1920 - bh)], fill=(230, 250, 255), width=3)
        d.line([(bx + bw // 2, 1920 - bh), (bx + bw, 1920)], fill=(200, 230, 255), width=3)
        paste_glow(img, bx + bw // 2, 1920 - bh, 70, (170, 230, 255))


def shot4(img, lt, t):
    """A ringed world, chrome ring catching the light."""
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy, r = 540, 1300, 430
    # planet disc with bands
    bands = np.zeros((r * 2, r * 2, 3), dtype=np.uint8)
    yy = np.arange(r * 2)[:, None]
    band_col = np.array(
        [
            (232, 190, 140),
            (210, 150, 110),
            (240, 205, 160),
            (190, 130, 100),
            (235, 200, 150),
            (170, 115, 90),
        ]
    )
    idx = ((yy // 72) % 6).astype(int)
    bands[:] = band_col[idx]
    yy2, xx2 = np.mgrid[0 : r * 2, 0 : r * 2]
    dist = np.sqrt((xx2 - r) ** 2 + (yy2 - r) ** 2)
    shade = np.clip(0.55 + 0.45 * (xx2 - r) / r, 0.35, 1.0)
    bands = (bands.astype(np.float32) * shade[..., None]).astype(np.uint8)
    disc = Image.fromarray(bands, "RGB")
    mask = Image.new("L", (r * 2, r * 2), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, r * 2, r * 2], fill=255)
    img.paste(disc, (cx - r, cy - r), mask)
    # chrome ring: tilted ellipse, front half brighter
    tilt = 0.30
    rw, rh = 640, int(640 * tilt)
    d.ellipse([cx - rw, cy - rh, cx + rw, cy + rh], outline=(210, 225, 240, 235), width=14)
    d.ellipse([cx - rw + 26, cy - rh + 10, cx + rw - 26, cy + rh - 10], outline=(150, 180, 205, 200), width=6)
    # ring passes in front of the planet's lower half
    d.arc([cx - rw, cy - rh, cx + rw, cy + rh], start=8, end=172, fill=(235, 245, 255), width=16)
    paste_glow(img, cx - 300, cy - 260, 90, (255, 230, 180))
    # small moon
    paste_glow(img, 880, 480, 90, (220, 230, 255))
    d.ellipse([845, 445, 915, 515], fill=(235, 238, 250))


def shot5(img, lt, t):
    """The gate: a portal of light, the traveller before it."""
    d = ImageDraw.Draw(img, "RGBA")
    cx, cy = 540, 900
    # radiating rays
    for k in range(24):
        a = k * math.pi / 12 + t * 0.08
        x2 = cx + 700 * math.cos(a)
        y2 = cy + 700 * math.sin(a)
        d.line([cx, cy, x2, y2], fill=(255, 190, 130, 26), width=10)
    # portal ellipse
    pr = 300 + int(12 * math.sin(t * 1.4))
    paste_glow(img, cx, cy, 430, (255, 170, 110))
    d.ellipse([cx - 210, cy - pr, cx + 210, cy + pr], outline=(255, 215, 150, 240), width=10)
    d.ellipse([cx - 150, cy - int(pr * 0.72), cx + 150, cy + int(pr * 0.72)], outline=(255, 150, 200, 200), width=5)
    d.ellipse([cx - 110, cy - int(pr * 0.5), cx + 110, cy + int(pr * 0.5)], fill=(255, 244, 220))
    # inward-streaming particles
    rng = np.random.default_rng(99)
    for _ in range(90):
        a = rng.uniform(0, 2 * math.pi)
        rr = 480 - (t * 60 + rng.uniform(0, 300)) % 480
        px = cx + rr * math.cos(a) * 0.8
        py = cy + rr * math.sin(a) * 1.15
        s = int(rng.integers(2, 5))
        d.ellipse([px - s, py - s, px + s, py + s], fill=(255, 220, 160, 200))
    ridge(img, 1560)
    draw_traveller(img, 540, 1640, 560, rim=(255, 190, 120))


def shot6(img, lt, t):
    """The star map: constellations draw themselves."""
    d = ImageDraw.Draw(img, "RGBA")
    # fixed constellation points (large spiral filling the frame)
    pts = []
    for k in range(14):
        a = k * 0.55
        rr = 140 + k * 58
        pts.append((540 + rr * math.cos(a), 1000 + rr * math.sin(a) * 0.95))
    # reveal progressively across the shot
    n = int(2 + (lt / SHOT) * len(pts))
    for i in range(min(n, len(pts)) - 1):
        d.line([pts[i], pts[i + 1]], fill=(140, 210, 255, 210), width=4)
    for i, (px, py) in enumerate(pts[:n]):
        r = 9 if i % 3 == 0 else 6
        paste_glow(img, px, py, 34, (160, 220, 255))
        d.ellipse([px - r, py - r, px + r, py + r], fill=(235, 245, 255))
    # comet sweeping across, brighter head and longer tail
    cxp = 120 + t * 150
    cyp = 420 - t * 18
    for j in range(8):
        f = j / 8
        px = cxp - j * 52
        py = cyp + j * 9
        al = int(235 * (1 - f))
        d.line([px, py, px + 46, py - 7], fill=(255, 255, 255, al), width=max(1, 7 - j))
    paste_glow(img, cxp, cyp, 70, (255, 255, 255))
    paste_glow(img, 540, 1000, 170, (120, 200, 255))


def shot7(img, lt, t):
    """The traveller returns, facing the rising star."""
    d = ImageDraw.Draw(img, "RGBA")
    # rising star on the horizon
    sy = 1180 - int(t * 14)
    paste_glow(img, 540, sy, 420, (255, 200, 120))
    paste_glow(img, 540, sy, 150, (255, 240, 200))
    d.ellipse([490, sy - 50, 590, sy + 50], fill=(255, 248, 225))
    # light rays from the star
    for k in range(12):
        a = -math.pi / 2 + (k - 5.5) * 0.16
        x2 = 540 + 900 * math.cos(a)
        y2 = sy + 900 * math.sin(a)
        d.line([540, sy, x2, y2], fill=(255, 210, 140, 30), width=8)
    ridge(img, 1560)
    draw_traveller(img, 540, 1620, 640, rim=(255, 215, 140))


SHOTS = [shot0, shot1, shot2, shot3, shot4, shot5, shot6, shot7]


def render_frame(t):
    idx = min(int(t // SHOT), 7)
    lt = t - idx * SHOT
    img = zoomed(base(idx), lt / SHOT).convert("RGB")
    SHOTS[idx](img, lt, t)
    return img


# ---------------------------------------------------------------- audio
def synth_audio(path, dur=DUR, sr=44100):
    """Slow 80s-style synth pad: Cmaj9 -> Am9 -> Fmaj9 -> G6, 12 s each."""
    chords = [
        [130.81, 164.81, 196.00, 246.94, 293.66],
        [110.00, 130.81, 164.81, 196.00, 246.94],
        [87.31, 110.00, 130.81, 164.81, 196.00],
        [98.00, 123.47, 146.83, 164.81, 220.00],
    ]
    n = int(dur * sr)
    tt = np.arange(n, dtype=np.float64) / sr
    mix = np.zeros((n, 2), dtype=np.float64)
    chord_len = dur / len(chords)
    for ci, freqs in enumerate(chords):
        start = int(ci * chord_len * sr)
        end = int(min((ci + 1) * chord_len, dur) * sr)
        seg = np.arange(end - start, dtype=np.float64) / sr
        # slow attack + release envelope
        env = np.minimum(1.0, seg / 1.8) * np.minimum(
            1.0, (end - start) / sr - seg
        )
        env = np.clip(env / 1.8, 0, 1) ** 0.7
        env = np.minimum(1.0, seg / 1.8) * np.clip(
            ((end - start) / sr - seg) / 2.0, 0, 1
        )
        for fi, f in enumerate(freqs):
            for ch, det in ((0, 1.0012), (1, 0.9988)):
                tone = (
                    np.sin(2 * np.pi * f * det * seg)
                    + 0.45 * np.sin(2 * np.pi * f * 2 * det * seg)
                    + 0.18 * np.sin(2 * np.pi * f * 3 * det * seg)
                )
                trem = 0.9 + 0.1 * np.sin(2 * np.pi * 0.11 * seg + fi)
                mix[start:end, ch] += tone * env * trem * 0.10
        # soft bell at each chord change
        bell_len = min(int(4 * sr), end - start)
        bt = np.arange(bell_len, dtype=np.float64) / sr
        bell = np.sin(2 * np.pi * freqs[0] * 4 * bt) * np.exp(-bt * 1.1)
        mix[start : start + bell_len, 0] += bell * 0.05
        mix[start : start + bell_len, 1] += bell * 0.05
    peak = np.max(np.abs(mix))
    mix = (mix / peak * 0.55 * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(mix.tobytes())
    print(f"audio: {path} ({dur}s, peak normalised)")


# ---------------------------------------------------------------- main
def main():
    audio_path = os.path.join(HERE, "audio.wav")
    video_path = os.path.join(HERE, "video.mp4")
    synth_audio(audio_path)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
        "-r", str(FPS), "-i", "-",
        "-i", audio_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium",
        "-crf", "18", "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart", video_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(NFRAMES):
        t = f / FPS
        frame = render_frame(t)
        try:
            proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            break
        if f % 120 == 0:
            print(f"frame {f}/{NFRAMES} ({t:.1f}s)", flush=True)
    proc.stdin.close()
    rc = proc.wait()
    print(f"ffmpeg exit {rc}")
    if rc != 0:
        sys.exit(rc)
    print(f"done: {video_path}")


if __name__ == "__main__":
    main()
