"""
 Eternal Pink Rose Bouquet  -  3D ASCII procedural animation
 pip install numpy opencv-python pillow
 python bouquet.py            (live window)
 python bouquet.py --save     (writes out/bouquet.mp4)
"""
import argparse
import os
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ==============================================================================
# Easy Config Variables
# ==============================================================================
RECIPIENT_NAME = "for you"                         # Displayed on the hanging gift tag
OPENING_TEXT   = "Real flowers die. These don't."  # Top message during pull-back
CLOSING_TEXT   = "Yours, forever."                 # Closing message below the bow
ACCENT_THEME   = "pink"                            # Supports "pink", "red", "white"

# ==============================================================================
# Video & Exact 68/32 Vertical Layout
# ==============================================================================
WIDTH  = 1080
HEIGHT = 1920
FPS    = 60
DURATION = 15.0
TOTAL_FRAMES = int(FPS * DURATION)

TOP_H = int(round(HEIGHT * 0.68))  # 1306 px - upper 3D ASCII render stage
BOT_Y = TOP_H
BOT_H = HEIGHT - TOP_H             #  614 px - lower 32% scrolling code panel

W, H = WIDTH, TOP_H
CX, CY = W * 0.50, H * 0.515

# ==============================================================================
# Accent Theme Palettes (RGB float32, converted to BGR on output)
# ==============================================================================
THEMES = {
    "pink": {
        "shadow":   np.array([115.0,   8.0,  55.0], dtype=np.float32),
        "core":     np.array([185.0,   8.0,  90.0], dtype=np.float32),
        "mid":      np.array([238.0,  18.0, 118.0], dtype=np.float32),
        "bright":   np.array([255.0, 115.0, 175.0], dtype=np.float32),
        "outer":    np.array([255.0, 198.0, 222.0], dtype=np.float32),
        "rim":      np.array([255.0, 234.0, 246.0], dtype=np.float32),
        "aura":     np.array([ 48.0,   4.0,  26.0], dtype=np.float32),
        "heart":    (245, 58, 112),
    },
    "red": {
        "shadow":   np.array([ 86.0,   4.0,  16.0], dtype=np.float32),
        "core":     np.array([162.0,  10.0,  28.0], dtype=np.float32),
        "mid":      np.array([224.0,  22.0,  46.0], dtype=np.float32),
        "bright":   np.array([252.0,  86.0, 102.0], dtype=np.float32),
        "outer":    np.array([255.0, 168.0, 178.0], dtype=np.float32),
        "rim":      np.array([255.0, 226.0, 230.0], dtype=np.float32),
        "aura":     np.array([ 46.0,   4.0,  10.0], dtype=np.float32),
        "heart":    (235, 36, 56),
    },
    "white": {
        "shadow":   np.array([ 96.0, 102.0, 116.0], dtype=np.float32),
        "core":     np.array([168.0, 174.0, 186.0], dtype=np.float32),
        "mid":      np.array([218.0, 222.0, 232.0], dtype=np.float32),
        "bright":   np.array([242.0, 244.0, 250.0], dtype=np.float32),
        "outer":    np.array([250.0, 250.0, 255.0], dtype=np.float32),
        "rim":      np.array([255.0, 255.0, 255.0], dtype=np.float32),
        "aura":     np.array([ 28.0,  32.0,  44.0], dtype=np.float32),
        "heart":    (235, 238, 248),
    },
}

LEAF_DARK   = np.array([ 18.0, 106.0,  52.0], dtype=np.float32)
LEAF_MID    = np.array([ 38.0, 174.0,  94.0], dtype=np.float32)
LEAF_HIGH   = np.array([128.0, 244.0, 170.0], dtype=np.float32)
STEM_COL    = np.array([ 28.0, 128.0,  68.0], dtype=np.float32)
SILVER_DARK = np.array([142.0, 148.0, 160.0], dtype=np.float32)
SILVER_MID  = np.array([214.0, 220.0, 232.0], dtype=np.float32)
SILVER_HOT  = np.array([255.0, 255.0, 255.0], dtype=np.float32)

FONT_MONO = "C:/Windows/Fonts/consola.ttf"
ASCII_RAMP = " .,:;-=+*#%@"
CELL_W, CELL_H = 5, 7


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return np.where(t < 0.5, 4.0 * t ** 3, 1.0 - (-2.0 * t + 2.0) ** 3 / 2.0)


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def rot_xyz(rx, ry, rz):
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def build_glyph_atlas(ramp=ASCII_RAMP, cw=CELL_W, ch=CELL_H):
    """Pre-render crisp monochrome ASCII glyph masks ordered by luminance density."""
    font = ImageFont.truetype(FONT_MONO, ch + 1)
    atlas = np.zeros((len(ramp), ch, cw), dtype=np.float32)
    raw, dens = [], []
    for sym in ramp:
        im = Image.new("L", (cw * 2, ch * 2), 0)
        ImageDraw.Draw(im).text((1, -1), sym, font=font, fill=255)
        arr = np.asarray(im.resize((cw, ch), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        raw.append(arr)
        dens.append(float(arr.mean()))
    order = np.argsort(dens)
    for out_i, src_i in enumerate(order):
        if out_i == 0:
            continue
        g = raw[src_i]
        atlas[out_i] = np.clip(g / max(float(g.max()), 0.35), 0.0, 1.0)
    return atlas


def build_rose_geometry(theme, radius=100.0, tiers=None, nu=22, nv=18):
    """Upward-cupped 3D botanical rose with tall glowing spiral heart and scalloped blush-rimmed petals."""
    if tiers is None:
        # (n_petals, r_base, r_tip, y_base, y_peak, rim_curl, half_arc_deg, phase_offset, layer_t)
        tiers = [
            (5, 0.04, 0.22,  0.14, 0.62, 0.01, 56.0, 0.00, 0.06),
            (5, 0.13, 0.37,  0.10, 0.56, 0.02, 48.0, 0.62, 0.22),
            (6, 0.22, 0.54,  0.05, 0.48, 0.04, 41.0, 0.28, 0.44),
            (6, 0.32, 0.74,  0.00, 0.38, 0.07, 35.0, 0.80, 0.68),
            (7, 0.42, 0.98, -0.04, 0.26, 0.10, 28.0, 0.44, 0.94),
        ]

    u_lin = np.linspace(-1.0, 1.0, nu, dtype=np.float32)
    v_lin = np.linspace(0.05, 1.0, nv, dtype=np.float32)
    uu, vv = np.meshgrid(u_lin, v_lin)
    uu = uu.ravel()
    vv = vv.ravel()

    pts_list, nrm_list, col_list = [], [], []
    # Broad rounded rose petal silhouette (full curved spoon shape, never spiky)
    w_env = np.sin(np.pi * np.power(0.14 + 0.82 * vv, 0.76))
    cup_u = 1.0 - uu * uu

    for n_p, rb, rt, yb, yp, curl, arc_deg, ph0, lt in tiers:
        half_arc = np.deg2rad(arc_deg)
        for k in range(n_p):
            phi0 = ph0 + (k / n_p) * 2.0 * np.pi + lt * 0.42
            jitter = 0.03 * np.sin(k * 2.3 + lt * 7.1)
            phi = phi0 + uu * half_arc * (0.38 + 0.66 * w_env)

            # Cupped radial expansion: rises tightly from stem then opens into a graceful upward saucer
            r_curve = rb + (rt - rb) * (0.16 * vv + 0.84 * np.power(vv, 1.18))
            belly = (0.045 + 0.040 * lt) * cup_u * np.sin(np.pi * vv)
            lip_out = (0.02 + 0.09 * lt) * np.power(vv, 3.6) * (0.55 + 0.45 * cup_u)
            ruffle = 0.020 * lt * np.sin(uu * 3.14159 + k * 1.7) * np.power(vv, 2.4)
            r = radius * (r_curve + belly + lip_out + ruffle + jitter * vv)

            # Upward-cupped vertical profile: petals rise cleanly into a chalice and only kiss outward at the very lip
            y_cup = yb + (yp - yb) * np.sin(vv * np.pi * 0.50)
            lip_roll = curl * np.power(vv, 4.0) * (0.60 + 0.40 * cup_u)
            corner_soft = (uu * uu) * (0.03 + 0.05 * lt) * vv
            y = radius * (y_cup - lip_roll - corner_soft + 0.018 * np.cos(uu * np.pi) * np.power(vv, 3.0))

            cp, sp = np.cos(phi), np.sin(phi)
            x = r * cp
            z = r * sp

            # Velvety normals catching top-front key light strongly on the inner cup and curled rim
            ny = 0.48 + 0.42 * (1.0 - lt * 0.30) + 0.48 * np.power(vv, 2.2)
            nr = 0.48 + 0.46 * lt
            nx = nr * cp - 0.16 * uu * sp
            nz = nr * sp + 0.16 * uu * cp
            nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6

            # Rich vibrant hot-pink spiral core -> velvety rose mid-petals -> crisp thin blush-white curled lip!
            v_col = np.clip((vv - 0.08) / 0.92, 0.0, 1.0)[:, None]
            if lt < 0.32:
                # Tall central spiral heart glows vivid saturated hot-pink/magenta (never washed out white!)
                col = theme["core"] * (1.0 - v_col) + theme["mid"] * (v_col * 0.48) + theme["bright"] * (v_col * 0.52)
                rim_scale = 0.22
            elif lt < 0.65:
                # Mid cupped petals: deep plum shadow base -> lush hot pink face -> soft blush rim
                col = theme["shadow"] * (1.0 - v_col) + theme["mid"] * (v_col * 0.62) + theme["bright"] * (v_col * 0.38)
                rim_scale = 0.58
            else:
                # Outer open petals: deep velvet crevice -> vivid pink body -> bright blush-ivory outer edge
                col = theme["shadow"] * (1.0 - v_col) + theme["mid"] * (v_col * 0.55) + theme["bright"] * (v_col * 0.45)
                rim_scale = 0.84

            # Razor-crisp luminous blush rim strictly along the curled upper edge so 85% of every petal stays rich pink!
            top_rim = np.power(vv, 7.2) * rim_scale
            side_rim = np.power(np.abs(uu), 6.0) * np.power(vv, 2.2) * (0.14 * rim_scale)
            rim_k = np.clip(top_rim + side_rim, 0.0, 0.88)[:, None]
            col = col * (1.0 - rim_k) + theme["rim"] * rim_k

            # Deep ambient occlusion inside each petal pocket creates crisp dark valleys between concentric rings!
            ao_base = 0.44 if lt < 0.32 else 0.14
            ao = (ao_base + (1.0 - ao_base) * np.power(vv, 1.25))[:, None]
            ao = np.clip(ao + rim_k * 0.45, 0.12, 1.30)
            col = col * ao

            pts_list.append(np.stack([x, y, z], 1))
            nrm_list.append(np.stack([nx / nlen, ny / nlen, nz / nlen], 1))
            col_list.append(col)

    return (
        np.vstack(pts_list).astype(np.float32),
        np.vstack(nrm_list).astype(np.float32),
        np.vstack(col_list).astype(np.float32),
    )


def build_single_petal(theme, scale=28.0):
    """Sculpted curved 3D loose petal with glowing blush-pink rim and vivid magenta core."""
    uu, vv = np.meshgrid(np.linspace(-1.0, 1.0, 9, dtype=np.float32), np.linspace(0.05, 1.0, 10, dtype=np.float32))
    uu, vv = uu.ravel(), vv.ravel()
    w = np.sin(np.pi * np.power(vv, 0.72)) * scale * 0.68
    x = uu * w
    y = (vv - 0.5) * scale * 1.18
    z = (1.0 - uu * uu) * scale * 0.24 - np.power(vv, 2.2) * scale * 0.18
    pts = np.stack([x, y, z], 1).astype(np.float32)
    nrm = np.tile(np.array([0.0, 0.35, 0.93], np.float32), (len(pts), 1))
    rim = np.clip(np.power(vv, 3.6) * 0.55 + np.power(np.abs(uu), 3.4) * 0.30, 0.0, 0.85)[:, None]
    col = theme["mid"] * (1.0 - vv[:, None]) + theme["bright"] * (vv[:, None] * 0.55) + theme["outer"] * (vv[:, None] * 0.45)
    col = col * (1.0 - rim) + theme["rim"] * rim
    return pts, nrm, col.astype(np.float32)


def build_leaf_geometry(length=126.0, width=68.0):
    """Broad curved 3D emerald rose leaf built facing camera (+Z) with bright central vein."""
    uu, vv = np.meshgrid(np.linspace(-1.0, 1.0, 14, dtype=np.float32), np.linspace(0.04, 1.0, 20, dtype=np.float32))
    uu, vv = uu.ravel(), vv.ravel()
    env = np.sin(np.pi * np.power(vv, 0.72)) * (1.0 - 0.08 * np.sin(vv * 16.0) ** 2)
    x = uu * width * 0.5 * env
    y = vv * length
    z = np.sin(vv * np.pi) * 16.0 - (vv ** 2.0) * 22.0 - np.abs(uu) * 8.0
    pts = np.stack([x, y, z], 1).astype(np.float32)
    nrm = np.stack([uu * 0.28, np.full_like(uu, 0.35), np.full_like(uu, 0.90)], 1).astype(np.float32)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-6

    edge_t = np.power(np.abs(uu), 1.5)[:, None]
    tip_t = vv[:, None]
    vein = np.exp(-((uu * 6.5) ** 2))[:, None] * 0.42
    col = LEAF_DARK * (1.0 - 0.65 * tip_t) + LEAF_MID * (0.65 * tip_t)
    col = col * (1.0 - 0.48 * edge_t) + LEAF_HIGH * np.clip(0.48 * edge_t * tip_t + vein, 0.0, 0.85)
    return pts, nrm, col.astype(np.float32)


def build_ribbon_and_stems(rng):
    """Bundled emerald stems, shimmering silver-white wrap, 3D double-loop bow, and draped tails."""
    pts_l, nrm_l, col_l = [], [], []

    # 1. Bundled stems fanning from waist (y = -115) up into the rose dome (+115) and down to (-295)
    n_stems = 16
    for k in range(n_stems):
        ang = (k / n_stems) * 2.0 * np.pi + 0.15
        r_top = 45.0 + (k % 3) * 44.0
        r_waist = 22.0 + (k % 2) * 8.0
        r_bot = 52.0 + (k % 3) * 14.0
        ts = np.linspace(0.0, 1.0, 52, dtype=np.float32)
        y = -295.0 + ts * 410.0
        # Waist pinch at ts ~ 0.44 (y = -115)
        w_u = ts - 0.44
        rad = np.where(
            w_u >= 0.0,
            r_waist + (r_top - r_waist) * (np.maximum(0.0, w_u) / 0.56) ** 1.25,
            r_waist + (r_bot - r_waist) * (np.maximum(0.0, -w_u) / 0.44) ** 1.15,
        )
        for off in (-3.0, 0.0, 3.0):
            x = (rad + off) * np.cos(ang + off * 0.015)
            z = (rad + off) * np.sin(ang + off * 0.015)
            pts_l.append(np.stack([x, y, z], 1))
            nrm_l.append(np.stack([np.cos(ang) * np.ones_like(y), np.zeros_like(y), np.sin(ang) * np.ones_like(y)], 1))
            col_l.append(np.tile(STEM_COL * (0.85 + 0.35 * (off > 0)), (len(y), 1)))

    # 2. Shimmering silver-white ribbon wrap around the bouquet waist + lower flared wrap collar
    uu, vv = np.meshgrid(np.linspace(0.0, 2.0 * np.pi, 72, dtype=np.float32), np.linspace(0.0, 1.0, 34, dtype=np.float32))
    uu, vv = uu.ravel(), vv.ravel()
    y_w = -288.0 + vv * 290.0
    # Hourglass bouquet wrap silhouette (tight waist at y = -118, flared upper wrap & lower stem skirt)
    t_w = (y_w + 118.0) / 170.0
    r_wrap = 38.0 + 115.0 * (np.maximum(0.0, t_w) ** 1.35) + 46.0 * (np.maximum(0.0, -t_w) ** 1.18)
    # Keep upper wrap delicate & open so green leaves show through; denser silver skirt below waist
    keep = (y_w < -65.0) | ((np.sin(uu * 8.0 + vv * 12.0) > -0.25) & (y_w < 15.0))
    uu, vv, y_w, r_wrap = uu[keep], vv[keep], y_w[keep], r_wrap[keep]
    xw = r_wrap * np.cos(uu)
    zw = r_wrap * np.sin(uu)
    # Only keep front-facing / wrap pleats shimmering
    pleat = 0.55 + 0.45 * np.sin(uu * 14.0 + y_w * 0.04)
    col_w = SILVER_DARK * (1.0 - pleat[:, None]) + SILVER_MID * (pleat[:, None] * 0.65) + SILVER_HOT * (pleat[:, None] * 0.35)
    pts_l.append(np.stack([xw, y_w, zw], 1))
    nrm_l.append(np.stack([np.cos(uu), np.full_like(uu, 0.25), np.sin(uu)], 1))
    col_l.append(col_w)

    # 3. Sculpted 3D Pinched Satin Bow Loops + Inner Back-Fold + Knot + Flowing Tails at the front waist
    for side in (-1.0, 1.0):
        # Front satin wing loop (pinched cleanly at knot, graceful tapered ribbon silhouette)
        tb, wb = np.meshgrid(np.linspace(0.0, 2.0 * np.pi, 68, dtype=np.float32), np.linspace(-1.0, 1.0, 14, dtype=np.float32))
        tb, wb = tb.ravel(), wb.ravel()
        sin_h = np.maximum(0.0, np.sin(tb * 0.5))
        pinch = 0.24 + 0.76 * (sin_h ** 0.85)
        lx = side * (8.0 + 114.0 * (sin_h ** 0.92))
        ly = -114.0 + 30.0 * np.sin(tb) * pinch + wb * 16.0 * pinch
        lz = 48.0 + 24.0 * sin_h * np.cos(tb * 0.5) + wb * 7.0
        n_b = np.stack([side * 0.22 * np.ones_like(lx), wb * 0.42, np.full_like(lx, 0.88)], 1)
        sheen = 0.40 + 0.60 * (1.0 - np.abs(wb) ** 1.3)
        c_b = SILVER_MID * (1.0 - sheen[:, None]) + SILVER_HOT * sheen[:, None]
        pts_l.append(np.stack([lx, ly, lz], 1))
        nrm_l.append(n_b)
        col_l.append(c_b)

        # Shaded inner back-wall of the bow loop so the bow has true 3D folded depth (never hollow eyes!)
        ub, vb = np.meshgrid(np.linspace(0.15, 0.94, 24, dtype=np.float32), np.linspace(-1.0, 1.0, 10, dtype=np.float32))
        ub, vb = ub.ravel(), vb.ravel()
        bx = side * (12.0 + 102.0 * ub)
        by = -114.0 + vb * 26.0 * np.sin(ub * np.pi * 0.88)
        bz = 36.0 - 8.0 * np.sin(ub * np.pi)
        pts_l.append(np.stack([bx, by, bz], 1))
        nrm_l.append(np.tile(np.array([0.0, 0.15, 0.98], np.float32), (len(bx), 1)))
        col_l.append(np.tile(SILVER_DARK * 0.68, (len(bx), 1)))

        # Flowing ribbon tail streaming downward from bow knot
        tt, wt = np.meshgrid(np.linspace(0.0, 1.0, 44, dtype=np.float32), np.linspace(-1.0, 1.0, 8, dtype=np.float32))
        tt, wt = tt.ravel(), wt.ravel()
        tx = side * (12.0 + 42.0 * (tt ** 1.15) + 8.0 * np.sin(tt * 5.0)) + wt * 11.0
        ty = -120.0 - tt * 182.0
        tz = 48.0 + 12.0 * np.sin(tt * 3.8) + wt * 3.0
        n_t = np.stack([wt * 0.3, np.full_like(tx, 0.2), np.full_like(tx, 0.92)], 1)
        c_t = SILVER_DARK * 0.2 + SILVER_MID * 0.45 + SILVER_HOT * 0.35
        pts_l.append(np.stack([tx, ty, tz], 1))
        nrm_l.append(n_t)
        col_l.append(np.tile(c_t, (len(tx), 1)))

    # Center bow knot
    phi_k = np.arccos(rng.uniform(-1.0, 1.0, 320).astype(np.float32))
    th_k = rng.uniform(0.0, 2.0 * np.pi, 320).astype(np.float32)
    kx = 20.0 * np.sin(phi_k) * np.cos(th_k)
    ky = -114.0 + 18.0 * np.cos(phi_k)
    kz = 52.0 + 16.0 * np.sin(phi_k) * np.sin(th_k)
    pts_l.append(np.stack([kx, ky, kz], 1))
    nrm_l.append(np.stack([np.sin(phi_k) * np.cos(th_k), np.cos(phi_k), np.sin(phi_k) * np.sin(th_k)], 1))
    col_l.append(np.tile(SILVER_HOT * 0.92, (len(kx), 1)))

    return (
        np.vstack(pts_l).astype(np.float32),
        np.vstack(nrm_l).astype(np.float32),
        np.vstack(col_l).astype(np.float32),
    )


def render_text_overlay(text, y_pos, with_heart=False, heart_rgb=(245, 58, 112)):
    """Pre-render crisp monospace overlay text (with clean vector heart if requested)."""
    img = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_MONO, 27)
    tw = d.textlength(text, font=font)
    heart_gap = 28 if with_heart else 0
    x0 = (W - (tw + heart_gap)) * 0.5
    d.text((x0, y_pos), text, font=font, fill=(238, 238, 242))

    if with_heart:
        # Crisp anti-aliased vector heart right after text (never breaks with missing emoji glyphs)
        hx = x0 + tw + 16
        hy = y_pos + 16
        th = np.linspace(0.0, 2.0 * np.pi, 64)
        px = hx + 0.62 * 16.0 * (np.sin(th) ** 3)
        py = hy - 0.62 * (13.0 * np.cos(th) - 5.0 * np.cos(2 * th) - 2.0 * np.cos(3 * th) - np.cos(4 * th))
        poly = list(zip(px.tolist(), py.tolist()))
        d.polygon(poly, fill=heart_rgb)

    return np.asarray(img, dtype=np.float32)[:, :, ::-1]


class Bouquet:
    def __init__(self, theme_name=ACCENT_THEME, seed=14):
        rng = np.random.default_rng(seed)
        self.theme = THEMES.get(theme_name, THEMES["pink"])
        self.atlas = build_glyph_atlas()
        self.cols = W // CELL_W
        self.rows = H // CELL_H
        self.n_levels = len(ASCII_RAMP)

        # Subtle deep burgundy/plum radial glow backdrop behind the bouquet
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        rr = np.hypot((xx - CX) / (W * 0.46), (yy - H * 0.44) / (H * 0.36))
        aura_env = np.exp(-(rr ** 2) * 1.65)[..., None]
        self.bg_aura = aura_env * self.theme["aura"][::-1]  # BGR

        # 1. Hero center rose angled at ~48 deg so the tall glowing spiral bud and upward-cupped petals shine cleanly!
        self.hero_pts, self.hero_nrm, self.hero_col = build_rose_geometry(self.theme, radius=104.0, nu=28, nv=22)
        self.hero_rot = rot_xyz(np.deg2rad(48.0), np.deg2rad(-4.0), np.deg2rad(0.0))
        self.hero_pos = np.array([0.0, 152.0, 74.0], dtype=np.float32)

        # 2. Six distinct surrounding pink roses + 2 tucked side buds spaced cleanly so every rose reads clearly!
        surround_specs = [
            ((-154.0, 224.0,  22.0), 0.80, 44.0, -24.0, 5.2),
            (( 154.0, 220.0,  24.0), 0.80, 44.0,  24.0, 5.6),
            ((-188.0,  86.0,  58.0), 0.78, 54.0, -34.0, 6.0),
            (( 188.0,  84.0,  56.0), 0.78, 54.0,  34.0, 6.4),
            ((   0.0,  16.0, 122.0), 0.84, 58.0,   2.0, 6.8),
            ((   0.0, 294.0, -24.0), 0.78, 34.0,   0.0, 7.2),
            ((-236.0, 170.0, -26.0), 0.54, 48.0, -44.0, 7.6),
            (( 236.0, 166.0, -28.0), 0.54, 48.0,  44.0, 7.9),
        ]
        base_r_pts, base_r_nrm, base_r_col = build_rose_geometry(self.theme, radius=98.0, nu=16, nv=14)
        self.surr_roses = []
        for pos, sc, rx, ry, t0 in surround_specs:
            R = rot_xyz(np.deg2rad(rx), np.deg2rad(ry), np.deg2rad(rng.uniform(-16.0, 16.0)))
            self.surr_roses.append((
                (base_r_pts * sc) @ R.T,
                base_r_nrm @ R.T,
                base_r_col,
                np.array(pos, np.float32),
                t0,
            ))

        # 3. Lush broad emerald rose leaves fanning radially outward facing the viewer around the rose dome
        l_pts, l_nrm, l_col = build_leaf_geometry(length=118.0, width=66.0)
        leaf_p, leaf_n, leaf_c = [], [], []
        # (ox, oy, oz, rz_deg_radial_fan, rx_tilt, ry_yaw, scale)
        leaf_specs = [
            # Lower emerald collar framing the ribbon & base of roses
            (-116.0, -18.0,  22.0,  128.0,  18.0, -18.0, 1.05),
            ( 116.0, -18.0,  22.0, -128.0,  18.0,  18.0, 1.05),
            (-156.0,  24.0,   4.0,  104.0,  14.0, -24.0, 1.08),
            ( 156.0,  24.0,   4.0, -104.0,  14.0,  24.0, 1.08),
            ( -78.0, -32.0,  46.0,  148.0,  22.0, -12.0, 0.92),
            (  78.0, -32.0,  46.0, -148.0,  22.0,  12.0, 0.92),
            # Side & crown emerald leaves peeking proudly past the outer roses
            (-210.0, 132.0, -22.0,   78.0,  10.0, -26.0, 1.06),
            ( 210.0, 132.0, -22.0,  -78.0,  10.0,  26.0, 1.06),
            (-188.0, 232.0, -34.0,   48.0,   8.0, -20.0, 1.02),
            ( 188.0, 232.0, -34.0,  -48.0,   8.0,  20.0, 1.02),
            (-104.0, 294.0, -48.0,   24.0,   6.0, -12.0, 0.94),
            ( 104.0, 294.0, -48.0,  -24.0,   6.0,  12.0, 0.94),
        ]
        for lx, ly, lz, rz, rx, ry, sc in leaf_specs:
            R = rot_xyz(np.deg2rad(rx), np.deg2rad(ry), np.deg2rad(rz))
            leaf_p.append((l_pts * sc) @ R.T + np.array([lx, ly, lz], np.float32))
            leaf_n.append(l_nrm @ R.T)
            leaf_c.append(l_col)

        # Baby's-breath tiny glowing white/blush dots scattered in the greenery
        n_bb = 260
        ba = rng.uniform(0.0, 2.0 * np.pi, n_bb).astype(np.float32)
        br = rng.uniform(145.0, 238.0, n_bb).astype(np.float32)
        by = rng.uniform(-10.0, 150.0, n_bb).astype(np.float32)
        leaf_p.append(np.stack([br * np.cos(ba), by, br * np.sin(ba) * 0.85], 1))
        leaf_n.append(np.tile(np.array([0.0, 0.6, 0.8], np.float32), (n_bb, 1)))
        leaf_c.append(np.tile(self.theme["rim"], (n_bb, 1)))

        self.leaf_pts = np.vstack(leaf_p).astype(np.float32)
        self.leaf_nrm = np.vstack(leaf_n).astype(np.float32)
        self.leaf_col = np.vstack(leaf_c).astype(np.float32)

        # 4. Bundled stems + shimmering silver-white ribbon wrap & 3D bow
        self.rib_pts, self.rib_nrm, self.rib_col = build_ribbon_and_stems(rng)

        # 5. 14 Drifting 3D loose petals floating gracefully around the bouquet
        p_pts, p_nrm, p_col = build_single_petal(self.theme, scale=26.0)
        self.loose_base = (p_pts, p_nrm, p_col)
        K_LP = 14
        self.lp_x0 = rng.uniform(-340.0, 340.0, K_LP).astype(np.float32)
        self.lp_y0 = rng.uniform(-240.0, 360.0, K_LP).astype(np.float32)
        self.lp_z0 = rng.uniform(-140.0, 220.0, K_LP).astype(np.float32)
        self.lp_vy = rng.uniform(18.0, 44.0, K_LP).astype(np.float32)
        self.lp_vx = rng.uniform(-16.0, 16.0, K_LP).astype(np.float32)
        self.lp_rot = rng.uniform(0.4, 1.4, (K_LP, 3)).astype(np.float32)
        self.lp_ph = rng.uniform(0.0, 2.0 * np.pi, K_LP).astype(np.float32)

        # Ambient faint sparkle motes drifting in the plum aura
        K_SP = 90
        self.sp_x = rng.uniform(30.0, W - 30.0, K_SP).astype(np.float32)
        self.sp_y = rng.uniform(40.0, H - 40.0, K_SP).astype(np.float32)
        self.sp_vy = rng.uniform(8.0, 24.0, K_SP).astype(np.float32)
        self.sp_ph = rng.uniform(0.0, 2.0 * np.pi, K_SP).astype(np.float32)

        # Pre-rendered opening & closing text overlays
        self.txt_open = render_text_overlay(OPENING_TEXT, y_pos=96, with_heart=False)
        self.txt_close = render_text_overlay(CLOSING_TEXT, y_pos=H - 118, with_heart=True, heart_rgb=self.theme["heart"])

        # Pre-rendered crisp angled "for you" gift tag sprite
        self.tag_w, self.tag_h = 156, 62
        self.tag_sprite = self._build_tag_sprite(RECIPIENT_NAME)

        # Reusable ASCII cell buffers
        self.cell_rgb = np.zeros((self.rows, self.cols, 3), dtype=np.float32)
        self.cell_lum = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.small = np.zeros((H // 2, W // 2, 3), dtype=np.float32)
        self.glow = np.zeros((H, W, 3), dtype=np.float32)

    def _build_tag_sprite(self, label):
        im = Image.new("RGBA", (self.tag_w, self.tag_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([2, 2, self.tag_w - 3, self.tag_h - 3], radius=8, fill=(10, 8, 12, 232), outline=(228, 228, 236, 255), width=2)
        d.ellipse([12, self.tag_h // 2 - 4, 20, self.tag_h // 2 + 4], outline=(228, 228, 236, 255), width=2)
        font = ImageFont.truetype(FONT_MONO, 21)
        tw = d.textlength(label, font=font)
        d.text((28 + (self.tag_w - 36 - tw) * 0.5, (self.tag_h - 24) * 0.5), label, font=font, fill=(242, 242, 246, 255))
        return im

    def project_and_splat(self, pts, nrms, cols, cam_z, focal, cam_cy, yaw, pitch):
        """Transform 3D surface points, compute directional velvet lighting, and z-sort into ASCII cells."""
        R_cam = rot_xyz(pitch, yaw, 0.0)
        p = pts @ R_cam.T
        n = nrms @ R_cam.T

        # Studio key light (front-top-left) + bright velvety specular pop
        L_key = np.array([-0.22, 0.52, 0.82], dtype=np.float32)
        L_key /= np.linalg.norm(L_key)
        ndotl = np.clip(np.abs(n @ L_key), 0.0, 1.0)
        spec = np.power(np.clip(n[:, 2], 0.0, 1.0), 2.4) * 0.42
        shade = 0.50 + 0.94 * (ndotl ** 0.78) + spec

        z_dist = cam_z - p[:, 2]
        valid = z_dist > 80.0
        if not np.any(valid):
            return

        pv = p[valid]
        zv = z_dist[valid]
        inv = focal / zv
        sx = CX + pv[:, 0] * inv
        sy = cam_cy - pv[:, 1] * inv

        gc = np.floor(sx / CELL_W).astype(np.int32)
        gr = np.floor(sy / CELL_H).astype(np.int32)
        in_b = (gc >= 0) & (gc < self.cols) & (gr >= 0) & (gr < self.rows)
        if not np.any(in_b):
            return

        gc = gc[in_b]
        gr = gr[in_b]
        z_cam = pv[in_b, 2]
        sv = np.clip(shade[valid][in_b], 0.14, 1.38)
        cv_rgb = np.clip(cols[valid][in_b] * sv[:, None], 0.0, 255.0)

        # Drive ASCII glyph density directly from shaded surface brightness so dark petal crevices stay sparse & bright rims shine with @#%
        c_lum = (0.30 * cv_rgb[:, 0] + 0.50 * cv_rgb[:, 1] + 0.20 * cv_rgb[:, 2]) / 255.0
        c_max = np.max(cv_rgb, axis=1) / 255.0
        glyph_v = np.clip(0.55 * c_lum + 0.52 * c_max, 0.08, 1.0)

        # Exact back-to-front painter's sort: closest surface overwrites background cells cleanly!
        order = np.argsort(z_cam)
        self.cell_rgb[gr[order], gc[order]] = cv_rgb[order]
        self.cell_lum[gr[order], gc[order]] = glyph_v[order]

    def draw_hanging_tag(self, canvas, t, cam_z, focal, cam_cy, yaw, pitch, alpha):
        """Project the silver bow knot to 2D and composite the swaying angled 'for you' gift tag."""
        if alpha <= 0.01:
            return
        R_cam = rot_xyz(pitch, yaw, 0.0)
        knot = np.array([12.0, -116.0, 56.0], dtype=np.float32) @ R_cam.T
        inv = focal / max(80.0, cam_z - knot[2])
        kx = CX + knot[0] * inv
        ky = cam_cy - knot[1] * inv

        sway = 26.0 + 4.5 * np.sin(t * 1.9)
        tx = kx + 58.0 * np.cos(np.deg2rad(sway))
        ty = ky + 58.0 * np.sin(np.deg2rad(sway))

        # Fine silver string from bow knot to tag eyelet
        str_col = (210 * alpha, 210 * alpha, 220 * alpha)
        cv2.line(canvas, (int(kx), int(ky)), (int(tx), int(ty)), str_col, 2, cv2.LINE_AA)

        # Rotate crisp tag sprite around eyelet
        rot_im = self.tag_sprite.rotate(-sway, resample=Image.Resampling.BICUBIC, expand=True)
        arr = np.asarray(rot_im, dtype=np.float32)
        th, tw = arr.shape[:2]
        # Anchor rotated tag near its left-upper eyelet
        px = int(tx - tw * 0.16)
        py = int(ty - th * 0.30)
        x0, y0 = max(0, px), max(0, py)
        x1, y1 = min(W, px + tw), min(H, py + th)
        if x1 <= x0 or y1 <= y0:
            return
        sub = arr[y0 - py:y1 - py, x0 - px:x1 - px]
        a = (sub[:, :, 3:4] / 255.0) * alpha
        bgr = sub[:, :, :3][:, :, ::-1]
        canvas[y0:y1, x0:x1] = bgr * a + canvas[y0:y1, x0:x1] * (1.0 - a)

    def frame(self, t):
        # Smooth camera pull-back from macro close-up of single hero rose (0 -> 2.6s) to full bouquet (2.6 -> 6.4s)
        pull = float(ease((t - 2.6) / 3.8))
        cam_z = 435.0 + 705.0 * pull
        focal = 1080.0 + 180.0 * pull
        cam_cy = (H * 0.85) * (1.0 - pull) + (H * 0.535) * pull

        # Gentle 3D orbital sway keeping the rose faces pitched gracefully toward the camera
        yaw = 0.20 * np.sin(t * 0.55) + 0.24 * (1.0 - pull) * np.sin(t * 0.72)
        pitch = np.deg2rad(-3.0 + 2.5 * np.sin(t * 0.48))

        pts_batch, nrm_batch, col_batch = [], [], []

        # 1. Hero central rose (blooms smoothly right from frame 0!)
        hero_bloom = 0.80 + 0.20 * float(ease(t / 2.6))
        hp = (self.hero_pts * hero_bloom) @ self.hero_rot.T + self.hero_pos
        hn = self.hero_nrm @ self.hero_rot.T
        pts_batch.append(hp)
        nrm_batch.append(hn)
        col_batch.append(self.hero_col)

        # 2. Greenery, stems & shimmering silver ribbon emerge as camera pulls back (3.2 -> 6.4s)
        wrap_u = float(ease((t - 3.1) / 2.6))
        if wrap_u > 0.01:
            # Grow smoothly outward from center waist
            pivot = np.array([0.0, -90.0, 0.0], np.float32)
            pts_batch.append((self.leaf_pts - pivot) * wrap_u + pivot)
            nrm_batch.append(self.leaf_nrm)
            col_batch.append(self.leaf_col * np.clip(wrap_u * 1.3, 0.0, 1.0))

            pts_batch.append((self.rib_pts - pivot) * wrap_u + pivot)
            nrm_batch.append(self.rib_nrm)
            col_batch.append(self.rib_col * np.clip(wrap_u * 1.3, 0.0, 1.0))

        # 3. Six surrounding pink roses + 2 buds bloom outward in lush staggered waves (5.4 -> 10.2s)
        for r_pts, r_nrm, r_col, r_pos, t0 in self.surr_roses:
            bu = float(ease((t - t0) / 1.9))
            if bu > 0.01:
                pts_batch.append(r_pts * bu + r_pos)
                nrm_batch.append(r_nrm)
                col_batch.append(r_col * np.clip(bu * 1.35, 0.0, 1.0))

        # 4. 14 Drifting 3D loose pink petals tumbling across the scene
        lp_p, lp_n, lp_c = self.loose_base
        for k in range(len(self.lp_x0)):
            ly = ((self.lp_y0[k] - t * self.lp_vy[k] + 280.0) % 660.0) - 280.0
            lx = self.lp_x0[k] + self.lp_vx[k] * t + 28.0 * np.sin(t * 1.1 + self.lp_ph[k])
            lz = self.lp_z0[k] + 24.0 * np.cos(t * 0.9 + self.lp_ph[k])
            # Keep loose petals framed nicely during both macro close-up and full bouquet
            scale_lp = 0.72 + 0.35 * pull
            R_lp = rot_xyz(t * self.lp_rot[k, 0] + self.lp_ph[k], t * self.lp_rot[k, 1], t * self.lp_rot[k, 2])
            pts_batch.append((lp_p * scale_lp) @ R_lp.T + np.array([lx * (0.55 + 0.45 * pull), ly * (0.55 + 0.45 * pull) + 120.0 * (1.0 - pull), lz], np.float32))
            nrm_batch.append(lp_n @ R_lp.T)
            col_batch.append(lp_c)

        # Single combined Z-buffered ASCII cell projection (exact petal-over-petal occlusion!)
        self.cell_rgb.fill(0.0)
        self.cell_lum.fill(0.0)
        self.project_and_splat(
            np.vstack(pts_batch), np.vstack(nrm_batch), np.vstack(col_batch),
            cam_z=cam_z, focal=focal, cam_cy=cam_cy, yaw=yaw, pitch=pitch,
        )

        # Rasterize ASCII cell matrix -> crisp (H, W, 3) BGR canvas in one vectorized pass
        bins = np.clip((self.cell_lum * (self.n_levels - 1)).astype(np.int32), 0, self.n_levels - 1)
        glyph_mask = self.atlas[bins].transpose(0, 2, 1, 3).reshape(self.rows * CELL_H, self.cols * CELL_W)
        rgb_up = np.repeat(np.repeat(self.cell_rgb, CELL_H, axis=0), CELL_W, axis=1)
        bgr_art = rgb_up[:, :, ::-1] * glyph_mask[..., None]

        canvas = self.bg_aura.copy()
        ah, aw = bgr_art.shape[:2]
        oy, ox = (H - ah) // 2, (W - aw) // 2
        canvas[oy:oy + ah, ox:ox + aw] += bgr_art

        # Subtle floating magic dust sparkles in the plum aura
        sy_s = (self.sp_y - t * self.sp_vy) % H
        sx_s = (self.sp_x + 12.0 * np.sin(t * 1.4 + self.sp_ph)) % W
        sa_s = (0.35 + 0.65 * np.sin(t * 4.0 + self.sp_ph)) * 125.0
        xi = np.clip(sx_s.astype(np.int32), 1, W - 2)
        yi = np.clip(sy_s.astype(np.int32), 1, H - 2)
        scol = self.theme["bright"][::-1] / 255.0
        for c in range(3):
            canvas[yi, xi, c] += sa_s * scol[c]

        # Soft velvety specular bloom around bright rose rims & silver ribbon
        cv2.resize(canvas, (W // 2, H // 2), dst=self.small, interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(self.small, (0, 0), 4.2, dst=self.small)
        cv2.resize(self.small, (W, H), dst=self.glow, interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(canvas, 1.0, self.glow, 0.54, 0.0, dst=canvas)

        # Crisp angled hanging "for you" gift tag attached to the silver bow
        tag_a = float(ease((t - 4.4) / 1.5))
        self.draw_hanging_tag(canvas, t, cam_z, focal, cam_cy, yaw, pitch, tag_a)

        # Opening & closing monospace stage overlays
        open_a = float(ease((t - 2.9) / 1.1)) * (1.0 - float(ease((t - 7.8) / 1.1)))
        if open_a > 0.005:
            canvas += self.txt_open * open_a

        close_a = float(ease((t - 10.2) / 1.4))
        if close_a > 0.005:
            canvas += self.txt_close * close_a

        return np.clip(canvas, 0, 255).astype(np.uint8)

    def frames(self):
        for i in range(TOTAL_FRAMES):
            yield self.frame(i / FPS)


def save_mp4(path="out/bouquet.mp4"):
    here = os.path.dirname(os.path.abspath(__file__))
    full = path if os.path.isabs(path) else os.path.join(here, path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", full,
    ], stdin=subprocess.PIPE)
    scene = Bouquet()
    for i, f in enumerate(scene.frames()):
        ff.stdin.write(f.tobytes())
        if i % 150 == 0:
            print(f"{i}/{TOTAL_FRAMES}", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"Saved {full} (exit {ff.returncode})")


def show_live():
    scene = Bouquet()
    t0 = time.perf_counter()
    for i, f in enumerate(scene.frames()):
        cv2.imshow("bouquet", cv2.resize(f, (540, 653)))
        ms = max(1, int((t0 + (i + 1) / FPS - time.perf_counter()) * 1000))
        if cv2.waitKey(ms) == 27:
            break
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Eternal 3D ASCII Rose Bouquet animation.")
    parser.add_argument("--save", action="store_true", help="Write out/bouquet.mp4.")
    parser.add_argument("--theme", choices=("pink", "red", "white"), default=ACCENT_THEME)
    args = parser.parse_args()
    if args.save:
        save_mp4()
    else:
        show_live()


if __name__ == "__main__":
    main()
