"""
 Morpho  -  3D Raytraced ASCII Bioluminescent Butterfly & Glowing Hearts
 pip install numpy opencv-python pillow
 python morpho.py            (live window)
 python morpho.py --save     (writes out/morpho.mp4)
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
WING_THEME   = "morpho"                              # Supports "morpho", "monarch", "sakura"
OPENING_TEXT = "Every wingbeat carries a quiet wish."
CLOSING_TEXT = "Some souls were meant to find each other."
WINGBEAT_HZ  = 0.44                                  # Hypnotic slow-motion 3D wingbeat

# ==============================================================================
# Video & Exact 68/32 Vertical Layout
# ==============================================================================
WIDTH  = 1080
HEIGHT = 1920
FPS    = 60
DURATION = 15.0
TOTAL_FRAMES = int(FPS * DURATION)

TOP_H = 1308                       # Exact 68% upper stage (divisible by CELL_H = 6)
BOT_Y = TOP_H
BOT_H = HEIGHT - TOP_H             # 612 px lower 32% scrolling code panel

W, H = WIDTH, TOP_H
CELL_W, CELL_H = 5, 6
COLS, ROWS = W // CELL_W, H // CELL_H  # 216 x 218 = 47,088 raytraced ASCII cells

# ==============================================================================
# Structural Iridescence Palettes (RGB float32, converted to BGR on output)
# ==============================================================================
THEMES = {
    "morpho": {
        "border":  np.array([ 10.0,  12.0,  34.0], dtype=np.float32),
        "violet":  np.array([106.0,  42.0, 245.0], dtype=np.float32),
        "deep":    np.array([ 20.0,  62.0, 226.0], dtype=np.float32),
        "mid":     np.array([ 16.0, 166.0, 255.0], dtype=np.float32),
        "bright":  np.array([104.0, 242.0, 255.0], dtype=np.float32),
        "spec":    np.array([238.0, 250.0, 255.0], dtype=np.float32),
        "aura":    np.array([ 10.0,  20.0,  54.0], dtype=np.float32),
        "dust_a":  np.array([ 86.0, 236.0, 255.0], dtype=np.float32),
        "dust_b":  np.array([174.0, 102.0, 255.0], dtype=np.float32),
        "hearts":  (
            (255, 108, 186),  # Luminous rose-pearl heart accent
            ( 94, 236, 255),  # Electric ice-cyan heart
            (184, 122, 255),  # Bioluminescent lavender-violet heart
        ),
        "close_heart": (255, 96, 174),
    },
    "monarch": {
        "border":  np.array([ 18.0,  10.0,   8.0], dtype=np.float32),
        "violet":  np.array([196.0,  28.0,  46.0], dtype=np.float32),
        "deep":    np.array([214.0,  58.0,  12.0], dtype=np.float32),
        "mid":     np.array([252.0, 134.0,  20.0], dtype=np.float32),
        "bright":  np.array([255.0, 212.0,  72.0], dtype=np.float32),
        "spec":    np.array([255.0, 248.0, 222.0], dtype=np.float32),
        "aura":    np.array([ 46.0,  16.0,   6.0], dtype=np.float32),
        "dust_a":  np.array([255.0, 202.0,  78.0], dtype=np.float32),
        "dust_b":  np.array([255.0,  94.0,  52.0], dtype=np.float32),
        "hearts":  (
            (255, 112,  84),
            (255, 204,  88),
            (255, 152, 188),
        ),
        "close_heart": (255, 104, 82),
    },
    "sakura": {
        "border":  np.array([ 28.0,   8.0,  26.0], dtype=np.float32),
        "violet":  np.array([162.0,  40.0, 214.0], dtype=np.float32),
        "deep":    np.array([178.0,  22.0, 114.0], dtype=np.float32),
        "mid":     np.array([248.0,  82.0, 174.0], dtype=np.float32),
        "bright":  np.array([255.0, 180.0, 226.0], dtype=np.float32),
        "spec":    np.array([255.0, 242.0, 250.0], dtype=np.float32),
        "aura":    np.array([ 44.0,   8.0,  32.0], dtype=np.float32),
        "dust_a":  np.array([255.0, 168.0, 222.0], dtype=np.float32),
        "dust_b":  np.array([192.0, 114.0, 255.0], dtype=np.float32),
        "hearts":  (
            (255, 118, 194),
            (255, 196, 232),
            (196, 128, 255),
        ),
        "close_heart": (255, 104, 186),
    },
}

FONT_MONO = "C:/Windows/Fonts/consola.ttf"
ASCII_RAMP = " .,:;-=+*#%@"


def ease(t):
    t = float(np.clip(t, 0.0, 1.0))
    return 4.0 * t ** 3 if t < 0.5 else 1.0 - (-2.0 * t + 2.0) ** 3 / 2.0


def ease_out(t):
    t = float(np.clip(t, 0.0, 1.0))
    return 1.0 - (1.0 - t) ** 3


def rot_xyz(rx, ry, rz):
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], np.float32)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], np.float32)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def build_glyph_atlas(ramp=ASCII_RAMP, cw=CELL_W, ch=CELL_H):
    """Pre-render crisp Consolas ASCII glyph masks sorted by ink density."""
    font = ImageFont.truetype(FONT_MONO, ch + 2)
    atlas = np.zeros((len(ramp), ch, cw), dtype=np.float32)
    raw, dens = [], []
    for sym in ramp:
        im = Image.new("L", (cw * 3, ch * 3), 0)
        ImageDraw.Draw(im).text((2, -1), sym, font=font, fill=255)
        arr = np.asarray(im.resize((cw, ch), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        raw.append(arr)
        dens.append(float(arr.mean()))
    order = np.argsort(dens)
    for out_i, src_i in enumerate(order):
        if out_i == 0:
            continue
        g = raw[src_i]
        atlas[out_i] = np.clip(g / max(float(g.max()), 0.36), 0.0, 1.0)
    return atlas


def build_heart_sprite(rgb, size=60, hollow=False):
    """Pre-render a razor-crisp 3D-shaded micro-ASCII glowing heart using exact parametric silhouette + distance transform."""
    pad = 16
    s = size + pad * 2
    hi = s * 2
    cx, cy = hi * 0.5, hi * 0.52
    sc = (size * 2) / 34.0

    th = np.linspace(0.0, 2.0 * np.pi, 160)
    px = cx + sc * 16.0 * (np.sin(th) ** 3)
    py = cy - sc * (13.0 * np.cos(th) - 5.0 * np.cos(2 * th) - 2.0 * np.cos(3 * th) - np.cos(4 * th))
    poly = list(zip(px.tolist(), py.tolist()))

    # Exact crisp heart mask at 2x supersampling
    mask_hi = Image.new("L", (hi, hi), 0)
    ImageDraw.Draw(mask_hi).polygon(poly, fill=255)
    mask_u8 = np.asarray(mask_hi.resize((s, s), Image.Resampling.LANCZOS), dtype=np.uint8)
    inside = (mask_u8.astype(np.float32) / 255.0)

    # Exact Euclidean distance inward from heart silhouette -> true smooth 3D pillow dome!
    dist_in = cv2.distanceTransform((mask_u8 > 127).astype(np.uint8), cv2.DIST_L2, 5)
    max_d = max(float(dist_in.max()), 1.0)
    depth = np.clip(dist_in / max_d, 0.0, 1.0)
    dome = np.sqrt(np.clip(depth * (2.0 - depth), 0.0, 1.0))

    # Crisp delicate luminous rim (thin colored glow right along silhouette, NEVER a thick white cartoon stroke!)
    rim_band = np.exp(-(((dist_in - 1.4) / 1.35) ** 2)) * (mask_u8 > 64)

    # Studio 3D upper-left specular highlight on the pillowed lobes
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    hl = np.exp(-(((xx - (s * 0.5 - size * 0.16)) ** 2 + (yy - (s * 0.5 - size * 0.14)) ** 2) / (size * size * 0.045))) * inside

    # Fine micro-ASCII stipple texture matching the butterfly's glowing glyph aesthetic
    stipple = (((xx.astype(np.int32) % 3) != 0) & ((yy.astype(np.int32) % 3) != 0)).astype(np.float32)
    stipple = 0.36 + 0.64 * stipple

    # Soft optical bloom halo around the crisp heart silhouette
    halo = cv2.GaussianBlur(inside * 0.65, (0, 0), size * 0.14)

    col_bgr = np.array([rgb[2], rgb[1], rgb[0]], dtype=np.float32)
    deep_bgr = col_bgr * 0.38
    spec_bgr = np.array([255.0, 240.0, 250.0], dtype=np.float32)

    if hollow:
        # Delicate gossamer thin-rim luminous crystal heart with soft inner tint
        sprite = (
            halo[..., None] * col_bgr * 0.42
            + (inside * stipple)[..., None] * col_bgr * 0.24
            + (rim_band * stipple)[..., None] * (col_bgr * 0.92 + spec_bgr * 0.24)
        )
    else:
        # Rich 3D pillow-shaded glowing micro-ASCII jewel heart
        body = (inside * stipple)[..., None]
        sprite = (
            halo[..., None] * col_bgr * 0.46
            + body * (deep_bgr * (1.0 - dome[..., None]) + col_bgr * dome[..., None] * 1.05)
            + (rim_band * stipple)[..., None] * col_bgr * 0.58
            + (hl * stipple)[..., None] * spec_bgr * 0.52
        )
    return np.clip(sprite, 0.0, 255.0).astype(np.float32)


def render_caption(text, y_pos, color=(234, 242, 252), with_heart=False, heart_rgb=(255, 96, 174)):
    """Pre-render crisp minimal monospace caption with optional luminous vector heart."""
    img = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_MONO, 24)
    tw = d.textlength(text, font=font)
    gap = 28 if with_heart else 0
    x0 = (W - (tw + gap)) * 0.5
    d.text((x0, y_pos), text, font=font, fill=color)
    if with_heart:
        hx = x0 + tw + 16
        hy = y_pos + 14
        th = np.linspace(0.0, 2.0 * np.pi, 64)
        px = hx + 0.58 * 16.0 * (np.sin(th) ** 3)
        py = hy - 0.58 * (13.0 * np.cos(th) - 5.0 * np.cos(2 * th) - 2.0 * np.cos(3 * th) - np.cos(4 * th))
        d.polygon(list(zip(px.tolist(), py.tolist())), fill=heart_rgb)
    return np.asarray(img, dtype=np.float32)[:, :, ::-1]


def eval_wing_shape(u, v):
    """Authentic Blue Morpho / Ulysses Swallowtail wing silhouette with sweeping falcate forewing and overlapping hindwing."""
    uf = u - 0.01
    vf = v - 0.14
    rf = np.sqrt(uf * uf + vf * vf + 1e-8)
    af = np.arctan2(vf, np.maximum(uf, 1e-6))

    fs = np.clip((af + 0.46) / 1.38, 0.0, 1.0)
    r_fore_env = (
        1.48 * np.power(np.sin(fs * np.pi), 0.48)
        + 0.72 * np.exp(-((af - 0.52) / 0.28) ** 2)
        - 0.14 * np.exp(-((af - 0.02) / 0.24) ** 2)
    )
    fore_scallop = 0.022 * np.sin(af * 22.0) * np.power(np.sin(fs * np.pi), 0.8)
    r_fore = np.where((af > -0.46) & (af < 0.92), np.maximum(0.0, r_fore_env + fore_scallop), 0.0)
    d_fore = r_fore - rf

    uh = u - 0.01
    vh = v + 0.02
    rh = np.sqrt(uh * uh + vh * vh + 1e-8)
    ah = np.arctan2(vh, np.maximum(uh, 1e-6))

    hs = np.clip((ah + 1.48) / 1.54, 0.0, 1.0)
    r_hind_env = (
        1.14 * np.power(np.sin(hs * np.pi), 0.50)
        * (0.86 + 0.20 * np.exp(-((ah + 0.68) / 0.45) ** 2))
    )
    tail = 0.24 * np.exp(-((ah + 1.04) / 0.072) ** 2)
    hind_scallop = 0.028 * np.sin(ah * 20.0) * np.sin(hs * np.pi)
    r_hind = np.where((ah > -1.48) & (ah < 0.06), np.maximum(0.0, r_hind_env + tail + hind_scallop), 0.0)
    d_hind = r_hind - rh

    edge_dist = np.maximum(d_fore, d_hind)
    inside = (u >= 0.015) & (edge_dist > 0.0)
    is_fore = d_fore >= (d_hind - 0.02)
    norm_r = np.where(is_fore, rf / np.maximum(r_fore, 0.1), rh / np.maximum(r_hind, 0.1))
    return inside, edge_dist, is_fore, np.clip(norm_r, 0.0, 1.0), af, ah


def shade_wing_surface(u, v, n_world, v_dir, theme, t, pulse_wave=0.0):
    """High-contrast thin-film iridescent wing shader: velvet obsidian border, crisp anatomical veins, luminous pearl spots."""
    inside, edge_dist, is_fore, nr, af, ah = eval_wing_shape(u, v)
    rgb = np.zeros((u.shape[0], 3), dtype=np.float32)
    if not np.any(inside):
        return inside, rgb

    iu = u[inside]
    iv = v[inside]
    ied = edge_dist[inside]
    ifore = is_fore[inside]
    inr = nr[inside]
    iaf = af[inside]
    iah = ah[inside]
    nw = n_world[inside]
    vd = v_dir[inside]

    # 1. Clean Anatomical Radiating Venation
    fore_vein_angles = np.array([-0.26, -0.06, 0.14, 0.32, 0.48, 0.62, 0.76], dtype=np.float32)
    hind_vein_angles = np.array([-1.28, -1.04, -0.82, -0.58, -0.34, -0.14], dtype=np.float32)

    af_bend = iaf - 0.06 * (inr ** 1.6)
    ah_bend = iah + 0.05 * (inr ** 1.6)
    df_min = np.min(np.abs(af_bend[:, None] - fore_vein_angles[None, :]), axis=1)
    dh_min = np.min(np.abs(ah_bend[:, None] - hind_vein_angles[None, :]), axis=1)
    d_vein = np.where(ifore, df_min, dh_min) * (0.35 + 0.85 * inr)

    v_width = 0.014 + 0.012 * (1.0 - inr)
    veins = np.exp(-((d_vein / v_width) ** 2))
    cell_f = np.exp(-(((inr - 0.42) / 0.016) ** 2)) * ((iaf > 0.05) & (iaf < 0.68))
    cell_h = np.exp(-(((inr - 0.38) / 0.018) ** 2)) * ((iah > -1.08) & (iah < -0.24))
    vein_mask = np.clip(veins * 0.92 + np.where(ifore, cell_f, cell_h) * 0.78, 0.0, 1.0)

    # 2. Dramatic Velvet Obsidian Outer Border + Luminous Pearl Marginal Spots
    apex_extra = 0.14 * np.exp(-((iaf - 0.56) / 0.22) ** 2) * ifore
    border_w = np.where(ifore, 0.26 + apex_extra, 0.22)
    border_t = np.clip((border_w - ied) / 0.12, 0.0, 1.0)
    border_t = np.clip(border_t + 0.08 * np.sin(np.where(ifore, iaf * 20.0, iah * 18.0)) * (1.0 - border_t), 0.0, 1.0)
    inner_body = 1.0 - border_t

    s_ang = np.where(ifore, iaf * 15.0, iah * 12.0)
    row1 = np.exp(-(((ied - 0.082) / 0.026) ** 2)) * np.power(np.maximum(0.0, np.cos(s_ang)), 5.5) * 1.20
    row2 = np.exp(-(((ied - 0.158) / 0.022) ** 2)) * np.power(np.maximum(0.0, np.sin(s_ang)), 7.0) * 0.88
    ap1 = np.exp(-((np.hypot(iu - 1.48, iv - 0.88) / 0.056) ** 2)) * 1.25
    ap2 = np.exp(-((np.hypot(iu - 1.36, iv - 0.96) / 0.044) ** 2)) * 0.96
    ap3 = np.exp(-((np.hypot(iu - 1.56, iv - 0.74) / 0.044) ** 2)) * 0.92
    spots = np.clip((row1 + row2) * (inr > 0.48) + (ap1 + ap2 + ap3) * ifore, 0.0, 1.0)

    # 3. True Physical Thin-Film Iridescence + Bioluminescent Energy Pulse Wave on Each Wingbeat!
    cos_v = np.clip(np.abs(np.sum(nw * vd, axis=1)), 0.0, 1.0)
    L1 = np.array([-0.42, 0.56, 0.71], dtype=np.float32)
    L1 /= np.linalg.norm(L1)
    L2 = np.array([0.48, 0.24, 0.84], dtype=np.float32)
    L2 /= np.linalg.norm(L2)

    nd1 = np.abs(nw @ L1)
    nd2 = np.abs(nw @ L2)
    H1 = L1 + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    H1 /= np.linalg.norm(H1)
    spec = np.power(np.clip(np.abs(nw @ H1), 0.0, 1.0), 9.0)

    # Bioluminescent cyan-sapphire shimmer wave radiating outward on each downstroke (pure color, zero white washout!)
    ripple = np.exp(-(((inr - pulse_wave) / 0.18) ** 2)) * 0.26

    irid_wave = 0.5 + 0.5 * np.sin(inr * 4.2 - cos_v * 3.6 + t * 0.85)
    irid = np.clip(0.50 * cos_v + 0.34 * nd1 + 0.24 * irid_wave, 0.0, 1.0)

    w1 = np.clip(irid * 2.2, 0.0, 1.0)[:, None]
    w2 = np.clip((irid - 0.46) / 0.54, 0.0, 1.0)[:, None]
    col_wing = theme["deep"] * (1.0 - w1) + theme["mid"] * w1 * (1.0 - w2) + theme["bright"] * w2

    # Rich electric royal-violet iridescence at wing base & grazing angles for dramatic luxury contrast
    violet_k = np.clip(
        np.power(1.0 - cos_v, 1.65) * 0.78
        + np.exp(-(((inr - 0.22) / 0.22) ** 2)) * 0.55
        + np.exp(-(((ied - border_w) / 0.14) ** 2)) * 0.35,
        0.0, 0.85,
    )[:, None]
    col_wing = col_wing * (1.0 - violet_k * 0.62) + theme["violet"] * (violet_k * 0.62)

    crown = np.exp(-(((inr - 0.56) / 0.22) ** 2))
    scales = 0.92 + 0.12 * np.sin(iu * 54.0 + iv * 16.0) * np.cos(iv * 50.0 - iu * 12.0)
    root_ao = 0.32 + 0.68 * np.clip(inr / 0.24, 0.0, 1.0)
    lit = np.clip((0.30 + 0.72 * (nd1 ** 0.85) + 0.20 * nd2 + 0.22 * crown + ripple * 0.65) * root_ao * scales, 0.16, 1.16)

    membrane = col_wing * lit[:, None] + theme["spec"] * (spec * 0.55 * inner_body)[:, None]
    membrane = membrane * (1.0 - 0.82 * vein_mask[:, None]) + theme["border"] * (0.40 * vein_mask[:, None])

    rim_edge = np.exp(-((ied / 0.028) ** 2)) * 0.90 + np.power(1.0 - cos_v, 2.2) * 0.48
    border_col = theme["border"] * (0.55 + 0.45 * nd1[:, None]) + theme["mid"] * (rim_edge * 0.56)[:, None]

    final_col = membrane * inner_body[:, None] + border_col * border_t[:, None]
    final_col = final_col * (1.0 - spots[:, None] * 0.90) + theme["spec"] * (spots[:, None] * 1.28)

    rgb[inside] = np.clip(final_col, 0.0, 255.0)
    return inside, rgb


def intersect_capsule(ro, rd, a, b, rad):
    """Vectorized exact analytical ray-capsule intersection for slender 3D body & antennae."""
    ba = b - a
    oa = ro - a
    baba = float(np.dot(ba, ba)) + 1e-8
    bard = rd @ ba
    baoa = oa @ ba
    rdoa = np.sum(rd * oa, axis=1)
    oaoa = np.sum(oa * oa, axis=1)

    c_a = baba - bard * bard
    c_b = baba * rdoa - baoa * bard
    c_c = baba * oaoa - baoa * baoa - rad * rad * baba
    disc = c_b * c_b - c_a * c_c

    hit = disc >= 0.0
    t_out = np.full(ro.shape[0], 1e9, dtype=np.float32)
    n_out = np.zeros_like(ro)
    if not np.any(hit):
        return t_out, n_out

    h_idx = np.where(hit)[0]
    sq = np.sqrt(np.maximum(0.0, disc[h_idx]))
    t_cyl = (-c_b[h_idx] - sq) / np.maximum(c_a[h_idx], 1e-6)
    y_cyl = baoa[h_idx] + t_cyl * bard[h_idx]

    in_cyl = (y_cyl > 0.0) & (y_cyl < baba) & (t_cyl > 0.05)
    if np.any(in_cyl):
        ii = h_idx[in_cyl]
        ti = t_cyl[in_cyl]
        p = ro[ii] + rd[ii] * ti[:, None]
        h_proj = np.clip(((p - a) @ ba) / baba, 0.0, 1.0)[:, None]
        t_out[ii] = ti
        n_out[ii] = (p - a - h_proj * ba) / rad

    for center in (a, b):
        oc = ro - center
        b_s = np.sum(oc * rd, axis=1)
        c_s = np.sum(oc * oc, axis=1) - rad * rad
        d_s = b_s * b_s - c_s
        hs = d_s >= 0.0
        if np.any(hs):
            si = np.where(hs)[0]
            ts = -b_s[si] - np.sqrt(np.maximum(0.0, d_s[si]))
            better = (ts > 0.05) & (ts < t_out[si])
            if np.any(better):
                bi = si[better]
                tb = ts[better]
                p = ro[bi] + rd[bi] * tb[:, None]
                t_out[bi] = tb
                n_out[bi] = (p - center) / rad

    return t_out, n_out


class MorphoScene:
    def __init__(self, theme_name=WING_THEME, seed=27):
        rng = np.random.default_rng(seed)
        self.theme = THEMES.get(theme_name, THEMES["morpho"])
        self.atlas = build_glyph_atlas()
        self.n_levels = len(ASCII_RAMP)

        # Precompute 47,088 continuous camera grid rays
        xs = (np.arange(COLS, dtype=np.float32) + 0.5) * CELL_W - W * 0.5
        ys = H * 0.5 - (np.arange(ROWS, dtype=np.float32) + 0.5) * CELL_H
        gx, gy = np.meshgrid(xs, ys)
        self.ray_x = (gx / (W * 0.5)).ravel().astype(np.float32)
        self.ray_y = (gy / (W * 0.5)).ravel().astype(np.float32)
        self.n_rays = COLS * ROWS

        # Deep sapphire-violet radial studio aura
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        rr = np.hypot((xx - W * 0.5) / (W * 0.52), (yy - H * 0.48) / (H * 0.40))
        self.bg_aura = (np.exp(-(rr ** 2) * 1.80)[..., None] * self.theme["aura"][::-1]).astype(np.float32)

        # Slender velvety 3D butterfly body + graceful curved antennae
        self.body_segs = [
            (np.array([0.0,  0.04, 0.01], np.float32), np.array([0.0,  0.34, 0.02], np.float32), 0.068),
            (np.array([0.0,  0.36, 0.03], np.float32), np.array([0.0,  0.42, 0.04], np.float32), 0.056),
            (np.array([0.0,  0.02, 0.00], np.float32), np.array([0.0, -0.34, -0.02], np.float32), 0.046),
            (np.array([0.0, -0.34, -0.02], np.float32), np.array([0.0, -0.66, -0.05], np.float32), 0.032),
        ]
        self.ant_segs = []
        for s in (-1.0, 1.0):
            pts = [
                np.array([s * 0.03, 0.43, 0.05], np.float32),
                np.array([s * 0.13, 0.62, 0.15], np.float32),
                np.array([s * 0.28, 0.80, 0.22], np.float32),
                np.array([s * 0.45, 0.92, 0.26], np.float32),
            ]
            for j in range(len(pts) - 1):
                self.ant_segs.append((pts[j], pts[j + 1], 0.013))
            self.ant_segs.append((pts[-1], pts[-1] + np.array([s * 0.03, 0.03, 0.01], np.float32), 0.024))

        # Pre-rendered glowing crystalline 3D heart sprites (6 styles: 3 jewel tones x solid/hollow)
        self.heart_sprites = []
        for rgb in self.theme["hearts"]:
            self.heart_sprites.append(build_heart_sprite(rgb, size=62, hollow=False))
            self.heart_sprites.append(build_heart_sprite(rgb, size=62, hollow=True))

        # 36 Orbiting & Rising 3D Ethereal Micro-ASCII Hearts encircling the butterfly (fast, clean, never cluttered!)
        n_h = 36
        self.h_kind = rng.integers(0, len(self.heart_sprites), n_h)
        rose_mask = rng.random(n_h) < 0.48
        self.h_kind = np.where(rose_mask, rng.integers(0, 2, n_h), self.h_kind)

        self.h_ang0 = np.linspace(0.0, 2.0 * np.pi, n_h, endpoint=False).astype(np.float32) + rng.uniform(-0.18, 0.18, n_h).astype(np.float32)
        self.h_rad = rng.uniform(1.58, 2.48, n_h).astype(np.float32)
        self.h_y0 = rng.uniform(-1.65, 1.65, n_h).astype(np.float32)
        self.h_vy = rng.uniform(0.18, 0.40, n_h).astype(np.float32)
        self.h_w = rng.uniform(0.16, 0.36, n_h).astype(np.float32) * np.where(np.arange(n_h) % 2 == 0, 1.0, -1.0)
        self.h_scale = rng.uniform(0.38, 0.82, n_h).astype(np.float32)
        self.h_tilt0 = rng.uniform(-22.0, 22.0, n_h).astype(np.float32)
        self.h_ph = rng.uniform(0.0, 2.0 * np.pi, n_h).astype(np.float32)

        # Target heart-constellation halo around the butterfly in the finale (strictly above bottom caption & below top caption!)
        th_halo = np.linspace(0.0, 2.0 * np.pi, n_h, endpoint=False).astype(np.float32)
        hx_c = 1.56 * (np.sin(th_halo) ** 3)
        hy_c = 0.125 * (13.0 * np.cos(th_halo) - 5.0 * np.cos(2 * th_halo) - 2.0 * np.cos(3 * th_halo) - np.cos(4 * th_halo)) + 0.14
        hz_c = -0.30 + 0.45 * np.sin(th_halo * 2.0)
        self.h_const_pos = np.stack([hx_c * 1.46, hy_c * 1.04, hz_c], axis=1).astype(np.float32)

        # 420 Luminous 3D wingtip stardust vortex particles streaming behind the beating wings
        n_trail = 420
        self.tr_side = np.where(np.arange(n_trail) % 2 == 0, 1.0, -1.0).astype(np.float32)
        self.tr_age_off = rng.uniform(0.0, 4.4, n_trail).astype(np.float32)
        is_tip = rng.random(n_trail) < 0.70
        self.tr_u_off = np.where(is_tip, rng.uniform(1.38, 1.92, n_trail), rng.uniform(0.65, 1.22, n_trail)).astype(np.float32)
        self.tr_v_off = np.where(is_tip, rng.uniform(0.42, 1.00, n_trail), rng.uniform(-1.02, -0.42, n_trail)).astype(np.float32)
        self.tr_drift = rng.normal(0.0, 0.15, (n_trail, 3)).astype(np.float32)
        self.tr_ph = rng.uniform(0.0, 2.0 * np.pi, n_trail).astype(np.float32)
        self.tr_col_mix = rng.uniform(0.0, 1.0, n_trail).astype(np.float32)
        self.tr_size = rng.uniform(1.4, 3.6, n_trail).astype(np.float32)

        # Ambient floating bokeh stardust motes
        n_amb = 90
        self.am_x = rng.uniform(24.0, W - 24.0, n_amb).astype(np.float32)
        self.am_y = rng.uniform(30.0, H - 30.0, n_amb).astype(np.float32)
        self.am_vy = rng.uniform(12.0, 28.0, n_amb).astype(np.float32)
        self.am_ph = rng.uniform(0.0, 2.0 * np.pi, n_amb).astype(np.float32)

        # Crisp poetic opening & closing captions
        self.cap_open = render_caption(OPENING_TEXT, y_pos=90, with_heart=False)
        self.cap_close = render_caption(CLOSING_TEXT, y_pos=H - 110, with_heart=True, heart_rgb=self.theme["close_heart"])

        # Reusable dual-scale optical bloom buffers
        self.small1 = np.zeros((H // 2, W // 2, 3), dtype=np.float32)
        self.small2 = np.zeros((H // 4, W // 4, 3), dtype=np.float32)
        self.glow1 = np.zeros((H, W, 3), dtype=np.float32)
        self.glow2 = np.zeros((H, W, 3), dtype=np.float32)

    def wing_flap_angle(self, t):
        """Instant dramatic wing-unfold hook at t=0..1.6s -> hypnotic slow-motion 3D beats -> majestic wide hero hover."""
        # Frame 0 starts gracefully folded at +1.05 rad (full butterfly centered!) and sweeps open into full wingspan by t=1.6s!
        unfold = ease_out(t / 1.65)
        settle = ease((t - 11.2) / 3.2)
        ph = 2.0 * np.pi * WINGBEAT_HZ * max(0.0, t - 1.35)
        beat = 0.22 + 0.44 * np.sin(ph) - 0.08 * np.sin(2.0 * ph)
        finale_breathe = 0.14 + 0.11 * np.sin(t * 1.35)
        start_open = 1.02 * (1.0 - unfold) + 0.12 * unfold
        active = ease((t - 1.35) / 1.1)
        flap = start_open * (1.0 - active) + beat * active
        return float(flap * (1.0 - settle) + finale_breathe * settle)

    def butterfly_pose(self, t):
        """Viral 100%-centered choreography: ZERO cropped frames! Opens full-butterfly awakening -> 3D orbital flight -> heart-halo finale."""
        intro = ease_out(t / 1.8)
        orbit = ease((t - 1.8) / 2.2)
        settle = ease((t - 11.0) / 3.4)

        # Always keep the FULL butterfly proudly centered in the frame from frame 0 to 900!
        # Dramatic slight push-back during initial wing unfold (3.08 -> 3.55), then graceful 3D orbital arc
        orbit_ang = 0.36 * np.sin((t - 1.6) * 0.48) * orbit * (1.0 - 0.62 * settle) + 0.14 * settle
        cam_r = (3.12 * (1.0 - intro) + 3.58 * intro) + 0.16 * np.sin(t * 0.42) * orbit + 0.28 * settle
        cam_x = cam_r * np.sin(orbit_ang)
        cam_z = cam_r * np.cos(orbit_ang)
        cam_y = -0.34 - 0.16 * intro + 0.22 * np.cos(t * 0.38) * orbit * (1.0 - 0.6 * settle)
        cam_pos = np.array([cam_x, cam_y, cam_z], dtype=np.float32)

        # Always aimed cleanly at the butterfly's heart/thorax center!
        cam_tgt = np.array([0.0, 0.06, 0.0], dtype=np.float32)

        flap = self.wing_flap_angle(t)
        bob_y = -0.085 * np.sin(flap * 1.65) * orbit + 0.05 * np.sin(t * 1.1)
        b_pitch = np.deg2rad(-24.0 + 7.5 * np.sin(t * 0.62) * orbit * (1.0 - 0.55 * settle))
        b_yaw   = np.deg2rad(14.0 * np.sin(t * 0.46) * orbit * (1.0 - 0.55 * settle) - 8.0 * settle)
        b_roll  = np.deg2rad(9.5 * np.cos(t * 0.50) * orbit * (1.0 - 0.65 * settle) + 3.5 * settle)
        R_body = rot_xyz(b_pitch, b_yaw, b_roll)
        b_pos = np.array([0.04 * np.sin(t * 0.52) * orbit * (1.0 - 0.65 * settle), bob_y, 0.0], dtype=np.float32)

        focal = 1.68
        # Radial bioluminescent energy pulse wave sweeping outward along the wings on each downstroke
        pulse_wave = float(((t * WINGBEAT_HZ) % 1.0) * 1.35)
        return cam_pos, cam_tgt, focal, R_body, b_pos, flap, orbit, settle, pulse_wave

    def trace_wing(self, ro_b, rd_b, side, flap, t, pulse_wave, best_t, best_rgb):
        """Exact analytical ray intersection with aeroelastically curved 3D hinged butterfly wing."""
        ang = side * flap
        ca, sa = np.cos(ang), np.sin(ang)

        ro_x = ro_b[:, 0] * ca - ro_b[:, 2] * sa
        ro_y = ro_b[:, 1]
        ro_z = ro_b[:, 0] * sa + ro_b[:, 2] * ca

        rd_x = rd_b[:, 0] * ca - rd_b[:, 2] * sa
        rd_y = rd_b[:, 1]
        rd_z = rd_b[:, 0] * sa + rd_b[:, 2] * ca

        valid_dir = np.abs(rd_z) > 1e-4
        t_hit = np.where(valid_dir, -ro_z / np.where(valid_dir, rd_z, 1.0), -1.0)

        u0 = side * (ro_x + rd_x * t_hit)
        v0 = ro_y + rd_y * t_hit
        flex = 0.080 * np.sin(2.0 * np.pi * WINGBEAT_HZ * max(0.0, t - 1.35) - 0.72)
        u_cl = np.clip(u0, 0.0, 2.2)
        z_surf = 0.072 * np.sin(u_cl * 1.55) + flex * (u_cl ** 1.65) - 0.042 * np.maximum(0.0, -v0) * u_cl
        t_hit = np.where(valid_dir, (z_surf - ro_z) / np.where(valid_dir, rd_z, 1.0), -1.0)

        cand = valid_dir & (t_hit > 0.1) & (t_hit < best_t)
        if not np.any(cand):
            return

        idx = np.where(cand)[0]
        ti = t_hit[idx]
        u = side * (ro_x[idx] + rd_x[idx] * ti)
        v = ro_y[idx] + rd_y[idx] * ti

        u_c = np.clip(u, 0.0, 2.2)
        dz_du = 0.072 * 1.55 * np.cos(u_c * 1.55) + flex * 1.65 * np.power(np.maximum(u_c, 1e-4), 0.65) - 0.042 * np.maximum(0.0, -v)
        dz_dv = np.where(v < 0.0, 0.042 * u_c, 0.0)
        nx_w = -side * dz_du
        ny_w = -dz_dv
        nz_w = np.ones_like(u)
        nlen = np.sqrt(nx_w * nx_w + ny_w * ny_w + nz_w * nz_w) + 1e-6
        nx_w /= nlen
        ny_w /= nlen
        nz_w /= nlen

        nx_b = nx_w * ca + nz_w * sa
        ny_b = ny_w
        nz_b = -nx_w * sa + nz_w * ca
        n_b = np.stack([nx_b, ny_b, nz_b], axis=1)
        v_dir = -rd_b[idx]

        hit_mask, col = shade_wing_surface(u, v, n_b, v_dir, self.theme, t, pulse_wave)
        if np.any(hit_mask):
            hi = idx[hit_mask]
            best_t[hi] = ti[hit_mask]
            best_rgb[hi] = col[hit_mask]

    def trace_body(self, ro_b, rd_b, best_t, best_rgb):
        """Exact analytical ray-capsule shading for slender velvety 3D body & glowing curved antennae."""
        L1 = np.array([-0.42, 0.56, 0.71], dtype=np.float32)
        L1 /= np.linalg.norm(L1)
        base_col = self.theme["border"] * 0.90 + np.array([10.0, 12.0, 22.0], np.float32)
        rim_col = self.theme["bright"]

        for segs, is_ant in ((self.body_segs, False), (self.ant_segs, True)):
            for a, b, rad in segs:
                ts, ns = intersect_capsule(ro_b, rd_b, a, b, rad)
                better = ts < best_t
                if not np.any(better):
                    continue
                bi = np.where(better)[0]
                best_t[bi] = ts[bi]
                nb = ns[bi]
                vd = -rd_b[bi]
                ndotl = np.clip(nb @ L1, 0.0, 1.0)
                fres = np.power(1.0 - np.clip(np.sum(nb * vd, axis=1), 0.0, 1.0), 2.0)
                if is_ant:
                    col = base_col * 0.45 + rim_col * (0.58 + 0.62 * fres)[:, None]
                else:
                    p_hit = ro_b[bi] + rd_b[bi] * ts[bi, None]
                    band = 0.5 + 0.5 * np.sin(p_hit[:, 1] * 42.0)
                    col = base_col * (0.42 + 0.78 * ndotl[:, None]) + rim_col * (fres * 0.96 + band * 0.16)[:, None]
                best_rgb[bi] = np.clip(col, 0.0, 255.0)

    def _draw_hearts_layer(self, canvas, t, cam_pos, R_cam, focal, settle, front_pass=False):
        """Composite glowing 3D crystalline hearts orbiting the butterfly (split cleanly behind/in front of butterfly!)."""
        # Free-floating rising spiral orbits around the butterfly
        ang = self.h_ang0 + t * self.h_w
        rad = self.h_rad + 0.20 * np.sin(t * 0.9 + self.h_ph)
        fx = rad * np.cos(ang)
        fz = rad * np.sin(ang) * 0.85
        fy = ((self.h_y0 + t * self.h_vy + 2.15) % 4.30) - 2.15

        # Smoothly gather into a breathtaking glowing heart-constellation halo around the butterfly in the finale!
        halo_u = ease((t - 10.0) / 3.6) * 0.78
        wx = fx * (1.0 - halo_u) + (self.h_const_pos[:, 0] + 0.08 * np.sin(t * 1.4 + self.h_ph)) * halo_u
        wy = fy * (1.0 - halo_u) + (self.h_const_pos[:, 1] + 0.08 * np.cos(t * 1.2 + self.h_ph)) * halo_u
        wz = fz * (1.0 - halo_u) + self.h_const_pos[:, 2] * halo_u

        pts_w = np.stack([wx, wy, wz], axis=1).astype(np.float32)
        p_cam = (pts_w - cam_pos) @ R_cam
        z_cam = p_cam[:, 2]
        # Butterfly sits around z_cam ~ norm(cam_pos); split cleanly into back-pass vs front-pass!
        z_mid = float(np.linalg.norm(cam_pos))
        if front_pass:
            valid = (z_cam > 0.75) & (z_cam <= z_mid)
        else:
            valid = z_cam > z_mid
        if not np.any(valid):
            return

        # Sort back-to-front for natural depth layering
        idxs = np.where(valid)[0]
        idxs = idxs[np.argsort(-z_cam[idxs])]

        for j in idxs:
            zc = float(z_cam[j])
            sx = W * 0.5 + (float(p_cam[j, 0]) / zc) * focal * (W * 0.5)
            sy = H * 0.5 - (float(p_cam[j, 1]) / zc) * focal * (W * 0.5)
            if sx < -70 or sx > W + 70 or sy < 135 or sy > H - 155:
                continue

            # Keep front-pass hearts framing the periphery cleanly so they enhance (never block!) the butterfly's wings
            if front_pass:
                dist_c = np.hypot((sx - W * 0.5) / 360.0, (sy - H * 0.48) / 310.0)
                if dist_c < 0.85:
                    continue

            # Gentle heartbeat pulse + smooth vertical safe-zone fade
            pulse = 0.88 + 0.16 * np.sin(t * 3.1 + float(self.h_ph[j]))
            top_fade = float(np.clip((sy - 135.0) / 80.0, 0.0, 1.0))
            bot_fade = float(np.clip((H - 155.0 - sy) / 80.0, 0.0, 1.0))
            depth_fade = float(np.clip(3.2 / zc, 0.38, 1.05))
            alpha = (0.52 + 0.42 * min(top_fade, bot_fade)) * depth_fade * (0.76 + 0.24 * pulse)

            px_size = int(np.clip(round(float(self.h_scale[j]) * 96.0 * pulse * (3.2 / zc)), 20, 108))
            spr = self.heart_sprites[int(self.h_kind[j])]
            rot_deg = float(self.h_tilt0[j]) + 9.0 * np.sin(t * 1.15 + float(self.h_ph[j]))

            resized = cv2.resize(spr, (px_size, px_size), interpolation=cv2.INTER_LINEAR)
            M = cv2.getRotationMatrix2D((px_size * 0.5, px_size * 0.5), rot_deg, 1.0)
            rotated = cv2.warpAffine(resized, M, (px_size, px_size), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))

            # Additive luminous blending onto canvas
            x0 = int(round(sx - px_size * 0.5))
            y0 = int(round(sy - px_size * 0.5))
            rx0, ry0 = max(0, x0), max(0, y0)
            rx1, ry1 = min(W, x0 + px_size), min(H, y0 + px_size)
            if rx1 <= rx0 or ry1 <= ry0:
                continue
            sub = rotated[ry0 - y0:ry1 - y0, rx0 - x0:rx1 - x0] * (alpha * 0.88)
            # Soft screen-like additive blend prevents overlapping hearts from blowing out into white blobs
            dst = canvas[ry0:ry1, rx0:rx1]
            canvas[ry0:ry1, rx0:rx1] = dst + sub * np.clip(1.0 - dst / 290.0, 0.25, 1.0)

    def composite_wingtip_dust(self, canvas, t, cam_pos, R_cam, focal, R_body, b_pos):
        """Luminous 3D wingtip stardust vortices shimmering behind the flapping butterfly."""
        cycle = 4.4
        age = (t + self.tr_age_off) % cycle
        spawn_t = np.maximum(0.0, t - age)

        w_ph = 2.0 * np.pi * WINGBEAT_HZ * np.maximum(0.0, spawn_t - 1.35)
        flap_s = 0.22 + 0.44 * np.sin(w_ph) - 0.08 * np.sin(2.0 * w_ph)
        ang = self.tr_side * flap_s

        xw = self.tr_side * self.tr_u_off
        yw = self.tr_v_off
        px_b = xw * np.cos(ang)
        py_b = yw
        pz_b = -xw * np.sin(ang)

        swirl = age * 1.65 + self.tr_ph
        r_vort = 0.18 * (age ** 0.78)
        px_b += self.tr_drift[:, 0] * age + r_vort * np.cos(swirl) * self.tr_side
        py_b += self.tr_drift[:, 1] * age - 0.16 * age + r_vort * 0.65 * np.sin(swirl)
        pz_b += self.tr_drift[:, 2] * age - 0.34 * age

        pts_w = np.stack([px_b, py_b, pz_b], axis=1) @ R_body.T + b_pos
        p_cam = (pts_w - cam_pos) @ R_cam
        z_cam = p_cam[:, 2]
        valid = z_cam > 0.30
        if not np.any(valid):
            return

        pc = p_cam[valid]
        ag = age[valid]
        ph = self.tr_ph[valid]
        cm = self.tr_col_mix[valid]
        sz = self.tr_size[valid]

        sx = W * 0.5 + (pc[:, 0] / pc[:, 2]) * focal * (W * 0.5)
        sy = H * 0.5 - (pc[:, 1] / pc[:, 2]) * focal * (W * 0.5)

        life = np.sin(np.clip(ag / cycle, 0.0, 1.0) * np.pi)
        twinkle = 0.52 + 0.48 * np.sin(t * 5.0 + ph)
        alpha = life * twinkle * np.clip(2.4 / pc[:, 2], 0.30, 1.20)

        col_rgb = self.theme["dust_a"] * (1.0 - cm[:, None]) + self.theme["dust_b"] * cm[:, None]
        col_bgr = col_rgb[:, ::-1]

        in_b = (sx >= 8) & (sx < W - 8) & (sy >= 8) & (sy < H - 8) & (alpha > 0.08)
        dust_layer = np.zeros_like(canvas)
        for j in np.where(in_b)[0]:
            xi, yi = int(sx[j]), int(sy[j])
            a = float(alpha[j])
            c = col_bgr[j] * (a * 1.15)
            r = int(max(1, round(sz[j] * (0.55 + 0.45 * a))))
            cv2.circle(dust_layer, (xi, yi), r + 2, (float(c[0] * 0.32), float(c[1] * 0.32), float(c[2] * 0.32)), -1, cv2.LINE_AA)
            cv2.circle(dust_layer, (xi, yi), max(1, r), (float(min(255, c[0] * 1.1)), float(min(255, c[1] * 1.1)), float(min(255, c[2] * 1.1))), -1, cv2.LINE_AA)
        canvas += dust_layer

    def frame(self, t):
        cam_pos, cam_tgt, focal, R_body, b_pos, flap, orbit, settle, pulse_wave = self.butterfly_pose(t)

        fwd = cam_tgt - cam_pos
        fwd /= np.linalg.norm(fwd) + 1e-8
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(fwd, up_ref)
        right /= np.linalg.norm(right) + 1e-8
        up = np.cross(right, fwd)
        R_cam = np.stack([right, up, fwd], axis=1).astype(np.float32)

        rd_c = np.stack([self.ray_x, self.ray_y, np.full(self.n_rays, focal, np.float32)], axis=1)
        rd_c /= np.linalg.norm(rd_c, axis=1, keepdims=True) + 1e-8
        rd_w = rd_c @ R_cam.T

        ro_b_single = (cam_pos - b_pos) @ R_body
        ro_b = np.broadcast_to(ro_b_single, rd_w.shape)
        rd_b = rd_w @ R_body

        best_t = np.full(self.n_rays, 1e9, dtype=np.float32)
        best_rgb = np.zeros((self.n_rays, 3), dtype=np.float32)

        self.trace_wing(ro_b, rd_b, +1.0, flap, t, pulse_wave, best_t, best_rgb)
        self.trace_wing(ro_b, rd_b, -1.0, flap, t, pulse_wave, best_t, best_rgb)
        self.trace_body(ro_b, rd_b, best_t, best_rgb)

        # Start with deep studio aura + background 3D glowing hearts BEHIND the butterfly
        canvas = self.bg_aura.copy()
        self._draw_hearts_layer(canvas, t, cam_pos, R_cam, focal, settle, front_pass=False)

        # Composite luminous 3D wingtip stardust vortices
        self.composite_wingtip_dust(canvas, t, cam_pos, R_cam, focal, R_body, b_pos)

        # Overlay razor-sharp 5x6 raytraced ASCII butterfly cleanly over background hearts
        cell_rgb = best_rgb.reshape(ROWS, COLS, 3)
        hit_2d = (best_t.reshape(ROWS, COLS) < 1e8)
        c_lum = (0.24 * cell_rgb[:, :, 0] + 0.56 * cell_rgb[:, :, 1] + 0.20 * cell_rgb[:, :, 2]) / 255.0
        c_max = np.max(cell_rgb, axis=2) / 255.0
        cell_v = np.where(hit_2d, np.clip(0.40 * c_lum + 0.72 * c_max, 0.14, 1.0), 0.0)

        bins = np.clip((cell_v * (self.n_levels - 1)).astype(np.int32), 0, self.n_levels - 1)
        glyph_mask = self.atlas[bins].transpose(0, 2, 1, 3).reshape(H, W)
        rgb_up = np.repeat(np.repeat(cell_rgb, CELL_H, axis=0), CELL_W, axis=1)
        hit_up = np.repeat(np.repeat(hit_2d, CELL_H, axis=0), CELL_W, axis=1)[..., None]
        bgr_art = rgb_up[:, :, ::-1] * glyph_mask[..., None]

        # Preserve the rich sapphire studio aura behind the butterfly while cleanly occluding back-pass hearts!
        canvas = np.where(hit_up, self.bg_aura + canvas * 0.12, canvas) + bgr_art * 1.28 + rgb_up[:, :, ::-1] * 0.06

        # Foreground 3D glowing hearts drifting gracefully around the periphery!
        self._draw_hearts_layer(canvas, t, cam_pos, R_cam, focal, settle, front_pass=True)

        # Subtle floating studio light motes
        sy_s = (self.am_y - t * self.am_vy) % H
        sx_s = (self.am_x + 14.0 * np.sin(t * 1.2 + self.am_ph)) % W
        sa_s = (0.30 + 0.70 * np.sin(t * 3.4 + self.am_ph)) * 140.0
        xi = np.clip(sx_s.astype(np.int32), 1, W - 2)
        yi = np.clip(sy_s.astype(np.int32), 1, H - 2)
        scol = self.theme["bright"][::-1] / 255.0
        for c in range(3):
            canvas[yi, xi, c] += sa_s * scol[c]

        # Cinema-grade dual-scale optical bloom
        cv2.resize(canvas, (W // 2, H // 2), dst=self.small1, interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(self.small1, (0, 0), 3.4, dst=self.small1)
        cv2.resize(self.small1, (W, H), dst=self.glow1, interpolation=cv2.INTER_LINEAR)

        cv2.resize(self.small1, (W // 4, H // 4), dst=self.small2, interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(self.small2, (0, 0), 8.0, dst=self.small2)
        cv2.resize(self.small2, (W, H), dst=self.glow2, interpolation=cv2.INTER_LINEAR)

        cv2.addWeighted(canvas, 1.0, self.glow1, 0.42, 0.0, dst=canvas)
        cv2.addWeighted(canvas, 1.0, self.glow2, 0.26, 0.0, dst=canvas)

        # Crisp poetic opening & closing captions
        open_a = ease((t - 1.0) / 1.0) * (1.0 - ease((t - 6.8) / 1.1))
        if open_a > 0.005:
            canvas += self.cap_open * open_a

        close_a = ease((t - 10.2) / 1.4)
        if close_a > 0.005:
            canvas += self.cap_close * close_a

        return np.clip(canvas, 0, 255).astype(np.uint8)

    def frames(self):
        for i in range(TOTAL_FRAMES):
            yield self.frame(i / FPS)


def save_mp4(path="out/morpho.mp4"):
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
    scene = MorphoScene()
    for i, f in enumerate(scene.frames()):
        ff.stdin.write(f.tobytes())
        if i % 150 == 0:
            print(f"{i}/{TOTAL_FRAMES}", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"Saved {full} (exit {ff.returncode})")


def show_live():
    scene = MorphoScene()
    t0 = time.perf_counter()
    for i, f in enumerate(scene.frames()):
        cv2.imshow("morpho", cv2.resize(f, (540, 654)))
        ms = max(1, int((t0 + (i + 1) / FPS - time.perf_counter()) * 1000))
        if cv2.waitKey(ms) == 27:
            break
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="3D Raytraced ASCII Bioluminescent Morpho Butterfly & Hearts.")
    parser.add_argument("--save", action="store_true", help="Write out/morpho.mp4.")
    parser.add_argument("--theme", choices=("morpho", "monarch", "sakura"), default=WING_THEME)
    args = parser.parse_args()
    if args.save:
        save_mp4()
    else:
        show_live()


if __name__ == "__main__":
    main()
