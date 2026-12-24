"""
 3D Christmas Snow Globe 2027  -  procedural particle animation
 pip install numpy opencv-python pillow
 python snowglobe.py            (live window)
 python snowglobe.py --save     (writes out/snowglobe.mp4)
"""
import argparse
import os
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1080, 1185
FPS = 60
DURATION = 15.0

CX, CY = W * 0.50, H * 0.445
CAM_Z = 910.0
FOCAL = 1120.0
PITCH = np.deg2rad(-17.5)

FONT_SERIF = "C:/Windows/Fonts/georgia.ttf"
FONT_MONO = "C:/Windows/Fonts/consola.ttf"

# BGR festive palette: pure black void + emerald, gold, ruby, cobalt, icy snow
COL_GOLD = np.array([88, 210, 250], np.float32)
COL_GOLD_HOT = np.array([214, 248, 255], np.float32)
COL_RED = np.array([38, 36, 236], np.float32)
COL_RED_HOT = np.array([88, 102, 255], np.float32)
COL_GREEN_DARK = np.array([34, 104, 16], np.float32)
COL_GREEN_BRIGHT = np.array([86, 212, 54], np.float32)
COL_BLUE = np.array([252, 118, 32], np.float32)
COL_SNOW = np.array([255, 242, 232], np.float32)
COL_SNOW_ICE = np.array([232, 182, 152], np.float32)
COL_WARM_WIN = np.array([156, 238, 255], np.float32)
COL_CABIN = np.array([56, 124, 206], np.float32)
COL_CABIN_EDGE = np.array([96, 174, 240], np.float32)
COL_GLASS = np.array([255, 230, 202], np.float32)


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return np.where(t < 0.5, 4.0 * t ** 3, 1.0 - (-2.0 * t + 2.0) ** 3 / 2.0)


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_star_3d(n, center_y, outer_r, inner_r, depth, rng):
    """Volumetric 3D 5-pointed star with cross-faceted depth."""
    pts = []
    for i in range(n):
        arm = int(rng.integers(0, 5))
        a0 = np.pi * 0.5 + arm * (2.0 * np.pi / 5.0)
        side = -1 if rng.random() < 0.5 else 1
        a1 = a0 + side * (np.pi / 5.0)
        p_tip = np.array([outer_r * np.cos(a0), outer_r * np.sin(a0), 0.0])
        p_in = np.array([inner_r * np.cos(a1), inner_r * np.sin(a1), 0.0])
        z_sign = 1.0 if rng.random() < 0.5 else -1.0
        p_ctr = np.array([0.0, 0.0, depth * z_sign])

        u, v = rng.random(), rng.random()
        if u + v > 1.0:
            u, v = 1.0 - u, 1.0 - v
        p = p_ctr + u * (p_tip - p_ctr) + v * (p_in - p_ctr)
        if i % 3 == 0:
            p = np.array([p[2], p[1], -p[0]])
        p[1] += center_y
        pts.append(p)
    arr = np.array(pts, np.float32)
    r_n = np.clip(np.hypot(arr[:, 0], arr[:, 1] - center_y) / outer_r, 0.0, 1.0)[:, None]
    cols = COL_GOLD_HOT * (1.0 - 0.45 * r_n) + COL_GOLD * (0.45 * r_n)
    return arr, cols


def make_pine_tree(n, cx, cz, base_y, height, base_r, rng):
    """Dense layered 3D conical Christmas pine with crisp glowing bauble ornaments."""
    tiers = 6
    pts = np.zeros((n, 3), np.float32)
    cols = np.zeros((n, 3), np.float32)
    bright = np.ones(n, np.float32)

    n_orn = int(n * 0.16)
    n_fol = n - n_orn

    h_frac = rng.random(n_fol).astype(np.float32) ** 0.80
    tier_u = (h_frac * tiers) % 1.0
    max_r = base_r * (1.0 - 0.88 * h_frac) * (0.58 + 0.42 * (1.0 - tier_u))
    # Concentrate foliage densely near outer shell so silhouette is razor-sharp
    rad = max_r * (0.62 + 0.38 * np.sqrt(rng.random(n_fol).astype(np.float32)))
    ang = rng.uniform(0.0, 2.0 * np.pi, n_fol).astype(np.float32)

    pts[:n_fol, 0] = cx + rad * np.cos(ang)
    pts[:n_fol, 1] = base_y + h_frac * height - 4.5 * (rad / (base_r + 1e-5))
    pts[:n_fol, 2] = cz + rad * np.sin(ang)

    outer = np.clip((rad / (max_r + 1e-5) - 0.55) / 0.45, 0.0, 1.0)[:, None]
    snow_tip = (rng.random(n_fol) < 0.18) & (outer[:, 0] > 0.76)
    c_fol = COL_GREEN_DARK * (1.0 - outer) + COL_GREEN_BRIGHT * outer
    c_fol[snow_tip] = COL_SNOW
    cols[:n_fol] = c_fol
    bright[:n_fol] = 1.05 + 0.42 * outer[:, 0]

    # Clustered spherical bauble ornaments on outer branches
    n_balls = 18
    per_ball = n_orn // n_balls
    palette = np.array([COL_RED_HOT, COL_GOLD_HOT, COL_BLUE], np.float32)
    idx_o = n_fol
    for b_i in range(n_balls):
        oh = 0.12 + 0.76 * (b_i / n_balls)
        orad = base_r * (1.0 - 0.86 * oh) * 0.98
        oang = b_i * 2.39996
        bx = cx + orad * np.cos(oang)
        by = base_y + oh * height
        bz = cz + orad * np.sin(oang)
        cnt = per_ball if b_i < n_balls - 1 else (n - idx_o)
        phi = np.arccos(rng.uniform(-1.0, 1.0, cnt).astype(np.float32))
        th = rng.uniform(0.0, 2.0 * np.pi, cnt).astype(np.float32)
        br = 5.2
        pts[idx_o:idx_o + cnt, 0] = bx + br * np.sin(phi) * np.cos(th)
        pts[idx_o:idx_o + cnt, 1] = by + br * np.cos(phi)
        pts[idx_o:idx_o + cnt, 2] = bz + br * np.sin(phi) * np.sin(th)
        cols[idx_o:idx_o + cnt] = palette[b_i % 3]
        bright[idx_o:idx_o + cnt] = 1.85
        idx_o += cnt

    return pts, cols, bright


def make_gift_box(n, cx, cy, cz, sx, sy, sz, yaw, box_col, rib_col, rng):
    """Crisp 3D wrapped gift box with sharp illuminated edges, crossing ribbons, and top bow."""
    pts = np.zeros((n, 3), np.float32)
    cols = np.zeros((n, 3), np.float32)
    bright = np.ones(n, np.float32)

    n_bow = int(n * 0.14)
    n_edge = int(n * 0.18)
    n_body = n - n_bow - n_edge

    faces = rng.integers(0, 6, n_body)
    u = rng.uniform(-0.5, 0.5, n_body).astype(np.float32)
    v = rng.uniform(-0.5, 0.5, n_body).astype(np.float32)
    lx = np.zeros(n_body, np.float32)
    ly = np.zeros(n_body, np.float32)
    lz = np.zeros(n_body, np.float32)

    m = faces == 0
    lx[m], ly[m], lz[m] = u[m] * sx, v[m] * sy, 0.5 * sz
    m = faces == 1
    lx[m], ly[m], lz[m] = u[m] * sx, v[m] * sy, -0.5 * sz
    m = faces == 2
    lx[m], ly[m], lz[m] = 0.5 * sx, v[m] * sy, u[m] * sz
    m = faces == 3
    lx[m], ly[m], lz[m] = -0.5 * sx, v[m] * sy, u[m] * sz
    m = faces == 4
    lx[m], ly[m], lz[m] = u[m] * sx, 0.5 * sy, v[m] * sz
    m = faces == 5
    lx[m], ly[m], lz[m] = u[m] * sx, -0.5 * sy, v[m] * sz

    is_rib = (np.abs(lx) < sx * 0.14) | (np.abs(lz) < sz * 0.14)
    cols[:n_body] = np.where(is_rib[:, None], rib_col, box_col)
    bright[:n_body] = np.where(is_rib, 1.55, 1.15)

    # Crisp 12-edge wireframe highlight so every gift box reads with razor clarity
    e_id = rng.integers(0, 12, n_edge)
    et = rng.uniform(-0.5, 0.5, n_edge).astype(np.float32)
    ex = np.zeros(n_edge, np.float32)
    ey = np.zeros(n_edge, np.float32)
    ez = np.zeros(n_edge, np.float32)
    for k in range(12):
        mk = e_id == k
        if k < 4:
            ex[mk] = et[mk] * sx
            ey[mk] = (0.5 if k % 2 else -0.5) * sy
            ez[mk] = (0.5 if k >= 2 else -0.5) * sz
        elif k < 8:
            ex[mk] = (0.5 if (k - 4) % 2 else -0.5) * sx
            ey[mk] = et[mk] * sy
            ez[mk] = (0.5 if (k - 4) >= 2 else -0.5) * sz
        else:
            ex[mk] = (0.5 if (k - 8) % 2 else -0.5) * sx
            ey[mk] = (0.5 if (k - 8) >= 2 else -0.5) * sy
            ez[mk] = et[mk] * sz
    cols[n_body:n_body + n_edge] = box_col * 0.65 + rib_col * 0.35
    bright[n_body:n_body + n_edge] = 1.45

    # Sculpted ribbon bow on top
    bt = rng.uniform(0.0, 2.0 * np.pi, n_bow).astype(np.float32)
    br = (sx * 0.27) * np.abs(np.sin(2.0 * bt))
    bx = br * np.cos(bt)
    bz = br * np.sin(bt)
    by = 0.5 * sy + np.abs(np.sin(2.0 * bt)) * (sy * 0.24) + rng.normal(0.0, 1.0, n_bow).astype(np.float32)

    all_x = np.concatenate([lx, ex, bx])
    all_y = np.concatenate([ly, ey, by])
    all_z = np.concatenate([lz, ez, bz])

    ca, sa = np.cos(yaw), np.sin(yaw)
    pts[:, 0] = cx + all_x * ca - all_z * sa
    pts[:, 1] = cy + all_y
    pts[:, 2] = cz + all_x * sa + all_z * ca
    cols[n_body + n_edge:] = rib_col
    bright[n_body + n_edge:] = 1.68
    return pts, cols, bright


def make_alpine_cabin(rng):
    """High-definition 3D illuminated Alpine cabin with crisp walls, glowing windows, snow roof, and chimney."""
    pts_list, cols_list, br_list = [], [], []
    base_y = -132.0
    bw, bh, bd = 122.0, 84.0, 102.0

    # 1. Cabin walls + crisp corner timber beams + glowing golden windows & arched door
    nw = 6200
    faces = rng.integers(0, 4, nw)
    u = rng.uniform(-0.5, 0.5, nw).astype(np.float32)
    v = rng.uniform(0.0, 1.0, nw).astype(np.float32)
    x = np.zeros(nw, np.float32)
    y = base_y + v * bh
    z = np.zeros(nw, np.float32)

    m = faces == 0
    x[m], z[m] = u[m] * bw, 0.5 * bd
    m = faces == 1
    x[m], z[m] = u[m] * bw, -0.5 * bd
    m = faces == 2
    x[m], z[m] = 0.5 * bw, u[m] * bd
    m = faces == 3
    x[m], z[m] = -0.5 * bw, u[m] * bd

    c = np.tile(COL_CABIN, (nw, 1))
    b = np.full(nw, 1.08, np.float32)

    # Crisp timber corner posts & horizontal log highlights
    corner = (np.abs(u) > 0.45) | (v > 0.94) | (v < 0.06)
    c[corner] = COL_CABIN_EDGE
    b[corner] = 1.38

    front = faces == 0
    door = front & (np.abs(x) < 16.0) & (v < 0.60)
    win_f = front & (np.abs(np.abs(x) - 36.0) < 12.5) & (v > 0.34) & (v < 0.74)
    side = (faces == 2) | (faces == 3)
    win_s = side & (np.abs(z) < 20.0) & (v > 0.36) & (v < 0.76)
    back_w = (faces == 1) & (np.abs(x) < 24.0) & (v > 0.36) & (v < 0.76)

    glow_win = win_f | win_s | back_w
    c[door] = COL_RED_HOT * 0.78 + COL_GOLD * 0.22
    b[door] = 1.35
    c[glow_win] = COL_WARM_WIN
    b[glow_win] = 2.15

    # Sharp window frames & mullions
    mull = glow_win & ((np.abs(v - 0.55) < 0.03) | (np.abs(np.abs(x) - 36.0) < 1.6) | (side & (np.abs(z) < 1.6)))
    c[mull] = COL_CABIN * 0.45
    b[mull] = 0.35

    pts_list.append(np.stack([x, y, z], 1))
    cols_list.append(c)
    br_list.append(b)

    # 2. Steep snow-laden gable roof with crimson eaves & crisp ridge line
    nr = 4600
    roof_h = 70.0
    ov_w, ov_d = bw * 0.63, bd * 0.60
    side_r = np.where(rng.random(nr) < 0.5, 1.0, -1.0).astype(np.float32)
    s_u = rng.uniform(0.0, 1.0, nr).astype(np.float32)
    s_z = rng.uniform(-ov_d, ov_d, nr).astype(np.float32)
    rx = side_r * s_u * ov_w
    ry = base_y + bh + roof_h * (1.0 - s_u) + rng.normal(0.0, 0.8, nr).astype(np.float32)

    eave = s_u > 0.84
    ridge = s_u < 0.06
    rc = np.where(eave[:, None], COL_RED_HOT, COL_SNOW * 0.84 + COL_SNOW_ICE * 0.16)
    rc = np.where(ridge[:, None], COL_SNOW, rc)
    rb = np.where(eave, 1.48, np.where(ridge, 1.60, 1.32)).astype(np.float32)
    pts_list.append(np.stack([rx, ry, s_z], 1))
    cols_list.append(rc.astype(np.float32))
    br_list.append(rb)

    # Front & back gable triangles with glowing attic window
    ng = 1200
    gz_sign = np.where(rng.random(ng) < 0.5, 1.0, -1.0).astype(np.float32)
    gu = rng.random(ng).astype(np.float32)
    gv = rng.random(ng).astype(np.float32)
    flip = gu + gv > 1.0
    gu[flip] = 1.0 - gu[flip]
    gv[flip] = 1.0 - gv[flip]
    gx = (gu - gv) * (bw * 0.5)
    gy = base_y + bh + (1.0 - gu - gv) * roof_h
    gz = gz_sign * (0.5 * bd)
    attic = (gz_sign > 0) & (np.hypot(gx, gy - (base_y + bh + 25.0)) < 12.0)
    gc = np.where(attic[:, None], COL_WARM_WIN, COL_CABIN_EDGE * 0.92)
    gb = np.where(attic, 2.15, 1.08).astype(np.float32)
    pts_list.append(np.stack([gx, gy, gz], 1))
    cols_list.append(gc.astype(np.float32))
    br_list.append(gb)

    # 3. Stone/brick chimney with snowy crown
    nc = 900
    cf = rng.integers(0, 4, nc)
    cu = rng.uniform(-11.0, 11.0, nc).astype(np.float32)
    cv = rng.uniform(0.0, 44.0, nc).astype(np.float32)
    cx0, cy0, cz0 = 32.0, base_y + bh + 25.0, -15.0
    chx = np.where(cf < 2, cx0 + cu, cx0 + np.where(cf == 2, 11.0, -11.0))
    chz = np.where(cf >= 2, cz0 + cu, cz0 + np.where(cf == 0, 11.0, -11.0))
    chy = cy0 + cv
    rim_snow = cv > 38.0
    chc = np.where(rim_snow[:, None], COL_SNOW, COL_RED_HOT * 0.82 + COL_CABIN * 0.18)
    chb = np.where(rim_snow, 1.45, 1.15).astype(np.float32)
    pts_list.append(np.stack([chx, chy, chz], 1))
    cols_list.append(chc.astype(np.float32))
    br_list.append(chb)

    return np.vstack(pts_list), np.vstack(cols_list), np.concatenate(br_list)


def render_title_overlay():
    """Render wide-tracked champagne-ivory MERRY CHRISTMAS + 2027 subtitle."""
    img = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    f_main = ImageFont.truetype(FONT_SERIF, 42)
    f_sub = ImageFont.truetype(FONT_MONO, 19)

    title = "M  E  R  R  Y     C  H  R  I  S  T  M  A  S"
    sub = "2  0  2  7"

    tw = d.textlength(title, font=f_main)
    sw = d.textlength(sub, font=f_sub)
    y_main = int(H * 0.855)
    y_sub = y_main + 54

    d.text(((W - tw) * 0.5, y_main), title, font=f_main, fill=(244, 234, 208))
    d.text(((W - sw) * 0.5, y_sub), sub, font=f_sub, fill=(142, 160, 184))
    return np.array(img, np.float32)[:, :, ::-1]


def build_word_sprites():
    """Pre-render subtle festive micro-words for ambient background atmosphere."""
    words = ["snow", "gold", "wish", "noel", "star", "joy", "merry", "peace"]
    font = ImageFont.truetype(FONT_MONO, 13)
    sprites = []
    for w in words:
        tw = int(np.ceil(font.getlength(w))) + 4
        im = Image.new("L", (tw, 18), 0)
        ImageDraw.Draw(im).text((2, 1), w, font=font, fill=255)
        sprites.append(np.array(im, np.float32) / 255.0)
    return sprites


def splat_pts(canvas, sx, sy, col, alpha, big_mask=None):
    xi = np.round(sx).astype(np.int32)
    yi = np.round(sy).astype(np.int32)
    ok = (xi >= 1) & (xi < W - 1) & (yi >= 1) & (yi < H - 1) & (alpha > 0.01)
    if not np.any(ok):
        return
    xi, yi = xi[ok], yi[ok]
    vals = col[ok] * alpha[ok, None]
    flat = canvas.reshape(-1, 3)
    idx = yi * W + xi
    for c in range(3):
        flat[:, c] += np.bincount(idx, weights=vals[:, c], minlength=W * H)

    if big_mask is not None:
        bm = big_mask[ok]
        if np.any(bm):
            bx, by, bv = xi[bm], yi[bm], vals[bm] * 0.36
            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                bidx = (by + oy) * W + (bx + ox)
                for c in range(3):
                    flat[:, c] += np.bincount(bidx, weights=bv[:, c], minlength=W * H)


class SnowGlobe:
    def __init__(self, seed=27):
        rng = np.random.default_rng(seed)

        pts_all, cols_all, br_all, delay_all, big_all, solid_all = [], [], [], [], [], []

        def add_group(pts, cols, br, t_start, t_span, is_big=False, is_solid=True):
            n = len(pts)
            pts_all.append(pts.astype(np.float32))
            cols_all.append(cols.astype(np.float32))
            br_all.append(br.astype(np.float32))
            delay_all.append(t_start + rng.random(n).astype(np.float32) * t_span)
            big_all.append(np.full(n, is_big, dtype=bool))
            solid_all.append(np.full(n, is_solid, dtype=bool))

        # 1. Crown Golden 5-Pointed Star (0.05 -> 1.1s)
        s_pts, s_cols = make_star_3d(2400, center_y=282.0, outer_r=46.0, inner_r=20.0, depth=18.0, rng=rng)
        add_group(s_pts, s_cols, np.full(len(s_pts), 1.72, np.float32), 0.05, 0.90, is_big=True, is_solid=True)

        # 2. Ornate Crimson & Gold Pedestal Base (1.3 -> 3.3s)
        npd = 7400
        py_u = rng.random(npd).astype(np.float32)
        py = -212.0 + py_u * 66.0
        pr = 166.0 + 44.0 * ((1.0 - py_u) ** 1.4) + 10.0 * np.sin(py_u * np.pi * 2.0)
        pang = rng.uniform(0.0, 2.0 * np.pi, npd).astype(np.float32)
        p_pts = np.stack([pr * np.cos(pang), py, pr * np.sin(pang)], 1)
        is_trim = (py_u > 0.85) | (py_u < 0.14) | ((py_u > 0.45) & (py_u < 0.54))
        p_cols = np.where(is_trim[:, None], COL_GOLD_HOT, COL_RED_HOT * 0.88)
        p_br = np.where(is_trim, 1.65, 1.28).astype(np.float32)
        add_group(p_pts, p_cols, p_br, 1.25, 1.80, is_big=True, is_solid=True)

        # 3. Interior Snow Floor & Outer Icy Snow Carpet (1.5 -> 4.0s)
        n_in_snow = 3600
        ir = 202.0 * np.sqrt(rng.random(n_in_snow).astype(np.float32))
        ia = rng.uniform(0.0, 2.0 * np.pi, n_in_snow).astype(np.float32)
        iy = -134.0 + 5.0 * np.cos(ir * 0.025) + rng.normal(0.0, 1.6, n_in_snow).astype(np.float32)
        in_pts = np.stack([ir * np.cos(ia), iy, ir * np.sin(ia)], 1)
        in_cols = np.where((rng.random(n_in_snow) < 0.68)[:, None], COL_SNOW, COL_SNOW_ICE)
        add_group(in_pts, in_cols, np.full(n_in_snow, 1.28, np.float32), 1.55, 1.85, is_solid=True)

        n_out_snow = 6400
        orad = np.sqrt(rng.uniform(194.0 ** 2, 348.0 ** 2, n_out_snow).astype(np.float32))
        oang = rng.uniform(0.0, 2.0 * np.pi, n_out_snow).astype(np.float32)
        oy = -216.0 + rng.normal(0.0, 2.6, n_out_snow).astype(np.float32)
        out_pts = np.stack([orad * np.cos(oang), oy, orad * np.sin(oang)], 1)
        fade_r = np.clip((348.0 - orad) / 118.0, 0.22, 1.0)
        out_cols = COL_SNOW * fade_r[:, None] + COL_SNOW_ICE * (1.0 - fade_r[:, None])
        add_group(out_pts, out_cols, (0.95 + 0.72 * fade_r).astype(np.float32), 1.90, 2.15, is_big=True, is_solid=False)

        # 4. Crisp 3D Illuminated Alpine Cabin (2.2 -> 5.0s)
        c_pts, c_cols, c_br = make_alpine_cabin(rng)
        add_group(c_pts, c_cols, c_br, 2.20, 2.30, is_big=True, is_solid=True)

        # 5. Two Dense Snow-Dusted Emerald Pines flanking the cabin (2.9 -> 5.7s)
        t1_pts, t1_cols, t1_br = make_pine_tree(4400, -114.0, -26.0, -134.0, 168.0, 64.0, rng)
        t2_pts, t2_cols, t2_br = make_pine_tree(4000, 116.0, 24.0, -134.0, 148.0, 56.0, rng)
        add_group(t1_pts, t1_cols, t1_br, 2.90, 2.15, is_big=True, is_solid=True)
        add_group(t2_pts, t2_cols, t2_br, 3.20, 2.15, is_big=True, is_solid=True)

        # 6. Four Crisp Wrapped 3D Gift Boxes around the base (4.8 -> 7.6s)
        gifts = [
            (-168.0, -187.0, 174.0, 60.0, 60.0, 60.0, 0.35, COL_RED_HOT * 0.92, COL_GOLD_HOT),
            (170.0, -191.0, 160.0, 54.0, 52.0, 54.0, -0.42, COL_BLUE, COL_GOLD_HOT),
            (46.0, -193.0, 222.0, 50.0, 48.0, 50.0, 0.22, COL_GREEN_BRIGHT * 0.92, COL_RED_HOT),
            (-194.0, -192.0, -110.0, 52.0, 50.0, 52.0, 0.78, COL_SNOW, COL_RED_HOT),
        ]
        for idx_g, g in enumerate(gifts):
            gp, gc, gb = make_gift_box(2400, *g, rng)
            add_group(gp, gc, gb, 4.75 + idx_g * 0.30, 1.80, is_big=True, is_solid=True)

        # 7. Twin Spiraling Crimson & Gold Garlands wrapping the globe (5.4 -> 8.4s)
        ngar = 4400
        gt = rng.uniform(0.0, 1.0, ngar).astype(np.float32)
        strand = (rng.random(ngar) < 0.5).astype(np.float32)
        gy = -152.0 + gt * 368.0
        sphere_r = np.sqrt(np.maximum(12.0, 244.0 ** 2 - (gy - 18.0) ** 2)) + 12.0
        gang = gt * (4.2 * np.pi) + strand * np.pi
        jitter = rng.normal(0.0, 2.6, (ngar, 3)).astype(np.float32)
        g_pts = np.stack([sphere_r * np.cos(gang), gy, sphere_r * np.sin(gang)], 1) + jitter
        g_cols = np.where((strand < 0.5)[:, None], COL_RED_HOT, COL_GOLD_HOT)
        add_group(g_pts, g_cols, np.full(ngar, 1.55, np.float32), 5.30, 2.30, is_big=True, is_solid=False)

        # 8. Translucent Crystal 3D Glass Globe Shell with Fresnel rim shimmer (6.0 -> 9.0s)
        ngl = 4800
        u_s = rng.uniform(-0.62, 0.99, ngl).astype(np.float32)
        phi = np.arccos(u_s)
        th = rng.uniform(0.0, 2.0 * np.pi, ngl).astype(np.float32)
        r_g = 238.0
        gl_pts = np.stack([
            r_g * np.sin(phi) * np.cos(th),
            18.0 + r_g * np.cos(phi),
            r_g * np.sin(phi) * np.sin(th),
        ], 1).astype(np.float32)
        gl_cols = np.where((rng.random(ngl) < 0.80)[:, None], COL_GLASS, COL_GOLD_HOT)
        self.glass_start = sum(len(a) for a in pts_all)
        add_group(gl_pts, gl_cols, np.full(ngl, 0.68, np.float32), 5.95, 2.25, is_solid=False)
        self.glass_end = sum(len(a) for a in pts_all)

        self.pts = np.vstack(pts_all)
        self.cols = np.vstack(cols_all)
        self.bright = np.concatenate(br_all)
        self.delay = np.concatenate(delay_all)
        self.is_big = np.concatenate(big_all)
        self.is_solid = np.concatenate(solid_all)
        self.n = len(self.pts)
        self.phase = rng.uniform(0.0, 2.0 * np.pi, self.n).astype(np.float32)
        self.swirl_r = rng.uniform(75.0, 200.0, self.n).astype(np.float32)
        self.swirl_a = rng.uniform(1.8, 3.4, self.n).astype(np.float32)

        # Swirling interior snowstorm particles inside glass dome
        K_IN = 560
        sr = 214.0 * (rng.random(K_IN).astype(np.float32) ** 0.45)
        sa = rng.uniform(0.0, 2.0 * np.pi, K_IN).astype(np.float32)
        sy = rng.uniform(-125.0, 222.0, K_IN).astype(np.float32)
        self.in_sr = sr
        self.in_sa = sa
        self.in_sy = sy
        self.in_vy = rng.uniform(22.0, 50.0, K_IN).astype(np.float32)
        self.in_va = rng.uniform(0.35, 0.80, K_IN).astype(np.float32)
        self.in_ph = rng.uniform(0.0, 2.0 * np.pi, K_IN).astype(np.float32)

        # Chimney smoke particles rising inside the globe
        K_SM = 110
        self.sm_u0 = rng.uniform(0.0, 1.0, K_SM).astype(np.float32)
        self.sm_sp = rng.uniform(0.18, 0.34, K_SM).astype(np.float32)
        self.sm_ph = rng.uniform(0.0, 2.0 * np.pi, K_SM).astype(np.float32)

        # Crisp foreground & ambient falling snowflakes
        K_FG = 180
        self.fg_x = rng.uniform(20.0, W - 20.0, K_FG).astype(np.float32)
        self.fg_y = rng.uniform(0.0, H, K_FG).astype(np.float32)
        self.fg_vy = rng.uniform(24.0, 56.0, K_FG).astype(np.float32)
        self.fg_vx = rng.uniform(-12.0, 12.0, K_FG).astype(np.float32)
        self.fg_ph = rng.uniform(0.0, 2.0 * np.pi, K_FG).astype(np.float32)
        self.fg_col = np.where((rng.random(K_FG) < 0.78)[:, None], COL_SNOW, COL_GOLD_HOT)

        # Ambient micro-word sprites floating softly in the dark periphery
        self.word_sprites = build_word_sprites()
        K_WD = 38
        self.wd_id = rng.integers(0, len(self.word_sprites), K_WD)
        self.wd_x0 = rng.uniform(20.0, W - 80.0, K_WD).astype(np.float32)
        self.wd_y0 = rng.uniform(40.0, H - 180.0, K_WD).astype(np.float32)
        self.wd_vx = rng.uniform(4.0, 14.0, K_WD).astype(np.float32) * np.where(rng.random(K_WD) < 0.5, 1.0, -1.0)
        self.wd_ph = rng.uniform(0.0, 2.0 * np.pi, K_WD).astype(np.float32)
        self.wd_col = np.where((rng.random(K_WD) < 0.55)[:, None], COL_GOLD * 0.45, COL_SNOW_ICE * 0.42)

        self.title_layer = render_title_overlay()
        self.cv = np.zeros((H, W, 3), np.float32)
        self.zbuf = np.full((H // 3, W // 3), -1e5, np.float32)
        self.small = np.zeros((H // 2, W // 2, 3), np.float32)
        self.glow = np.zeros((H, W, 3), np.float32)

    def project(self, pts, yaw):
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(PITCH), np.sin(PITCH)

        x1 = pts[:, 0] * cy + pts[:, 2] * sy
        z1 = -pts[:, 0] * sy + pts[:, 2] * cy
        y2 = pts[:, 1] * cp - z1 * sp
        z2 = pts[:, 1] * sp + z1 * cp

        inv = FOCAL / np.maximum(120.0, CAM_Z - z2)
        sx = CX + x1 * inv
        screen_y = CY - y2 * inv
        depth = np.clip((z2 + 340.0) / 680.0, 0.25, 1.25)
        return sx, screen_y, z2, depth

    def draw_words(self, t):
        cv = self.cv
        for i in range(len(self.wd_id)):
            sp = self.word_sprites[self.wd_id[i]]
            sh, sw = sp.shape
            x = int((self.wd_x0[i] + self.wd_vx[i] * t) % (W - sw - 10)) + 5
            y = int(self.wd_y0[i] + 6.0 * np.sin(t * 0.9 + self.wd_ph[i]))
            if y < 0 or y + sh >= H:
                continue
            dist_c = np.hypot(x - CX, y - CY)
            periph = np.clip((dist_c - 220.0) / 160.0, 0.10, 1.0)
            a = float((0.35 + 0.30 * np.sin(t * 1.6 + self.wd_ph[i])) * periph)
            cv[y:y + sh, x:x + sw] += sp[..., None] * (self.wd_col[i] * a)

    def frame(self, t):
        cv = self.cv
        cv.fill(0)

        self.draw_words(t)
        yaw = t * 0.44 - 0.18 * float(smooth((t - 11.5) / 3.5))

        # 1. Main 60,000-particle 3D snow globe with coarse Z-buffer depth occlusion for razor clarity
        u = ease((t - self.delay) / 1.75)
        vis = u > 0.005
        if np.any(vis):
            p = self.pts[vis]
            uv = u[vis]
            rem = (1.0 - uv) ** 1.35
            ang = self.phase[vis] + rem * self.swirl_a[vis]
            rad = rem * self.swirl_r[vis]
            p_cur = p.copy()
            p_cur[:, 0] += rad * np.cos(ang)
            p_cur[:, 1] += rem * 52.0 * np.sin(self.phase[vis])
            p_cur[:, 2] += rad * np.sin(ang)

            sx, sy, z2, depth = self.project(p_cur, yaw)
            tw = 0.84 + 0.16 * np.sin(t * 4.8 + self.phase[vis])
            alpha = self.bright[vis] * depth * tw * np.clip(uv * 1.6, 0.0, 1.0)

            # Build 3x3-binned Z-buffer from settled solid objects so back faces don't blur through front faces
            self.zbuf.fill(-1e5)
            solid_v = self.is_solid[vis] & (uv > 0.72)
            zx = np.clip((sx / 3.0).astype(np.int32), 0, W // 3 - 1)
            zy = np.clip((sy / 3.0).astype(np.int32), 0, H // 3 - 1)
            if np.any(solid_v):
                np.maximum.at(self.zbuf, (zy[solid_v], zx[solid_v]), z2[solid_v])
                front_z = self.zbuf[zy, zx]
                occluded = self.is_solid[vis] & (z2 < front_z - 22.0)
                alpha[occluded] *= 0.16

            # Fresnel rim boost on crystal glass shell
            idx_vis = np.flatnonzero(vis)
            is_gl = (idx_vis >= self.glass_start) & (idx_vis < self.glass_end)
            if np.any(is_gl):
                cy_w, sy_w = np.cos(yaw), np.sin(yaw)
                gx = p_cur[is_gl, 0]
                gz = p_cur[is_gl, 2]
                z_view = -gx * sy_w + gz * cy_w
                fresnel = np.power(np.clip(1.0 - np.abs(z_view) / 238.0, 0.0, 1.0), 1.8)
                alpha[is_gl] *= (0.22 + 2.45 * fresnel)

            splat_pts(cv, sx, sy, self.cols[vis], alpha.astype(np.float32), self.is_big[vis])

        # 2. Cozy chimney smoke wisps curling up inside the globe
        sm_vis = float(ease((t - 4.0) / 1.8))
        if sm_vis > 0.01:
            su = (self.sm_u0 + t * self.sm_sp) % 1.0
            sm_x = 32.0 + np.sin(su * 5.0 + t * 2.0 + self.sm_ph) * (8.0 + 18.0 * su)
            sm_y = -14.0 + su * 185.0
            sm_z = -15.0 + np.cos(su * 4.2 + t * 1.8 + self.sm_ph) * (6.0 + 14.0 * su)
            sx, sy, _, sd = self.project(np.stack([sm_x, sm_y, sm_z], 1).astype(np.float32), yaw)
            sa = np.sin(np.pi * su) * 0.72 * sm_vis * sd
            scol = np.tile(COL_SNOW * 0.65 + COL_GOLD_HOT * 0.35, (len(su), 1))
            splat_pts(cv, sx, sy, scol, sa.astype(np.float32))

        # 3. Swirling 3D snowstorm inside the glass dome
        snow_vis = float(ease((t - 5.8) / 2.2))
        if snow_vis > 0.01:
            sy_pos = ((self.in_sy - t * self.in_vy + 125.0) % 345.0) - 125.0
            max_r = np.sqrt(np.maximum(16.0, 226.0 ** 2 - (sy_pos - 18.0) ** 2))
            sr = np.minimum(self.in_sr, max_r * 0.94)
            sa_ang = self.in_sa + t * self.in_va
            spts = np.stack([sr * np.cos(sa_ang), sy_pos, sr * np.sin(sa_ang)], 1).astype(np.float32)
            sx, sy, _, sd = self.project(spts, yaw)
            sa = (0.55 + 0.45 * np.sin(t * 5.0 + self.in_ph)) * snow_vis * sd * 1.15
            scol = np.tile(COL_SNOW, (len(sr), 1))
            splat_pts(cv, sx, sy, scol, sa.astype(np.float32))

        # Controlled crisp bloom so every particle stays jewel-sharp
        cv2.resize(cv, (W // 2, H // 2), dst=self.small, interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(self.small, (0, 0), 3.2, dst=self.small)
        cv2.resize(self.small, (W, H), dst=self.glow, interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(cv, 1.0, self.glow, 0.38, 0.0, dst=cv)

        # 4. Finale champagne-ivory MERRY CHRISTMAS + 2027 reveal (10.4 -> 15.0s)
        title_a = float(ease((t - 10.4) / 1.9))
        if title_a > 0.005:
            cv += self.title_layer * title_a

        # 5. Crisp foreground snowflakes drifting in front of the scene and title
        fg_vis = float(ease((t - 0.8) / 2.0))
        if fg_vis > 0.01:
            fx = (self.fg_x + self.fg_vx * t + 14.0 * np.sin(t * 1.5 + self.fg_ph)) % W
            fy = (self.fg_y + self.fg_vy * t) % H
            fa = (0.48 + 0.52 * np.sin(t * 3.8 + self.fg_ph)) * fg_vis * 1.18
            splat_pts(cv, fx, fy, self.fg_col, fa.astype(np.float32), np.ones(len(fx), dtype=bool))

        return cv2.convertScaleAbs(cv)

    def frames(self):
        for i in range(int(DURATION * FPS)):
            yield self.frame(i / FPS)


def save_mp4(path="out/snowglobe.mp4"):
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
    scene = SnowGlobe()
    total = int(DURATION * FPS)
    for i, f in enumerate(scene.frames()):
        ff.stdin.write(f.tobytes())
        if i % 150 == 0:
            print(f"{i}/{total}", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"Saved {full} (exit {ff.returncode})")


def show_live():
    scene = SnowGlobe()
    t0 = time.perf_counter()
    for i, f in enumerate(scene.frames()):
        cv2.imshow("snowglobe", f)
        ms = max(1, int((t0 + (i + 1) / FPS - time.perf_counter()) * 1000))
        if cv2.waitKey(ms) == 27:
            break
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="3D Christmas Snow Globe 2027 particle animation.")
    parser.add_argument("--save", action="store_true", help="Write out/snowglobe.mp4.")
    args = parser.parse_args()
    if args.save:
        save_mp4()
    else:
        show_live()


if __name__ == "__main__":
    main()

# Merry Christmas 2027
