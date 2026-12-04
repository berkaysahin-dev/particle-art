"""
 Eye -> Space Horizon  -  made of 15,000 particles
 pip install numpy opencv-python
 python eye.py            (live window)
 python eye.py --save     (writes out/eye.mp4)
"""
import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np

W, H = 960, 720
FPS = 60
DURATION = 14.0
N = 15000
HORIZON_IMG = "horizon.png"

PX, PY, PR = 570.0, 340.0, 190.0
RING_TILT = np.deg2rad(-30.5)

EYE_CX, EYE_CY = W * 0.50, H * 0.54
EYE_HALF_W = 244.0
R_IRIS = 92.0
R_PUPIL = 33.0

# Eye warm pearl-ivory -> amber-gold -> bronze (BGR)
EYE_TOP = np.array([210, 232, 255], np.float32)
EYE_MID = np.array([105, 178, 255], np.float32)
EYE_BOT = np.array([62, 112, 205], np.float32)

# Space horizon cyan -> sky blue -> violet (BGR)
SPC_TOP = np.array([245, 255, 130], np.float32)
SPC_MID = np.array([255, 175, 70], np.float32)
SPC_BOT = np.array([255, 120, 195], np.float32)
ORB = np.array([255, 150, 235], np.float32)


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return np.where(t < 0.5, 4.0 * t ** 3, 1.0 - (-2.0 * t + 2.0) ** 3 / 2.0)


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bezier_quad(p0, p1, p2, n=22):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return ((1.0 - t) ** 2) * p0 + 2.0 * (1.0 - t) * t * p1 + (t ** 2) * p2


def lid_curves(scale, cx, cy):
    """Upper and lower human eyelid curves y(u) for normalized u in [-1, 1]."""
    def y_up(u):
        uc = np.clip(u, -1.0, 1.0)
        peak = np.exp(-((uc + 0.14) / 0.58) ** 2)
        env = np.power(np.maximum(0.0, 1.0 - uc * uc), 0.72)
        return cy - scale * (76.0 * env + 32.0 * peak * env - 7.0 * uc)

    def y_lo(u):
        uc = np.clip(u, -1.0, 1.0)
        env = np.power(np.maximum(0.0, 1.0 - uc * uc), 0.85)
        belly = np.exp(-((uc - 0.10) / 0.68) ** 2)
        return cy + scale * (58.0 * env + 20.0 * belly * env - 5.0 * uc)

    return y_up, y_lo


def eye_gradient(y):
    t = np.clip(y / H, 0.0, 1.0)[..., None]
    a = np.clip(t * 2.0, 0.0, 1.0)
    b = np.clip(t * 2.0 - 1.0, 0.0, 1.0)
    return EYE_TOP * (1.0 - a) + EYE_MID * a * (1.0 - b) + EYE_BOT * b


def space_gradient(y):
    t = np.clip(y / H, 0.0, 1.0)[..., None]
    a = np.clip(t * 2.0, 0.0, 1.0)
    b = np.clip(t * 2.0 - 1.0, 0.0, 1.0)
    return SPC_TOP * (1.0 - a) + SPC_MID * a * (1.0 - b) + SPC_BOT * b


def load_lines(path):
    here = os.path.dirname(os.path.abspath(__file__))
    full = path if os.path.isabs(path) else os.path.join(here, path)
    img = cv2.imdecode(np.fromfile(full, np.uint8), cv2.IMREAD_GRAYSCALE)
    ink = (255 - img).astype(np.float32) / 255.0
    s = min((W - 24) / ink.shape[1], (H - 24) / ink.shape[0])
    ink = cv2.resize(ink, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    avg = cv2.GaussianBlur(ink, (0, 0), 3.0)
    ink = np.clip(ink * 1.35 - avg * 0.45, 0.0, 1.0)
    ink = np.clip((ink - 0.08) / 0.92, 0.0, 1.0) ** 0.85
    out = np.zeros((H, W), np.float32)
    oy, ox = (H - ink.shape[0]) // 2, (W - ink.shape[1]) // 2
    out[oy:oy + ink.shape[0], ox:ox + ink.shape[1]] = ink
    return out


def sample_targets(lines, n, rng, power=1.8, thresh=0.22):
    ys, xs = np.nonzero(lines > thresh)
    w = lines[ys, xs] ** power
    idx = rng.choice(len(xs), n, p=w / w.sum())
    return np.stack([xs[idx], ys[idx]], 1).astype(np.float32)


def sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    th = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi),
                     np.cos(phi),
                     np.sin(th) * np.sin(phi)], 1).astype(np.float32)


def splat(canvas, pts, col, alpha):
    x = pts[:, 0].astype(np.int32)
    y = pts[:, 1].astype(np.int32)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (alpha > 0)
    idx = y[ok] * W + x[ok]
    vals = col[ok] * alpha[ok, None]
    flat = canvas.reshape(-1, 3)
    for c in range(3):
        flat[:, c] += np.bincount(idx, weights=vals[:, c], minlength=W * H)


def build_engraved_eye():
    """Generate crisp 2x supersampled eyelid/lash/brow ink and separable volumetric iris."""
    S = 2
    w, h = W * S, H * S
    cx, cy = EYE_CX * S, EYE_CY * S
    half_w = EYE_HALF_W * S
    y_up_fn, y_lo_fn = lid_curves(S, cx, cy)
    rng = np.random.default_rng(29)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u_raw = (xx - cx) / half_w
    u_clip = np.clip(u_raw, -1.0, 1.0)
    yu_grid = y_up_fn(u_clip)
    yl_grid = y_lo_fn(u_clip)

    # Smooth lateral falloff stops all horizontal artifacts past corners
    lat_mask = np.exp(-np.maximum(0.0, np.abs(u_raw) - 0.92) ** 2 * 18.0)
    aperture = (np.abs(u_raw) <= 1.0) & (yy >= yu_grid) & (yy <= yl_grid)

    lids = np.zeros((h, w), dtype=np.float32)
    dist_up = yy - yu_grid
    dist_lo = yy - yl_grid
    skin_env = np.exp(-(((xx - cx) / (265.0 * S)) ** 2 + ((yy - cy) / (178.0 * S)) ** 2)) * lat_mask

    crease_off = -(24.0 + 18.0 * np.exp(-(u_clip * 1.1) ** 2)) * S - 5.0 * S * u_clip
    dome_hl = np.exp(-(((dist_up - crease_off * 0.48) / (10.5 * S)) ** 2)) * skin_env * 0.30
    brow_bone_hl = np.exp(-(((dist_up + 50.0 * S) / (16.0 * S)) ** 2)) * skin_env * 0.25
    cheek_hl = np.exp(-(((dist_lo - 20.0 * S) / (12.0 * S)) ** 2)) * skin_env * 0.22

    crease_mask = (np.abs(u_raw) < 0.96).astype(np.float32) * np.clip(1.0 - np.abs(u_raw) ** 4, 0.0, 1.0)
    crease_line = np.exp(-(((dist_up - crease_off) / (1.8 * S)) ** 2)) * crease_mask * 0.85
    lower_bag = np.exp(-(((dist_lo - (14.0 * S * np.power(np.maximum(0.0, 1.0 - u_clip ** 2), 0.75))) / (1.7 * S)) ** 2)) * crease_mask * 0.42

    skin_tone = np.where(~aperture, np.clip(dome_hl + brow_bone_hl + cheek_hl + crease_line + lower_bag, 0.0, 1.0), 0.0)
    stipple = 0.60 + 0.40 * rng.random((h, w)).astype(np.float32)
    lids += skin_tone * stipple

    # Upper & lower crisp lid borders + tear duct
    us = np.linspace(-1.0, 1.0, 420)
    xs = cx + us * half_w
    yu = y_up_fn(us)
    yl = y_lo_fn(us)
    cv2.polylines(lids, [np.stack([xs, yu], 1).astype(np.int32)], False, 0.96, 3 * S, cv2.LINE_AA)
    cv2.polylines(lids, [np.stack([xs[16:-16], yl[16:-16]], 1).astype(np.int32)], False, 0.48, 1 * S, cv2.LINE_AA)
    cv2.polylines(lids, [np.stack([xs[12:-12], yl[12:-12] + 4.5 * S], 1).astype(np.int32)], False, 0.82, 2 * S, cv2.LINE_AA)

    car = np.array([
        [cx - half_w - 6 * S, cy + 5 * S],
        [cx - half_w + 10 * S, cy - 1 * S],
        [cx - half_w + 22 * S, cy + 7 * S],
        [cx - half_w + 10 * S, cy + 14 * S],
    ], np.int32)
    cv2.polylines(lids, [car], False, 0.72, 2, cv2.LINE_AA)

    # Clustered natural S-curved eyelashes
    for c_i in range(34):
        base_u = -0.82 + (c_i / 33.0) * 1.74
        sub = 3 if -0.55 < base_u < 0.85 else 2
        fx = (36.0 * S) * (base_u + 0.34) + rng.uniform(-5, 5) * S
        tlen = (34.0 + 34.0 * np.sin(np.clip((base_u + 0.84) / 1.76, 0.0, 1.0) * np.pi * 0.78) + rng.uniform(-4, 6)) * S
        for _ in range(sub):
            u = base_u + rng.uniform(-0.015, 0.015)
            bx = cx + u * half_w
            by = float(y_up_fn(np.array([u]))[0])
            pts = bezier_quad(
                np.array([bx, by]),
                np.array([bx + fx * 0.34, by + 3.5 * S - tlen * 0.18]),
                np.array([bx + fx + rng.uniform(-3, 3) * S, by - tlen]),
                16,
            )
            for j in range(len(pts) - 1):
                frac = j / len(pts)
                a = float(0.95 * (1.0 - 0.62 * (frac ** 1.3)))
                cv2.line(lids, tuple(pts[j].astype(int)), tuple(pts[j + 1].astype(int)), a, 2 if frac < 0.45 else 1, cv2.LINE_AA)

    for c_i in range(24):
        base_u = -0.72 + (c_i / 23.0) * 1.54
        for _ in range(2):
            u = base_u + rng.uniform(-0.014, 0.014)
            bx = cx + u * half_w
            by = float(y_lo_fn(np.array([u]))[0]) + 4.0 * S
            tlen = (16.0 + 16.0 * np.sin((c_i / 24.0) * np.pi) + rng.uniform(-2, 4)) * S
            fx = (20.0 * S) * (u + 0.12)
            pts = bezier_quad(
                np.array([bx, by]),
                np.array([bx + fx * 0.45, by + tlen * 0.45]),
                np.array([bx + fx, by + tlen]),
                12,
            )
            for j in range(len(pts) - 1):
                a = float(0.72 * (1.0 - 0.65 * (j / len(pts))))
                cv2.line(lids, tuple(pts[j].astype(int)), tuple(pts[j + 1].astype(int)), a, 1, cv2.LINE_AA)

    # Organic layered eyebrow hairs
    brow = np.zeros((h, w), dtype=np.float32)
    for _ in range(380):
        u = rng.uniform(-1.18, 1.18)
        bx = cx + u * half_w * 1.08
        arch = -152.0 - 42.0 * np.cos((u - 0.14) * 1.55) + 42.0 * (u ** 2)
        thick_band = 13.0 * np.clip(1.0 - max(0.0, u - 0.15) * 0.62, 0.30, 1.0)
        by = cy + (arch + rng.normal(0.0, thick_band * 0.48)) * S
        ang = -1.25 + 1.05 * float(smooth((u + 1.15) / 2.3))
        hlen = (18.0 + 10.0 * rng.random()) * np.clip(1.0 - abs(u) * 0.25, 0.5, 1.0) * S
        pts = bezier_quad(
            np.array([bx, by]),
            np.array([bx + np.cos(ang) * hlen * 0.5, by + np.sin(ang) * hlen * 0.5]),
            np.array([bx + np.cos(ang + 0.18) * hlen, by + np.sin(ang + 0.18) * hlen]),
            8,
        )
        env = float(np.clip(1.0 - (abs(u) / 1.24) ** 2.6, 0.1, 0.92))
        cv2.polylines(brow, [pts.astype(np.int32)], False, env * 0.82, 1, cv2.LINE_AA)
    lids = np.clip(lids + brow, 0.0, 1.0)

    # High-res iris stroma mask centered at (EYE_CX, EYE_CY) for smooth gaze shifting
    dx_i = xx - cx
    dy_i = yy - cy
    rr = np.hypot(dx_i, dy_i)
    th = np.arctan2(dy_i, dx_i)
    wave_ang = th + 0.04 * np.sin(rr / (9.0 * S) + th * 5.0)
    fib = (
        0.48
        + 0.22 * np.cos(wave_ang * 37.0 + 0.3)
        + 0.14 * np.sin(wave_ang * 79.0 + 1.7)
        + 0.10 * np.cos(wave_ang * 131.0 - 0.9)
        + 0.06 * np.sin(wave_ang * 211.0 + 2.1)
    )
    r_ir, r_pu = R_IRIS * S, R_PUPIL * S
    nr = np.clip((rr - r_pu) / max(1.0, r_ir - r_pu), 0.0, 1.0)
    coll_r = 0.28 + 0.055 * np.sin(th * 19.0 + 0.4) + 0.03 * np.cos(th * 41.0)
    coll_glow = np.exp(-(((nr - coll_r) / 0.11) ** 2)) * 0.48
    pup_ring = np.exp(-(((nr - 0.04) / 0.05) ** 2)) * 0.35
    limbal = 1.0 - 0.65 * np.clip((nr - 0.80) / 0.20, 0.0, 1.0)
    limbal_rim = np.exp(-(((nr - 0.96) / 0.035) ** 2)) * 0.42
    iris = np.where((rr >= r_pu) & (rr <= r_ir), np.clip((0.30 + 0.70 * fib + coll_glow + pup_ring) * limbal + limbal_rim, 0.0, 1.0), 0.0)

    lids_lo = np.clip(cv2.resize(lids, (W, H), interpolation=cv2.INTER_AREA), 0.0, 1.0)
    iris_lo = np.clip(cv2.resize(iris, (W, H), interpolation=cv2.INTER_AREA), 0.0, 1.0)
    return lids_lo, iris_lo


def gaze_at(t):
    """Smooth realistic eye gaze sweep + natural blink, locking straight before zoom."""
    if t < 1.85:
        return 0.0, 0.0, 1.0, 1.0
    if t < 2.75:
        p = float(ease((t - 1.85) / 0.58))
        return -58.0 * p, -5.0 * p, 1.0, 1.0
    if t < 3.70:
        p = float(ease((t - 2.75) / 0.62))
        blink = 1.0 - 0.82 * float(np.exp(-((t - 3.16) / 0.085) ** 2))
        return -58.0 + 114.0 * p, -5.0 - 11.0 * p, blink, 1.0
    if t < 4.50:
        p = float(ease((t - 3.70) / 0.55))
        return 56.0 - 86.0 * p, -16.0 + 28.0 * p, 1.0, 1.0
    if t < 5.25:
        p = float(ease((t - 4.50) / 0.52))
        return -30.0 * (1.0 - p), 12.0 * (1.0 - p), 1.0, 1.0 + 0.30 * p
    p_d = float(smooth((t - 5.25) / 1.4))
    return 0.0, 0.0, 1.0, 1.30 + 1.25 * p_d


class EyeHorizon:
    def __init__(self, seed=7):
        rng = np.random.default_rng(seed)

        # 1. Engraved Eye Layers & 15,000 Eye Particle Cloud
        self.lids_map, self.iris_base = build_engraved_eye()
        y_up_fn, y_lo_fn = lid_curves(1.0, EYE_CX, EYE_CY)
        self.y_up_fn, self.y_lo_fn = y_up_fn, y_lo_fn

        self.x1d = np.arange(W, dtype=np.float32)
        self.y1d = np.arange(H, dtype=np.float32)
        self.yy, self.xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.u_grid = np.clip((self.xx - EYE_CX) / EYE_HALF_W, -1.0, 1.0)
        self.yu_base = y_up_fn(self.u_grid)
        self.yl_base = y_lo_fn(self.u_grid)

        # Combined reference eye intensity at rest for particle sampling
        eye_comb = np.clip(self.lids_map + self.iris_base * 0.95, 0.0, 1.0)
        self.eye_pts = sample_targets(eye_comb, N, rng, power=1.7, thresh=0.14)
        self.eye_col = eye_gradient(self.eye_pts[:, 1])

        # Identify which eye particles belong to the mobile iris disk
        r_e = np.hypot(self.eye_pts[:, 0] - EYE_CX, self.eye_pts[:, 1] - EYE_CY)
        self.eye_is_iris = r_e <= R_IRIS + 2.0

        # Initial cosmic swirl offsets for clean Frame-0 materialization
        ang0 = np.arctan2(self.eye_pts[:, 1] - EYE_CY, self.eye_pts[:, 0] - EYE_CX) + rng.uniform(-1.3, 1.3, N)
        rad0 = r_e + rng.uniform(80.0, 320.0, N)
        self.eye_start = np.stack([EYE_CX + rad0 * np.cos(ang0), EYE_CY + rad0 * np.sin(ang0)], 1).astype(np.float32)

        # 2. Space Horizon Layers (horizon.png) & 15,000 Space Particle Cloud
        self.spc_lines = load_lines(HORIZON_IMG)[..., None]
        self.spc_core = (self.spc_lines ** 1.8) * np.float32(62.0)
        self.spc_dst = sample_targets(self.spc_lines[..., 0], N, rng, power=2.0, thresh=0.25)
        self.spc_col = space_gradient(self.spc_dst[:, 1])

        dist_p = np.hypot(self.xx - PX, self.yy - PY)
        self.planet_mask = np.clip((PR - dist_p) / 14.0, 0.0, 1.0)[..., None]
        self.sky_mask = (np.clip((455.0 - self.yy) / 45.0, 0.0, 1.0) * np.clip((dist_p - PR) / 25.0, 0.0, 1.0))[..., None]
        self.grad_spc_y = space_gradient(np.arange(H, dtype=np.float32))[:, None, :]

        # Warp-tunnel streaks when diving inside dark pupil (hidden outside eye)
        M_warp = 420
        wang = rng.uniform(0.0, 2.0 * np.pi, M_warp).astype(np.float32)
        wrad = np.power(rng.uniform(0.14, 1.0, M_warp), 0.72).astype(np.float32)
        self.warp_dir = np.stack([wrad * np.cos(wang) * 460.0, wrad * np.sin(wang) * 350.0], 1).astype(np.float32)
        self.warp_z0 = rng.uniform(0.08, 1.0, M_warp).astype(np.float32)
        self.warp_warm = rng.random(M_warp) < 0.35

        # Orbiting icy ring grains around the gas giant
        M = 280
        self.ring_th = rng.uniform(0, 2 * np.pi, M).astype(np.float32)
        self.ring_a = rng.uniform(240.0, 392.0, M).astype(np.float32)
        self.ring_w = rng.uniform(0.28, 0.56, M).astype(np.float32)
        self.ring_ph = rng.uniform(0, 2 * np.pi, M).astype(np.float32)

        self.meteors = [
            (720, 48, 0.0, 2.3, 180.0),
            (380, 22, 0.75, 2.1, 165.0),
            (920, 130, 1.45, 2.4, 195.0),
            (540, 35, 2.05, 1.9, 150.0),
            (260, 70, 2.55, 2.2, 160.0),
        ]
        K = 75
        self.dust_x = rng.uniform(90, 410, K).astype(np.float32)
        self.dust_y0 = rng.uniform(430, 680, K).astype(np.float32)
        self.dust_sp = rng.uniform(14.0, 32.0, K).astype(np.float32)
        self.dust_ph = rng.uniform(0, 2 * np.pi, K).astype(np.float32)

        # Transition 3D sphere vortex inside the dark eye
        self.ball = sphere(N)[rng.permutation(N)]
        self.ball *= (1.0 + rng.normal(0.0, 0.07, N).astype(np.float32))[:, None]
        self.delay = (self.spc_dst[:, 0] / W) * 1.1 + rng.random(N) * 0.40
        self.swirl = rng.normal(0.0, 68.0, N).astype(np.float32)
        self.center = np.array([W * 0.52, H * 0.49], np.float32)
        self.R = 195.0
        self.ones = np.ones(N, np.float32)
        self.white = np.full((N, 3), 255, np.float32)
        self.bcol = self.white * 0.42 + self.spc_col * 0.58

        g = np.zeros((H, W), np.float32)
        cv2.circle(g, (int(self.center[0]), int(self.center[1])), 18, 1.0, -1)
        self.orb_glow = cv2.GaussianBlur(g, (0, 0), 24)[..., None] * 8.5 * ORB

        self.cv = np.zeros((H, W, 3), np.float32)
        self.small = np.zeros((H // 2, W // 2, 3), np.float32)
        self.glow = np.zeros((H, W, 3), np.float32)

    def ball_pos(self, t, grow=1.0):
        a, tilt = t * 1.85, 0.36
        p = self.ball
        x = p[:, 0] * np.cos(a) + p[:, 2] * np.sin(a)
        z = -p[:, 0] * np.sin(a) + p[:, 2] * np.cos(a)
        y = p[:, 1] * np.cos(tilt) - z * np.sin(tilt)
        z = p[:, 1] * np.sin(tilt) + z * np.cos(tilt)
        xy = self.center + np.stack([x, y], 1) * self.R * grow
        depth = (z + 1.6) / 2.6
        return xy, depth

    def draw_engraved_eye(self, t, gx, gy, blink, dilate, zoom, core_alpha):
        """Render crisp animated eye contours, shifted iris, pitch-black pupil, and 15,000 particles."""
        self.cv.fill(0)

        # Lid curves with blink interpolation
        mid_y = 0.5 * (self.yu_base + self.yl_base)
        hh = 0.5 * (self.yl_base - self.yu_base) * blink
        yu_b = mid_y - hh
        yl_b = mid_y + hh
        ap = (np.abs(self.xx - EYE_CX) <= EYE_HALF_W) & (self.yy >= yu_b) & (self.yy <= yl_b)

        # Shift iris layer by (gx, gy) and adjust pupil radius during zoom-in dilation
        dx = self.xx - (EYE_CX + gx)
        dy = self.yy - (EYE_CY + gy)
        r = np.hypot(dx, dy)
        r_pu = R_PUPIL * dilate

        # Sample iris texture radially scaled outside dilated pupil
        if abs(gx) > 0.1 or abs(gy) > 0.1:
            M = np.float32([[1.0, 0.0, gx], [0.0, 1.0, gy]])
            iris_shifted = cv2.warpAffine(self.iris_base, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0.0)
        else:
            iris_shifted = self.iris_base

        lid_shadow = np.clip((self.yy - yu_b) / 18.0, 0.30, 1.0)
        corner_sh = np.clip(1.0 - ((self.xx - EYE_CX) / 242.0) ** 2, 0.12, 1.0)

        # Sclera subtle pearl glow + completely PITCH-BLACK pupil (r < r_pu)!
        sclera = np.where(ap & (r > R_IRIS), 0.24 * lid_shadow * corner_sh, 0.0)
        iris_vis = np.where(ap & (r >= r_pu) & (r <= R_IRIS + 1.0), iris_shifted * lid_shadow, 0.0)

        # Crisp corneal catchlights (fade cleanly as camera enters pupil at 5.4s)
        g_fade = max(0.0, 1.0 - float(smooth((t - 5.35) / 0.65)))
        g1 = np.exp(-(((dx + 24.0) / 10.0) ** 2 + ((dy + 22.0) / 8.0) ** 2)) * 1.15
        g2 = np.exp(-(((dx - 20.0) / 5.5) ** 2 + ((dy - 17.0) / 5.5) ** 2)) * 0.45
        glint = np.where(ap & (r < R_IRIS * 0.94), (g1 + g2) * g_fade, 0.0)

        # Compose rest-space eye art, then warp by perspective zoom if camera dives in
        bgr_rest = np.zeros((H, W, 3), dtype=np.float32)
        if blink < 0.999:
            # Squeeze eyelids smoothly toward mid_y during micro-blink
            src_y = np.where(ap, self.yy, mid_y + (self.yy - mid_y) / max(0.25, 0.45 + 0.55 * blink))
            map_x = self.xx.astype(np.float32)
            map_y = np.clip(src_y, 0, H - 1).astype(np.float32)
            lids_warped = cv2.remap(self.lids_map, map_x, map_y, cv2.INTER_LINEAR, borderValue=0.0)
        else:
            lids_warped = self.lids_map

        bgr_rest[..., 2] = lids_warped * 242.0 + iris_vis * 255.0 + sclera * 238.0 + glint * 255.0
        bgr_rest[..., 1] = lids_warped * 178.0 + iris_vis * 168.0 + sclera * 222.0 + glint * 252.0
        bgr_rest[..., 0] = lids_warped * 124.0 + iris_vis * 76.0 + sclera * 208.0 + glint * 255.0

        # Ensure pitch-black circular pupil hole has ZERO leak inside
        bgr_rest[r < r_pu] = 0.0

        if zoom > 1.001:
            M_z = cv2.getRotationMatrix2D((EYE_CX, EYE_CY), 0.0, zoom)
            bgr_rest = cv2.warpAffine(bgr_rest, M_z, (W, H), flags=cv2.INTER_LINEAR, borderValue=0.0)

        if core_alpha > 0.005:
            self.cv += bgr_rest * core_alpha

        # 15,000 floating glowing eye particles overlay (coalescing 0->1.5s & breaking outward >= 5.35s)
        assemble = ease(t / 1.50)
        shatter = float(smooth((t - 5.35) / 1.65))
        if assemble < 1.0 or shatter > 0.0 or core_alpha < 0.95:
            pts = self.eye_start * (1.0 - assemble) + self.eye_pts * assemble
        else:
            pts = self.eye_pts.copy()

        # Subtle alive jitter
        pts = pts + np.stack([
            np.sin(t * 2.2 + self.swirl) * 1.1,
            np.cos(t * 1.9 + self.swirl) * 1.1,
        ], 1).astype(np.float32) * (0.4 + 0.6 * (1.0 - float(assemble)))

        # Shift iris particles with eye gaze & mask behind eyelids
        if abs(gx) > 0.01 or abs(gy) > 0.01:
            pts[self.eye_is_iris, 0] += gx * float(assemble)
            pts[self.eye_is_iris, 1] += gy * float(assemble)

        # Hide interior iris particles when inside expanded pitch-black pupil
        r_pt = np.hypot(pts[:, 0] - (EYE_CX + gx), pts[:, 1] - (EYE_CY + gy))
        iris_pt_vis = (~self.eye_is_iris) | (r_pt >= r_pu - 1.5)

        # Apply zoom perspective push during pupil dive
        if zoom > 1.001:
            rel_x = pts[:, 0] - EYE_CX
            rel_y = pts[:, 1] - EYE_CY
            pts[:, 0] = EYE_CX + rel_x * zoom * (1.0 + 0.35 * shatter)
            pts[:, 1] = EYE_CY + rel_y * zoom * (1.0 + 0.35 * shatter)

        # Particle weight blends strongly at assembly (0..1.7s) & shatter-dive (5.3..6.9s),
        # softly simmering across the engraved core during gaze stage (1.7..5.3s)
        fade_in_pts = 1.45 * (1.0 - float(smooth((t - 1.45) / 0.55))) + 0.32
        fade_dive = 1.0 - float(smooth((t - 6.35) / 0.60))
        if shatter > 0.01:
            fade_in_pts = max(fade_in_pts, 1.35 * shatter)
        p_alpha = np.where(iris_pt_vis, 1.0, 0.0).astype(np.float32) * (fade_in_pts * fade_dive)
        splat(self.cv, pts, self.eye_col, p_alpha)
        cv2.GaussianBlur(self.cv, (0, 0), 0.6, dst=self.cv)

    def draw_horizon_art(self, reveal=1.0, t_live=0.0):
        band, pos = 180.0, reveal * (W + 180.0)
        x = self.x1d[None, :, None]
        mask = np.clip((pos - x) / band, 0.0, 1.0)
        edge = np.exp(-((pos - band * 0.5 - x) / 22.0) ** 2)

        wave = 1.0
        if t_live > 0.0:
            neb_w = 0.22 * np.sin(self.x1d[None, :] * 0.016 - t_live * 2.5 + self.y1d[:, None] * 0.018)
            plt_w = 0.16 * np.sin(self.x1d[None, :] * 0.022 + self.y1d[:, None] * 0.03 - t_live * 3.2)
            mod = 1.0 + neb_w[..., None] * self.sky_mask + plt_w[..., None] * self.planet_mask
            wave = np.clip(mod, 0.72, 1.32)

        row = (self.grad_spc_y * mask * 0.95 + 255.0 * edge * 0.85) * wave
        np.multiply(self.spc_lines, row, out=self.cv)
        self.cv += self.spc_core * (mask * wave)

    def draw_live_cosmos(self, t, alpha_scale=1.0):
        th = self.ring_th + t * self.ring_w
        lx = self.ring_a * np.cos(th)
        ly = self.ring_a * 0.245 * np.sin(th)
        ct, st = np.cos(RING_TILT), np.sin(RING_TILT)
        rx = PX + lx * ct - ly * st
        ry = PY + lx * st + ly * ct

        behind_planet = (np.sin(th) < 0) & (np.hypot(rx - PX, ry - PY) < PR - 4.0)
        behind_horizon = ry > 505.0
        vis = ~(behind_planet | behind_horizon)
        if np.any(vis):
            pts = np.stack([rx[vis], ry[vis]], 1).astype(np.float32)
            col = space_gradient(pts[:, 1]) * 0.6 + 255.0 * 0.4
            tw = (0.55 + 0.45 * np.sin(t * 5.0 + self.ring_ph[vis])) * alpha_scale * 1.45
            splat(self.cv, pts, col, tw)

        dx, dy = -0.78, 0.62
        for sx0, sy0, offset, period, length in self.meteors:
            u = ((t - 9.0 + offset) % period) / period
            if u < 0.75:
                prog = u / 0.75
                fade = float(np.sin(np.pi * prog)) * alpha_scale
                hx = sx0 + dx * prog * 260.0
                hy = sy0 + dy * prog * 260.0
                for k in range(17):
                    f0, f1 = k / 17.0, (k + 1) / 17.0
                    p0 = (hx - dx * f0 * (length * 0.45), hy - dy * f0 * (length * 0.45))
                    p1 = (hx - dx * f1 * (length * 0.45), hy - dy * f1 * (length * 0.45))
                    if p0[1] < 475 and np.hypot(p0[0] - PX, p0[1] - PY) > PR + 8.0:
                        bri = ((1.0 - f0) ** 1.7) * fade
                        c = (255.0 * bri, 245.0 * bri, 200.0 * bri)
                        cv2.line(self.cv, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])),
                                 c, 2 if k < 4 else 1, cv2.LINE_AA)
                if hy < 475 and np.hypot(hx - PX, hy - PY) > PR + 8.0:
                    cv2.circle(self.cv, (int(hx), int(hy)), 2, (255.0 * fade, 255.0 * fade, 230.0 * fade), -1, cv2.LINE_AA)

        dy_cur = self.dust_y0 - ((t * self.dust_sp) % 145.0)
        dx_cur = self.dust_x + np.sin(t * 2.2 + self.dust_ph) * 7.0
        rise_u = (self.dust_y0 - dy_cur) / 145.0
        d_alpha = np.sin(np.pi * rise_u) * alpha_scale * 1.15
        d_pts = np.stack([dx_cur, dy_cur], 1).astype(np.float32)
        d_col = space_gradient(dy_cur) * 0.55 + 255.0 * 0.45
        splat(self.cv, d_pts, d_col, d_alpha.astype(np.float32))

    def frame(self, t):
        cv = self.cv
        ones, bcol = self.ones, self.bcol
        gx, gy, blink, dilate = gaze_at(t)

        # Stage 1 & 2 & 3a (0.00 -> 6.85): Eye materializes, gazes around, then dives into pitch-black pupil
        if t < 6.85:
            if t < 5.25:
                zoom = 1.0
                core_a = float(smooth((t - 0.85) / 0.75))
            else:
                p_z = float(ease((t - 5.25) / 1.60))
                zoom = float(np.exp(p_z * np.log(14.0)))
                core_a = max(0.0, 1.0 - float(smooth((t - 5.95) / 0.75)))
            self.draw_engraved_eye(t, gx, gy, blink, dilate, zoom, core_a)

            # Star-warp tunnel streaks inside dilated pitch-black pupil (> 5.75s)
            if t > 5.75:
                w_a = float(np.sin(np.clip((t - 5.75) / 1.45, 0.0, 1.0) * np.pi * 0.85))
                z_cur = np.maximum(0.08, (self.warp_z0 - (t - 5.75) * 1.15) % 1.0)
                z_prev = np.minimum(1.0, z_cur + 0.14)
                p_cur = (0.28 / z_cur)[:, None]
                p_prv = (0.28 / z_prev)[:, None]
                x1 = EYE_CX + self.warp_dir[:, 0] * p_cur[:, 0]
                y1 = EYE_CY + self.warp_dir[:, 1] * p_cur[:, 0]
                x0 = EYE_CX + self.warp_dir[:, 0] * p_prv[:, 0]
                y0 = EYE_CY + self.warp_dir[:, 1] * p_prv[:, 0]
                bri = w_a * np.clip((1.0 - z_cur) * 1.25, 0.15, 1.0)
                r_lim = R_PUPIL * dilate * zoom * 0.90
                in_p = (np.hypot(x1 - EYE_CX, y1 - EYE_CY) < r_lim) & (np.hypot(x0 - EYE_CX, y0 - EYE_CY) < r_lim)
                for j in np.nonzero(in_p)[0]:
                    b = float(bri[j])
                    c = (255.0 * b, 220.0 * b, 150.0 * b) if not self.warp_warm[j] else (130.0 * b, 195.0 * b, 255.0 * b)
                    cv2.line(cv, (int(x0[j]), int(y0[j])), (int(x1[j]), int(y1[j])), c, 1, cv2.LINE_AA)

        # Stage 3b (6.85 -> 8.15): Deep inside the eye's pitch blackness, particles coalesce into cosmic vortex
        elif t < 8.15:
            cv.fill(0)
            p_in = float(ease((t - 6.85) / 1.30))
            grow = 0.12 + 0.88 * p_in
            xy, d = self.ball_pos(t, grow=grow)
            alpha = d * d * 1.55 * (0.25 + 0.75 * smooth((t - 6.85) / 0.60))
            splat(cv, xy, self.bcol, alpha)
            cv2.GaussianBlur(cv, (0, 0), 0.6, dst=cv)

            orb_k = float(np.exp(-((t - 7.75) / 0.45) ** 2))
            if orb_k > 0.01:
                cv += self.orb_glow * orb_k

        # Stage 4a (8.15 -> 10.10): Cosmic vortex unfurls into 15,000 particles of ringed space horizon
        elif t < 10.10:
            cv.fill(0)
            xy0, d = self.ball_pos(8.15, grow=1.0)
            u = ease((t - 8.15 - self.delay * 0.58) / 1.25)
            mx = u[:, None]
            dx = self.spc_dst[:, 0] - xy0[:, 0]
            dy = self.spc_dst[:, 1] - xy0[:, 1]
            side = np.stack([-dy, dx], 1)
            side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-6
            arc = np.sin(np.pi * u)[:, None] * self.swirl[:, None] * side
            xy = xy0 * (1.0 - mx) + self.spc_dst * mx + arc
            col = bcol * (1.0 - mx) + self.spc_col * mx
            splat(cv, xy, col, ones * (d * d * (1.0 - u) + u) * 1.55)
            cv2.GaussianBlur(cv, (0, 0), 0.6, dst=cv)

        # Stage 4b (10.10 -> 14.0): Full living ringed planet horizon emerges with sweep, icy ring dust & meteors
        else:
            reveal = (t - 10.10) / 1.75
            fade = max(0.0, 1.0 - float(ease(reveal)))
            if fade > 0.01:
                cv.fill(0)
                twinkle = 0.6 + 0.4 * np.sin(t * 6.0 + self.swirl)
                splat(cv, self.spc_dst, self.spc_col, ones * fade * twinkle * 1.45)
                cv2.GaussianBlur(cv, (0, 0), 0.6, dst=cv)
                parts = cv.copy()
                self.draw_horizon_art(reveal, t_live=t)
                cv += parts
            else:
                self.draw_horizon_art(reveal, t_live=t)

            live_alpha = float(ease((t - 10.30) / 1.10))
            if live_alpha > 0.01:
                self.draw_live_cosmos(t, live_alpha)

        cv2.resize(cv, (W // 2, H // 2), dst=self.small, interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(self.small, (0, 0), 3.5, dst=self.small)
        cv2.resize(self.small, (W, H), dst=self.glow, interpolation=cv2.INTER_LINEAR)
        k = 0.28 if t < 5.25 and t > 1.50 else (0.72 - 0.44 * float(ease((t - 10.10) / 1.80)) if t >= 10.10 else 0.72)
        cv2.addWeighted(cv, 1.0, self.glow, k, 0.0, dst=cv)
        return cv2.convertScaleAbs(cv)

    def frames(self):
        for i in range(int(DURATION * FPS)):
            yield self.frame(i / FPS)


def save_mp4(path="out/eye.mp4"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", path,
    ], stdin=subprocess.PIPE)
    scene = EyeHorizon()
    for f in scene.frames():
        ff.stdin.write(f.tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"Saved {path} (exit {ff.returncode})")


def show_live():
    scene = EyeHorizon()
    t0 = time.perf_counter()
    for i, f in enumerate(scene.frames()):
        cv2.imshow("eye", f)
        ms = max(1, int((t0 + (i + 1) / FPS - time.perf_counter()) * 1000))
        if cv2.waitKey(ms) == 27:
            break
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Eye -> Space Horizon particle animation.")
    parser.add_argument("--save", action="store_true", help="Write out/eye.mp4.")
    args = parser.parse_args()
    if args.save:
        save_mp4()
    else:
        show_live()


if __name__ == "__main__":
    main()
