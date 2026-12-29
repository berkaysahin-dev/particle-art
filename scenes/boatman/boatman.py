"""
 Star River Boatman  -  made of 19,000 particles
 pip install numpy opencv-python
 python boatman.py            (live window)
 python boatman.py --save     (writes out/boatman.mp4)
"""
import argparse
import os
import subprocess
import time

import cv2
import numpy as np

W, H = 900, 1200
FPS = 60
DURATION = 14.0
N = 19000
IMAGE = "boatman.jpg"

# Key landmarks on the 900x1200 canvas
MX, MY = 450.0, 290.0          # Ringed crescent moon center
RX, RY = 450.0, 315.0          # Elliptical ring plane center
RING_TILT = np.deg2rad(-23.0)  # Tilted cosmic ring angle
LX, LY = 388.0, 735.0          # Ferryman's glowing lantern center

# BGR palette: luminous ice-cyan -> electric sapphire -> cosmic violet
TOP = np.array([250, 255, 160], np.float32)
MID = np.array([255, 184, 72], np.float32)
BOT = np.array([255, 102, 194], np.float32)
PEARL = np.array([255, 252, 232], np.float32)
LANTERN_COL = np.array([255, 245, 140], np.float32)


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return np.where(t < 0.5, 4.0 * t ** 3, 1.0 - (-2.0 * t + 2.0) ** 3 / 2.0)


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gradient(y):
    t = np.clip(y / H, 0.0, 1.0)[..., None]
    a = np.clip(t * 2.0, 0.0, 1.0)
    b = np.clip(t * 2.0 - 1.0, 0.0, 1.0)
    return TOP * (1.0 - a) + MID * a * (1.0 - b) + BOT * b


def load_artwork(path):
    """Load the luminous dark-ground cosmic engraving as a single unified plate (zero cutouts)."""
    here = os.path.dirname(os.path.abspath(__file__))
    full = path if os.path.isabs(path) else os.path.join(here, path)
    bgr = cv2.imdecode(np.fromfile(full, np.uint8), cv2.IMREAD_COLOR)
    s = min((W - 12) / bgr.shape[1], (H - 12) / bgr.shape[0])
    nw, nh = int(round(bgr.shape[1] * s)), int(round(bgr.shape[0] * s))
    bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)

    canvas_bgr = np.zeros((H, W, 3), np.float32)
    oy, ox = (H - nh) // 2, (W - nw) // 2
    canvas_bgr[oy:oy + nh, ox:ox + nw] = bgr

    # Extract crisp stippled line luminance while suppressing faint JPEG background haze
    lum = np.max(canvas_bgr, axis=2) / 255.0
    avg = cv2.GaussianBlur(lum, (0, 0), 3.0)
    lines = np.clip(lum * 1.18 - avg * 0.22, 0.0, 1.0)
    lines = np.clip((lines - 0.055) / 0.945, 0.0, 1.0) ** 0.92

    # Clean dark-suppressed RGB plate preserving the original cyan-sapphire-violet tint
    clean_mask = smooth(np.clip((lum - 0.045) / 0.14, 0.0, 1.0))[..., None]
    plate = canvas_bgr * clean_mask
    return lines, plate


def sample_targets(lines, plate, n, rng):
    ys, xs = np.nonzero(lines > 0.16)
    w = lines[ys, xs] ** 1.65
    idx = rng.choice(len(xs), n, p=w / w.sum())
    pts = np.stack([xs[idx], ys[idx]], 1).astype(np.float32)
    # Blend each particle's true sampled plate color with the luminous gradient for rich vibrance
    raw_c = plate[ys[idx], xs[idx]]
    grad_c = gradient(pts[:, 1])
    norm_raw = raw_c / np.maximum(np.max(raw_c, axis=1, keepdims=True), 1.0) * 255.0
    col = norm_raw * 0.68 + grad_c * 0.32
    return pts, col.astype(np.float32)


def eval_polyline(waypoints, u):
    """Evaluate smooth piecewise-linear / cubic-smoothed curve along waypoints for u in [0, 1]."""
    pts = np.asarray(waypoints, dtype=np.float32)
    seg = np.diff(pts, axis=0)
    lens = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    cum /= cum[-1]
    x = np.interp(u, cum, pts[:, 0])
    y = np.interp(u, cum, pts[:, 1])
    return x.astype(np.float32), y.astype(np.float32)


def splat(canvas, pts, col, alpha):
    x = pts[:, 0].astype(np.int32)
    y = pts[:, 1].astype(np.int32)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (alpha > 0)
    idx = y[ok] * W + x[ok]
    vals = col[ok] * alpha[ok, None]
    flat = canvas.reshape(-1, 3)
    for c in range(3):
        flat[:, c] += np.bincount(idx, weights=vals[:, c], minlength=W * H)


class Boatman:
    def __init__(self, path=IMAGE, seed=21):
        rng = np.random.default_rng(seed)
        self.lines, self.plate = load_artwork(path)
        self.core = (self.lines ** 2.1) * np.float32(36.0)

        self.yy, self.xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.grad_y = gradient(np.arange(H, dtype=np.float32))[:, None, :]

        # Smooth spatial wave masks for living shimmer along moon rings, river, and waterfall (zero seam edges!)
        ct, st = np.cos(-RING_TILT), np.sin(-RING_TILT)
        rx = (self.xx - RX) * ct - (self.yy - RY) * st
        ry = (self.xx - RX) * st + (self.yy - RY) * ct
        self.ring_r = np.hypot(rx / 355.0, ry / 92.0)
        self.ring_th = np.arctan2(ry / 92.0, rx / 355.0)
        self.ring_mask = smooth(np.clip((1.18 - self.ring_r) / 0.25, 0.0, 1.0)) * smooth(np.clip((self.ring_r - 0.56) / 0.16, 0.0, 1.0))

        self.river_mask = smooth(np.clip((self.yy - 470.0) / 85.0, 0.0, 1.0)) * smooth(np.clip((945.0 - self.yy) / 70.0, 0.0, 1.0))
        self.fall_mask = smooth(np.clip((self.yy - 890.0) / 60.0, 0.0, 1.0)) * smooth(np.clip((self.xx - 350.0) / 90.0, 0.0, 1.0))

        # Soft breathing optical glow centered exactly on the ferryman's lantern
        dl = np.hypot(self.xx - LX, self.yy - LY)
        self.lantern_glow = (
            np.exp(-((dl / 22.0) ** 2)) * 0.72
            + np.exp(-((dl / 88.0) ** 2)) * 0.24
        )[..., None] * LANTERN_COL

        # 19,000 target particles sampled across the unified engraving
        self.target, self.tcol = sample_targets(self.lines, self.plate, N, rng)

        pdx = self.target[:, 0] - MX
        pdy = self.target[:, 1] - MY
        self.pr = np.hypot(pdx, pdy).astype(np.float32)
        self.pth = np.arctan2(pdy, pdx).astype(np.float32)

        # Smooth staggered assembly (from moon & star-river) and dissolution (rising back to the moon)
        norm_y = np.clip(self.target[:, 1] / H, 0.0, 1.0)
        norm_r = np.clip(self.pr / 980.0, 0.0, 1.0)
        self.delay_in = (norm_r * 1.15 + rng.random(N) * 0.85).astype(np.float32)
        self.delay_out = ((1.0 - norm_y) * 1.05 + rng.random(N) * 0.80).astype(np.float32)
        self.swirl = rng.uniform(0.95, 2.25, N).astype(np.float32)
        self.phase = rng.uniform(0.0, 2.0 * np.pi, N).astype(np.float32)

        # 1. 420 Orbiting cosmic ring particles sweeping around the ringed crescent moon
        K_RING = 420
        self.rg_th0 = rng.uniform(0.0, 2.0 * np.pi, K_RING).astype(np.float32)
        self.rg_rad = rng.uniform(0.62, 1.06, K_RING).astype(np.float32)
        self.rg_sp = rng.uniform(0.26, 0.44, K_RING).astype(np.float32)
        self.rg_ph = rng.uniform(0.0, 2.0 * np.pi, K_RING).astype(np.float32)

        # 2. 560 Flowing Milky Way river current particles winding from the cosmic ring past the skiff to the waterfall!
        self.river_pts = [
            (725.0, 415.0), (630.0, 488.0), (470.0, 535.0), (295.0, 575.0),
            (375.0, 622.0), (575.0, 658.0), (648.0, 738.0), (595.0, 825.0),
            (555.0, 895.0), (618.0, 965.0),
        ]
        K_RIV = 560
        self.rv_u0 = rng.uniform(0.0, 1.0, K_RIV).astype(np.float32)
        self.rv_sp = rng.uniform(0.075, 0.145, K_RIV).astype(np.float32)
        self.rv_off = rng.normal(0.0, 34.0, K_RIV).astype(np.float32)
        self.rv_ph = rng.uniform(0.0, 2.0 * np.pi, K_RIV).astype(np.float32)

        # 3. 460 Cosmic waterfall cascade & rising stardust mist particles pouring over the cliff edge!
        K_FALL = 460
        self.fl_u0 = rng.uniform(0.0, 1.0, K_FALL).astype(np.float32)
        self.fl_sp = rng.uniform(0.24, 0.46, K_FALL).astype(np.float32)
        # Lip contour curving smoothly along the right/bottom waterfall edge
        self.fl_t = rng.uniform(0.0, 1.0, K_FALL).astype(np.float32)
        self.fl_x0 = (445.0 + self.fl_t * 320.0 + rng.normal(0.0, 14.0, K_FALL)).astype(np.float32)
        self.fl_y0 = (965.0 - 115.0 * np.sin(self.fl_t * np.pi * 0.85) + rng.normal(0.0, 12.0, K_FALL)).astype(np.float32)
        self.fl_drop = rng.uniform(175.0, 265.0, K_FALL).astype(np.float32)
        self.fl_drift = rng.normal(14.0, 16.0, K_FALL).astype(np.float32)
        self.fl_ph = rng.uniform(0.0, 2.0 * np.pi, K_FALL).astype(np.float32)

        # 4. 48 Lantern fireflies drifting upward off the boatman's glowing lantern
        K_LAN = 48
        self.ln_u0 = rng.uniform(0.0, 1.0, K_LAN).astype(np.float32)
        self.ln_sp = rng.uniform(0.14, 0.28, K_LAN).astype(np.float32)
        self.ln_sw = rng.normal(0.0, 26.0, K_LAN).astype(np.float32)
        self.ln_ph = rng.uniform(0.0, 2.0 * np.pi, K_LAN).astype(np.float32)

        # 5. Distant twinkling background stars
        K_ST = 120
        self.st_x = rng.uniform(15.0, W - 15.0, K_ST).astype(np.float32)
        self.st_y = rng.uniform(15.0, H - 15.0, K_ST).astype(np.float32)
        self.st_ph = rng.uniform(0.0, 2.0 * np.pi, K_ST).astype(np.float32)
        self.st_col = gradient(self.st_y) * 0.45 + PEARL * 0.55

        self.cv = np.zeros((H, W, 3), np.float32)
        self.small = np.zeros((H // 2, W // 2, 3), np.float32)
        self.glow = np.zeros((H, W, 3), np.float32)

    def draw_unified_art(self, t, reveal_in, reveal_out):
        """Render the unified cosmic engraving with living moon-ring, river, and waterfall shimmer waves."""
        # 1. Orbital light shimmer sweeping along the moon's tilted rings
        w_ring = 0.88 + 0.18 * np.sin(3.0 * self.ring_th - t * 2.4)
        # 2. Flowing current ripple moving smoothly down the winding Milky Way river
        w_riv = 0.88 + 0.18 * np.sin(self.yy * 0.045 - self.xx * 0.018 - t * 3.4)
        # 3. Falling streak shimmer cascading down the cosmic waterfall
        w_fall = 0.84 + 0.24 * np.sin(self.yy * 0.068 - t * 5.6 + np.sin(self.xx * 0.04) * 1.8)

        shimmer = (
            1.0
            + (w_ring - 1.0) * self.ring_mask
            + (w_riv - 1.0) * self.river_mask
            + (w_fall - 1.0) * self.fall_mask
        )

        # Sweeping vertical crystallization curtain during assembly (3.0s -> 5.4s)
        if reveal_in < 0.999:
            band = 240.0
            pos = reveal_in * (H + band)
            y = self.yy
            mask = np.clip((pos - y) / band, 0.0, 1.0)
            edge = np.exp(-((pos - band * 0.5 - y) / 26.0) ** 2)
            gain = mask * reveal_out
            self.cv += (self.plate * shimmer[..., None]) * (gain * 0.96)[..., None]
            self.cv += (self.lines * edge * reveal_out * 135.0)[..., None]
            self.cv += (self.core * gain)[..., None]
        else:
            gain = reveal_out
            self.cv += (self.plate * shimmer[..., None]) * (gain * 0.96) + (self.core * gain)[..., None]

    def draw_living_streams(self, t, alpha_scale=1.0):
        # 1. Orbiting stardust along the crescent moon's tilted elliptical rings
        th = self.rg_th0 + t * self.rg_sp
        lx = (365.0 * self.rg_rad) * np.cos(th)
        ly = (90.0 * self.rg_rad) * np.sin(th)
        ct, st = np.cos(RING_TILT), np.sin(RING_TILT)
        rx = RX + lx * ct - ly * st
        ry = RY + lx * st + ly * ct
        # Hide back-half particles passing directly behind the illuminated crescent arc
        dm = np.hypot(rx - MX, ry - MY)
        vis = np.where((ly < 0.0) & (dm < 175.0), 0.12, 1.0)
        ra = (0.48 + 0.52 * np.sin(t * 4.2 + self.rg_ph)) * vis * 1.15 * alpha_scale
        rpts = np.stack([rx, ry], 1).astype(np.float32)
        rcol = TOP * 0.65 + PEARL * 0.35
        splat(self.cv, rpts, np.tile(rcol, (len(rx), 1)), ra.astype(np.float32))

        # 2. Flowing luminous star-river currents winding from the ring past the boatman to the waterfall lip
        ru = (self.rv_u0 + t * self.rv_sp) % 1.0
        bx, by = eval_polyline(self.river_pts, ru)
        width_scale = 0.55 + 0.85 * np.sin(ru * np.pi)
        fx = bx + self.rv_off * width_scale + 12.0 * np.sin(t * 2.2 + self.rv_ph)
        fy = by + self.rv_off * 0.25 * width_scale
        r_life = np.sin(np.pi * ru) * (0.55 + 0.45 * np.sin(t * 4.5 + self.rv_ph)) * 1.25 * alpha_scale
        fpts = np.stack([fx, fy], 1).astype(np.float32)
        fcol = gradient(fy) * 0.72 + PEARL * 0.28
        splat(self.cv, fpts, fcol, r_life.astype(np.float32))

        # 3. Pouring cosmic waterfall cascades accelerating downward + misty spray blooming at the bottom
        fu = (self.fl_u0 + t * self.fl_sp) % 1.0
        wx = self.fl_x0 + self.fl_drift * (fu ** 1.3) + 6.0 * np.sin(fu * 8.0 + self.fl_ph)
        wy = self.fl_y0 + self.fl_drop * (fu ** 1.55)
        w_life = np.sin(np.pi * fu) * (0.55 + 0.45 * np.sin(t * 5.2 + self.fl_ph)) * 1.35 * alpha_scale
        wpts = np.stack([wx, wy], 1).astype(np.float32)
        mist_k = np.clip((fu - 0.55) / 0.45, 0.0, 1.0)[:, None]
        wcol = gradient(wy) * (1.0 - mist_k * 0.35) + BOT * (mist_k * 0.35)
        splat(self.cv, wpts, wcol, w_life.astype(np.float32))
        # Subtle upward-curling glowing waterfall mist motes near the base
        mx = wx + np.sin(t * 1.8 + self.fl_ph) * 24.0 * mist_k[:, 0]
        my = wy - 14.0 * (mist_k[:, 0] ** 2)
        splat(self.cv, np.stack([mx, my], 1).astype(np.float32), wcol * 0.75, (w_life * 0.45 * mist_k[:, 0]).astype(np.float32))

        # 4. Warm-cyan embers rising gracefully from the boatman's glowing lantern
        lu = (self.ln_u0 + t * self.ln_sp) % 1.0
        lx = LX + self.ln_sw * lu + 10.0 * np.sin(t * 2.4 + self.ln_ph) * lu
        ly = LY - 115.0 * (lu ** 1.15)
        la = np.sin(np.pi * lu) * (0.55 + 0.45 * np.sin(t * 5.0 + self.ln_ph)) * 1.30 * alpha_scale
        splat(self.cv, np.stack([lx, ly], 1).astype(np.float32), np.tile(LANTERN_COL, (len(lx), 1)), la.astype(np.float32))

        # 5. Distant twinkling stars
        sa = (0.35 + 0.65 * np.sin(t * 2.5 + self.st_ph)) * 0.72 * alpha_scale
        splat(self.cv, np.stack([self.st_x, self.st_y], 1).astype(np.float32), self.st_col, sa.astype(np.float32))

        # 6. Occasional delicate shooting star gliding across the top-right sky
        st_u = ((t - 4.8) % 5.8) / 1.15
        if 0.0 < st_u < 1.0:
            sx1 = 765.0 - 155.0 * st_u
            sy1 = 68.0 + 96.0 * st_u
            sx0 = sx1 + 52.0
            sy0 = sy1 - 32.0
            s_env = float(np.sin(np.pi * st_u)) * alpha_scale
            cv2.line(self.cv, (int(sx0), int(sy0)), (int(sx1), int(sy1)),
                     (255.0 * s_env, 248.0 * s_env, 200.0 * s_env), 2, cv2.LINE_AA)

    def frame(self, t):
        cv = self.cv
        cv.fill(0)

        # Slow, silky-smooth 14-second particle choreography matching the stairway rhythm
        reveal_in = float(ease((t - 3.00) / 2.45))         # 3.00s -> 5.45s slow crystallization curtain
        reveal_out = 1.0 - float(ease((t - 9.25) / 2.15))  # 9.25s -> 11.40s gentle dissolution back into stardust
        art_vis = reveal_in * reveal_out

        # 1. Unified single-plate cosmic engraving (zero cutout seams!)
        if art_vis > 0.005:
            self.draw_unified_art(t, reveal_in, reveal_out)

        # Soft breathing optical glow on the ferryman's lantern
        lan_pulse = (0.76 + 0.24 * np.sin(t * 3.2)) * art_vis
        if lan_pulse > 0.01:
            cv += self.lantern_glow * lan_pulse

        # 2. 19,000-particle system: slow celestial assembly -> living shimmer -> graceful ascent back to the moon
        if t < 5.75:
            u = ease((t - 0.10 - self.delay_in) / 2.65)
            r = 24.0 + (self.pr - 24.0) * u
            th = self.pth + ((1.0 - u) ** 1.35) * self.swirl
            px = MX + r * np.cos(th)
            py = MY + r * np.sin(th)
            twinkle = 0.72 + 0.28 * np.sin(t * 4.2 + self.phase)
            p_fade = 1.0 - 0.78 * float(ease((t - 3.55) / 2.15))
            p_alpha = 1.48 * p_fade * twinkle * np.clip(u * 2.2, 0.12, 1.0)
            splat(cv, np.stack([px, py], 1).astype(np.float32), self.tcol, p_alpha.astype(np.float32))
            if p_fade > 0.30:
                cv2.GaussianBlur(cv, (0, 0), 0.55, dst=cv)

        elif t < 9.15:
            twinkle = (0.45 + 0.55 * np.sin(t * 3.6 + self.phase)) * 0.32
            splat(cv, self.target, self.tcol, twinkle.astype(np.float32))

        else:
            u = ease((t - 9.35 - self.delay_out) / 2.85)
            r = self.pr * ((1.0 - u) ** 1.25) + 18.0 * u
            th = self.pth - (u ** 1.30) * (self.swirl * 1.25)
            px = MX + r * np.cos(th)
            py = MY + r * np.sin(th)
            hot = np.clip((u - 0.55) / 0.45, 0.0, 1.0)[:, None]
            pcol = self.tcol * (1.0 - 0.50 * hot) + PEARL * (0.50 * hot)
            lift_in = float(ease((t - 9.15) / 1.20))
            p_alpha = (0.32 + 1.08 * lift_in) * (1.0 - ease((u - 0.85) / 0.15))
            splat(cv, np.stack([px, py], 1).astype(np.float32), pcol, p_alpha.astype(np.float32))
            if lift_in > 0.35:
                cv2.GaussianBlur(cv, (0, 0), 0.55, dst=cv)

        # 3. Continuous orbiting moon rings, flowing star river, pouring waterfall, and lantern embers
        stream_vis = float(ease(t / 1.4)) * (1.0 - float(ease((t - 12.6) / 1.4)))
        if stream_vis > 0.01:
            self.draw_living_streams(t, alpha_scale=stream_vis)

        # 4. Gentle unified cinematic push-in across the whole composition
        zoom = 1.0 + 0.052 * float(smooth((t - 1.0) / 11.5))
        if zoom > 1.0005:
            Mz = cv2.getRotationMatrix2D((450.0, 560.0), 0.0, zoom)
            cv = cv2.warpAffine(cv, Mz, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

        # 5. Balanced optical bloom
        cv2.resize(cv, (W // 2, H // 2), dst=self.small, interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(self.small, (0, 0), 3.4, dst=self.small)
        cv2.resize(self.small, (W, H), dst=self.glow, interpolation=cv2.INTER_LINEAR)
        bloom_k = 0.42 + 0.26 * (1.0 - art_vis)
        cv2.addWeighted(cv, 1.0, self.glow, bloom_k, 0.0, dst=cv)
        return cv2.convertScaleAbs(cv)

    def frames(self):
        for i in range(int(DURATION * FPS)):
            yield self.frame(i / FPS)


def save_mp4(path="out/boatman.mp4"):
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
    scene = Boatman()
    total = int(DURATION * FPS)
    for i, f in enumerate(scene.frames()):
        ff.stdin.write(f.tobytes())
        if i % 120 == 0:
            print(f"{i}/{total}", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"Saved {full} (exit {ff.returncode})")


def show_live():
    scene = Boatman()
    t0 = time.perf_counter()
    for i, f in enumerate(scene.frames()):
        cv2.imshow("boatman", f)
        ms = max(1, int((t0 + (i + 1) / FPS - time.perf_counter()) * 1000))
        if cv2.waitKey(ms) == 27:
            break
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Star River Boatman particle animation.")
    parser.add_argument("--save", action="store_true", help="Write out/boatman.mp4.")
    args = parser.parse_args()
    if args.save:
        save_mp4()
    else:
        show_live()


if __name__ == "__main__":
    main()
