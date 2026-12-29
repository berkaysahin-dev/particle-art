"""
 Celestial Sky Whale  -  made of 19,000 particles
 pip install numpy opencv-python
 python skywhale.py            (live window)
 python skywhale.py --save     (writes out/skywhale.mp4)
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
IMAGE = "skywhale.jpg"

# Primary constellation heart focal center on 900x1200 canvas
WX, WY = 472.0, 345.0

# BGR palette: luminous ice-cyan -> electric sapphire -> cosmic violet
TOP = np.array([250, 255, 162], np.float32)
MID = np.array([255, 184, 72], np.float32)
BOT = np.array([255, 102, 194], np.float32)
PEARL = np.array([255, 252, 236], np.float32)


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

    lum = np.max(canvas_bgr, axis=2) / 255.0
    avg = cv2.GaussianBlur(lum, (0, 0), 3.0)
    lines = np.clip(lum * 1.18 - avg * 0.22, 0.0, 1.0)
    lines = np.clip((lines - 0.055) / 0.945, 0.0, 1.0) ** 0.92

    clean_mask = smooth(np.clip((lum - 0.045) / 0.14, 0.0, 1.0))[..., None]
    plate = canvas_bgr * clean_mask
    return lines, plate


def sample_targets(lines, plate, n, rng):
    ys, xs = np.nonzero(lines > 0.15)
    w = lines[ys, xs] ** 1.65
    idx = rng.choice(len(xs), n, p=w / w.sum())
    pts = np.stack([xs[idx], ys[idx]], 1).astype(np.float32)
    raw_c = plate[ys[idx], xs[idx]]
    grad_c = gradient(pts[:, 1])
    norm_raw = raw_c / np.maximum(np.max(raw_c, axis=1, keepdims=True), 1.0) * 255.0
    col = norm_raw * 0.70 + grad_c * 0.30
    return pts, col.astype(np.float32)


def eval_polyline(waypoints, u):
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


class SkyWhale:
    def __init__(self, path=IMAGE, seed=42):
        rng = np.random.default_rng(seed)
        self.lines, self.plate = load_artwork(path)
        self.core = (self.lines ** 2.1) * np.float32(34.0)

        self.yy, self.xx = np.mgrid[0:H, 0:W].astype(np.float32)
        # Diagonal body axis running from snout (105, 195) to tail fluke (805, 735)
        self.body_s = (self.xx * 0.78 + self.yy * 0.62) * 0.024
        self.whale_zone = smooth(np.clip((770.0 - self.yy) / 90.0, 0.0, 1.0))
        self.island_zone = smooth(np.clip((self.yy - 730.0) / 80.0, 0.0, 1.0))

        # 19,000 target particles sampled across the unified whale & floating island engraving
        self.target, self.tcol = sample_targets(self.lines, self.plate, N, rng)

        pdx = self.target[:, 0] - WX
        pdy = self.target[:, 1] - WY
        self.pr = np.hypot(pdx, pdy).astype(np.float32)
        self.pth = np.arctan2(pdy, pdx).astype(np.float32)

        norm_y = np.clip(self.target[:, 1] / H, 0.0, 1.0)
        norm_r = np.clip(self.pr / 920.0, 0.0, 1.0)
        self.delay_in = (norm_r * 1.15 + rng.random(N) * 0.85).astype(np.float32)
        self.delay_out = ((1.0 - norm_y) * 1.05 + rng.random(N) * 0.80).astype(np.float32)
        self.swirl = rng.uniform(0.95, 2.25, N).astype(np.float32)
        self.phase = rng.uniform(0.0, 2.0 * np.pi, N).astype(np.float32)

        # 1. Three sweeping stardust ribbon paths wrapping around the whale & drifting toward the island
        self.ribbons = [
            # Upper dorsal aurora ribbon streaming up-right
            [(445.0, 285.0), (540.0, 215.0), (618.0, 168.0), (712.0, 152.0), (790.0, 112.0)],
            # Main sweeping fin-to-tail-to-island stardust current
            [(205.0, 412.0), (184.0, 508.0), (318.0, 596.0), (535.0, 566.0),
             (732.0, 534.0), (792.0, 648.0), (735.0, 766.0), (682.0, 845.0), (558.0, 912.0)],
            # Lower belly curl stream
            [(236.0, 482.0), (398.0, 634.0), (616.0, 582.0), (772.0, 574.0)],
        ]
        self.rib_particles = []
        counts = (200, 360, 160)
        spreads = (26.0, 32.0, 22.0)
        for k, (cnt, spr) in enumerate(zip(counts, spreads)):
            self.rib_particles.append((
                rng.uniform(0.0, 1.0, cnt).astype(np.float32),
                rng.uniform(0.075, 0.145, cnt).astype(np.float32),
                rng.normal(0.0, spr, cnt).astype(np.float32),
                rng.uniform(0.0, 2.0 * np.pi, cnt).astype(np.float32),
            ))

        # 2. 28 Translucent glowing cosmic bubbles drifting gently upward around the whale's fins & tail
        K_BUB = 28
        self.bb_x0 = rng.uniform(135.0, 795.0, K_BUB).astype(np.float32)
        self.bb_y0 = rng.uniform(175.0, 840.0, K_BUB).astype(np.float32)
        self.bb_vy = rng.uniform(14.0, 34.0, K_BUB).astype(np.float32)
        self.bb_rad = rng.uniform(3.0, 7.5, K_BUB).astype(np.float32)
        self.bb_ph = rng.uniform(0.0, 2.0 * np.pi, K_BUB).astype(np.float32)

        # 3. Etched constellation nodes twinkling rhythmically inside the whale's silhouette
        self.const_stars = np.array([
            [196.0, 228.0], [352.0, 326.0], [472.0, 345.0],
            [578.0, 412.0], [618.0, 495.0], [452.0, 466.0], [524.0, 540.0],
        ], dtype=np.float32)
        self.const_ph = np.linspace(0.0, 2.0 * np.pi, len(self.const_stars), endpoint=False).astype(np.float32)

        # 4. 135 Glowing tree & floating-island embers drifting upward toward the whale
        K_UP = 135
        island_lines = self.lines.copy()
        island_lines[:740, :] = 0.0
        up_src, _ = sample_targets(island_lines, self.plate, K_UP, rng)
        self.up_x0 = up_src[:, 0]
        self.up_y0 = up_src[:, 1]
        self.up_u0 = rng.uniform(0.0, 1.0, K_UP).astype(np.float32)
        self.up_sp = rng.uniform(0.08, 0.16, K_UP).astype(np.float32)
        self.up_sw = rng.normal(0.0, 24.0, K_UP).astype(np.float32)
        self.up_ph = rng.uniform(0.0, 2.0 * np.pi, K_UP).astype(np.float32)

        # 5. Distant twinkling night-sky stars
        K_ST = 120
        self.st_x = rng.uniform(15.0, W - 15.0, K_ST).astype(np.float32)
        self.st_y = rng.uniform(15.0, H - 15.0, K_ST).astype(np.float32)
        self.st_ph = rng.uniform(0.0, 2.0 * np.pi, K_ST).astype(np.float32)
        self.st_col = gradient(self.st_y) * 0.45 + PEARL * 0.55

        self.cv = np.zeros((H, W, 3), np.float32)
        self.small = np.zeros((H // 2, W // 2, 3), np.float32)
        self.glow = np.zeros((H, W, 3), np.float32)

    def draw_unified_art(self, t, reveal_in, reveal_out):
        """Render the unified cosmic engraving with a living bioluminescent glide wave along the whale."""
        # Hypnotic glowing wave traveling cleanly from snout to tail fluke along the whale's body
        w_glide = 0.86 + 0.20 * np.sin(self.body_s - t * 2.8)
        # Subtle breathing shimmer on the floating island & solitary tree below
        w_isl = 0.92 + 0.12 * np.sin(self.yy * 0.032 - t * 2.0)

        shimmer = 1.0 + (w_glide - 1.0) * self.whale_zone + (w_isl - 1.0) * self.island_zone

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

    def draw_living_streams(self, t, alpha_scale=1.0, star_scale=1.0):
        # 1. Flowing stardust streams along all three cosmic ribbons
        for waypoints, (u0, sp, off, ph) in zip(self.ribbons, self.rib_particles):
            u = (u0 + t * sp) % 1.0
            bx, by = eval_polyline(waypoints, u)
            w_env = 0.50 + 0.85 * np.sin(u * np.pi)
            fx = bx + off * w_env + 11.0 * np.sin(t * 2.1 + ph)
            fy = by + off * 0.45 * w_env + 8.0 * np.cos(t * 1.9 + ph)
            life = np.sin(np.pi * u) * (0.52 + 0.48 * np.sin(t * 4.4 + ph)) * 1.25 * alpha_scale
            col = gradient(fy) * 0.72 + PEARL * 0.28
            splat(self.cv, np.stack([fx, fy], 1).astype(np.float32), col, life.astype(np.float32))

        # 2. Delicate glowing hollow cosmic bubbles drifting gently upward around the whale
        for j in range(len(self.bb_x0)):
            by = ((self.bb_y0[j] - t * self.bb_vy[j] - 120.0) % 760.0) + 120.0
            bx = self.bb_x0[j] + 18.0 * np.sin(t * 1.3 + self.bb_ph[j])
            env = float(np.sin(np.clip((by - 120.0) / 760.0, 0.0, 1.0) * np.pi))
            ba = float(env * (0.45 + 0.55 * np.sin(t * 2.8 + self.bb_ph[j])) * 0.78 * alpha_scale)
            if ba > 0.08:
                c = gradient(np.array([by], np.float32))[0] * 0.72 + PEARL * 0.28
                col_t = (float(c[0] * ba), float(c[1] * ba), float(c[2] * ba))
                r = int(round(self.bb_rad[j]))
                cv2.circle(self.cv, (int(bx), int(by)), r, col_t, 1, cv2.LINE_AA)
                cv2.circle(self.cv, (int(bx - r * 0.35), int(by - r * 0.35)), 1,
                           (255.0 * ba, 252.0 * ba, 236.0 * ba), -1, cv2.LINE_AA)

        # 3. Twinkling diamond cross-flares on the whale's etched constellation stars
        if star_scale > 0.02:
            for k in range(len(self.const_stars)):
                cx, cy = int(self.const_stars[k, 0]), int(self.const_stars[k, 1])
                tw = float((0.45 + 0.55 * np.sin(t * 3.8 + self.const_ph[k])) * star_scale)
                arm = int(6 + 6 * tw)
                col_f = (255.0 * tw, 248.0 * tw, 195.0 * tw)
                cv2.line(self.cv, (cx - arm, cy), (cx + arm, cy), col_f, 1, cv2.LINE_AA)
                cv2.line(self.cv, (cx, cy - arm), (cx, cy + arm), col_f, 1, cv2.LINE_AA)
                cv2.circle(self.cv, (cx, cy), 2, col_f, -1, cv2.LINE_AA)

        # 4. Gentle glowing embers rising off the solitary tree & floating island up toward the whale
        uu = (self.up_u0 + t * self.up_sp) % 1.0
        ux = self.up_x0 + self.up_sw * np.sin(np.pi * uu) + 12.0 * np.sin(t * 1.6 + self.up_ph) * uu
        uy = self.up_y0 - 210.0 * (uu ** 1.15)
        ulife = np.sin(np.pi * uu) * (0.50 + 0.50 * np.sin(t * 4.0 + self.up_ph)) * 1.15 * alpha_scale
        ucol = gradient(uy) * 0.68 + PEARL * 0.32
        splat(self.cv, np.stack([ux, uy], 1).astype(np.float32), ucol, ulife.astype(np.float32))

        # 5. Distant twinkling background stars
        sa = (0.35 + 0.65 * np.sin(t * 2.5 + self.st_ph)) * 0.72 * alpha_scale
        splat(self.cv, np.stack([self.st_x, self.st_y], 1).astype(np.float32), self.st_col, sa.astype(np.float32))

        # 6. Occasional shooting star gliding gently across the upper-left dark sky
        st_u = ((t - 5.2) % 6.0) / 1.10
        if 0.0 < st_u < 1.0:
            sx1 = 285.0 - 150.0 * st_u
            sy1 = 62.0 + 82.0 * st_u
            sx0 = sx1 + 52.0
            sy0 = sy1 - 28.0
            s_env = float(np.sin(np.pi * st_u)) * alpha_scale
            cv2.line(self.cv, (int(sx0), int(sy0)), (int(sx1), int(sy1)),
                     (255.0 * s_env, 248.0 * s_env, 200.0 * s_env), 2, cv2.LINE_AA)

    def frame(self, t):
        cv = self.cv
        cv.fill(0)

        # Slow, silky-smooth 14-second particle choreography matching stairway & boatman
        reveal_in = float(ease((t - 3.00) / 2.45))         # 3.00s -> 5.45s slow crystallization curtain
        reveal_out = 1.0 - float(ease((t - 9.25) / 2.15))  # 9.25s -> 11.40s gentle dissolution back into stardust
        art_vis = reveal_in * reveal_out

        # 1. Unified single-plate cosmic engraving (zero cutout seams!)
        if art_vis > 0.005:
            self.draw_unified_art(t, reveal_in, reveal_out)

        # 2. 19,000-particle system: slow celestial assembly -> living shimmer -> graceful dissolution
        if t < 5.75:
            u = ease((t - 0.10 - self.delay_in) / 2.65)
            r = 22.0 + (self.pr - 22.0) * u
            th = self.pth + ((1.0 - u) ** 1.35) * self.swirl
            px = WX + r * np.cos(th)
            py = WY + r * np.sin(th)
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
            px = WX + r * np.cos(th)
            py = WY + r * np.sin(th)
            hot = np.clip((u - 0.55) / 0.45, 0.0, 1.0)[:, None]
            pcol = self.tcol * (1.0 - 0.50 * hot) + PEARL * (0.50 * hot)
            lift_in = float(ease((t - 9.15) / 1.20))
            p_alpha = (0.32 + 1.08 * lift_in) * (1.0 - ease((u - 0.85) / 0.15))
            splat(cv, np.stack([px, py], 1).astype(np.float32), pcol, p_alpha.astype(np.float32))
            if lift_in > 0.35:
                cv2.GaussianBlur(cv, (0, 0), 0.55, dst=cv)

        # 3. Continuous stardust ribbons, floating cosmic bubbles, constellation twinkles, and rising tree embers
        stream_vis = float(ease(t / 1.4)) * (1.0 - float(ease((t - 12.6) / 1.4)))
        if stream_vis > 0.01:
            self.draw_living_streams(t, alpha_scale=stream_vis, star_scale=art_vis)

        # 4. Gentle unified cinematic push-in across the whole composition
        zoom = 1.0 + 0.052 * float(smooth((t - 1.0) / 11.5))
        if zoom > 1.0005:
            Mz = cv2.getRotationMatrix2D((450.0, 520.0), 0.0, zoom)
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


def save_mp4(path="out/skywhale.mp4"):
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
    scene = SkyWhale()
    total = int(DURATION * FPS)
    for i, f in enumerate(scene.frames()):
        ff.stdin.write(f.tobytes())
        if i % 120 == 0:
            print(f"{i}/{total}", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"Saved {full} (exit {ff.returncode})")


def show_live():
    scene = SkyWhale()
    t0 = time.perf_counter()
    for i, f in enumerate(scene.frames()):
        cv2.imshow("skywhale", f)
        ms = max(1, int((t0 + (i + 1) / FPS - time.perf_counter()) * 1000))
        if cv2.waitKey(ms) == 27:
            break
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Celestial Sky Whale particle animation.")
    parser.add_argument("--save", action="store_true", help="Write out/skywhale.mp4.")
    args = parser.parse_args()
    if args.save:
        save_mp4()
    else:
        show_live()


if __name__ == "__main__":
    main()
