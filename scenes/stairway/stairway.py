"""
 Stairway to the Unknown  -  made of 18,000 particles
 pip install numpy opencv-python
 python stairway.py            (live window)
 python stairway.py --save     (writes out/stairway.mp4)
"""
import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np

W, H = 900, 1200
FPS = 60
DURATION = 14.0
N = 18000
IMAGE = "stairway.jpg"

# Event horizon center on 900x1200 canvas
VX, VY = 437.0, 322.0

# BGR palette: ice cyan -> vivid sky blue -> deep cosmic violet
TOP = np.array([245, 255, 130], np.float32)
MID = np.array([255, 172, 58], np.float32)
BOT = np.array([255, 92, 175], np.float32)
PEARL = np.array([255, 250, 220], np.float32)
RING_COL = np.array([255, 235, 165], np.float32)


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


def load_lines(path):
    here = os.path.dirname(os.path.abspath(__file__))
    full = path if os.path.isabs(path) else os.path.join(here, path)
    img = cv2.imdecode(np.fromfile(full, np.uint8), cv2.IMREAD_GRAYSCALE)
    ink = (255 - img).astype(np.float32) / 255.0
    s = min((W - 24) / ink.shape[1], (H - 24) / ink.shape[0])
    ink = cv2.resize(ink, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    avg = cv2.GaussianBlur(ink, (0, 0), 3.0)
    ink = np.clip(ink * 1.32 - avg * 0.40, 0.0, 1.0)
    ink = np.clip((ink - 0.07) / 0.93, 0.0, 1.0) ** 0.86

    out = np.zeros((H, W), np.float32)
    oy, ox = (H - ink.shape[0]) // 2, (W - ink.shape[1]) // 2
    out[oy:oy + ink.shape[0], ox:ox + ink.shape[1]] = ink

    # Carve subtle dark singularity inside the black hole center
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rr = np.hypot(xx - VX, yy - VY)
    core_cut = np.clip((rr - 15.0) / 18.0, 0.0, 1.0)
    out *= core_cut
    return out


def sample_targets(lines, n, rng):
    ys, xs = np.nonzero(lines > 0.20)
    w = lines[ys, xs] ** 1.85
    idx = rng.choice(len(xs), n, p=w / w.sum())
    return np.stack([xs[idx], ys[idx]], 1).astype(np.float32)


def splat(canvas, pts, col, alpha):
    x = pts[:, 0].astype(np.int32)
    y = pts[:, 1].astype(np.int32)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (alpha > 0)
    idx = y[ok] * W + x[ok]
    vals = col[ok] * alpha[ok, None]
    flat = canvas.reshape(-1, 3)
    for c in range(3):
        flat[:, c] += np.bincount(idx, weights=vals[:, c], minlength=W * H)


class Stairway:
    def __init__(self, path=IMAGE, seed=7):
        rng = np.random.default_rng(seed)
        self.lines = load_lines(path)
        self.core = (self.lines ** 1.75) * np.float32(54.0)

        self.yy, self.xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.dx = self.xx - VX
        self.dy = self.yy - VY
        self.rr = np.hypot(self.dx, self.dy)
        self.th = np.arctan2(self.dy, self.dx)
        self.grad_y = gradient(np.arange(H, dtype=np.float32))[:, None, :]

        # Smooth mask for traveling luminous waves along the engraved vortex spiral arms
        vortex_zone = smooth(np.clip((405.0 - self.rr) / 115.0, 0.0, 1.0)) * smooth(np.clip((self.rr - 16.0) / 18.0, 0.0, 1.0))
        stairs_fade = smooth(np.clip((535.0 - self.yy) / 115.0, 0.0, 1.0))
        self.wave_mask = vortex_zone * stairs_fade

        # Subtle photon ring around the dark event horizon
        ring_band = np.exp(-((self.rr - 23.0) / 5.5) ** 2).astype(np.float32)
        ring_halo = np.exp(-((self.rr - 30.0) / 24.0) ** 2).astype(np.float32) * 0.22
        self.photon_ring = (ring_band * 0.68 + ring_halo)[..., None] * RING_COL

        # 18,000 target particles sampled across the unified engraving
        self.target = sample_targets(self.lines, N, rng)
        self.tcol = gradient(self.target[:, 1])

        pdx = self.target[:, 0] - VX
        pdy = self.target[:, 1] - VY
        self.pr = np.hypot(pdx, pdy).astype(np.float32)
        self.pth = np.arctan2(pdy, pdx).astype(np.float32)

        # Smooth staggered timing so particles flow slowly and organically across the whole frame
        norm_y = np.clip(self.target[:, 1] / H, 0.0, 1.0)
        norm_r = np.clip(self.pr / 880.0, 0.0, 1.0)
        self.delay_in = (norm_r * 1.15 + rng.random(N) * 0.85).astype(np.float32)
        self.delay_out = (norm_y * 1.10 + rng.random(N) * 0.75).astype(np.float32)
        self.swirl = rng.uniform(1.1, 2.5, N).astype(np.float32)
        self.phase = rng.uniform(0.0, 2.0 * np.pi, N).astype(np.float32)

        # 560 fine accretion inflow particles spiraling smoothly into the event horizon
        K_IN = 560
        self.in_u0 = rng.uniform(0.0, 1.0, K_IN).astype(np.float32)
        self.in_sp = rng.uniform(0.09, 0.19, K_IN).astype(np.float32)
        self.in_th0 = rng.uniform(0.0, 2.0 * np.pi, K_IN).astype(np.float32)
        self.in_rmax = rng.uniform(180.0, 410.0, K_IN).astype(np.float32)
        self.in_ph = rng.uniform(0.0, 2.0 * np.pi, K_IN).astype(np.float32)

        # 160 gentle gravity-lifted embers rising from the lower staircase toward the vortex
        K_UP = 160
        lower_lines = self.lines.copy()
        lower_lines[:540, :] = 0.0
        up_src = sample_targets(lower_lines, K_UP, rng)
        self.up_x0 = up_src[:, 0]
        self.up_y0 = up_src[:, 1]
        self.up_u0 = rng.uniform(0.0, 1.0, K_UP).astype(np.float32)
        self.up_sp = rng.uniform(0.09, 0.18, K_UP).astype(np.float32)
        self.up_sw = rng.normal(0.0, 20.0, K_UP).astype(np.float32)
        self.up_ph = rng.uniform(0.0, 2.0 * np.pi, K_UP).astype(np.float32)

        # Distant twinkling stars
        K_ST = 110
        self.st_x = rng.uniform(15.0, W - 15.0, K_ST).astype(np.float32)
        self.st_y = rng.uniform(15.0, H - 15.0, K_ST).astype(np.float32)
        self.st_ph = rng.uniform(0.0, 2.0 * np.pi, K_ST).astype(np.float32)
        self.st_col = gradient(self.st_y) * 0.5 + 255.0 * 0.5

        self.cv = np.zeros((H, W, 3), np.float32)
        self.small = np.zeros((H // 2, W // 2, 3), np.float32)
        self.glow = np.zeros((H, W, 3), np.float32)

    def draw_unified_art(self, t, reveal_in, reveal_out):
        """Render the unified engraving with inward-traveling luminous spiral currents."""
        ink = self.lines

        # Smooth inward-traveling luminous wave along the engraved vortex spiral arms (zero raster distortion)
        wave = 0.84 + 0.20 * np.sin(2.0 * self.th + self.rr * 0.044 + t * 2.5)
        shimmer = 1.0 * (1.0 - self.wave_mask) + wave * self.wave_mask

        # Sweeping vertical reveal band during assembly (like a slow crystallization curtain)
        if reveal_in < 0.999:
            band = 240.0
            pos = reveal_in * (H + band)
            y = self.yy
            mask = np.clip((pos - y) / band, 0.0, 1.0)
            edge = np.exp(-((pos - band * 0.5 - y) / 26.0) ** 2)
            row = self.grad_y * (mask * 0.94 * reveal_out)[..., None] + 255.0 * (edge * 0.55 * reveal_out)[..., None]
            self.cv += (ink * shimmer)[..., None] * row + (self.core * mask * reveal_out)[..., None]
        else:
            gain = reveal_out
            self.cv += (ink * shimmer * gain)[..., None] * (self.grad_y * 0.94) + (self.core * gain)[..., None]

    def draw_cosmic_streams(self, t, alpha_scale=1.0):
        # 1. Slow graceful accretion particles spiraling into the event horizon
        u = (self.in_u0 + t * self.in_sp) % 1.0
        r = self.in_rmax * ((1.0 - u) ** 1.25) + 19.0
        th = self.in_th0 + u * 4.4 + t * 0.35
        x = VX + r * np.cos(th)
        y = VY + r * np.sin(th)
        life = np.sin(np.pi * u) * (0.55 + 0.45 * np.sin(t * 4.5 + self.in_ph)) * alpha_scale
        pts = np.stack([x, y], 1).astype(np.float32)
        hot = np.clip(u * 1.15, 0.0, 1.0)[:, None]
        col = gradient(y) * (1.0 - hot * 0.55) + PEARL * (hot * 0.55)
        splat(self.cv, pts, col, (life * 1.30).astype(np.float32))

        # 2. Gentle gravity-lifted embers rising from stone steps toward black hole
        uu = (self.up_u0 + t * self.up_sp) % 1.0
        eu = uu ** 1.25
        ux = self.up_x0 * (1.0 - eu) + VX * eu + np.sin(np.pi * uu) * self.up_sw * np.cos(t * 1.1 + self.up_ph)
        uy = self.up_y0 * (1.0 - eu) + VY * eu - np.sin(np.pi * uu) * 22.0
        ulife = np.sin(np.pi * uu) * (0.50 + 0.50 * np.sin(t * 3.8 + self.up_ph)) * alpha_scale
        upts = np.stack([ux, uy], 1).astype(np.float32)
        ucol = gradient(uy) * 0.65 + PEARL * 0.35
        splat(self.cv, upts, ucol, (ulife * 1.05).astype(np.float32))

        # 3. Distant twinkling stars
        sa = (0.35 + 0.65 * np.sin(t * 2.4 + self.st_ph)) * 0.68 * alpha_scale
        spts = np.stack([self.st_x, self.st_y], 1).astype(np.float32)
        splat(self.cv, spts, self.st_col, sa.astype(np.float32))

    def frame(self, t):
        cv = self.cv
        cv.fill(0)

        # Slow, buttery-smooth transition envelopes over the full 14.0 seconds
        reveal_in = float(ease((t - 3.10) / 2.40))       # 3.10s -> 5.50s slow curtain crystallization
        reveal_out = 1.0 - float(ease((t - 9.20) / 2.10))  # 9.20s -> 11.30s slow melt back to particles
        art_vis = reveal_in * reveal_out

        # 1. Unified engraving layer (zero cutouts, zero seams)
        if art_vis > 0.005:
            self.draw_unified_art(t, reveal_in, reveal_out)

        # Subtle event horizon photon ring breathing softly
        ring_in = float(ease(t / 1.4))
        ring_out = 1.0 - float(ease((t - 12.8) / 1.2))
        ring_flare = float(np.exp(-((t - 12.6) / 0.65) ** 2)) * 0.75
        ring_pulse = (0.85 + 0.15 * np.sin(t * 2.6)) * ring_in * ring_out
        cv += self.photon_ring * (ring_pulse * 0.55 + ring_flare * ring_out)

        # 2. 18,000-particle system with slow, graceful trajectories
        if t < 5.80:
            # Slow spiral assembly from the event horizon (0.0 -> 4.6s) then gently melts into lines
            u = ease((t - 0.10 - self.delay_in) / 2.65)
            r = 20.0 + (self.pr - 20.0) * u
            th = self.pth + ((1.0 - u) ** 1.35) * self.swirl
            px = VX + r * np.cos(th)
            py = VY + r * np.sin(th)
            twinkle = 0.70 + 0.30 * np.sin(t * 4.2 + self.phase)
            p_fade = 1.0 - 0.76 * float(ease((t - 3.60) / 2.10))
            p_alpha = 1.45 * p_fade * twinkle * np.clip(u * 2.2, 0.12, 1.0)
            splat(cv, np.stack([px, py], 1).astype(np.float32), self.tcol, p_alpha.astype(np.float32))
            if p_fade > 0.30:
                cv2.GaussianBlur(cv, (0, 0), 0.55, dst=cv)

        elif t < 9.10:
            # Subtle living stardust shimmer breathing across the crystallized engraving
            twinkle = (0.45 + 0.55 * np.sin(t * 3.6 + self.phase)) * 0.34
            splat(cv, self.target, self.tcol, twinkle.astype(np.float32))

        else:
            # Slow gravitational dissolve (9.1s -> 14.0s): particles lift & spiral calmly into the void
            u = ease((t - 9.35 - self.delay_out) / 2.85)
            r = self.pr * ((1.0 - u) ** 1.25) + 14.0 * u
            th = self.pth + (u ** 1.30) * (self.swirl * 1.35)
            px = VX + r * np.cos(th)
            py = VY + r * np.sin(th)
            hot = np.clip((u - 0.55) / 0.45, 0.0, 1.0)[:, None]
            pcol = self.tcol * (1.0 - 0.55 * hot) + PEARL * (0.55 * hot)
            lift_in = float(ease((t - 9.10) / 1.20))
            p_alpha = (0.34 + 1.05 * lift_in) * (1.0 - ease((u - 0.85) / 0.15))
            splat(cv, np.stack([px, py], 1).astype(np.float32), pcol, p_alpha.astype(np.float32))
            if lift_in > 0.35:
                cv2.GaussianBlur(cv, (0, 0), 0.55, dst=cv)

        # 3. Continuous slow inflow streams & rising stairway embers
        stream_vis = float(ease(t / 1.5)) * (1.0 - float(ease((t - 12.6) / 1.4)))
        if stream_vis > 0.01:
            self.draw_cosmic_streams(t, alpha_scale=stream_vis)

        # 4. Unified slow cinematic push-in across the whole composition
        zoom = 1.0 + 0.055 * float(smooth((t - 1.0) / 11.5))
        if zoom > 1.0005:
            Mz = cv2.getRotationMatrix2D((470.0, 440.0), 0.0, zoom)
            cv = cv2.warpAffine(cv, Mz, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

        # 5. Balanced luminous bloom
        cv2.resize(cv, (W // 2, H // 2), dst=self.small, interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(self.small, (0, 0), 3.5, dst=self.small)
        cv2.resize(self.small, (W, H), dst=self.glow, interpolation=cv2.INTER_LINEAR)
        bloom_k = 0.44 + 0.28 * (1.0 - art_vis)
        cv2.addWeighted(cv, 1.0, self.glow, bloom_k, 0.0, dst=cv)
        return cv2.convertScaleAbs(cv)

    def frames(self):
        for i in range(int(DURATION * FPS)):
            yield self.frame(i / FPS)


def save_mp4(path="out/stairway.mp4"):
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
    scene = Stairway()
    total = int(DURATION * FPS)
    for i, f in enumerate(scene.frames()):
        ff.stdin.write(f.tobytes())
        if i % 120 == 0:
            print(f"{i}/{total}", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"Saved {full} (exit {ff.returncode})")


def show_live():
    scene = Stairway()
    t0 = time.perf_counter()
    for i, f in enumerate(scene.frames()):
        cv2.imshow("stairway", f)
        ms = max(1, int((t0 + (i + 1) / FPS - time.perf_counter()) * 1000))
        if cv2.waitKey(ms) == 27:
            break
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Stairway to the Unknown particle animation.")
    parser.add_argument("--save", action="store_true", help="Write out/stairway.mp4.")
    args = parser.parse_args()
    if args.save:
        save_mp4()
    else:
        show_live()


if __name__ == "__main__":
    main()
