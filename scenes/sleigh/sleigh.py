"""
 2027 Midnight Sleigh  -  made of 15,000 particles
 pip install numpy opencv-python
 python sleigh.py            (live window)
 python sleigh.py --save     (writes out/sleigh.mp4)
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
SLOW = 14.0 / 11.0
DURATION = 14.0
N = 15000
IMAGE = "sleigh.jpg"

# BGR palette: ice cyan -> sky winter blue -> deep violet
TOP = np.array([235, 255, 130], np.float32)
MID = np.array([255, 160, 50], np.float32)
BOT = np.array([255, 85, 165], np.float32)
ORB = np.array([255, 180, 255], np.float32)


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
    return out


def gradient(y):
    t = np.clip(y / H, 0.0, 1.0)[..., None]
    a = np.clip(t * 2.0, 0.0, 1.0)
    b = np.clip(t * 2.0 - 1.0, 0.0, 1.0)
    return TOP * (1.0 - a) + MID * a * (1.0 - b) + BOT * b


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return np.where(t < 0.5, 4.0 * t ** 3, 1.0 - (-2.0 * t + 2.0) ** 3 / 2.0)


def sample_targets(lines, n, rng):
    ys, xs = np.nonzero(lines > 0.22)
    w = lines[ys, xs] ** 1.9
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


class Sleigh:
    def __init__(self, path=IMAGE, seed=7):
        rng = np.random.default_rng(seed)
        self.lines = load_lines(path)[..., None]
        self.core = (self.lines ** 1.8) * np.float32(58.0)
        self.yy = np.arange(H, dtype=np.float32)
        self.xx = np.arange(W, dtype=np.float32)
        self.grad_y = gradient(self.yy)[:, None, :]
        self.target = sample_targets(self.lines[..., 0], N, rng)

        # Gentle drifting winter snowfall across midnight scene
        K = 140
        self.snow_x0 = rng.uniform(0.0, W, K).astype(np.float32)
        self.snow_y0 = rng.uniform(0.0, H * 0.85, K).astype(np.float32)
        self.snow_vx = rng.uniform(-16.0, -4.0, K).astype(np.float32)
        self.snow_vy = rng.uniform(22.0, 48.0, K).astype(np.float32)
        self.snow_ph = rng.uniform(0.0, 2.0 * np.pi, K).astype(np.float32)

        # Stardust trail flowing behind the leaping sleigh along upward diagonal arc
        M = 190
        self.wake_u0 = rng.uniform(0.0, 1.0, M).astype(np.float32)
        self.wake_rad = rng.normal(0.0, 18.0, M).astype(np.float32)
        self.wake_sp = rng.uniform(0.24, 0.45, M).astype(np.float32)
        self.wake_ph = rng.uniform(0.0, 2.0 * np.pi, M).astype(np.float32)

        self.ball = sphere(N)[rng.permutation(N)]
        self.ball *= (1.0 + rng.normal(0.0, 0.07, N).astype(np.float32))[:, None]
        self.delay = (self.target[:, 1] / H) * 1.15 + rng.random(N) * 0.45
        self.swirl = rng.normal(0.0, 72.0, N).astype(np.float32)
        self.tcol = gradient(self.target[:, 1])
        self.center = np.array([W * 0.50, H * 0.46], np.float32)
        self.R = 248.0
        self.ones = np.ones(N, np.float32)
        self.white = np.full((N, 3), 255, np.float32)
        self.bcol = self.white * 0.42 + self.tcol * 0.58
        self.cv = np.zeros((H, W, 3), np.float32)
        self.small = np.zeros((H // 2, W // 2, 3), np.float32)
        self.glow = np.zeros((H, W, 3), np.float32)

        g = np.zeros((H, W), np.float32)
        cx, cy = map(int, self.center)
        cv2.circle(g, (cx, cy), 22, 1.0, -1)
        self.orb_glow = cv2.GaussianBlur(g, (0, 0), 26)[..., None] * 9.0 * ORB

    def ball_pos(self, t, grow=1.0):
        a, tilt = t * 1.65, 0.35
        p = self.ball
        x = p[:, 0] * np.cos(a) + p[:, 2] * np.sin(a)
        z = -p[:, 0] * np.sin(a) + p[:, 2] * np.cos(a)
        y = p[:, 1] * np.cos(tilt) - z * np.sin(tilt)
        z = p[:, 1] * np.sin(tilt) + z * np.cos(tilt)
        xy = self.center + np.stack([x, y], 1) * self.R * grow
        depth = (z + 1.6) / 2.6
        return xy, depth

    def draw_art(self, reveal=1.0):
        band, pos = 180.0, reveal * (H + 180.0)
        y = self.yy[:, None, None]
        mask = np.clip((pos - y) / band, 0.0, 1.0)
        edge = np.exp(-((pos - band * 0.5 - y) / 20.0) ** 2)
        row = self.grad_y * mask * 0.94 + 255.0 * edge * 0.80
        np.multiply(self.lines, row, out=self.cv)
        self.cv += self.core * mask

    def draw_winter_fx(self, t, alpha_scale=1.0, wake_scale=1.0):
        # Soft falling ice snow & midnight stars
        sx = (self.snow_x0 + self.snow_vx * t + np.sin(t * 1.8 + self.snow_ph) * 14.0) % W
        sy = (self.snow_y0 + self.snow_vy * t) % H
        life = np.clip(np.sin(np.pi * ((sy / H) % 1.0)), 0.15, 1.0)
        tw = (0.55 + 0.45 * np.sin(t * 4.5 + self.snow_ph)) * life * alpha_scale * 1.25
        pts = np.stack([sx, sy], 1).astype(np.float32)
        col = gradient(sy) * 0.55 + 255.0 * 0.45
        splat(self.cv, pts, col, tw.astype(np.float32))

        if wake_scale > 0.01:
            # Flowing magic stardust trailing from sleigh toward upper-right sky
            u = (self.wake_u0 - t * self.wake_sp) % 1.0
            wx = 140.0 + u * 640.0 + np.sin(u * 5.2) * 28.0
            wy = 665.0 - u * 435.0 + np.cos(u * 6.0) * 26.0 + self.wake_rad
            wf = np.sin(np.pi * u) * (0.55 + 0.45 * np.sin(t * 6.0 + self.wake_ph)) * wake_scale * 1.35
            wpts = np.stack([wx, wy], 1).astype(np.float32)
            wcol = gradient(wy) * 0.45 + 255.0 * 0.55
            splat(self.cv, wpts, wcol, wf.astype(np.float32))

    def frame(self, t):
        cv = self.cv
        ones, bcol = self.ones, self.bcol

        # 0  calm enchanted midnight sleigh beneath falling snow (~1.0s)
        if t < 1.00:
            self.draw_art(1.0)
            self.draw_winter_fx(t, alpha_scale=0.90, wake_scale=0.55)

        # 1  scene shatters into 15,000 swirling blue-cyan particles forming a sphere
        elif t < 1.95:
            cv.fill(0)
            u = float(ease((t - 1.00) / 0.95))
            xy1, d = self.ball_pos(t)
            xy = self.target * (1.0 - u) + xy1 * u
            col = self.tcol * (1.0 - u) + bcol * u
            alpha = ones * 1.4 * (1.0 - u) + d * d * 1.6 * u
            splat(cv, xy, col, alpha)
            cv2.GaussianBlur(cv, (0, 0), 0.6, dst=cv)

        # 2  rotating star-sphere in winter void
        elif t < 3.15:
            cv.fill(0)
            xy, d = self.ball_pos(t)
            splat(cv, xy, bcol, d * d * 1.6)
            cv2.GaussianBlur(cv, (0, 0), 0.6, dst=cv)

        # 3  particles arc outward across the sky to rebuild sleigh & 2027
        elif t < 5.20:
            cv.fill(0)
            xy0, d = self.ball_pos(3.15)
            u = ease((t - 3.15 - self.delay * 0.6) / 1.25)
            mx = u[:, None]
            dx = self.target[:, 0] - xy0[:, 0]
            dy = self.target[:, 1] - xy0[:, 1]
            side = np.stack([-dy, dx], 1)
            side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-6
            arc = np.sin(np.pi * u)[:, None] * self.swirl[:, None] * side
            xy = xy0 * (1.0 - mx) + self.target * mx + arc
            col = bcol * (1.0 - mx) + self.tcol * mx
            splat(cv, xy, col, ones * (d * d * (1.0 - u) + u) * 1.5)
            cv2.GaussianBlur(cv, (0, 0), 0.6, dst=cv)

        # 4  crystallized midnight sleigh with glowing magic wake & drifting snow
        else:
            reveal = (t - 5.20) / 1.65
            fade = max(0.0, 1.0 - float(ease(reveal)))
            if fade > 0.01:
                cv.fill(0)
                twinkle = 0.6 + 0.4 * np.sin(t * 6.0 + self.swirl)
                splat(cv, self.target, self.tcol, ones * fade * twinkle * 1.4)
                cv2.GaussianBlur(cv, (0, 0), 0.6, dst=cv)
                parts = cv.copy()
                self.draw_art(reveal)
                cv += parts
            else:
                self.draw_art(reveal)

            live = float(ease((t - 5.35) / 0.85))
            if live > 0.01:
                self.draw_winter_fx(t, alpha_scale=live, wake_scale=live)

        orb_k = float(np.exp(-((t - 2.68) / 0.50) ** 2))
        if orb_k > 0.01:
            cv += self.orb_glow * orb_k

        cv2.resize(cv, (W // 2, H // 2), dst=self.small, interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(self.small, (0, 0), 3.5, dst=self.small)
        cv2.resize(self.small, (W, H), dst=self.glow, interpolation=cv2.INTER_LINEAR)
        k = 0.78 - 0.52 * float(ease((t - 5.20) / 1.8)) if t > 1.00 else 0.28
        cv2.addWeighted(cv, 1.0, self.glow, k, 0.0, dst=cv)
        return cv2.convertScaleAbs(cv)

    def frames(self):
        for i in range(int(DURATION * FPS)):
            yield self.frame(i / FPS / SLOW)


def save_mp4(path="out/sleigh.mp4"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", path,
    ], stdin=subprocess.PIPE)
    scene = Sleigh()
    for f in scene.frames():
        ff.stdin.write(f.tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"Saved {path} (exit {ff.returncode})")


def show_live():
    scene = Sleigh()
    t0 = time.perf_counter()
    for i, f in enumerate(scene.frames()):
        cv2.imshow("sleigh", f)
        ms = max(1, int((t0 + (i + 1) / FPS - time.perf_counter()) * 1000))
        if cv2.waitKey(ms) == 27:
            break
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="2027 Midnight Sleigh particle animation.")
    parser.add_argument("--save", action="store_true", help="Write out/sleigh.mp4.")
    args = parser.parse_args()
    if args.save:
        save_mp4()
    else:
        show_live()


if __name__ == "__main__":
    main()
