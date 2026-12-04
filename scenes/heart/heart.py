"""
 Botanical Heart  -  made of particles
 pip install numpy opencv-python
 python heart.py            (live window)
 python heart.py --save     (writes out/heart.mp4)
"""
import os
import subprocess
import sys
import time
import numpy as np
import cv2

W, H = 600, 830          # canvas
FPS = 60
SLOW = 14.0 / 11.0       # >1 = slower
DURATION = 14.0          # seconds
N = 15000                # particles
IMAGE = "heart.png"

TOP = np.array([245, 255, 130], np.float32)    # BGR  electric cyan
MID = np.array([255, 175, 70], np.float32)     # BGR  sky blue
BOT = np.array([255, 120, 195], np.float32)    # BGR  violet
ORB = np.array([255, 120, 255], np.float32)    # BGR  pink spark


def load_lines(path):
    here = os.path.dirname(os.path.abspath(__file__))
    full = path if os.path.isabs(path) else os.path.join(here, path)
    img = cv2.imdecode(np.fromfile(full, np.uint8), cv2.IMREAD_GRAYSCALE)
    ink = (255 - img).astype(np.float32) / 255.0
    ys, xs = np.where(ink > .15)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = min((W - 40) / ink.shape[1], (H - 40) / ink.shape[0])
    ink = cv2.resize(ink, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    avg = cv2.GaussianBlur(ink, (0, 0), 3.0)
    ink = np.clip(ink * 1.35 - avg * .45, 0, 1)
    ink = np.clip((ink - .08) / .92, 0, 1) ** .85
    out = np.zeros((H, W), np.float32)
    oy, ox = (H - ink.shape[0]) // 2, (W - ink.shape[1]) // 2
    out[oy:oy + ink.shape[0], ox:ox + ink.shape[1]] = ink
    return out


def gradient(y):
    t = np.clip(y / H, 0, 1)[..., None]
    a = np.clip(t * 2, 0, 1)
    b = np.clip(t * 2 - 1, 0, 1)
    return TOP * (1 - a) + MID * a * (1 - b) + BOT * b


def ease(t):
    t = np.clip(t, 0, 1)
    return np.where(t < .5, 4 * t ** 3, 1 - (-2 * t + 2) ** 3 / 2)


def sample_targets(lines, n, rng):
    ys, xs = np.nonzero(lines > 0.25)
    w = lines[ys, xs] ** 2
    idx = rng.choice(len(xs), n, p=w / w.sum())
    return np.stack([xs[idx], ys[idx]], 1).astype(np.float32)


def sphere(n):
    i = np.arange(n) + .5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** .5) * i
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


class Heart:
    def __init__(self, path=IMAGE, seed=7):
        rng = np.random.default_rng(seed)
        self.lines = load_lines(path)[..., None]
        self.core = (self.lines ** 1.8) * np.float32(65.0)
        self.yy = np.arange(H, dtype=np.float32)
        self.grad_y = gradient(self.yy)[:, None, :]
        self.target = sample_targets(self.lines[..., 0], N, rng)
        # two twin spheres that orbit and merge at center
        half = N // 2
        p0 = sphere(half)[rng.permutation(half)]
        p1 = sphere(N - half)[rng.permutation(N - half)]
        self.ball = np.vstack([p0, p1])
        self.ball *= (1 + rng.normal(0, .07, N).astype(np.float32))[:, None]
        self.side = np.where(np.arange(N) < half, -1.0, 1.0).astype(np.float32)
        self.delay = (self.target[:, 1] / H) * 1.3 + rng.random(N) * .4
        self.swirl = rng.normal(0, 60, N).astype(np.float32)
        self.tcol = gradient(self.target[:, 1])
        self.center = np.array([W / 2, H * .45], np.float32)
        self.ones = np.ones(N, np.float32)
        self.white = np.full((N, 3), 255, np.float32)
        self.bcol = self.white * .45 + self.tcol * .55
        self.cv = np.zeros((H, W, 3), np.float32)
        self.small = np.zeros((H // 2, W // 2, 3), np.float32)
        self.glow = np.zeros((H, W, 3), np.float32)
        g = np.zeros((H, W), np.float32)
        cx, cy = map(int, self.center)
        cv2.circle(g, (cx, cy), 18, 1.0, -1)
        self.orb_glow = cv2.GaussianBlur(g, (0, 0), 22)[..., None] * 9 * ORB

    def orbit_pos(self, t, sep, R):
        a, tilt = t * 1.8, .35
        p = self.ball
        x = p[:, 0] * np.cos(a) + p[:, 2] * np.sin(a)
        z = -p[:, 0] * np.sin(a) + p[:, 2] * np.cos(a)
        y = p[:, 1] * np.cos(tilt) - z * np.sin(tilt)
        z = p[:, 1] * np.sin(tilt) + z * np.cos(tilt)
        ang = (t - 1.0) * 2.1
        ox = np.cos(ang) * sep * self.side
        oy = np.sin(ang) * sep * .45 * self.side
        xy = self.center + np.stack([x * R + ox, y * R + oy], 1)
        depth = (z + 1.6) / 2.6
        return xy, depth

    def draw_art(self, reveal=1.0, gain=1.0):
        band, pos = 160, reveal * (H + 160)
        y = self.yy[:, None, None]
        mask = np.clip((pos - y) / band, 0, 1)
        edge = np.exp(-((pos - band * .5 - y) / 18) ** 2)
        row = (self.grad_y * mask * .95 + 255 * edge * .85) * gain
        np.multiply(self.lines, row, out=self.cv)
        self.cv += self.core * (mask * gain)

    def frame(self, t):
        cv = self.cv
        ones, bcol = self.ones, self.bcol

        # 0  finished heart with a soft heartbeat pulse
        if t < 1.0:
            beat = (np.exp(-((t - .32) / .08) ** 2) * .22
                    + np.exp(-((t - .54) / .10) ** 2) * .14)
            self.draw_art(1.0, 1.0 + beat)

        # 1  it shatters into two orbiting spheres
        elif t < 1.9:
            cv.fill(0)
            u = float(ease((t - 1.0) / .9))
            xy1, d = self.orbit_pos(t, 125.0 * u, 118.0)
            xy = self.target * (1 - u) + xy1 * u
            col = self.tcol * (1 - u) + bcol * u
            alpha = ones * 1.4 * (1 - u) + d * d * 1.6 * u
            splat(cv, xy, col, alpha)
            cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)

        # 2  the two spheres spiral together and merge in a flash
        elif t < 3.4:
            cv.fill(0)
            m = float(ease((t - 1.9) / .95))
            sep = 125.0 * (1.0 - m)
            R = 118.0 + 92.0 * m
            xy, d = self.orbit_pos(t, sep, R)
            splat(cv, xy, bcol, d * d * 1.6)
            cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)

        # 3  every piece flies back to its place
        elif t < 5.8:
            cv.fill(0)
            xy0, d = self.orbit_pos(3.4, 0.0, 210.0)
            u = ease((t - 3.4 - self.delay * .7) / 1.3)
            mx = u[:, None]
            dx = self.target[:, 0] - xy0[:, 0]
            dy = self.target[:, 1] - xy0[:, 1]
            side = np.stack([-dy, dx], 1)
            side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-6
            arc = np.sin(np.pi * u)[:, None] * self.swirl[:, None] * side
            xy = xy0 * (1 - mx) + self.target * mx + arc
            col = bcol * (1 - mx) + self.tcol * mx
            splat(cv, xy, col, ones * (d * d * (1 - u) + u) * 1.5)
            cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)

        # 4  the light sweeps down and the heart lights up
        else:
            reveal = (t - 5.8) / 2.2
            fade = max(0.0, 1.0 - float(ease(reveal)))
            shimmer = 1.0 + (.06 * np.sin(t * 4.0) if reveal > 1.0 else 0.0)
            if fade > .01:
                cv.fill(0)
                twinkle = .6 + .4 * np.sin(t * 6 + self.swirl)
                splat(cv, self.target, self.tcol, ones * fade * twinkle * 1.4)
                cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)
                particles = cv.copy()
                self.draw_art(reveal, shimmer)
                cv += particles
            else:
                self.draw_art(reveal, shimmer)

        # flash as the two spheres merge at center
        orb_k = np.exp(-((t - 2.95) / .55) ** 2)
        if orb_k > .01:
            cv += self.orb_glow * orb_k

        cv2.resize(cv, (W // 2, H // 2), dst=self.small,
                   interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(self.small, (0, 0), 3.5, dst=self.small)
        cv2.resize(self.small, (W, H), dst=self.glow,
                   interpolation=cv2.INTER_LINEAR)
        k = .8 - .52 * float(ease((t - 5.8) / 2.0)) if t > 1.0 else .28
        cv2.addWeighted(cv, 1.0, self.glow, k, 0.0, dst=cv)
        return cv2.convertScaleAbs(cv)

    def frames(self):
        for i in range(int(DURATION * FPS)):
            yield self.frame(i / FPS / SLOW)


if __name__ == "__main__":
    z = Heart()
    if "--save" in sys.argv:
        here = os.path.dirname(os.path.abspath(__file__))
        os.makedirs(os.path.join(here, "out"), exist_ok=True)
        out_path = os.path.join(here, "out", "heart.mp4")
        ff = subprocess.Popen([
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
            "-c:v", "libx264", "-preset", "slow", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path,
        ], stdin=subprocess.PIPE)
        for f in z.frames():
            ff.stdin.write(f.tobytes())
        ff.stdin.close()
        ff.wait()
    else:
        t0 = time.perf_counter()
        for i, f in enumerate(z.frames()):
            cv2.imshow("heart", f)
            ms = max(1, int((t0 + (i + 1) / FPS - time.perf_counter()) * 1000))
            if cv2.waitKey(ms) == 27:
                break
        cv2.waitKey(0)
