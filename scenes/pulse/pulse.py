"""
 Flatline to Heartbeat  -  made of particles
 pip install numpy opencv-python
 python pulse.py            (live window)
 python pulse.py --save     (writes out/pulse.mp4)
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
IMAGE = "pulse.png"

TOP = np.array([245, 255, 130], np.float32)    # BGR  electric cyan
MID = np.array([255, 175, 70], np.float32)     # BGR  sky blue
BOT = np.array([255, 120, 195], np.float32)    # BGR  violet
ORB = np.array([255, 120, 255], np.float32)    # BGR  pink spark


def load_lines(path):
    here = os.path.dirname(os.path.abspath(__file__))
    full = path if os.path.isabs(path) else os.path.join(here, path)
    img = cv2.imdecode(np.fromfile(full, np.uint8), cv2.IMREAD_GRAYSCALE)
    ink = (255 - img).astype(np.float32) / 255.0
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


class Pulse:
    def __init__(self, path=IMAGE, seed=7):
        rng = np.random.default_rng(seed)
        self.lines = load_lines(path)[..., None]
        self.core = (self.lines ** 1.8) * np.float32(65.0)
        self.yy = np.arange(H, dtype=np.float32)
        self.xx = np.arange(W, dtype=np.float32)[None, :, None]
        self.grad_y = gradient(self.yy)[:, None, :]
        self.target = sample_targets(self.lines[..., 0], N, rng)

        # bottom ECG strip only (used for the opening flatline -> spike -> shatter)
        ecg_mask = np.zeros_like(self.lines)
        ecg_mask[525:, :, 0] = self.lines[525:, :, 0]
        # exclude rising ribbons above the ECG baseline/spikes
        ecg_mask[:645, :360, 0] = 0.0
        ecg_mask[:615, 360:, 0] = 0.0
        self.ecg_lines = ecg_mask
        self.ecg_src = sample_targets(ecg_mask[..., 0], N, rng)
        self.ecol = gradient(self.ecg_src[:, 1])

        self.ball = sphere(N)[rng.permutation(N)]
        self.ball *= (1 + rng.normal(0, .07, N).astype(np.float32))[:, None]
        self.delay = (self.target[:, 1] / H) * 1.3 + rng.random(N) * .4
        self.swirl = rng.normal(0, 60, N).astype(np.float32)
        self.tcol = gradient(self.target[:, 1])
        self.center = np.array([W / 2, H * .45], np.float32)
        self.R = 210.0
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

        sg = np.zeros((H, W), np.float32)
        cv2.circle(sg, (300, 663), 14, 1.0, -1)
        self.spark_glow = cv2.GaussianBlur(sg, (0, 0), 18)[..., None] * 8 * ORB

    def ball_pos(self, t, grow=1.0):
        a, tilt = t * 1.6, .35
        p = self.ball
        x = p[:, 0] * np.cos(a) + p[:, 2] * np.sin(a)
        z = -p[:, 0] * np.sin(a) + p[:, 2] * np.cos(a)
        y = p[:, 1] * np.cos(tilt) - z * np.sin(tilt)
        z = p[:, 1] * np.sin(tilt) + z * np.cos(tilt)
        xy = self.center + np.stack([x, y], 1) * self.R * grow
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

        # 0  lonely flatline creeps across, strikes a spark, and trembles to life
        if t < 1.55:
            scan_x = 20.0 + min(1.0, t / 1.45) * (W - 40.0)
            mask = np.clip((scan_x - self.xx) / 24.0, 0, 1)
            head = np.exp(-((scan_x - self.xx) / 10.0) ** 2)
            row = self.grad_y * mask * .95 + 255 * head * .85
            np.multiply(self.ecg_lines, row, out=cv)
            amp = .6 + 3.2 * np.exp(-((t - .88) / .28) ** 2) if t > .72 else .35
            dy = float(amp * np.sin(t * 95.0))
            dx = float(amp * .45 * np.cos(t * 72.0))
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            cv[:] = cv2.warpAffine(cv, M, (W, H))
            if t > .72:
                vis = (self.ecg_src[:, 0] < scan_x) & (self.ecg_src[:, 0] > 280)
                jit = self.ecg_src.copy()
                jit[:, 1] += np.sin(t * 85.0 + self.swirl) * amp * 1.6
                jit[:, 0] += np.cos(t * 65.0 + self.swirl) * amp * .6
                splat(cv, jit, self.ecol, vis.astype(np.float32) * .45)
            sk = np.exp(-((t - .82) / .18) ** 2)
            if sk > .01:
                cv += self.spark_glow * sk

        # 1  the heartbeat shatters into the spinning bluish sphere
        elif t < 2.45:
            cv.fill(0)
            u = float(ease((t - 1.55) / .9))
            xy1, d = self.ball_pos(t)
            xy = self.ecg_src * (1 - u) + xy1 * u
            col = self.ecol * (1 - u) + bcol * u
            alpha = ones * 1.4 * (1 - u) + d * d * 1.6 * u
            splat(cv, xy, col, alpha)
            cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)

        # 2  the sphere spins + flash at center
        elif t < 3.8:
            cv.fill(0)
            xy, d = self.ball_pos(t)
            splat(cv, xy, bcol, d * d * 1.6)
            cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)

        # 3  particles swirl outward into the ECG + rising stars + heart
        elif t < 6.0:
            cv.fill(0)
            xy0, d = self.ball_pos(3.8)
            u = ease((t - 3.8 - self.delay * .65) / 1.25)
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

        # 4  light sweeps down and lights up the living heart
        else:
            reveal = (t - 6.0) / 2.2
            fade = max(0.0, 1.0 - float(ease(reveal)))
            beat = 0.0
            if reveal > 1.0:
                ph = (t - 8.2) % 1.0
                beat = (np.exp(-((ph - .15) / .06) ** 2) * .22
                        + np.exp(-((ph - .34) / .08) ** 2) * .13)
            if fade > .01:
                cv.fill(0)
                twinkle = .6 + .4 * np.sin(t * 6 + self.swirl)
                splat(cv, self.target, self.tcol, ones * fade * twinkle * 1.4)
                cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)
                particles = cv.copy()
                self.draw_art(reveal, 1.0 + beat)
                cv += particles
            else:
                self.draw_art(reveal, 1.0 + beat)
            if beat > .02:
                dy = float(beat * 7.5 * np.sin(t * 110.0))
                cv[:] = cv2.warpAffine(cv, np.float32([[1, 0, 0], [0, 1, dy]]), (W, H))

        orb_k = np.exp(-((t - 3.35) / .52) ** 2)
        if orb_k > .01:
            cv += self.orb_glow * orb_k

        cv2.resize(cv, (W // 2, H // 2), dst=self.small,
                   interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(self.small, (0, 0), 3.5, dst=self.small)
        cv2.resize(self.small, (W, H), dst=self.glow,
                   interpolation=cv2.INTER_LINEAR)
        k = .8 - .52 * float(ease((t - 6.0) / 2.0)) if t > 1.55 else .28
        cv2.addWeighted(cv, 1.0, self.glow, k, 0.0, dst=cv)
        return cv2.convertScaleAbs(cv)

    def frames(self):
        for i in range(int(DURATION * FPS)):
            yield self.frame(i / FPS / SLOW)


if __name__ == "__main__":
    z = Pulse()
    if "--save" in sys.argv:
        here = os.path.dirname(os.path.abspath(__file__))
        os.makedirs(os.path.join(here, "out"), exist_ok=True)
        out_path = os.path.join(here, "out", "pulse.mp4")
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
            cv2.imshow("pulse", f)
            ms = max(1, int((t0 + (i + 1) / FPS - time.perf_counter()) * 1000))
            if cv2.waitKey(ms) == 27:
                break
        cv2.waitKey(0)
