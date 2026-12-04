"""
 Ringed Horizon  -  made of particles
 pip install numpy opencv-python
 python horizon.py            (live window)
 python horizon.py --save     (writes out/horizon.mp4)
"""
import os
import subprocess
import sys
import time
import numpy as np
import cv2

W, H = 960, 720          # 4:3 landscape canvas
FPS = 60
SLOW = 14.0 / 11.0       # >1 = slower
DURATION = 14.0          # seconds
N = 15000                # particles
IMAGE = "horizon.png"

PX, PY, PR = 570.0, 340.0, 190.0   # gas giant center & radius
RING_TILT = np.deg2rad(-30.5)

TOP = np.array([245, 255, 130], np.float32)    # BGR  electric cyan
MID = np.array([255, 175, 70], np.float32)     # BGR  sky blue
BOT = np.array([255, 120, 195], np.float32)    # BGR  violet
ORB = np.array([255, 120, 255], np.float32)    # BGR  pink spark


def load_lines(path):
    here = os.path.dirname(os.path.abspath(__file__))
    full = path if os.path.isabs(path) else os.path.join(here, path)
    img = cv2.imdecode(np.fromfile(full, np.uint8), cv2.IMREAD_GRAYSCALE)
    ink = (255 - img).astype(np.float32) / 255.0
    s = min((W - 24) / ink.shape[1], (H - 24) / ink.shape[0])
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


class Horizon:
    def __init__(self, path=IMAGE, seed=7):
        rng = np.random.default_rng(seed)
        self.lines = load_lines(path)[..., None]
        self.core = (self.lines ** 1.8) * np.float32(62.0)
        self.yy = np.arange(H, dtype=np.float32)
        self.xx = np.arange(W, dtype=np.float32)
        self.grad_y = gradient(self.yy)[:, None, :]
        self.target = sample_targets(self.lines[..., 0], N, rng)

        gx = self.xx[None, :]
        gy = self.yy[:, None]

        # Planet interior & sky wave masks for subtle living shimmer
        dist_p = np.hypot(gx - PX, gy - PY)
        self.planet_mask = np.clip((PR - dist_p) / 14.0, 0.0, 1.0)[..., None]
        self.sky_mask = np.clip((455.0 - gy) / 45.0, 0.0, 1.0) * np.clip((dist_p - PR) / 25.0, 0.0, 1.0)
        self.sky_mask = self.sky_mask[..., None]

        # Orbiting icy ring grains around the gas giant
        M = 280
        self.ring_th = rng.uniform(0, 2 * np.pi, M).astype(np.float32)
        self.ring_a = rng.uniform(240.0, 392.0, M).astype(np.float32)
        self.ring_w = rng.uniform(0.28, 0.56, M).astype(np.float32)
        self.ring_ph = rng.uniform(0, 2 * np.pi, M).astype(np.float32)

        # Shooting meteor seeds
        self.meteors = [
            (720, 48, 0.0, 2.3, 180.0),
            (380, 22, 0.75, 2.1, 165.0),
            (920, 130, 1.45, 2.4, 195.0),
            (540, 35, 2.05, 1.9, 150.0),
            (260, 70, 2.55, 2.2, 160.0),
        ]

        # Rising canyon sparks near the astronaut
        K = 75
        self.dust_x = rng.uniform(90, 410, K).astype(np.float32)
        self.dust_y0 = rng.uniform(430, 680, K).astype(np.float32)
        self.dust_sp = rng.uniform(14.0, 32.0, K).astype(np.float32)
        self.dust_ph = rng.uniform(0, 2 * np.pi, K).astype(np.float32)

        self.ball = sphere(N)[rng.permutation(N)]
        self.ball *= (1 + rng.normal(0, .07, N).astype(np.float32))[:, None]
        self.delay = (self.target[:, 0] / W) * 1.15 + rng.random(N) * .45
        self.swirl = rng.normal(0, 65, N).astype(np.float32)
        self.tcol = gradient(self.target[:, 1])
        self.center = np.array([W * .53, H * .48], np.float32)
        self.R = 205.0
        self.ones = np.ones(N, np.float32)
        self.white = np.full((N, 3), 255, np.float32)
        self.bcol = self.white * .45 + self.tcol * .55
        self.cv = np.zeros((H, W, 3), np.float32)
        self.small = np.zeros((H // 2, W // 2, 3), np.float32)
        self.glow = np.zeros((H, W, 3), np.float32)

        g = np.zeros((H, W), np.float32)
        cx, cy = map(int, self.center)
        cv2.circle(g, (cx, cy), 18, 1.0, -1)
        self.orb_glow = cv2.GaussianBlur(g, (0, 0), 24)[..., None] * 9 * ORB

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

    def draw_art(self, lines, core, reveal=1.0, t_live=0.0):
        band, pos = 180, reveal * (W + 180)
        x = self.xx[None, :, None]
        mask = np.clip((pos - x) / band, 0, 1)
        edge = np.exp(-((pos - band * .5 - x) / 22) ** 2)

        # Travelling shimmer along sky nebula ribbons and planet storm bands
        wave = 1.0
        if t_live > 0.0:
            neb_w = 0.22 * np.sin(self.xx[None, :] * .016 - t_live * 2.5 + self.yy[:, None] * .018)
            plt_w = 0.16 * np.sin(self.xx[None, :] * .022 + self.yy[:, None] * .03 - t_live * 3.2)
            mod = 1.0 + neb_w[..., None] * self.sky_mask + plt_w[..., None] * self.planet_mask
            wave = np.clip(mod, 0.72, 1.32)

        row = (self.grad_y * mask * .95 + 255 * edge * .85) * wave
        np.multiply(lines, row, out=self.cv)
        self.cv += core * (mask * wave)

    def draw_live_cosmos(self, t, alpha_scale=1.0):
        # Orbiting ice & stardust particles along tilted planet ring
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
            col = gradient(pts[:, 1]) * .6 + 255 * .4
            tw = (.55 + .45 * np.sin(t * 5.0 + self.ring_ph[vis])) * alpha_scale * 1.45
            splat(self.cv, pts, col, tw)

        # Diagonal streaming shooting stars across the night sky
        dx, dy = -0.78, 0.62
        for sx0, sy0, offset, period, length in self.meteors:
            u = ((t - 4.8 + offset) % period) / period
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
                        c = (255 * bri, 245 * bri, 200 * bri)
                        cv2.line(self.cv, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])),
                                 c, 2 if k < 4 else 1, cv2.LINE_AA)
                if hy < 475 and np.hypot(hx - PX, hy - PY) > PR + 8.0:
                    cv2.circle(self.cv, (int(hx), int(hy)), 2, (255 * fade, 255 * fade, 230 * fade), -1, cv2.LINE_AA)

        # Rising glowing dust motes from the canyon cliff
        dy_cur = self.dust_y0 - ((t * self.dust_sp) % 145.0)
        dx_cur = self.dust_x + np.sin(t * 2.2 + self.dust_ph) * 7.0
        rise_u = (self.dust_y0 - dy_cur) / 145.0
        d_alpha = np.sin(np.pi * rise_u) * alpha_scale * 1.15
        d_pts = np.stack([dx_cur, dy_cur], 1).astype(np.float32)
        d_col = gradient(dy_cur) * .55 + 255 * .45
        splat(self.cv, d_pts, d_col, d_alpha.astype(np.float32))

    def frame(self, t):
        cv = self.cv
        ones, bcol = self.ones, self.bcol

        # 0  full horizon calm opening under gentle stardust (~1s)
        if t < 0.80:
            self.draw_art(self.lines, self.core, 1.0, t_live=t * .5)
            dy_cur = self.dust_y0 - ((t * self.dust_sp * .7) % 120.0)
            dx_cur = self.dust_x + np.sin(t * 2.0 + self.dust_ph) * 5.0
            d_pts = np.stack([dx_cur, dy_cur], 1).astype(np.float32)
            d_col = gradient(dy_cur) * .55 + 255 * .45
            splat(cv, d_pts, d_col,
                  np.sin(np.pi * ((self.dust_y0 - dy_cur) / 120.0)).astype(np.float32) * .9)

        # 1  scene breaks into 15,000 swirling particles pulling into a sphere
        elif t < 1.70:
            cv.fill(0)
            u = float(ease((t - 0.80) / .9))
            xy1, d = self.ball_pos(t)
            xy = self.target * (1 - u) + xy1 * u
            col = self.tcol * (1 - u) + bcol * u
            alpha = ones * 1.4 * (1 - u) + d * d * 1.6 * u
            splat(cv, xy, col, alpha)
            cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)

        # 2  the sphere spins + flash at center
        elif t < 2.90:
            cv.fill(0)
            xy, d = self.ball_pos(t)
            splat(cv, xy, bcol, d * d * 1.6)
            cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)

        # 3  particles unfurl into the full cosmic landscape
        elif t < 4.90:
            cv.fill(0)
            xy0, d = self.ball_pos(2.90)
            u = ease((t - 2.90 - self.delay * .6) / 1.2)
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

        # 4  living ringed horizon: light sweep, orbiting ice stones, meteors & nebula shimmer
        else:
            reveal = (t - 4.90) / 1.75
            fade = max(0.0, 1.0 - float(ease(reveal)))
            if fade > .01:
                cv.fill(0)
                twinkle = .6 + .4 * np.sin(t * 6 + self.swirl)
                splat(cv, self.target, self.tcol, ones * fade * twinkle * 1.4)
                cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)
                particles = cv.copy()
                self.draw_art(self.lines, self.core, reveal, t_live=t)
                cv += particles
            else:
                self.draw_art(self.lines, self.core, reveal, t_live=t)

            live_alpha = float(ease((t - 5.10) / 1.1))
            if live_alpha > .01:
                self.draw_live_cosmos(t, live_alpha)

        orb_k = np.exp(-((t - 2.43) / .50) ** 2)
        if orb_k > .01:
            cv += self.orb_glow * orb_k

        cv2.resize(cv, (W // 2, H // 2), dst=self.small,
                   interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(self.small, (0, 0), 3.5, dst=self.small)
        cv2.resize(self.small, (W, H), dst=self.glow,
                   interpolation=cv2.INTER_LINEAR)
        k = .8 - .52 * float(ease((t - 4.90) / 1.8)) if t > 0.80 else .28
        cv2.addWeighted(cv, 1.0, self.glow, k, 0.0, dst=cv)
        return cv2.convertScaleAbs(cv)

    def frames(self):
        for i in range(int(DURATION * FPS)):
            yield self.frame(i / FPS / SLOW)


if __name__ == "__main__":
    z = Horizon()
    if "--save" in sys.argv:
        here = os.path.dirname(os.path.abspath(__file__))
        os.makedirs(os.path.join(here, "out"), exist_ok=True)
        out_path = os.path.join(here, "out", "horizon.mp4")
        ff = subprocess.Popen([
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
            "-c:v", "libx264", "-preset", "slow", "-crf", "16",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path,
        ], stdin=subprocess.PIPE)
        for f in z.frames():
            ff.stdin.write(f.tobytes())
        ff.stdin.close()
        ff.wait()
    else:
        t0 = time.perf_counter()
        for i, f in enumerate(z.frames()):
            cv2.imshow("horizon", f)
            ms = max(1, int((t0 + (i + 1) / FPS - time.perf_counter()) * 1000))
            if cv2.waitKey(ms) == 27:
                break
        cv2.destroyAllWindows()
