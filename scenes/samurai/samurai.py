"""
 Crimson Ronin Katana Draw  -  made of particles
 pip install numpy opencv-python
 python samurai.py            (live window)
 python samurai.py --save     (writes out/samurai.mp4)
"""
import os
import subprocess
import sys
import time
import numpy as np
import cv2

W, H = 900, 1200         # 3:4 canvas
FPS = 60
SLOW = 14.0 / 11.0       # >1 = slower
DURATION = 14.0          # seconds
N = 15000                # particles
IMG_SHEATHED = "sheathed.png"
IMG_DRAWN = "drawn.png"

# BGR palette: pearl silver-white -> crimson red -> deep ruby
TOP = np.array([235, 240, 255], np.float32)
MID = np.array([62, 42, 255], np.float32)
BOT = np.array([34, 16, 175], np.float32)
ORB = np.array([110, 95, 255], np.float32)

# Drawn katana spine control points (hilt -> mid-blade -> tip)
BLADE_P0 = np.array([252.0, 468.0], np.float32)
BLADE_P1 = np.array([152.0, 342.0], np.float32)
BLADE_P2 = np.array([92.0, 198.0], np.float32)


def load_lines(path):
    here = os.path.dirname(os.path.abspath(__file__))
    full = path if os.path.isabs(path) else os.path.join(here, path)
    img = cv2.imdecode(np.fromfile(full, np.uint8), cv2.IMREAD_GRAYSCALE)
    ink = (255 - img).astype(np.float32) / 255.0
    s = min((W - 30) / ink.shape[1], (H - 30) / ink.shape[0])
    ink = cv2.resize(ink, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    avg = cv2.GaussianBlur(ink, (0, 0), 3.0)
    ink = np.clip(ink * 1.30 - avg * .36, 0, 1)
    ink = np.clip((ink - .06) / .94, 0, 1) ** .88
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
    ys, xs = np.nonzero(lines > 0.20)
    w = lines[ys, xs] ** 1.8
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


def bezier_blade(u):
    u = np.asarray(u, np.float32)[..., None]
    return ((1 - u) ** 2) * BLADE_P0 + 2 * (1 - u) * u * BLADE_P1 + (u ** 2) * BLADE_P2


class Samurai:
    def __init__(self, seed=7):
        rng = np.random.default_rng(seed)
        self.sh_lines = load_lines(IMG_SHEATHED)[..., None]
        self.sh_core = (self.sh_lines ** 1.8) * np.float32(55.0)
        self.sh_src = sample_targets(self.sh_lines[..., 0], N, rng)
        self.sh_col = gradient(self.sh_src[:, 1])

        self.dr_lines = load_lines(IMG_DRAWN)[..., None]
        self.dr_core = (self.dr_lines ** 1.8) * np.float32(55.0)
        self.dr_dst = sample_targets(self.dr_lines[..., 0], N, rng)
        self.dr_col = gradient(self.dr_dst[:, 1])

        self.yy = np.arange(H, dtype=np.float32)
        self.grad_y = gradient(self.yy)[:, None, :]

        # Drifting crimson sakura petals & lower cloak embers
        K = 95
        self.pet_x0 = rng.uniform(80, W - 120, K).astype(np.float32)
        self.pet_y0 = rng.uniform(160, H - 140, K).astype(np.float32)
        self.pet_vx = rng.uniform(18.0, 44.0, K).astype(np.float32)
        self.pet_vy = rng.uniform(14.0, 34.0, K).astype(np.float32)
        self.pet_ph = rng.uniform(0, 2 * np.pi, K).astype(np.float32)

        # Crescent katana slash wind grains sweeping upward past blade tip
        M = 180
        self.arc_u0 = rng.uniform(0.0, 1.0, M).astype(np.float32)
        self.arc_rad = rng.normal(0.0, 14.0, M).astype(np.float32)
        self.arc_sp = rng.uniform(0.32, 0.58, M).astype(np.float32)
        self.arc_ph = rng.uniform(0, 2 * np.pi, M).astype(np.float32)

        self.ball = sphere(N)[rng.permutation(N)]
        self.ball *= (1 + rng.normal(0, .07, N).astype(np.float32))[:, None]
        self.delay = (self.dr_dst[:, 1] / H) * 1.2 + rng.random(N) * .4
        self.swirl = rng.normal(0, 75, N).astype(np.float32)
        self.center = np.array([W * .48, H * .44], np.float32)
        self.R = 250.0
        self.ones = np.ones(N, np.float32)
        self.white = np.full((N, 3), 255, np.float32)
        self.bcol = self.white * .36 + self.dr_col * .64
        self.cv = np.zeros((H, W, 3), np.float32)
        self.small = np.zeros((H // 2, W // 2, 3), np.float32)
        self.glow = np.zeros((H, W, 3), np.float32)

        g = np.zeros((H, W), np.float32)
        cx, cy = map(int, self.center)
        cv2.circle(g, (cx, cy), 22, 1.0, -1)
        self.orb_glow = cv2.GaussianBlur(g, (0, 0), 26)[..., None] * 9 * ORB

        # Glint glow sprite on sheathed hilt & drawn tsuba
        sg = np.zeros((H, W), np.float32)
        cv2.circle(sg, (int(BLADE_P0[0]), int(BLADE_P0[1])), 16, 1.0, -1)
        self.hilt_glow = cv2.GaussianBlur(sg, (0, 0), 20)[..., None] * 8 * ORB

        hg = np.zeros((H, W), np.float32)
        cv2.circle(hg, (345, 595), 14, 1.0, -1)
        self.sheath_glow = cv2.GaussianBlur(hg, (0, 0), 18)[..., None] * 7 * ORB

    def ball_pos(self, t, grow=1.0):
        a, tilt = t * 1.65, .35
        p = self.ball
        x = p[:, 0] * np.cos(a) + p[:, 2] * np.sin(a)
        z = -p[:, 0] * np.sin(a) + p[:, 2] * np.cos(a)
        y = p[:, 1] * np.cos(tilt) - z * np.sin(tilt)
        z = p[:, 1] * np.sin(tilt) + z * np.cos(tilt)
        xy = self.center + np.stack([x, y], 1) * self.R * grow
        depth = (z + 1.6) / 2.6
        return xy, depth

    def draw_art(self, lines, core, reveal=1.0):
        band, pos = 180, reveal * (H + 180)
        y = self.yy[:, None, None]
        mask = np.clip((pos - y) / band, 0, 1)
        edge = np.exp(-((pos - band * .5 - y) / 20) ** 2)
        row = self.grad_y * mask * .92 + 255 * edge * .78
        np.multiply(lines, row, out=self.cv)
        self.cv += core * mask

    def draw_petals(self, t, alpha_scale=1.0):
        cyc = (t * 0.28) % 1.0
        px = (self.pet_x0 + self.pet_vx * (t % 3.6) + np.sin(t * 2.2 + self.pet_ph) * 14.0) % W
        py = (self.pet_y0 + self.pet_vy * (t % 3.6)) % H
        life = np.sin(np.pi * ((t * 0.45 + self.pet_ph / (2 * np.pi)) % 1.0))
        a = life * alpha_scale * 1.2
        pts = np.stack([px, py], 1).astype(np.float32)
        col = gradient(py) * .65 + 255 * .35
        splat(self.cv, pts, col, a.astype(np.float32))

    def draw_katana_fx(self, t, alpha_scale=1.0):
        # Sweeping slash aura arcing past blade tip toward eclipse top
        u = (self.arc_u0 + t * self.arc_sp) % 1.0
        ang = 2.65 - u * 1.35
        cx_a, cy_a = 335.0, 390.0
        rad = 265.0 + u * 25.0 + self.arc_rad
        ax = cx_a + np.cos(ang) * rad
        ay = cy_a - np.sin(ang) * rad
        fade = np.sin(np.pi * u) * (.55 + .45 * np.sin(t * 6.0 + self.arc_ph)) * alpha_scale * 1.35
        pts = np.stack([ax, ay], 1).astype(np.float32)
        col = gradient(ay) * .5 + 255 * .5
        splat(self.cv, pts, col, fade.astype(np.float32))

        # Metallic specular glint traveling up the curved katana edge
        gu = ((t - 5.35) % 2.15) / 1.15
        if 0.0 <= gu <= 1.0:
            gp = bezier_blade(gu)
            gx, gy = float(gp[0]), float(gp[1])
            gf = float(np.sin(np.pi * gu)) * alpha_scale
            cv2.circle(self.cv, (int(gx), int(gy)), 4, (255 * gf, 255 * gf, 255 * gf), -1, cv2.LINE_AA)
            cv2.circle(self.cv, (int(gx), int(gy)), 9, (120 * gf, 110 * gf, 255 * gf), 1, cv2.LINE_AA)
            # Trailing sparks off moving blade highlight
            us = np.clip(gu - np.linspace(0.02, 0.16, 12), 0.0, 1.0)
            sp = bezier_blade(us)
            sp[:, 0] += np.sin(t * 19.0 + np.arange(12)) * 4.0
            sp[:, 1] -= np.arange(12) * 1.5
            splat(self.cv, sp, np.full((12, 3), 255, np.float32),
                  np.linspace(1.2, 0.2, 12, dtype=np.float32) * gf)

    def frame(self, t):
        cv = self.cv
        ones = self.ones

        # 0  sheathed stance under falling crimson petals + hilt glint
        if t < 1.00:
            self.draw_art(self.sh_lines, self.sh_core, 1.0)
            self.draw_petals(t, .85)
            sk = np.exp(-((t - .78) / .14) ** 2)
            if sk > .01:
                cv += self.sheath_glow * sk

        # 1  sheathed samurai shatters into 15,000 swirling particles
        elif t < 1.95:
            cv.fill(0)
            u = float(ease((t - 1.00) / .95))
            xy1, d = self.ball_pos(t)
            xy = self.sh_src * (1 - u) + xy1 * u
            col = self.sh_col * (1 - u) + self.bcol * u
            alpha = ones * 1.4 * (1 - u) + d * d * 1.6 * u
            splat(cv, xy, col, alpha)
            cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)

        # 2  eclipse sphere spins + flash of drawn steel
        elif t < 3.15:
            cv.fill(0)
            xy, d = self.ball_pos(t)
            splat(cv, xy, self.bcol, d * d * 1.6)
            cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)

        # 3  particles whip outward along sword-slash arcs into drawn blade pose
        elif t < 5.20:
            cv.fill(0)
            xy0, d = self.ball_pos(3.15)
            u = ease((t - 3.15 - self.delay * .6) / 1.25)
            mx = u[:, None]
            dx = self.dr_dst[:, 0] - xy0[:, 0]
            dy = self.dr_dst[:, 1] - xy0[:, 1]
            side = np.stack([-dy, dx], 1)
            side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-6
            arc = np.sin(np.pi * u)[:, None] * self.swirl[:, None] * side
            xy = xy0 * (1 - mx) + self.dr_dst * mx + arc
            col = self.bcol * (1 - mx) + self.dr_col * mx
            splat(cv, xy, col, ones * (d * d * (1 - u) + u) * 1.5)
            cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)

        # 4  katana drawn! metallic edge glint, wind slash & drifting sakura petals
        else:
            reveal = (t - 5.20) / 1.65
            fade = max(0.0, 1.0 - float(ease(reveal)))
            if fade > .01:
                cv.fill(0)
                twinkle = .6 + .4 * np.sin(t * 6 + self.swirl)
                splat(cv, self.dr_dst, self.dr_col, ones * fade * twinkle * 1.4)
                cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)
                particles = cv.copy()
                self.draw_art(self.dr_lines, self.dr_core, reveal)
                cv += particles
            else:
                self.draw_art(self.dr_lines, self.dr_core, reveal)

            live = float(ease((t - 5.35) / .85))
            if live > .01:
                self.draw_petals(t, live)
                self.draw_katana_fx(t, live)

            # Tsuba steel flash + damped micro tremor on unsheathe lock
            hk = np.exp(-((t - 5.55) / .22) ** 2)
            if hk > .01:
                cv += self.hilt_glow * hk
            if 5.35 < t < 5.95:
                sh = np.exp(-(t - 5.35) * 6.5) * 4.0
                sx = float(sh * np.sin(t * 95.0))
                sy = float(sh * np.cos(t * 82.0))
                cv[:] = cv2.warpAffine(cv, np.float32([[1, 0, sx], [0, 1, sy]]), (W, H))

        orb_k = np.exp(-((t - 2.68) / .50) ** 2)
        if orb_k > .01:
            cv += self.orb_glow * orb_k

        cv2.resize(cv, (W // 2, H // 2), dst=self.small,
                   interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(self.small, (0, 0), 3.5, dst=self.small)
        cv2.resize(self.small, (W, H), dst=self.glow,
                   interpolation=cv2.INTER_LINEAR)
        k = .78 - .52 * float(ease((t - 5.20) / 1.8)) if t > 1.00 else .26
        cv2.addWeighted(cv, 1.0, self.glow, k, 0.0, dst=cv)
        return cv2.convertScaleAbs(cv)

    def frames(self):
        for i in range(int(DURATION * FPS)):
            yield self.frame(i / FPS / SLOW)


if __name__ == "__main__":
    z = Samurai()
    if "--save" in sys.argv:
        here = os.path.dirname(os.path.abspath(__file__))
        os.makedirs(os.path.join(here, "out"), exist_ok=True)
        out_path = os.path.join(here, "out", "samurai.mp4")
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
            cv2.imshow("samurai", f)
            ms = max(1, int((t0 + (i + 1) / FPS - time.perf_counter()) * 1000))
            if cv2.waitKey(ms) == 27:
                break
        cv2.destroyAllWindows()
