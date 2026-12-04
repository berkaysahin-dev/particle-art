"""
 2027  -  a New Year tree, made of particles
 pip install numpy opencv-python
 python newyear.py            (live window)
 python newyear.py --save     (writes newyear.mp4)
"""
import sys
import numpy as np
import cv2

W, H = 600, 830          # canvas
FPS = 30
SLOW = 13.5 / 11.0       # >1 = slower
DURATION = 13.5          # seconds
N = 12000                # particles
IMAGE = "tree.png"

TOP = np.array([235, 255, 120], np.float32)    # BGR  electric cyan
MID = np.array([255, 150, 40], np.float32)     # BGR  sky blue
BOT = np.array([255, 70, 120], np.float32)     # BGR  violet
ORB = np.array([255, 120, 255], np.float32)    # BGR  pink spark


def load_lines(path):
    raw = np.fromfile(path, np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    ink = 255 - img                                   # white lines on black
    ys, xs = np.where(ink > 40)
    ink = ink[ys.min():ys.max(), xs.min():xs.max()]
    s = min((W - 40) / ink.shape[1], (H - 40) / ink.shape[0])
    ink = cv2.resize(ink, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    out = np.zeros((H, W), np.float32)
    oy, ox = (H - ink.shape[0]) // 2, (W - ink.shape[1]) // 2
    out[oy:oy + ink.shape[0], ox:ox + ink.shape[1]] = ink / 255.0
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
    x = pts[:, 0].astype(int)
    y = pts[:, 1].astype(int)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (alpha > 0)
    np.add.at(canvas, (y[ok], x[ok]), col[ok] * alpha[ok, None])


class NewYear:
    def __init__(self, path=IMAGE, seed=7):
        rng = np.random.default_rng(seed)
        self.lines = load_lines(path)
        self.color_art = self.lines[..., None] * gradient(np.arange(H)[:, None] * np.ones((1, W)))
        self.target = sample_targets(self.lines, N, rng)
        self.ball = sphere(N)[rng.permutation(N)]
        self.ball *= (1 + rng.normal(0, .07, N).astype(np.float32))[:, None]
        self.delay = (self.target[:, 1] / H) * 1.3 + rng.random(N) * .4
        self.swirl = rng.normal(0, 60, N).astype(np.float32)
        self.tcol = gradient(self.target[:, 1])
        self.center = np.array([W / 2, H * .45], np.float32)
        self.R = 210.0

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

    def finished(self, t, reveal=1.0):
        band = 160
        yy = np.arange(H, dtype=np.float32)[:, None, None]
        mask = np.clip((reveal * (H + band) - yy) / band, 0, 1)
        edge = np.exp(-((reveal * (H + band) - band * .5 - yy) / 18) ** 2)
        return self.color_art * mask * .8 + 255 * edge * self.lines[..., None] * .9

    def frame(self, t):
        cv = np.zeros((H, W, 3), np.float32)
        ones = np.ones(N, np.float32)
        white = np.full((N, 3), 255, np.float32)

        # 0  open on the finished tree, right away
        if t < .7:
            pulse = 1 + .25 * np.sin(t * 14)
            cv += self.finished(t) * pulse
            splat(cv, self.target, self.tcol, ones * .8)

        # 1  it shatters into a spinning ball
        elif t < 1.6:
            u = float(ease((t - .7) / .9))
            xy1, d = self.ball_pos(t)
            xy = self.target * (1 - u) + xy1 * u
            col = self.tcol * (1 - u) + white * u
            splat(cv, xy, col, ones * 1.5)

        # 2  the ball spins
        elif t < 3.0:
            xy, d = self.ball_pos(t)
            splat(cv, xy, white * .55 + self.tcol * .45, d * d * 1.6)

        # 3  every piece flies back to its place
        elif t < 5.4:
            xy0, d = self.ball_pos(3.0)
            u = ease((t - 3.0 - self.delay * .7) / 1.3)
            mx = u[:, None]
            side = np.stack([-(self.target[:, 1] - xy0[:, 1]), self.target[:, 0] - xy0[:, 0]], 1)
            side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-6
            arc = np.sin(np.pi * u)[:, None] * self.swirl[:, None] * side
            xy = xy0 * (1 - mx) + self.target * mx + arc
            col = white * (1 - mx) + self.tcol * mx
            splat(cv, xy, col, ones * (d * d * (1 - u) + u) * 1.5)

        # 4  the light sweeps down and the tree lights up
        else:
            reveal = (t - 5.4) / 2.2
            cv += self.finished(t, reveal)
            fade = 1 - .8 * float(ease(reveal))
            twinkle = .6 + .4 * np.sin(t * 6 + self.swirl)
            splat(cv, self.target, self.tcol, ones * fade * twinkle * 1.5)

        # a spark at the center of the ball
        orb_k = np.exp(-((t - 2.6) / .6) ** 2)
        if orb_k > .01:
            g = np.zeros((H, W), np.float32)
            cx, cy = map(int, self.center)
            cv2.circle(g, (cx, cy), 18, 1.0, -1)
            g = cv2.GaussianBlur(g, (0, 0), 22) * 9
            cv += g[..., None] * ORB * orb_k

        cv = cv2.GaussianBlur(cv, (0, 0), .6)
        glow = cv2.GaussianBlur(cv, (0, 0), 9)
        out = cv + glow * (.8 - .45 * float(ease((t - 5.4) / 2.0)) if t > .7 else .45)
        return np.clip(out, 0, 255).astype(np.uint8)

    def frames(self):
        for i in range(int(DURATION * FPS)):
            yield self.frame(i / FPS / SLOW)


if __name__ == "__main__":
    z = NewYear()
    if "--save" in sys.argv:
        vw = cv2.VideoWriter("newyear.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for f in z.frames():
            vw.write(f)
        vw.release()
    else:
        for f in z.frames():
            cv2.imshow("2027", f)
            if cv2.waitKey(1000 // FPS) == 27:
                break
        cv2.waitKey(0)
