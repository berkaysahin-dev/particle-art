"""
 Thread of Fate  -  made of particles
 pip install numpy opencv-python
 python thread.py            (live window)
 python thread.py --save     (writes out/thread.mp4)
"""
import os
import subprocess
import sys
import time
import numpy as np
import cv2

W, H = 900, 1200         # 3:4 canvas
FPS = 60
DURATION = 14.0          # seconds
N = 15000                # particles
IMG_LEFT = "left_hand.png"
IMG_RIGHT = "right_hand.png"

# BGR palette: pearl silver-white hands + vivid crimson thread & embers
SILVER_TOP = np.array([250, 248, 245], np.float32)
SILVER_BOT = np.array([205, 200, 205], np.float32)
CRIMSON = np.array([62, 34, 255], np.float32)
CRIMSON_HOT = np.array([150, 140, 255], np.float32)

# Exact anchors on the resting close composition (W=900, H=1200)
L_CENTER = np.array([260.0, 825.0], np.float32)
R_CENTER = np.array([635.0, 325.0], np.float32)
L_WRIST_A = np.array([115.0, 905.0], np.float32)
L_WRIST_B = np.array([235.0, 995.0], np.float32)
L_KNUCKLE = np.array([386.0, 568.0], np.float32)
L_FINGER = np.array([426.0, 524.0], np.float32)

R_FINGER = np.array([464.0, 558.0], np.float32)
R_PALM = np.array([588.0, 405.0], np.float32)
R_WRIST_A = np.array([676.0, 134.0], np.float32)
R_WRIST_B = np.array([768.0, 212.0], np.float32)


def load_sprite(path):
    here = os.path.dirname(os.path.abspath(__file__))
    full = path if os.path.isabs(path) else os.path.join(here, path)
    img = cv2.imdecode(np.fromfile(full, np.uint8), cv2.IMREAD_GRAYSCALE)
    ink = (255 - img).astype(np.float32) / 255.0
    if ink.shape != (H, W):
        ink = cv2.resize(ink, (W, H), interpolation=cv2.INTER_AREA)
    avg = cv2.GaussianBlur(ink, (0, 0), 3.0)
    ink = np.clip(ink * 1.28 - avg * .32, 0, 1)
    return np.clip((ink - .05) / .95, 0, 1) ** .88


def ease(t):
    t = np.clip(t, 0, 1)
    return np.where(t < .5, 4 * t ** 3, 1 - (-2 * t + 2) ** 3 / 2)


def sample_targets(lines, n, rng):
    ys, xs = np.nonzero(lines > 0.18)
    w = lines[ys, xs] ** 1.7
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


def hand_xform(t):
    """Return left & right rigid transforms converging smoothly toward center."""
    reach = float(ease((t - 0.6) / 8.2))
    gap = 1.0 - reach

    # Left hand glides upward-right from lower-left; slight gentle pitch rotation
    ldx, ldy = -148.0 * gap, 185.0 * gap
    lang = -4.5 * gap
    # Right hand glides downward-left from upper-right
    rdx, rdy = 148.0 * gap, -185.0 * gap
    rang = -4.5 * gap

    ML = cv2.getRotationMatrix2D((float(L_CENTER[0]), float(L_CENTER[1])), lang, 1.0)
    ML[0, 2] += ldx
    ML[1, 2] += ldy

    MR = cv2.getRotationMatrix2D((float(R_CENTER[0]), float(R_CENTER[1])), rang, 1.0)
    MR[0, 2] += rdx
    MR[1, 2] += rdy
    return ML, MR, reach


def xform_pts(M, pts):
    p = np.asarray(pts, np.float32)
    single = (p.ndim == 1)
    if single:
        p = p[None, :]
    out = p @ M[:, :2].T + M[:, 2][None, :]
    return out[0] if single else out


def catmull_rom(ctrl, samples_per_seg=24):
    pts = [ctrl[0]] + list(ctrl) + [ctrl[-1]]
    out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        ts = np.linspace(0, 1, samples_per_seg, endpoint=False, dtype=np.float32)[:, None]
        t2, t3 = ts * ts, ts * ts * ts
        seg = 0.5 * ((2 * p1) + (-p0 + p2) * ts
                     + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                     + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
        out.append(seg)
    out.append(np.array([ctrl[-1]], np.float32))
    return np.vstack(out).astype(np.float32)


class ThreadScene:
    def __init__(self, seed=7):
        rng = np.random.default_rng(seed)
        self.l_lines = load_sprite(IMG_LEFT)
        self.r_lines = load_sprite(IMG_RIGHT)

        n_l = N // 2
        n_r = N - n_l
        self.l_pts = sample_targets(self.l_lines, n_l, rng)
        self.r_pts = sample_targets(self.r_lines, n_r, rng)

        # Organic stardust clouds scattered cleanly around each arm's starting pose
        ML0, MR0, _ = hand_xform(0.0)
        l_pts0 = xform_pts(ML0, self.l_pts)
        r_pts0 = xform_pts(MR0, self.r_pts)
        self.l_src = l_pts0 + rng.normal(0.0, 78.0, (n_l, 2)).astype(np.float32)
        self.r_src = r_pts0 + rng.normal(0.0, 78.0, (n_r, 2)).astype(np.float32)

        self.l_delay = rng.random(n_l).astype(np.float32) * .75
        self.r_delay = rng.random(n_r).astype(np.float32) * .75
        self.l_swirl = rng.normal(0, 52, n_l).astype(np.float32)
        self.r_swirl = rng.normal(0, 52, n_r).astype(np.float32)

        self.silver_l = np.full((n_l, 3), SILVER_TOP, np.float32)
        self.silver_r = np.full((n_r, 3), SILVER_TOP, np.float32)
        self.crimson_l = np.full((n_l, 3), CRIMSON, np.float32)
        self.crimson_r = np.full((n_r, 3), CRIMSON, np.float32)

        # Floating crimson & silver dust sparks across scene
        K = 140
        self.dust_x = rng.uniform(40, W - 40, K).astype(np.float32)
        self.dust_y = rng.uniform(60, H - 60, K).astype(np.float32)
        self.dust_sp = rng.uniform(10.0, 26.0, K).astype(np.float32)
        self.dust_ph = rng.uniform(0, 2 * np.pi, K).astype(np.float32)
        self.dust_is_red = rng.random(K) < 0.65

        # Fingertip spark bursts emitted at near-touch climax (not a center sphere)
        M = 220
        ang = rng.uniform(0, 2 * np.pi, M).astype(np.float32)
        spd = rng.uniform(28.0, 145.0, M).astype(np.float32)
        self.burst_v = np.stack([np.cos(ang) * spd, np.sin(ang) * spd], 1).astype(np.float32)
        self.burst_red = rng.random(M) < 0.62

        self.cv = np.zeros((H, W, 3), np.float32)
        self.small = np.zeros((H // 2, W // 2, 3), np.float32)
        self.glow = np.zeros((H, W, 3), np.float32)

    def draw_hand_layer(self, t, ML, MR, line_gain):
        if line_gain <= 0.01:
            return
        lw = cv2.warpAffine(self.l_lines, ML, (W, H), flags=cv2.INTER_LINEAR)
        rw = cv2.warpAffine(self.r_lines, MR, (W, H), flags=cv2.INTER_LINEAR)
        combined = np.maximum(lw, rw)[..., None]
        core = (combined ** 1.7) * np.float32(55.0)
        yy = (np.arange(H, dtype=np.float32) / H)[:, None, None]
        col = SILVER_TOP * (1.0 - yy) + SILVER_BOT * yy
        self.cv += (combined * col * 0.92 + core) * line_gain

    def draw_thread(self, t, ML, MR, reach, vis):
        if vis <= 0.01:
            return
        lwa = xform_pts(ML, L_WRIST_A)
        lwb = xform_pts(ML, L_WRIST_B)
        lk = xform_pts(ML, L_KNUCKLE)
        lf = xform_pts(ML, L_FINGER)
        rf = xform_pts(MR, R_FINGER)
        rp = xform_pts(MR, R_PALM)
        rwa = xform_pts(MR, R_WRIST_A)
        rwb = xform_pts(MR, R_WRIST_B)

        # Gentle S-curve dip across fingertip gap when distant; pulls smoothly as fingers converge
        mid = (lf + rf) * 0.5
        sag = (1.0 - reach) * 46.0 + 18.0 * reach + 4.0 * np.sin(t * 2.6)
        bridge = np.array([mid[0] + 12.0 * (1.0 - reach), mid[1] + sag], np.float32)
        l_loop = np.array([lwa[0] - 24.0, lwa[1] + 52.0], np.float32)
        l_arc = np.array([(lwb[0] + lk[0]) * .5 + 52.0, (lwb[1] + lk[1]) * .5 + 28.0], np.float32)
        r_loop = np.array([rwb[0] + 22.0, rwb[1] - 44.0], np.float32)

        ctrl = [l_loop, lwa, lwb, l_arc, lk, bridge, rf, rp, rwa, rwb, r_loop]
        curve = catmull_rom(ctrl, samples_per_seg=22)

        # Draw glowing crimson thread + additive luminous pulse
        pts_i = np.round(curve).astype(np.int32).reshape(-1, 1, 2)
        glow_col = tuple((CRIMSON * (0.68 * vis)).tolist())
        core_col = tuple((CRIMSON_HOT * (1.18 * vis)).tolist())
        cv2.polylines(self.cv, [pts_i], False, glow_col, 4, cv2.LINE_AA)
        cv2.polylines(self.cv, [pts_i], False, core_col, 2, cv2.LINE_AA)

        # Additive pulse spark racing smoothly along the thread
        pu = 0.5 + 0.44 * np.sin(t * 2.1)
        idx = int(pu * (len(curve) - 1))
        splat(self.cv, curve[max(0, idx - 2):min(len(curve), idx + 3)],
              np.full((min(5, len(curve)), 3), 255, np.float32),
              np.full(min(5, len(curve)), 1.6 * vis, np.float32))

        # Luminous crimson stardust shedding along the thread
        sample_idx = np.linspace(0, len(curve) - 1, 90, dtype=np.int32)
        tp = curve[sample_idx].copy()
        tp[:, 0] += np.sin(t * 4.5 + sample_idx * .7) * (6.0 + 4.0 * (1.0 - reach))
        tp[:, 1] += np.cos(t * 3.8 + sample_idx * .9) * (6.0 + 4.0 * (1.0 - reach))
        cols = np.full((len(tp), 3), CRIMSON_HOT, np.float32)
        splat(self.cv, tp, cols, np.full(len(tp), 1.15 * vis, np.float32))

    def frame(self, t):
        cv = self.cv
        cv.fill(0)
        ML, MR, reach = hand_xform(t)

        l_dst = xform_pts(ML, self.l_pts)
        r_dst = xform_pts(MR, self.r_pts)

        # 1. Particle formation phase (0.0 -> 2.8s): scatter clouds swirl onto moving hands
        form_t = np.clip((t - 0.1) / 2.4, 0.0, 1.0)
        ul = ease((t - 0.1 - self.l_delay * .7) / 1.55)
        ur = ease((t - 0.1 - self.r_delay * .7) / 1.55)

        def swirl_pos(src, dst, u, swirl):
            mx = u[:, None]
            dx = dst[:, 0] - src[:, 0]
            dy = dst[:, 1] - src[:, 1]
            side = np.stack([-dy, dx], 1)
            side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-6
            arc = np.sin(np.pi * u)[:, None] * swirl[:, None] * side
            return src * (1 - mx) + dst * mx + arc

        l_xy = swirl_pos(self.l_src, l_dst, ul, self.l_swirl)
        r_xy = swirl_pos(self.r_src, r_dst, ur, self.r_swirl)

        # Ongoing particle shimmer over moving hands (trailing embers as hands move!)
        line_gain = float(ease((t - 1.35) / 1.45))
        part_alpha = max(0.38, 1.4 - 0.85 * line_gain)
        trail = (1.0 - reach) * 14.0 + 1.5
        l_jit = l_xy + np.stack([-trail * np.abs(np.sin(self.l_swirl + t * 5)),
                                 trail * np.abs(np.cos(self.l_swirl + t * 4))], 1).astype(np.float32) * 0.45
        r_jit = r_xy + np.stack([trail * np.abs(np.sin(self.r_swirl + t * 5)),
                                 -trail * np.abs(np.cos(self.r_swirl + t * 4))], 1).astype(np.float32) * 0.45

        splat(cv, l_jit, self.silver_l * .85 + self.crimson_l * .15,
              np.full(len(l_jit), part_alpha, np.float32))
        splat(cv, r_jit, self.silver_r * .85 + self.crimson_r * .15,
              np.full(len(r_jit), part_alpha, np.float32))
        cv2.GaussianBlur(cv, (0, 0), .6, dst=cv)

        # 2. Crisp steel-plate hand engravings moving continuously closer
        self.draw_hand_layer(t, ML, MR, line_gain)

        # 3. Dynamic crimson thread woven between the moving hands
        thread_vis = float(ease((t - 1.2) / 1.2))
        self.draw_thread(t, ML, MR, reach, thread_vis)

        # 4. Fingertip ember burst when hands converge to a breath apart (no circle/sphere)
        if t > 8.4:
            bt = t - 8.4
            fade_b = float(np.sin(np.pi * np.clip(bt / 3.6, 0.0, 1.0))) * 1.45
            if fade_b > .01:
                lf = xform_pts(ML, L_FINGER)
                rf = xform_pts(MR, R_FINGER)
                touch = (lf + rf) * 0.5
                disp = self.burst_v * (bt ** 0.78)
                bp = touch[None, :] + disp
                bcol = np.where(self.burst_red[:, None], CRIMSON_HOT, SILVER_TOP)
                splat(cv, bp, bcol.astype(np.float32),
                      np.full(len(bp), fade_b, np.float32))
                sk = float(np.exp(-((t - 8.85) / .28) ** 2))
                if sk > .01:
                    tx, ty = int(touch[0]), int(touch[1])
                    y0, y1 = max(0, ty - 36), min(H, ty + 37)
                    x0, x1 = max(0, tx - 36), min(W, tx + 37)
                    yy_s, xx_s = np.ogrid[y0 - ty:y1 - ty, x0 - tx:x1 - tx]
                    rad = np.exp(-(xx_s * xx_s + yy_s * yy_s) / 95.0).astype(np.float32)[..., None]
                    cv[y0:y1, x0:x1] += rad * CRIMSON_HOT * (1.8 * sk)

        # 5. Soft ambient crimson & silver stardust floating throughout
        dy = (self.dust_y - t * self.dust_sp) % H
        dx = self.dust_x + np.sin(t * 1.8 + self.dust_ph) * 8.0
        da = (0.45 + 0.55 * np.sin(t * 3.5 + self.dust_ph)) * 0.95
        dpts = np.stack([dx, dy], 1).astype(np.float32)
        dcol = np.where(self.dust_is_red[:, None], CRIMSON_HOT, SILVER_TOP).astype(np.float32)
        splat(cv, dpts, dcol, da.astype(np.float32))

        cv2.resize(cv, (W // 2, H // 2), dst=self.small, interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(self.small, (0, 0), 3.5, dst=self.small)
        cv2.resize(self.small, (W, H), dst=self.glow, interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(cv, 1.0, self.glow, 0.42, 0.0, dst=cv)
        return cv2.convertScaleAbs(cv)

    def frames(self):
        for i in range(int(DURATION * FPS)):
            yield self.frame(i / FPS)


if __name__ == "__main__":
    z = ThreadScene()
    if "--save" in sys.argv:
        here = os.path.dirname(os.path.abspath(__file__))
        os.makedirs(os.path.join(here, "out"), exist_ok=True)
        out_path = os.path.join(here, "out", "thread.mp4")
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
            cv2.imshow("thread", f)
            ms = max(1, int((t0 + (i + 1) / FPS - time.perf_counter()) * 1000))
            if cv2.waitKey(ms) == 27:
                break
        cv2.destroyAllWindows()
