"""Renders the vertical 9:16 video: 3D raytraced ASCII Morpho butterfly on top (68%), scrolling Python code below (32%).
Output: out/morpho_reel.mp4 (1080x1920, 60 fps, H.264, silent) + docs/{preview.png, stages.jpg, video.jpg}.
"""
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def _load_font(path, size, family='mono'):
    import sys as _sys, pathlib as _pl
    _root = str(_pl.Path(__file__).resolve().parents[2])
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from font_utils import load_font
    return load_font(path, size, family)

from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Token

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import morpho as mod  # noqa: E402

RW, RH = 1080, 1920
ART_H = mod.H  # 1308 (exact 68% vertical split)
HDR_Y = ART_H + 10
CODE_Y = ART_H + 54
CODE_H = RH - CODE_Y - 18  # 540 px scrolling terminal viewport
CODE_X = 46
CODE_W = RW - CODE_X * 2

FONT_MONO = "C:/Windows/Fonts/consola.ttf"
FS, LH = 16, 22

# Sleek sapphire-cyan-violet dark studio syntax palette harmonized with the Morpho butterfly
COLORS = [
    (Token.Comment, (108, 122, 146)),
    (Token.Literal.String.Doc, (124, 138, 162)),
    (Token.Literal.String, (132, 232, 255)),
    (Token.Literal.Number, (162, 238, 206)),
    (Token.Keyword, (192, 152, 255)),
    (Token.Name.Builtin, (238, 228, 186)),
    (Token.Name.Function, (148, 214, 255)),
    (Token.Name.Class, (138, 242, 224)),
    (Token.Name.Namespace, (138, 242, 224)),
    (Token.Operator, (206, 216, 232)),
    (Token.Name, (208, 224, 248)),
]
DEFAULT = (224, 230, 242)


def color_for(tok):
    for t, c in COLORS:
        if tok in t:
            return c
    return DEFAULT


def save_img(path, bgr, quality=92):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ext = os.path.splitext(path)[1].lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, bgr, params)
    if ok:
        buf.tofile(path)


def render_header():
    img = Image.new("RGB", (RW, 36), (0, 0, 0))
    d = ImageDraw.Draw(img)
    f = _load_font(FONT_MONO, 21, 'mono')
    d.text((52, 6), "morpho.py", font=f, fill=(214, 222, 236))
    return np.array(img, dtype=np.uint8)[:, :, ::-1].copy()


def render_code_sheet(src):
    """Pre-render the full syntax-highlighted source file into a crisp BGR strip."""
    font = _load_font(FONT_MONO, FS, 'mono')
    lines = src.splitlines()
    sheet_h = (len(lines) + 8) * LH + 60
    img = Image.new("RGB", (CODE_W, sheet_h), (0, 0, 0))
    d = ImageDraw.Draw(img)

    gutter = 58
    x, y, line = gutter, 16, 1
    d.text((6, y), f"{line:>3}", font=font, fill=(92, 104, 124))
    for tok, val in lex(src, PythonLexer()):
        parts = val.split("\n")
        for k, part in enumerate(parts):
            if k:
                line += 1
                x, y = gutter, y + LH
                d.text((6, y), f"{line:>3}", font=font, fill=(92, 104, 124))
            if part:
                d.text((x, y), part, font=font, fill=color_for(tok))
                x += font.getlength(part)
    return np.array(img, dtype=np.uint8)[:, :, ::-1].copy()


def build_fade_mask():
    """Smooth top/bottom edge fade keeping the scrolling code clean and readable."""
    m = np.ones(CODE_H, dtype=np.float32)
    top_n = 44
    bot_n = 68
    m[:top_n] = np.linspace(0.0, 1.0, top_n, dtype=np.float32) ** 1.25
    m[-bot_n:] = np.linspace(1.0, 0.0, bot_n, dtype=np.float32) ** 1.25
    return m[:, None, None]


def scroll_y_for(t, start_y, end_y):
    """Hold cleanly on the Easy Config block for 1.5s, then glide smoothly downward through the 3D raytracer."""
    if t <= 1.5:
        return float(start_y)
    u = float(np.clip((t - 1.5) / (mod.DURATION - 1.9), 0.0, 1.0))
    e = u * u * (3.0 - 2.0 * u)
    return start_y + (end_y - start_y) * e


def compose_frame(art_bgr, hdr, sheet, fade, y_pos):
    frame = np.zeros((RH, RW, 3), dtype=np.uint8)
    frame[:ART_H] = art_bgr
    edge = np.linspace(1.0, 0.0, 24, dtype=np.float32)[:, None, None]
    frame[ART_H - 24:ART_H] = (frame[ART_H - 24:ART_H].astype(np.float32) * edge).astype(np.uint8)

    frame[HDR_Y:HDR_Y + hdr.shape[0]] = hdr
    y0 = int(np.clip(round(y_pos), 0, max(0, sheet.shape[0] - CODE_H)))
    crop = sheet[y0:y0 + CODE_H].astype(np.float32) * fade
    frame[CODE_Y:CODE_Y + CODE_H, CODE_X:CODE_X + CODE_W] = np.clip(crop, 0, 255).astype(np.uint8)
    return frame


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    src = open("morpho.py", encoding="utf-8").read()
    hdr = render_header()
    sheet = render_code_sheet(src)
    fade = build_fade_mask()

    # Start right on Easy Config Variables (WING_THEME, OPENING_TEXT, CLOSING_TEXT, WINGBEAT_HZ)
    start_y = 14 * LH
    end_y = min(max(start_y + 100, sheet.shape[0] - CODE_H), start_y + 390 * LH)

    os.makedirs("out", exist_ok=True)
    os.makedirs("docs", exist_ok=True)
    out = os.path.join("out", "morpho_reel.mp4")
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{RW}x{RH}", "-r", str(mod.FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", out,
    ], stdin=subprocess.PIPE)

    scene = mod.MorphoScene()
    stage_idx = {int(0.3 * mod.FPS): 0, int(2.4 * mod.FPS): 1, int(6.2 * mod.FPS): 2, int(10.8 * mod.FPS): 3}
    stage_frames = [None] * 4
    preview_idx = int(10.8 * mod.FPS)
    video_snap_idx = int(10.8 * mod.FPS)

    for i in range(mod.TOTAL_FRAMES):
        t = i / mod.FPS
        art = scene.frame(t)
        frame = compose_frame(art, hdr, sheet, fade, scroll_y_for(t, start_y, end_y))
        ff.stdin.write(frame.tobytes())

        if i in stage_idx:
            stage_frames[stage_idx[i]] = art.copy()
        if i == preview_idx:
            save_img(os.path.join("docs", "preview.png"), art)
        if i == video_snap_idx:
            save_img(os.path.join("docs", "video.jpg"), cv2.resize(frame, (540, 960), interpolation=cv2.INTER_AREA), quality=92)
        if i % 150 == 0:
            print(f"{i}/{mod.TOTAL_FRAMES}", flush=True)

    ff.stdin.close()
    ff.wait()

    if all(f is not None for f in stage_frames):
        strip = np.hstack([cv2.resize(f, (420, 509), interpolation=cv2.INTER_AREA) for f in stage_frames])
        save_img(os.path.join("docs", "stages.jpg"), strip, quality=92)

    print(f"Saved {out} (exit {ff.returncode})")


if __name__ == "__main__":
    main()
