"""Renders the vertical 9:16 video: 3D snow globe on top (62%), bright live-scrolling Python code below (38%).
Output: out/snowglobe_reel.mp4 (1080x1920, 60 fps, H.264, silent).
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
import snowglobe as mod  # noqa: E402

RW, RH = 1080, 1920
ART_H = mod.H  # 1185
HDR_Y = 1200
CODE_Y = 1244
CODE_H = RH - CODE_Y - 18  # 658
CODE_X = 48
CODE_W = RW - CODE_X * 2

FONT_MONO = "C:/Windows/Fonts/consola.ttf"
FONT_SERIF = "C:/Windows/Fonts/georgia.ttf"
FS, LH = 17, 23

COLORS = [
    (Token.Comment, (124, 158, 134)),
    (Token.Literal.String.Doc, (124, 158, 134)),
    (Token.Literal.String, (255, 210, 140)),
    (Token.Literal.Number, (162, 236, 178)),
    (Token.Keyword, (216, 170, 255)),
    (Token.Name.Builtin, (246, 236, 176)),
    (Token.Name.Function, (252, 232, 162)),
    (Token.Name.Class, (132, 232, 210)),
    (Token.Name.Namespace, (132, 232, 210)),
    (Token.Operator, (224, 230, 240)),
    (Token.Name, (184, 224, 252)),
]
DEFAULT = (228, 234, 244)


def color_for(tok):
    for t, c in COLORS:
        if tok in t:
            return c
    return DEFAULT


def render_header():
    img = Image.new("RGB", (RW, 40), (0, 0, 0))
    d = ImageDraw.Draw(img)
    f = _load_font(FONT_SERIF, 22, 'serif')
    d.text((54, 6), "snowglobe.py", font=f, fill=(238, 236, 226))
    return np.array(img, dtype=np.uint8)[:, :, ::-1].copy()


def render_code_sheet(src):
    """Pre-render the full syntax-highlighted source file into a crisp high-contrast BGR strip."""
    font = _load_font(FONT_MONO, FS, 'mono')
    lines = src.splitlines()
    sheet_h = (len(lines) + 8) * LH + 60
    img = Image.new("RGB", (CODE_W, sheet_h), (0, 0, 0))
    d = ImageDraw.Draw(img)

    gutter = 62
    x, y, line = gutter, 16, 1
    d.text((6, y), f"{line:>4}", font=font, fill=(108, 118, 136))
    for tok, val in lex(src, PythonLexer()):
        parts = val.split("\n")
        for k, part in enumerate(parts):
            if k:
                line += 1
                x, y = gutter, y + LH
                d.text((6, y), f"{line:>4}", font=font, fill=(108, 118, 136))
            if part:
                d.text((x, y), part, font=font, fill=color_for(tok))
                x += font.getlength(part)
    return np.array(img, dtype=np.uint8)[:, :, ::-1].copy()


def build_fade_mask():
    """Smooth top/bottom edge fade keeping the core scrolling code bright and legible."""
    m = np.ones(CODE_H, dtype=np.float32)
    top_n = 52
    bot_n = 72
    m[:top_n] = np.linspace(0.0, 1.0, top_n, dtype=np.float32) ** 1.25
    m[-bot_n:] = np.linspace(1.0, 0.0, bot_n, dtype=np.float32) ** 1.25
    return m[:, None, None]


def scroll_ease(u):
    """Smooth scroll decelerating calmly to settle on # Merry Christmas 2027."""
    u = float(np.clip(u, 0.0, 1.0))
    return 1.0 - (1.0 - u) ** 2.25


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    src = open("snowglobe.py", encoding="utf-8").read()
    hdr = render_header()
    sheet = render_code_sheet(src)
    fade = build_fade_mask()
    max_y = max(0, sheet.shape[0] - CODE_H)

    os.makedirs("out", exist_ok=True)
    out = os.path.join("out", "snowglobe_reel.mp4")
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{RW}x{RH}", "-r", str(mod.FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", out,
    ], stdin=subprocess.PIPE)

    scene = mod.SnowGlobe()
    total = int(mod.DURATION * mod.FPS)
    for i, art in enumerate(scene.frames()):
        frame = np.zeros((RH, RW, 3), dtype=np.uint8)
        frame[:ART_H, :RW] = art
        frame[HDR_Y:HDR_Y + 40, :RW] = hdr

        t = i / mod.FPS
        sy = int(max_y * scroll_ease(t / (mod.DURATION - 1.3)))
        crop = sheet[sy:sy + CODE_H].astype(np.float32) * fade
        frame[CODE_Y:CODE_Y + CODE_H, CODE_X:CODE_X + CODE_W] = crop.astype(np.uint8)

        ff.stdin.write(frame.tobytes())
        if i % 150 == 0:
            print(f"{i}/{total}", flush=True)

    ff.stdin.close()
    ff.wait()
    print(f"Saved {out} (exit {ff.returncode})")


if __name__ == "__main__":
    main()
