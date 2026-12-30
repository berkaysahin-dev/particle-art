"""Renders the Instagram reel: zeus.py animation on the left, its own source scrolling on the right.
Output: out/zeus_reel.mp4 (1080x1920, 30 fps, H.264, silent - add the audio inside Instagram)."""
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
import zeus  # noqa: E402

RW, RH = 1080, 1920
ART_X = 0
BAND_Y = (RH - zeus.H) // 2
CODE_X = zeus.W + 20
CODE_W = RW - CODE_X
FONT = "C:/Windows/Fonts/consola.ttf"
FS, LH = 14, 18
TAB_H = 30

# VS Code Dark+ palette (RGB)
COLORS = [
    (Token.Comment, (106, 153, 85)),
    (Token.Literal.String.Doc, (106, 153, 85)),
    (Token.Literal.String, (206, 145, 120)),
    (Token.Literal.Number, (181, 206, 168)),
    (Token.Keyword, (197, 134, 192)),
    (Token.Name.Builtin, (220, 220, 170)),
    (Token.Name.Function, (220, 220, 170)),
    (Token.Name.Class, (78, 201, 176)),
    (Token.Name.Namespace, (78, 201, 176)),
    (Token.Operator, (212, 212, 212)),
    (Token.Name, (156, 220, 254)),
]
DEFAULT = (212, 212, 212)
EDITOR_BG = (30, 30, 30)


def color_for(tok):
    for t, c in COLORS:
        if tok in t:
            return c
    return DEFAULT


def render_code(src):
    font = _load_font(FONT, FS, 'mono')
    lines = src.splitlines()
    gutter = 40
    img = Image.new("RGB", (CODE_W, len(lines) * LH + 40), EDITOR_BG)
    d = ImageDraw.Draw(img)
    x, y, line = gutter, 6, 1
    d.text((4, y), f"{line:>3}", font=font, fill=(110, 118, 129))
    for tok, val in lex(src, PythonLexer()):
        parts = val.split("\n")
        for k, part in enumerate(parts):
            if k:
                line += 1
                x, y = gutter, y + LH
                d.text((4, y), f"{line:>3}", font=font, fill=(110, 118, 129))
            if part:
                d.text((x, y), part, font=font, fill=color_for(tok))
                x += font.getlength(part)
    return np.array(img)[:, :, ::-1].copy()  # BGR


def editor_chrome():
    font = _load_font(FONT, 13, 'mono')
    bar = Image.new("RGB", (CODE_W, TAB_H), (37, 37, 38))
    d = ImageDraw.Draw(bar)
    d.rectangle([0, 0, 110, TAB_H], fill=EDITOR_BG)
    d.rectangle([0, 0, 110, 1], fill=(0, 122, 204))
    d.text((12, 8), "zeus.py", font=font, fill=(230, 230, 230))
    d.ellipse([92, 12, 98, 18], fill=(230, 230, 230))
    return np.array(bar)[:, :, ::-1].copy()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    src = open("zeus.py", encoding="utf-8").read()
    code = render_code(src)
    chrome = editor_chrome()
    view_h = zeus.H - TAB_H
    scroll_max = max(0, code.shape[0] - view_h)

    os.makedirs("out", exist_ok=True)
    out = os.path.join("out", "zeus_reel.mp4")
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{RW}x{RH}", "-r", str(zeus.FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", out,
    ], stdin=subprocess.PIPE)

    z = zeus.Zeus()
    total = int(zeus.DURATION * zeus.FPS)
    for i, art in enumerate(z.frames()):
        t = i / zeus.FPS
        frame = np.zeros((RH, RW, 3), np.uint8)
        frame[BAND_Y:BAND_Y + zeus.H, ART_X:ART_X + zeus.W] = art
        # code scrolls like someone reading through it, settles before the end
        p = float(zeus.ease((t - .8) / 16.0))
        off = int(p * scroll_max)
        panel = frame[BAND_Y:BAND_Y + zeus.H, CODE_X:CODE_X + CODE_W]
        panel[:TAB_H] = chrome
        panel[TAB_H:] = code[off:off + view_h]
        ff.stdin.write(frame.tobytes())
        if i % 60 == 0:
            print(f"{i}/{total}", flush=True)
    ff.stdin.close()
    ff.wait()
    print("saved", out, "exit", ff.returncode)


if __name__ == "__main__":
    main()
