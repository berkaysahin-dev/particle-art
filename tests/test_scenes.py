import pathlib
import py_compile
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from font_utils import load_font


def test_all_python_files_compile():
    py_files = [
        p for p in ROOT.rglob("*.py")
        if ".git" not in p.parts and "__pycache__" not in p.parts
    ]
    assert len(py_files) >= 40
    for f in py_files:
        py_compile.compile(str(f), doraise=True)


def test_no_raw_truetype_calls_remain_in_make_reel():
    for reel in sorted(ROOT.rglob("make_reel.py")):
        src = reel.read_text(encoding="utf-8")
        assert "ImageFont.truetype(" not in src, f"Raw ImageFont.truetype found in {reel}"


def test_load_font_falls_back_cleanly_on_missing_windows_path():
    for family in ("mono", "sans", "serif"):
        font = load_font("/nonexistent/C:/Windows/Fonts/missing.ttf", 16, family=family)
        assert font is not None
