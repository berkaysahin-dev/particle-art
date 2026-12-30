"""Cross-platform Pillow font loader for particle-art reel generators."""

from PIL import ImageFont

_FALLBACKS = {
    "mono": [
        "C:/Windows/Fonts/consola.ttf",
        "DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Monaco.ttf",
    ],
    "sans": [
        "C:/Windows/Fonts/segoeui.ttf",
        "DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ],
    "serif": [
        "C:/Windows/Fonts/georgia.ttf",
        "DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/System/Library/Fonts/Times.ttc",
    ],
}


def load_font(path: str, size: int, family: str = "mono"):
    """Load preferred font path if available; fall back cleanly on Linux/macOS."""
    candidates = [path] + _FALLBACKS.get(family, _FALLBACKS["mono"])
    for candidate in candidates:
        if not candidate:
            continue
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default(size)
