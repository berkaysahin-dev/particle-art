# bouquet

3D ASCII pink rose bouquet animation in Python, NumPy, OpenCV, and Pillow. Opens on a macro view of a layered parametric 3D rose with drifting petals, pulls back to reveal seven sculpted roses framed by broad emerald leaves, bundled stems, a satin silver-white bow, and a swaying hanging gift tag.

Customizable config variables at the top of `bouquet.py`: `RECIPIENT_NAME`, `OPENING_TEXT`, `CLOSING_TEXT`, and `ACCENT_THEME` (`"pink"`, `"red"`, `"white"`).

![Preview](docs/preview.png)

## Stages

![Animation stages](docs/stages.jpg)

## Vertical Reel Output

![Vertical reel layout](docs/video.jpg)

## Usage

```bash
python bouquet.py                  # Live OpenCV preview (ESC to quit)
python bouquet.py --save           # Render out/bouquet.mp4 (1080x1306, 60 fps)
python make_reel.py                # Render out/bouquet_reel.mp4 (1080x1920, 60 fps)
```
