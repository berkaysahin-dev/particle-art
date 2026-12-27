# morpho

3D raytraced ASCII bioluminescent Morpho butterfly animation in Python, NumPy, OpenCV, and Pillow. Intersects 47,088 continuous rays per frame against aeroelastically flexed 3D wings and a slender capsule-traced body and antennae, featuring thin-film structural iridescence, radiating dark velvet venation, pearl-white marginal spots, and swirling 3D wingtip stardust vortices.

Customizable config variables at the top of `morpho.py`: `WING_THEME` (`"morpho"`, `"monarch"`, `"sakura"`), `OPENING_TEXT`, `CLOSING_TEXT`, and `WINGBEAT_HZ`.

![Preview](docs/preview.png)

## Stages

![Animation stages](docs/stages.jpg)

## Vertical Reel Output

![Vertical reel layout](docs/video.jpg)

## Usage

```bash
python morpho.py          # Live OpenCV preview (ESC to quit)
python morpho.py --save   # Render out/morpho.mp4 (1080x1308, 60 fps)
python make_reel.py       # Render out/morpho_reel.mp4 (1080x1920, 60 fps)
```
