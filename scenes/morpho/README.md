# morpho

3D raytraced ASCII bioluminescent Morpho butterfly & glowing hearts animation in Python, NumPy, OpenCV, and Pillow. Opens cleanly centered on the full butterfly unfolding its aeroelastically flexed 3D wings with thin-film sapphire-cyan-violet iridescence, radiating dark velvet venation, luminous pearl marginal spots, swirling 3D wingtip stardust vortices, and orbiting 3D micro-ASCII glowing hearts that gather into a constellation halo for the finale.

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
