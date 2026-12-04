# particle-cosmos

A spiral galaxy that morphs into Saturn, collapses into a spinning sphere, and unfolds into a deep-space scene with a black hole, Saturn, and a galaxy made of 15,000 particles.

`cosmos.py` animates the line engravings (`galaxy.png`, `saturn.png`, `cosmos.png`) with NumPy and OpenCV.

<p align="center">
  <img src="docs/preview.png" width="420" alt="Particle cosmos">
</p>

## What happens

![stages](docs/stages.jpg)

1. The spiral galaxy opens on screen.
2. Its particles morph into ringed Saturn.
3. Saturn collapses into a spinning sphere with a flash of light at the center.
4. All 15,000 particles burst back to form the black hole, Saturn, and galaxy together.
5. A bright line sweeps down and lights the cosmos up in a cyan to violet gradient.

The whole thing runs for 14 seconds at 60 FPS.

## Run it

Double-click `start.bat` on Windows (or run `python start.py`) to install dependencies automatically and choose a mode, or run manually:

```bash
pip install -r requirements.txt
python cosmos.py           # live window, ESC to quit
python cosmos.py --save    # writes out/cosmos.mp4
```

## Vertical video

`make_reel.py` renders a 1080x1920 video with the animation on the left and the source scrolling on the right.

<p align="center">
  <img src="docs/video.jpg" width="300" alt="Vertical video preview">
</p>

```bash
python make_reel.py         # out/cosmos_reel.mp4
```

It pipes frames into `ffmpeg`, so that needs to be on your PATH. The code panel uses Consolas from the Windows fonts folder; change `FONT` in `make_reel.py` on macOS or Linux.

## Settings

At the top of `cosmos.py`:

| Setting | What it does |
|---|---|
| `N` | number of particles |
| `FPS` | frame rate |
| `DURATION` | length in seconds |
| `SLOW` | stretches or squeezes the timing |
| `TOP`, `MID`, `BOT` | gradient colors (BGR) |
| `ORB` | color of the flash |
| `IMAGE` | final combined space engraving |

## License

MIT
