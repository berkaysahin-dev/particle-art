# particle-canyon

A canyon stone arch under a river of stars that breaks into 15,000 particles and unfolds with flowing Milky Way stardust, streaming meteors, and shimmering night-sky waves.

`canyon.py` animates the line engraving (`canyon.png`) with NumPy and OpenCV.

<p align="center">
  <img src="docs/preview.png" width="480" alt="Particle canyon">
</p>

## What happens

![stages](docs/stages.jpg)

1. The sandstone canyon arch, lone traveler, and Milky Way sky open beneath drifting stardust.
2. The scene shatters and pulls into a spinning 3D particle sphere.
3. A flash of light at the center of the sphere.
4. Every particle swirls outward into its spot across the canyon walls, natural bridge, and galaxy band.
5. Light sweeps across the full engraving while stardust flows diagonally behind the stone arch, meteors streak across the sky, and nebula waves shimmer smoothly.

The whole thing runs for 14 seconds at 60 FPS.

## Run it

Double-click `start.bat` on Windows (or run `python start.py`) to install dependencies automatically and choose a mode, or run manually:

```bash
pip install -r requirements.txt
python canyon.py           # live window, ESC to quit
python canyon.py --save    # writes out/canyon.mp4
```

## Vertical video

`make_reel.py` renders a 1080x1920 video with the animation on top and the Command Prompt session scrolling the source code below.

<p align="center">
  <img src="docs/video.jpg" width="300" alt="Vertical video preview">
</p>

```bash
python make_reel.py         # out/canyon_reel.mp4
```

It pipes frames into `ffmpeg`, so that needs to be on your PATH. The terminal panel uses Consolas and Segoe UI from the Windows fonts folder; change `FONT` and `UI_FONT` in `make_reel.py` on macOS or Linux.

## Settings

At the top of `canyon.py`:

| Setting | What it does |
|---|---|
| `N` | number of particles |
| `FPS` | frame rate |
| `DURATION` | length in seconds |
| `SLOW` | stretches or squeezes the timing |
| `TOP`, `MID`, `BOT` | gradient colors (BGR) |
| `ORB` | color of the flash |
| `IMAGE` | the drawing to use; any black line art on white works |

## License

[MIT](LICENSE)
