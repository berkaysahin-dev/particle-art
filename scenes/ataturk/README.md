# particle-ataturk

A crimson and pearl-white engraving of Mustafa Kemal Atatürk under a crescent and star that breaks into 15,000 particles and rises back together.

`ataturk.py` animates the line engraving (`ataturk.png`) with NumPy and OpenCV.

<p align="center">
  <img src="docs/preview.png" width="420" alt="Particle Ataturk">
</p>

## What happens

![stages](docs/stages.jpg)

1. The engraved portrait and crescent star appear gently amid rising ember particles.
2. Everything dissolves and pulls into a spinning 3D sphere.
3. A warm crimson-white flash at the center of the sphere.
4. Every particle swirls outward to its spot on the portrait and crescent star.
5. Light sweeps down and lights the drawing up in a pearl-white to deep ruby gradient while embers drift upward.

The whole thing runs for 14 seconds at 60 FPS.

## Run it

Double-click `start.bat` on Windows (or run `python start.py`) to install dependencies automatically and choose a mode, or run manually:

```bash
pip install -r requirements.txt
python ataturk.py           # live window, ESC to quit
python ataturk.py --save    # writes out/ataturk.mp4
```

## Vertical video

`make_reel.py` renders a 1080x1920 video with the animation on the left and the source scrolling on the right.

<p align="center">
  <img src="docs/video.jpg" width="300" alt="Vertical video preview">
</p>

```bash
python make_reel.py         # out/ataturk_reel.mp4
```

It pipes frames into `ffmpeg`, so that needs to be on your PATH. The code panel uses Consolas from the Windows fonts folder; change `FONT` in `make_reel.py` on macOS or Linux.

## Settings

At the top of `ataturk.py`:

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
