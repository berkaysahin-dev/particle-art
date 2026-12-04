# particle-heart

A botanical and celestial heart engraving that breaks into two orbiting particle spheres and merges back together.

`heart.py` animates the line engraving (`heart.png`) with NumPy and OpenCV.

<p align="center">
  <img src="docs/preview.png" width="420" alt="Particle heart">
</p>

## What happens

![stages](docs/stages.jpg)

1. The finished heart is on screen with a soft heartbeat pulse.
2. It shatters into 15,000 particles and splits into two orbiting spheres.
3. The two spheres spiral inward and merge in a flash of light.
4. Every particle flies back to its own spot on the drawing.
5. A bright line sweeps down and lights the drawing up in a cyan to violet gradient.

The whole thing runs for 14 seconds at 60 FPS.

## Run it

Double-click `start.bat` on Windows (or run `python start.py`) to install dependencies automatically and choose a mode, or run manually:

```bash
pip install -r requirements.txt
python heart.py           # live window, ESC to quit
python heart.py --save    # writes out/heart.mp4
```

## Vertical video

`make_reel.py` renders a 1080x1920 video with the animation on the left and the source scrolling on the right.

<p align="center">
  <img src="docs/video.jpg" width="300" alt="Vertical video preview">
</p>

```bash
python make_reel.py         # out/heart_reel.mp4
```

It pipes frames into `ffmpeg`, so that needs to be on your PATH. The code panel uses Consolas from the Windows fonts folder; change `FONT` in `make_reel.py` on macOS or Linux.

## Settings

At the top of `heart.py`:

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

MIT
