# particle-pulse

A flatline ECG trace that sparks to life, shatters into 15,000 particles, and rises into a celestial heart.

`pulse.py` animates the line engraving (`pulse.png`) with NumPy and OpenCV.

<p align="center">
  <img src="docs/preview.png" width="420" alt="Particle pulse">
</p>

## What happens

![stages](docs/stages.jpg)

1. A flat ECG line sweeps across, strikes a spark at the center, and spikes to life.
2. The heartbeat shatters and collapses into a spinning sphere.
3. A flash of light at the center of the sphere.
4. Every particle swirls outward to its spot on the rising heart and stars.
5. A bright line sweeps down and lights the drawing up in a cyan to violet gradient.

The whole thing runs for 14 seconds at 60 FPS.

## Run it

Double-click `start.bat` on Windows (or run `python start.py`) to install dependencies automatically and choose a mode, or run manually:

```bash
pip install -r requirements.txt
python pulse.py           # live window, ESC to quit
python pulse.py --save    # writes out/pulse.mp4
```

## Vertical video

`make_reel.py` renders a 1080x1920 video with the animation on the left and the source scrolling on the right.

<p align="center">
  <img src="docs/video.jpg" width="300" alt="Vertical video preview">
</p>

```bash
python make_reel.py         # out/pulse_reel.mp4
```

It pipes frames into `ffmpeg`, so that needs to be on your PATH. The code panel uses Consolas from the Windows fonts folder; change `FONT` in `make_reel.py` on macOS or Linux.

## Settings

At the top of `pulse.py`:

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
