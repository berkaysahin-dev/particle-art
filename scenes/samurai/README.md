# particle-samurai

A lone ronin beneath a crimson lunar eclipse who shatters into 15,000 particles and reassembles with katana drawn, steel edge glints, and drifting cherry-blossom embers.

`samurai.py` animates both engraved keyframes (`sheathed.png`, `drawn.png`) with NumPy and OpenCV.

<p align="center">
  <img src="docs/preview.png" width="420" alt="Particle samurai">
</p>

## What happens

![stages](docs/stages.jpg)

1. The ronin stands silently beneath the pine branch and eclipse ring with katana sheathed as petals drift past.
2. Everything breaks apart into 15,000 pearl-white and crimson particles pulling into a spinning sphere.
3. A flash of light at the center of the eclipse core.
4. Particles whip outward along curved sword-slash arcs into the drawn katana combat stance.
5. Light sweeps across the drawn blade while a metallic edge glint, wind slash aura, and drifting sakura embers loop cleanly.

The whole thing runs for 14 seconds at 60 FPS.

## Run it

Double-click `start.bat` on Windows (or run `python start.py`) to install dependencies automatically and choose a mode, or run manually:

```bash
pip install -r requirements.txt
python samurai.py           # live window, ESC to quit
python samurai.py --save    # writes out/samurai.mp4
```

## Vertical video

`make_reel.py` renders a 1080x1920 video showcasing the full-width animation above and the live scrolling source panel below.

<p align="center">
  <img src="docs/video.jpg" width="300" alt="Vertical video preview">
</p>

```bash
python make_reel.py         # out/samurai_reel.mp4
```

It pipes frames into `ffmpeg`, so that needs to be on your PATH. The code panel uses Consolas from the Windows fonts folder; change `FONT` in `make_reel.py` on macOS or Linux.

## Settings

At the top of `samurai.py`:

| Setting | What it does |
|---|---|
| `N` | number of particles |
| `FPS` | frame rate |
| `DURATION` | length in seconds |
| `SLOW` | stretches or squeezes the timing |
| `TOP`, `MID`, `BOT` | gradient colors (BGR) |
| `ORB` | color of the flash |
| `IMG_SHEATHED`, `IMG_DRAWN` | keyframe drawings (black ink on white) |

## License

[MIT](LICENSE)
