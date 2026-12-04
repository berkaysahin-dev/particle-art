# particle-thread

Two engraved pearl-silver hands coalescing out of 15,000 particles and reaching across darkness until their fingertips nearly touch, connected by an animated crimson thread of fate.

`thread.py` animates both moving hands (`left_hand.png`, `right_hand.png`), trailing stardust, and spline thread dynamics with NumPy and OpenCV.

<p align="center">
  <img src="docs/preview.png" width="420" alt="Particle thread">
</p>

## What happens

![stages](docs/stages.jpg)

1. Scattered silver and crimson particles whirl into two separated hands in opposite corners.
2. Both hands continuously glide toward each other while shedding floating stardust.
3. The glowing crimson thread pulls taut between their wrists and reaching fingers with a live pulse racing across it.
4. At the closest point between the fingertips, crimson and silver sparks burst outward while floating embers linger around the hands.

The whole thing runs for 14 seconds at 60 FPS.

## Run it

Double-click `start.bat` on Windows (or run `python start.py`) to install dependencies automatically and choose a mode, or run manually:

```bash
pip install -r requirements.txt
python thread.py           # live window, ESC to quit
python thread.py --save    # writes out/thread.mp4
```

## Vertical video

`make_reel.py` renders a 1080x1920 video showcasing the full-width animation above and the live scrolling source panel below.

<p align="center">
  <img src="docs/video.jpg" width="300" alt="Vertical video preview">
</p>

```bash
python make_reel.py         # out/thread_reel.mp4
```

It pipes frames into `ffmpeg`, so that needs to be on your PATH. The code panel uses Consolas from the Windows fonts folder; change `FONT` in `make_reel.py` on macOS or Linux.

## Settings

At the top of `thread.py`:

| Setting | What it does |
|---|---|
| `N` | number of particles |
| `FPS` | frame rate |
| `DURATION` | length in seconds |
| `SILVER_TOP`, `SILVER_BOT` | engraved hand gradient colors (BGR) |
| `CRIMSON`, `CRIMSON_HOT` | thread and spark colors (BGR) |
| `IMG_LEFT`, `IMG_RIGHT` | separate moving hand drawings |

## License

[MIT](LICENSE)
