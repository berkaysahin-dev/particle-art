# particle-tree-2027

A New Year tree that breaks into 12,000 particles and puts itself back together.

The drawing itself is code as well: `draw_tree.py` builds the engraving (branches, needles, baubles, lights, gifts, snowflakes) out of lines and hatching, and `newyear.py` animates it with NumPy and OpenCV.

<p align="center">
  <img src="docs/preview.png" width="420" alt="Particle tree 2027">
</p>

## What happens

![stages](docs/stages.jpg)

1. The finished tree is on screen from the first frame.
2. It shatters and the particles collapse into a spinning sphere.
3. A flash of light at the center of the sphere.
4. Every particle flies back to its own spot on the drawing.
5. A bright line sweeps down and lights the tree up in a cyan to violet gradient.

The whole thing runs for 13.5 seconds.

## Run it

```bash
pip install -r requirements.txt
python newyear.py           # live window, ESC to quit
python newyear.py --save    # writes newyear.mp4
```

`tree.png` is already in the repo. To redraw it after changing something in `draw_tree.py`:

```bash
python draw_tree.py
```

## Vertical video

`make_reel.py` renders a 1080x1920 video with the animation on the left and the source scrolling on the right.

<p align="center">
  <img src="docs/video.jpg" width="300" alt="Vertical video preview">
</p>

```bash
python make_reel.py         # out/newyear_reel.mp4
```

It pipes frames into `ffmpeg`, so that needs to be on your PATH. The code panel uses Consolas from the Windows fonts folder; change `FONT` in `make_reel.py` on macOS or Linux.

## Settings

At the top of `newyear.py`:

| Setting | What it does |
|---|---|
| `N` | number of particles |
| `DURATION` | length in seconds |
| `SLOW` | stretches or squeezes the timing |
| `TOP`, `MID`, `BOT` | gradient colors (BGR) |
| `ORB` | color of the flash |
| `IMAGE` | the drawing to use; any black line art on white works |

## License

MIT
