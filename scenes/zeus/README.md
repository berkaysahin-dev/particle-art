# ZEUS — King of the Sky

A storm of 12,000 particles gathers into a sphere, a bolt of light flashes at its core, and the particles fly apart to rebuild the face of Zeus.

Pure Python. NumPy + OpenCV, nothing else.

<p align="center">
  <img src="docs/preview.png" width="420" alt="Zeus particle art">
</p>

## How it plays out

![stages](docs/stages.jpg)

1. **Birth of the storm:** particles appear one by one and form a rotating 3D sphere.
2. **Lightning core:** a glowing orb pulses at the center of the sphere.
3. **The storm takes a shape:** every particle arcs to its own spot on the portrait, from top to bottom.
4. **Thunder:** a bright scan line sweeps down and reveals the full engraving in a cyan → blue → violet gradient.

## Run it

```bash
pip install -r requirements.txt
python zeus.py           # live window, press ESC to quit
python zeus.py --save    # writes zeus.mp4
```

Keep `zeus.jpg` in the same folder as `zeus.py`.

## Vertical video (1080×1920)

`make_reel.py` renders a vertical video with the animation on the left and the source code scrolling on the right.

<p align="center">
  <img src="docs/reel.png" width="300" alt="Vertical video preview">
</p>

```bash
python make_reel.py      # -> out/zeus_reel.mp4
```

This needs `ffmpeg` on your PATH. The code panel uses the Consolas font on Windows; change `FONT` in `make_reel.py` on macOS or Linux.

## Make your own

Swap `zeus.jpg` for any black-and-white line drawing or engraving on a light background and run it again. A few settings at the top of `zeus.py` to play with:

| Setting | What it does |
|---|---|
| `N` | number of particles |
| `SLOW` | overall speed (higher is slower) |
| `TOP`, `MID`, `BOT` | gradient colors (BGR) |
| `ORB` | color of the lightning core |

## Credits

Source image: *Otricoli Zeus* engraving (1889), public domain, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Otricoli_Zeus_-_1889_drawing.jpg).

## License

MIT
