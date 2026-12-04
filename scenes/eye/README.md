# particle-eye

Procedural particle animation written in Python and NumPy. A close-up eye assembles from 15,000 drifting particles, looks around with dynamic gaze and corneal catchlights, dilates its pitch-black pupil, and pulls the camera straight inside to reveal a ringed planet horizon in deep space.

![Preview](docs/preview.png)

## Stages

![Animation stages](docs/stages.jpg)

1. **Eye Coalescence (`0.0s - 1.85s`)**: 15,000 luminous particles spiral inward to form sculpted eyelids, lashes, brow contours, and radial iris fibers.
2. **Pupil Gaze (`1.85s - 5.25s`)**: The eyeball and catchlights glance left, sweep up-right with a subtle blink, look lower-left, and lock straight onto the viewer while the pupil remains pitch black.
3. **Pupil Dive (`5.25s - 8.15s`)**: A continuous zoom dives into the widening pupil as warp streaks rush past and particles gather inside the dark center.
4. **Cosmic Horizon (`8.15s - 14.0s`)**: 15,000 particles unfurl across curved arcs into a ringed gas giant horizon with orbiting ring dust and shooting stars.

## Vertical Reel Output

![Vertical reel layout](docs/video.jpg)

## Quick Start

Double-click `start.bat` on Windows or run:

```bash
pip install -r requirements.txt
python start.py
```

Direct CLI usage:

```bash
python eye.py          # Live OpenCV preview window (ESC to quit)
python eye.py --save   # Render out/eye.mp4 (960x720, 60 fps)
python make_reel.py    # Render out/eye_reel.mp4 (1080x1920, 60 fps)
```

Requires `ffmpeg` on `PATH` for MP4 export.

## License

MIT — see [LICENSE](LICENSE).
