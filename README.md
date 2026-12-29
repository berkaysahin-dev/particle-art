# particle-art

A collection of 20 procedural particle animations written in Python using NumPy, OpenCV, Pillow, and Pygments. Each scene coalesces from thousands of independent particles, transitions through 3D spatial dynamics, and exports both standalone clips and vertical 9:16 code-reel renders.

## Scenes

| Scene | Description | Preview |
|---|---|---|
| [skywhale](scenes/skywhale) | Constellation-etched celestial humpback whale gliding above a floating island with stardust ribbons and bubbles | ![skywhale](scenes/skywhale/docs/preview.png) |
| [boatman](scenes/boatman) | Ferryman drifting along a glowing star river cascading into a cosmic waterfall beneath a ringed crescent moon | ![boatman](scenes/boatman/docs/preview.png) |
| [morpho](scenes/morpho) | 3D raytraced ASCII bioluminescent Morpho butterfly surrounded by orbiting glowing hearts and stardust | ![morpho](scenes/morpho/docs/preview.png) |
| [snowglobe](scenes/snowglobe) | 3D rotating Christmas snow globe with glowing Alpine cabin, emerald pines, gifts, and ribbons | ![snowglobe](scenes/snowglobe/docs/preview.png) |
| [stairway](scenes/stairway) | Floating spiral staircase and lone astronaut facing a continuously spinning wormhole vortex | ![stairway](scenes/stairway/docs/preview.png) |
| [eye](scenes/eye) | Engraved eye with dynamic gaze diving through the pupil into a ringed space horizon | ![eye](scenes/eye/docs/preview.png) |
| [sleigh](scenes/sleigh) | 2027 midnight sleigh and reindeer in ice-cyan particles with flowing stardust and snow | ![sleigh](scenes/sleigh/docs/preview.png) |
| [samurai](scenes/samurai) | Lone ronin beneath a crimson lunar eclipse with katana draw and edge glints | ![samurai](scenes/samurai/docs/preview.png) |
| [thread](scenes/thread) | Reaching engraved silver hands linked by a glowing crimson thread | ![thread](scenes/thread/docs/preview.png) |
| [ataturk](scenes/ataturk) | Crimson and pearl-white engraving of Mustafa Kemal Ataturk under crescent and star | ![ataturk](scenes/ataturk/docs/preview.png) |
| [canyon](scenes/canyon) | Sandstone canyon arch and lone traveler beneath Milky Way stardust | ![canyon](scenes/canyon/docs/preview.png) |
| [horizon](scenes/horizon) | Cliffside astronaut facing a ringed gas giant horizon with meteors | ![horizon](scenes/horizon/docs/preview.png) |
| [cosmos](scenes/cosmos) | Spiral galaxy unfolding into Saturn and a deep-space black hole | ![cosmos](scenes/cosmos/docs/preview.png) |
| [pulse](scenes/pulse) | Flatline ECG trace sparking into particles to rise into a celestial heart | ![pulse](scenes/pulse/docs/preview.png) |
| [heart](scenes/heart) | Botanical celestial heart breaking into two orbiting spheres | ![heart](scenes/heart/docs/preview.png) |
| [love](scenes/love) | Twilight silhouette beneath a starry particle heart | ![love](scenes/love/docs/preview.png) |
| [knight](scenes/knight) | Resting knight under a tree dissolving into drifting particles | ![knight](scenes/knight/docs/preview.png) |
| [iceberg](scenes/iceberg) | Surface iceberg tip expanding to reveal its full submerged mountain | ![iceberg](scenes/iceberg/docs/preview.png) |
| [tree](scenes/tree) | Winter evergreen breaking into 12,000 glowing particles | ![tree](scenes/tree/docs/preview.png) |
| [zeus](scenes/zeus) | Storm-lit engraving of Zeus assembling from particle currents | ![zeus](scenes/zeus/docs/preview.png) |

## Quick Start

Double-click `start.bat` on Windows or run:

```bash
pip install -r requirements.txt
python start.py
```

Direct CLI launcher:

```bash
python start.py --list
python start.py --scene eye --mode live
python start.py --scene eye --mode save
python start.py --scene eye --mode reel
```

Requires `ffmpeg` on `PATH` for MP4 video export.

## Structure

Each directory inside `scenes/` is self-contained with its source script, vertical `make_reel.py` composer, reference assets, and rendered `docs/` previews.

## License

MIT — see [LICENSE](LICENSE).
