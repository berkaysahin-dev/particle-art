import argparse
import importlib.util
import os
import shutil
import subprocess
import sys

SCENES = [
    ("skywhale", "skywhale.py", "Constellation humpback whale gliding above a floating island with stardust ribbons and bubbles"),
    ("boatman", "boatman.py", "Ferryman rowing across a glowing Milky Way waterfall beneath a ringed crescent moon"),
    ("morpho", "morpho.py", "3D raytraced ASCII Morpho butterfly with thin-film iridescence and orbiting glowing hearts"),
    ("snowglobe", "snowglobe.py", "3D rotating Christmas snow globe with illuminated cabin, pines, gifts, and snow"),
    ("stairway", "stairway.py", "Floating spiral staircase and astronaut facing a spinning wormhole vortex"),
    ("eye", "eye.py", "Close-up eye with dynamic gaze diving into a ringed cosmic horizon"),
    ("sleigh", "sleigh.py", "2027 midnight sleigh and reindeer in cyan-blue particles and falling snow"),
    ("samurai", "samurai.py", "Crimson lunar ronin breaking into 15,000 particles with drawn katana"),
    ("thread", "thread.py", "Pearl-silver hands reaching across darkness with a crimson thread"),
    ("ataturk", "ataturk.py", "Engraved portrait of Mustafa Kemal Ataturk under crescent and star"),
    ("canyon", "canyon.py", "Sandstone canyon arch and traveler beneath flowing Milky Way dust"),
    ("horizon", "horizon.py", "Cliffside astronaut facing a colossal ringed gas giant horizon"),
    ("cosmos", "cosmos.py", "Spiral galaxy morphing into Saturn and a black hole vista"),
    ("pulse", "pulse.py", "ECG flatline sparking into 15,000 particles to form a heart"),
    ("heart", "heart.py", "Botanical and celestial engraved heart splitting into dual orbits"),
    ("love", "love.py", "Twilight silhouette under a starry heart built from particles"),
    ("knight", "knight.py", "Resting medieval knight beneath a stylized tree"),
    ("iceberg", "iceberg.py", "Tiny surface iceberg tip expanding to reveal its submerged mass"),
    ("tree", "newyear.py", "Winter evergreen tree shattering into 12,000 luminous particles"),
    ("zeus", "zeus.py", "Engraved Zeus bust emerging from stormy stormlight particles"),
]


def ensure_deps():
    need = ("numpy", "cv2", "PIL", "pygments")
    if all(importlib.util.find_spec(m) for m in need):
        return
    print("Installing dependencies...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


def run_scene(slug, script, mode):
    here = os.path.dirname(os.path.abspath(__file__))
    cwd = os.path.join(here, "scenes", slug)
    if mode in ("save", "reel") and not shutil.which("ffmpeg"):
        print("ffmpeg was not found on PATH. Install it first to export MP4.")
        return 1
    if mode == "live":
        return subprocess.call([sys.executable, script], cwd=cwd)
    if mode == "save":
        return subprocess.call([sys.executable, script, "--save"], cwd=cwd)
    return subprocess.call([sys.executable, "make_reel.py"], cwd=cwd)


def main():
    parser = argparse.ArgumentParser(description="Particle Art Collection Launcher")
    parser.add_argument("--list", action="store_true", help="List available scenes and exit.")
    parser.add_argument("--scene", help="Scene slug (e.g. eye, samurai, horizon).")
    parser.add_argument("--mode", choices=("live", "save", "reel"), default="live")
    args = parser.parse_args()

    if args.list:
        for idx, (slug, script, desc) in enumerate(SCENES, 1):
            print(f"{idx:>2}. {slug:<9} ({script}) - {desc}")
        return 0

    ensure_deps()

    if args.scene:
        match = [s for s in SCENES if s[0] == args.scene]
        if not match:
            print(f"Unknown scene: {args.scene}")
            return 1
        slug, script, _ = match[0]
        return run_scene(slug, script, args.mode)

    print("\n  Particle Art Collection\n")
    for idx, (slug, _, desc) in enumerate(SCENES, 1):
        print(f"  {idx:>2}) {slug:<9} - {desc}")

    raw = input(f"\nSelect scene [1-{len(SCENES)}] (default 1): ").strip() or "1"
    if not raw.isdigit() or not (1 <= int(raw) <= len(SCENES)):
        print("Invalid selection.")
        return 1
    slug, script, _ = SCENES[int(raw) - 1]

    print(f"\n  1) Run live animation ({script})")
    print("  2) Save animation MP4 (--save)")
    print("  3) Render vertical reel (make_reel.py)\n")
    choice = input("Select mode [1/2/3] (default 1): ").strip() or "1"
    mode_map = {"1": "live", "2": "save", "3": "reel"}
    if choice not in mode_map:
        print("Invalid mode.")
        return 1
    return run_scene(slug, script, mode_map[choice])


if __name__ == "__main__":
    raise SystemExit(main())
