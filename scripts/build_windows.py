#!/usr/bin/env python3
"""Build a self-contained, zero-dependency portable Windows package (`Conduct-Windows-x64.zip`).

Steps performed:
  1. Ensures execution inside `vision/.venv` (where PyInstaller & MediaPipe live).
  2. Verifies `assets/GeneralUser-GS.sf2`, `assets/hand_landmarker.task`, and `songs/*.json`.
  3. Compiles `audio-engine` in `--release` mode.
  4. Generates a multi-resolution Conduct `.ico` (dark obsidian, glowing magenta wave, gold baton).
  5. Packages `run.py` via PyInstaller `--onedir --noconsole --name Conduct`,
     collecting `mediapipe` native libraries (`libmediapipe.dll`), OpenCV, Pillow, and `python-osc`.
  6. Copies `audio-engine.exe`, `assets/`, `songs/`, and `README.txt` into `dist/Conduct/`.
  7. Smoke-tests `dist/Conduct/Conduct.exe --check` headlessly (verifying assets + songbook + teardown).
  8. Archives `dist/Conduct/` atomically into `dist/Conduct-Windows-x64.zip` and prints size + SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Sequence
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
DIST_DIR = REPO_ROOT / "dist"
APP_NAME = "Conduct"
ZIP_FILENAME = "Conduct-Windows-x64.zip"

MIN_SF2_BYTES = 20 * 1024 * 1024
MIN_TASK_BYTES = 5 * 1024 * 1024


def find_venv_python() -> Path:
    candidates = (
        REPO_ROOT / "vision" / ".venv" / "Scripts" / "python.exe",
        REPO_ROOT / "vision" / ".venv" / "bin" / "python",
    )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate `vision/.venv`. Set up the virtual environment first."
    )


def generate_app_icon(icon_path: Path) -> Path:
    """Programmatically render a sleek dark/gold/magenta `Conduct` baton + wave `.ico` via Pillow."""
    from PIL import Image, ImageDraw

    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # 1. Dark obsidian rounded tile with warm brushed-gold rim
    draw.rounded_rectangle(
        (8, 8, size - 9, size - 9),
        radius=54,
        fill=(14, 16, 26, 255),
        outline=(255, 218, 128, 240),
        width=6,
    )

    # 2. Glowing magenta-violet oscilloscope ribbon across lower third
    pts: list[tuple[float, float]] = []
    for i in range(96):
        u = i / 95.0
        x = 26.0 + u * (size - 52.0)
        taper = 0.5 * (1.0 - math.cos(2.0 * math.pi * u))
        y = 192.0 - math.sin(u * 4.0 * math.pi) * 23.0 * taper
        pts.append((x, y))

    draw.line(pts, fill=(195, 55, 185, 135), width=18, joint="curve")
    draw.line(pts, fill=(245, 95, 225, 220), width=9, joint="curve")
    draw.line(pts, fill=(255, 224, 252, 255), width=4, joint="curve")

    # 3. Conductor's arc of glowing landmark stars above baton tip
    for cx, cy, r in ((68, 72, 6), (104, 48, 7), (148, 44, 7), (186, 60, 8)):
        draw.ellipse(
            (cx - r - 6, cy - r - 6, cx + r + 6, cy + r + 6),
            fill=(255, 232, 165, 72),
        )
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 252, 244, 250))

    # 4. Sleek diagonal gold conductor's baton with glowing tip
    bx0, by0 = 64.0, 158.0
    bx1, by1 = 188.0, 62.0
    draw.line([(bx0, by0), (bx1, by1)], fill=(255, 205, 105, 95), width=18)
    draw.line([(bx0, by0), (bx1, by1)], fill=(248, 212, 118, 255), width=8)
    # Cork/ivory grip at base
    gx1 = bx0 + (bx1 - bx0) * 0.22
    gy1 = by0 + (by1 - by0) * 0.22
    draw.line([(bx0, by0), (gx1, gy1)], fill=(255, 244, 220, 255), width=11)
    # Brilliant baton tip glow
    draw.ellipse((bx1 - 14, by1 - 14, bx1 + 14, by1 + 14), fill=(255, 130, 235, 110))
    draw.ellipse((bx1 - 6, by1 - 6, bx1 + 6, by1 + 6), fill=(255, 255, 255, 255))

    icon_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(
        icon_path,
        format="ICO",
        sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)],
    )
    assert icon_path.is_file() and icon_path.stat().st_size > 512
    return icon_path


def build_readme_text() -> str:
    return """========================================================================
Conduct — Webcam Hand-Gesture Chord & Theremin Instrument (Windows x64)
========================================================================

QUICK START (PLAY IN 10 SECONDS)
--------------------------------
1. IMPORTANT: Extract (unzip) the ENTIRE `Conduct` folder first!
   Do NOT double-click `Conduct.exe` from inside a compressed .zip preview
   window—keep `Conduct.exe`, `audio-engine.exe`, `_internal/`, `assets/`,
   and `songs/` together in the same folder.

2. Double-click `Conduct.exe` to start playing immediately.
   No Python, Rust, external drivers, or internet connection are required.

3. Windows SmartScreen Note:
   Because this is an independent unsigned build, Windows may show a blue
   "Windows protected your PC" prompt the first time you open it.
   Click "More info" -> "Run anyway".

4. Play Instantly with Edge-Docked Visual Hand Guides:
   Conduct launches straight into lush built-in `Warm Synth` (native virtual-analog
   synth engine with true infinite sustain!) with non-blocking `LEFT HAND` &
   `RIGHT HAND` visual guides docked along the far edges of the screen (`?` toggles).
   Want a guided song? Click `Tutorial ->` at the bottom of the `LEFT HAND` card
   to launch Avril Lavigne's "Complicated (Starter Tutorial)" in forgiving `Wait-for-Me`
   mode (`Key: F`, `Clean Guitar`, `Pop Strum`)!

HOW TO PLAY CHORDS (`Mode: Chords`)
-----------------------------------
Hold your palms facing your webcam:

  LEFT HAND (Scale Degree I - VII):
    * 1 to 5 fingers     -> Chords I, II, III, IV, V
    * Index + Pinky      -> Chord VI (rock horns)
    * Index+Pinky+Thumb  -> Chord VII
    * Closed Fist        -> Mute / Silence
    * Press `d` (or click `In-Key`) to unlock free wrist-tilt Major/Minor.
    * Press `x` (or click `Shift: Off`) to enable optional vertical Accidental Shift
      (raise Left hand high for +1 sharp `#`, lower Left hand low for -1 flat `b`).

  RIGHT HAND (Voicing, Tone & Volume — when `2-Hand` mode is active):
    * 1 finger           -> Root Triad
    * 2 fingers          -> 1st Inversion (3rd in the bass)
    * 3 fingers          -> 7th Chord (Maj7 / Min7)
    * 4 fingers          -> Dom7 (Major) / Dim7 (Minor)
    * Thumb extended     -> Drop Octave (-8ve)
    * Tilt wrist         -> Sweep resonant virtual-analog / low-pass tone filter
    * Press `v` (`Vol: Hand Y`) -> Raise/lower Right hand for wide expressive volume
      swells (`8% - 100%`) with a live vertical volume meter along the right edge.

LIVE CHORD LOOPER & THEREMIN SOLO OVERDUB (`l` + `t`)
-----------------------------------------------------
  * Press `l` (or click `Loop`) to arm the built-in Live Chord Looper—recording starts
    automatically on the very first chord you play (zero dead air).
  * Press `l` again to close the loop and play it continuously (press `l` again to
    pause/resume; press `Shift+L` or click `x` to clear; press `Shift+S` to save to `songs/`).
  * Press `t` (`Mode: Theremin`) while your chord loop is playing to solo live over
    your own looped progression!
      - Right Hand Height -> 2-octave melody pitch along the right-edge pitch rail
      - Right Wrist Tilt  -> Expressive vibrato
      - Left Open Hand    -> Lead expression swell (close Left fist to silence lead)
      - Press `k`         -> Toggle `Scale-Snap` (always in key) vs `Glide` (Theremin)

INSTRUMENTS, GROOVE HOLD-LOOPING, SONGBOOK, SOUNDFONTS & DAW MIDI
-----------------------------------------------------------------
  * Hybrid Audio Engine (`1` - `7`):
      - `1 Warm Synth`, `5 Bright Synth`, `6 Retro Synth`: Pure-Rust virtual-analog
        polyphonic synthesizer with resonant analog filter, stereo chorus & lush reverb.
      - `2 Electric Piano`, `3 Clean Guitar`, `4 Strings`, `7 Horns`: Built-in
        GeneralUser-GS SoundFont (`SF2`) instruments.
  * `Groove` (`b`)       : 5 universal modes (`Sustain`, `Synth Pulse`, `Pop Strum`,
                           `Ballad Arp`, `Classic Arp`) that work across ALL 7 presets
                           in Free Play (`<` / `>` adjusts BPM), Songs, and Live Loops!
  * `Songs` (`s`)        : Browse the built-in Avril Lavigne Songbook + warm-ups,
                           switch between `Wait-for-Me` and `Tempo` (50%-125%),
                           or click `+ Import` to import `.cho`/`.chopro`/`.txt`
                           chord sheets (all lyrics are automatically stripped).
  * `Rec` (`r`)          : Record chord progressions to `songs/my_take_NNN.json`.
  * `SF2` (`u`)          : Hot-swap custom `.sf2` SoundFont banks live with zero clicks!
                           Drop `.sf2` files in `assets/soundfonts/` or click `+ Load .sf2...`.
  * `MIDI` (`o`) / `a`   : Send live Channel 1 MIDI chords, strums, CCs & pitch-bend into
                           FL Studio / Ableton (via `loopMIDI` or Windows 11 MIDI Loopback),
                           and press `a` (`Audio: On/Off`) to mute/unmute built-in audio.

KEYBOARD SHORTCUTS SUMMARY
--------------------------
  * `1` - `7`     : Switch instrument (1 Warm Synth, 2 Electric Piano, 3 Clean Guitar,
                    4 Strings, 5 Bright Synth, 6 Retro Synth, 7 Horns)
  * `[` / `]`     : Change musical key (C through B — live side guides update instantly!)
  * `-` / `+`     : Adjust master volume in 5% steps (`v` toggles expressive `Vol: Hand Y`)
  * `l` / `Shift+L` : Cycle Live Chord Looper (`Arm -> Record -> Play <-> Pause`) / Clear
  * `Shift+S`     : Save current live loop to `songs/my_loop_NNN.json`
  * `t` / `k`     : Switch `Chords <-> Theremin` / toggle `Scale-Snap <-> Glide`
  * `b` / `,`/`.` : Cycle Groove (`Sustain / Synth Pulse / Pop Strum / Ballad Arp / Classic Arp`) / BPM
  * `x` / `d`     : Toggle Left-hand `Shift: +/-1` (`#`/`b`) / Toggle `In-Key` vs `Tilt Maj/Min`
  * `s` / `r`     : Open Songbook drawer / Start or stop Chord Recorder
  * `u`           : Open custom `.sf2` SoundFont hot-swap menu
  * `o` / `a`     : Cycle external DAW MIDI port / Toggle built-in Audio
  * `m` / `f`     : Toggle `1-Hand` vs `2-Hand` / Toggle `Tone: Tilt` vs `Tone: Fixed`
  * `?` / `i`     : Toggle Edge-Docked Visual Hand Guides / Toggle FPS & MIDI inspector
  * `q` or Esc    : Quit cleanly

TROUBLESHOOTING
---------------
* If the camera cannot open, check Windows Settings > Privacy & Security > Camera
  and ensure desktop apps are allowed to access your camera, and close other apps
  (Zoom/Teams/OBS) that may be holding exclusive access to the webcam.
* Startup errors are logged to `conduct-error.log` beside `Conduct.exe`.
"""


def create_zip_atomically(source_dir: Path, zip_dest: Path) -> tuple[int, str]:
    """Compress `source_dir` into `zip_dest` via `.part` staging + `fsync` + atomic `replace`."""
    part_path = zip_dest.with_suffix(zip_dest.suffix + ".part")
    if part_path.exists():
        part_path.unlink()

    files_to_pack = sorted(p for p in source_dir.rglob("*") if p.is_file())
    assert len(files_to_pack) > 0, f"No files found in {source_dir}"

    with part_path.open("wb") as raw_out:
        with zipfile.ZipFile(
            raw_out, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as zf:
            for file_path in files_to_pack:
                rel_arc = Path(APP_NAME) / file_path.relative_to(source_dir)
                zf.write(file_path, arcname=rel_arc.as_posix())
        raw_out.flush()
        os.fsync(raw_out.fileno())

    part_path.replace(zip_dest)
    assert zip_dest.is_file() and not part_path.exists()

    hasher = hashlib.sha256()
    total_bytes = 0
    with zip_dest.open("rb") as f:
        for _ in range(8192):
            chunk = f.read(256 * 1024)
            if not chunk:
                break
            total_bytes += len(chunk)
            hasher.update(chunk)

    return total_bytes, hasher.hexdigest()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build portable Windows Conduct app folder and .zip archive."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate prerequisites and preview planned build steps without writing artifacts.",
    )
    parser.add_argument(
        "--skip-zip",
        action="store_true",
        help="Build `dist/Conduct/` folder only without compressing the `.zip` archive.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    venv_python = find_venv_python()
    if Path(sys.executable).resolve() != venv_python:
        return subprocess.call([str(venv_python), str(Path(__file__).resolve()), *raw_argv])

    args = parse_args(raw_argv)

    sf2_src = REPO_ROOT / "assets" / "GeneralUser-GS.sf2"
    task_src = REPO_ROOT / "assets" / "hand_landmarker.task"
    songs_src = REPO_ROOT / "songs"
    song_files = sorted(songs_src.glob("*.json")) if songs_src.is_dir() else []

    if not sf2_src.is_file() or sf2_src.stat().st_size < MIN_SF2_BYTES:
        print(
            "[build] ERROR: Missing assets/GeneralUser-GS.sf2. Run `python3.11 scripts/fetch_assets.py`.",
            file=sys.stderr,
        )
        return 1
    if not task_src.is_file() or task_src.stat().st_size < MIN_TASK_BYTES:
        print(
            "[build] ERROR: Missing assets/hand_landmarker.task. Run `python3.11 scripts/fetch_assets.py`.",
            file=sys.stderr,
        )
        return 1
    if len(song_files) < 10:
        print(
            f"[build] ERROR: Expected >=10 song JSON files in `songs/`, found {len(song_files)}.",
            file=sys.stderr,
        )
        return 1

    app_out_dir = DIST_DIR / APP_NAME
    zip_out_path = DIST_DIR / ZIP_FILENAME

    if args.dry_run:
        print(f"[DRY-RUN] Using venv interpreter : {venv_python}")
        print(f"[DRY-RUN] Verified SoundFont     : {sf2_src} ({sf2_src.stat().st_size / (1024*1024):.1f} MiB)")
        print(f"[DRY-RUN] Verified Hand model    : {task_src} ({task_src.stat().st_size / (1024*1024):.1f} MiB)")
        print(f"[DRY-RUN] Verified Songbook      : {len(song_files)} songs in {songs_src}")
        print(f"[DRY-RUN] Would build release Rust binary + PyInstaller --onedir --noconsole -> {app_out_dir}")
        print(f"[DRY-RUN] Would create portable archive -> {zip_out_path}")
        return 0

    # Clean up legacy pre-rebrand artifacts if present so `dist/` only holds Conduct
    for legacy_name in ("GestureSynth", "GestureSynth-Windows-x64.zip"):
        legacy_path = DIST_DIR / legacy_name
        if legacy_path.is_dir():
            shutil.rmtree(legacy_path, ignore_errors=True)
        elif legacy_path.is_file():
            legacy_path.unlink(missing_ok=True)

    # 1. Build Rust audio-engine in --release mode
    print("[1/5] Building Rust `audio-engine` (--release)...")
    cargo_manifest = REPO_ROOT / "audio-engine" / "Cargo.toml"
    cargo_res = subprocess.run(
        ["cargo", "build", "--release", "--manifest-path", str(cargo_manifest)],
        cwd=str(REPO_ROOT),
        check=False,
    )
    audio_exe_src = REPO_ROOT / "audio-engine" / "target" / "release" / "audio-engine.exe"
    if cargo_res.returncode != 0 or not audio_exe_src.is_file():
        print("[build] ERROR: Cargo release build failed.", file=sys.stderr)
        return 1

    # 2. Generate custom Conduct .ico
    print("[2/5] Generating Conduct `.ico` icon...")
    icon_path = generate_app_icon(BUILD_DIR / "conduct.ico")

    # 3. Package via PyInstaller (--onedir --noconsole --name Conduct)
    print("[3/5] Running PyInstaller (`--onedir --noconsole --name Conduct`)...")
    if app_out_dir.exists():
        shutil.rmtree(app_out_dir)

    pyi_cmd = [
        str(venv_python),
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--noconsole",
        "--name",
        APP_NAME,
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(BUILD_DIR / "pyinstaller"),
        "--specpath",
        str(BUILD_DIR),
        "--icon",
        str(icon_path),
        "--paths",
        str(REPO_ROOT),
        "--collect-all",
        "mediapipe",
        "--hidden-import",
        "vision.gestures",
        "--hidden-import",
        "vision.harmony",
        "--hidden-import",
        "vision.hud",
        "--hidden-import",
        "vision.looper",
        "--hidden-import",
        "vision.songbook",
        "--hidden-import",
        "pythonosc.udp_client",
        "--hidden-import",
        "pythonosc.osc_packet",
        str(REPO_ROOT / "run.py"),
    ]
    pyi_res = subprocess.run(pyi_cmd, cwd=str(REPO_ROOT), check=False)
    built_exe = app_out_dir / f"{APP_NAME}.exe"
    if pyi_res.returncode != 0 or not built_exe.is_file():
        print("[build] ERROR: PyInstaller packaging failed.", file=sys.stderr)
        return 1

    # 4. Copy audio-engine.exe, assets/, songs/, and README.txt beside Conduct.exe
    print("[4/5] Staging `audio-engine.exe`, `assets/`, `songs/`, and `README.txt`...")
    shutil.copy2(audio_exe_src, app_out_dir / "audio-engine.exe")
    staged_assets = app_out_dir / "assets"
    (staged_assets / "soundfonts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(sf2_src, staged_assets / sf2_src.name)
    shutil.copy2(task_src, staged_assets / task_src.name)

    staged_songs = app_out_dir / "songs"
    staged_songs.mkdir(parents=True, exist_ok=True)
    for s_file in song_files:
        shutil.copy2(s_file, staged_songs / s_file.name)

    (app_out_dir / "README.txt").write_text(build_readme_text(), encoding="utf-8")

    # Smoke-test the frozen Conduct.exe headlessly (--check) before zipping!
    print("      Running headless post-build smoke check (`Conduct.exe --check`)...")
    smoke = subprocess.run(
        [
            str(built_exe),
            "--check",
            "--osc-port",
            "19040",
            "--wave-port",
            "19041",
        ],
        cwd=str(app_out_dir),
        check=False,
        timeout=30.0,
    )
    if smoke.returncode != 0:
        err_log = app_out_dir / "conduct-error.log"
        detail = err_log.read_text(encoding="utf-8") if err_log.is_file() else "(no log)"
        print(
            f"[build] ERROR: Frozen Conduct.exe failed post-build check (exit {smoke.returncode}):\n{detail}",
            file=sys.stderr,
        )
        return 1

    unpacked_bytes = sum(
        p.stat().st_size for p in app_out_dir.rglob("*") if p.is_file()
    )
    print(
        f"      Unpacked portable folder ready: {app_out_dir} ({unpacked_bytes / (1024*1024):.1f} MiB)"
    )

    if args.skip_zip:
        return 0

    # 5. Compress portable .zip archive atomically
    print(f"[5/5] Creating portable archive `{zip_out_path}`...")
    zip_bytes, zip_sha256 = create_zip_atomically(app_out_dir, zip_out_path)
    print("\n=== Portable Windows Build Complete ===")
    print(f"  Folder  : {app_out_dir} ({unpacked_bytes / (1024*1024):.1f} MiB)")
    print(f"  Archive : {zip_out_path} ({zip_bytes / (1024*1024):.1f} MiB)")
    print(f"  SHA-256 : {zip_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
