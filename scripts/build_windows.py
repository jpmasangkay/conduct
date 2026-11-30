#!/usr/bin/env python3
"""Build a self-contained, zero-dependency portable Windows package (`GestureSynth-Windows-x64.zip`).

Steps performed:
  1. Ensures execution inside `vision/.venv` (where PyInstaller & MediaPipe live).
  2. Verifies `assets/GeneralUser-GS.sf2` and `assets/hand_landmarker.task`.
  3. Compiles `audio-engine` in `--release` mode.
  4. Generates a multi-resolution Gesture Synth `.ico` icon programmatically with Pillow.
  5. Packages `run.py` via PyInstaller `--onedir --noconsole --name GestureSynth`,
     collecting `mediapipe` native libraries (`libmediapipe.dll`), OpenCV, Pillow, and `python-osc`.
  6. Copies `audio-engine.exe`, `assets/`, and `README.txt` into `dist/GestureSynth/`.
  7. Archives `dist/GestureSynth/` atomically into `dist/GestureSynth-Windows-x64.zip` and prints size + SHA-256.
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
APP_NAME = "GestureSynth"
ZIP_FILENAME = "GestureSynth-Windows-x64.zip"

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
    """Programmatically render a crisp dark/gold/magenta Gesture Synth `.ico` via Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # 1. Dark obsidian rounded tile with warm gold rim
    draw.rounded_rectangle(
        (8, 8, size - 9, size - 9),
        radius=54,
        fill=(16, 18, 28, 255),
        outline=(255, 220, 130, 235),
        width=6,
    )

    # 2. Glowing magenta-violet oscilloscope wave across lower third
    pts: list[tuple[float, float]] = []
    for i in range(96):
        u = i / 95.0
        x = 26.0 + u * (size - 52.0)
        taper = 0.5 * (1.0 - math.cos(2.0 * math.pi * u))
        y = 186.0 - math.sin(u * 4.0 * math.pi) * 24.0 * taper
        pts.append((x, y))

    draw.line(pts, fill=(195, 55, 185, 135), width=18, joint="curve")
    draw.line(pts, fill=(245, 95, 225, 220), width=9, joint="curve")
    draw.line(pts, fill=(255, 220, 252, 255), width=4, joint="curve")

    # 3. Three glowing white hand landmark dots forming a subtle arc at top
    for cx, cy, r in ((82, 58, 8), (128, 44, 9), (174, 58, 8)):
        draw.ellipse(
            (cx - r - 6, cy - r - 6, cx + r + 6, cy + r + 6),
            fill=(255, 248, 235, 70),
        )
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 255, 255, 250))

    # 4. Warm gold serif Roman numeral 'V' / chord emblem in center
    win_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    font = None
    for name in ("georgiab.ttf", "georgia.ttf", "timesbd.ttf", "arialbd.ttf"):
        try:
            font = ImageFont.truetype(str(win_fonts / name), size=92)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    label = "I\u00b7V"
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (size - tw) // 2 - bbox[0]
    ty = 108 - th // 2 - bbox[1]
    draw.text((tx + 2, ty + 4), label, font=font, fill=(6, 8, 14, 180))
    draw.text((tx, ty), label, font=font, fill=(255, 224, 132, 255))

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
Gesture Synth — Two-Handed Webcam Chord Instrument (Portable Windows x64)
========================================================================

QUICK START
-----------
1. IMPORTANT: Extract (unzip) the ENTIRE `GestureSynth` folder first!
   Do NOT double-click `GestureSynth.exe` from inside a compressed .zip
   preview window—keep `GestureSynth.exe`, `audio-engine.exe`, `_internal/`,
   and `assets/` together in the same folder.

2. Double-click `GestureSynth.exe` to play.
   No Python, Rust, drivers, or internet connection are required.

3. Windows SmartScreen Note:
   Because this is an independent unsigned build, Windows may show a blue
   "Windows protected your PC" prompt the first time you open it.
   Click "More info" -> "Run anyway".

HOW TO PLAY
-----------
Hold your palms facing your webcam:

  LEFT HAND (Scale Degree I - VII):
    * 1 to 5 fingers   -> Chords I, II, III, IV, V
    * Index + Pinky    -> Chord VI (rock horns)
    * Index+Pinky+Thumb-> Chord VII
    * Closed Fist      -> Mute / Silence
    * Press `d` (or click `In-Key`) to unlock free wrist-tilt Major/Minor.

  RIGHT HAND (Voicing & Tone):
    * 1 finger         -> Root Triad
    * 2 fingers        -> 1st Inversion (3rd in the bass)
    * 3 fingers        -> 7th Chord (Maj7 / Min7)
    * 4 fingers        -> Dom7 (Major) / Dim7 (Minor)
    * Thumb extended   -> Drop Octave (-8ve)
    * Tilt wrist       -> Sweep warm-to-bright low-pass tone filter

KEYBOARD & CLICKABLE SHORTCUTS
------------------------------
  * `1` - `7`  : Switch instrument preset:
                   1 Warm Synth      5 Bright Synth
                   2 Electric Piano  6 Retro Synth
                   3 Clean Guitar    7 Horns
                   4 Strings
  * `[` / `]`  : Change musical key (C through B)
  * `-` / `+`  : Adjust volume in 5% steps (or press `v` for Hand-Y volume)
  * `m`        : Toggle 2-Hand Mode vs 1-Hand Mode (Left-hand-only triads)
  * `?` or `g` : Show / hide the on-screen Visual Gesture Guide
  * `i`        : Toggle compact FPS / MIDI inspector
  * `q` or Esc : Quit cleanly

TROUBLESHOOTING
---------------
* If the camera cannot open, check Windows Settings > Privacy & Security > Camera
  and ensure desktop apps are allowed to access your camera, and close other apps
  (Zoom/Teams/OBS) that may be holding exclusive access to the webcam.
* Startup errors are logged to `gesture-synth-error.log` beside `GestureSynth.exe`.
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
        # Bounded chunk loop (up to 2 GiB @ 256 KiB chunks)
        for _ in range(8192):
            chunk = f.read(256 * 1024)
            if not chunk:
                break
            total_bytes += len(chunk)
            hasher.update(chunk)

    return total_bytes, hasher.hexdigest()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build portable Windows GestureSynth app folder and .zip archive."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate prerequisites and preview planned build steps without writing artifacts.",
    )
    parser.add_argument(
        "--skip-zip",
        action="store_true",
        help="Build `dist/GestureSynth/` folder only without compressing the `.zip` archive.",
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

    app_out_dir = DIST_DIR / APP_NAME
    zip_out_path = DIST_DIR / ZIP_FILENAME

    if args.dry_run:
        print(f"[DRY-RUN] Using venv interpreter : {venv_python}")
        print(f"[DRY-RUN] Verified SoundFont     : {sf2_src} ({sf2_src.stat().st_size / (1024*1024):.1f} MiB)")
        print(f"[DRY-RUN] Verified Hand model    : {task_src} ({task_src.stat().st_size / (1024*1024):.1f} MiB)")
        print(f"[DRY-RUN] Would build release Rust binary + PyInstaller --onedir --noconsole -> {app_out_dir}")
        print(f"[DRY-RUN] Would create portable archive -> {zip_out_path}")
        return 0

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

    # 2. Generate custom Gesture Synth .ico
    print("[2/5] Generating Gesture Synth `.ico` icon...")
    icon_path = generate_app_icon(BUILD_DIR / "gesture_synth.ico")

    # 3. Package via PyInstaller (--onedir --noconsole)
    print("[3/5] Running PyInstaller (`--onedir --noconsole --name GestureSynth`)...")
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

    # 4. Copy audio-engine.exe, assets/, and README.txt beside GestureSynth.exe
    print("[4/5] Staging `audio-engine.exe`, `assets/`, and `README.txt`...")
    shutil.copy2(audio_exe_src, app_out_dir / "audio-engine.exe")
    staged_assets = app_out_dir / "assets"
    staged_assets.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sf2_src, staged_assets / sf2_src.name)
    shutil.copy2(task_src, staged_assets / task_src.name)
    (app_out_dir / "README.txt").write_text(build_readme_text(), encoding="utf-8")

    # Smoke-test the frozen GestureSynth.exe headlessly (--check) before zipping!
    print("      Running headless post-build smoke check (`GestureSynth.exe --check`)...")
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
        err_log = app_out_dir / "gesture-synth-error.log"
        detail = err_log.read_text(encoding="utf-8") if err_log.is_file() else "(no log)"
        print(
            f"[build] ERROR: Frozen GestureSynth.exe failed post-build check (exit {smoke.returncode}):\n{detail}",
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
