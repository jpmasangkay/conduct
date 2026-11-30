#!/usr/bin/env python3
"""Single-command launcher & frozen Windows app entrypoint for Conduct.

Supports both:
  - Dev mode (`python3.11 run.py` or `.\\vision\\.venv\\Scripts\\python.exe run.py`):
    auto-enters `vision/.venv`, checks/builds `audio-engine --release`, and runs in-process.
  - Packaged portable Windows mode (`Conduct.exe` built with PyInstaller `--onedir --noconsole`):
    locates bundled `assets/`, `songs/`, and `audio-engine.exe` relative to `sys.executable` / `sys._MEIPASS`,
    spawns `audio-engine.exe` with `CREATE_NO_WINDOW` (zero console popups), and surfaces any
    startup failure via a native Windows `MessageBoxW` dialog + `conduct-error.log`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from typing import Sequence

# Guard against `sys.stdout`/`sys.stderr` being `None` in PyInstaller `--noconsole` builds
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115

IS_FROZEN: bool = bool(getattr(sys, "frozen", False))
REPO_ROOT: Path = (
    Path(sys.executable).resolve().parent
    if IS_FROZEN
    else Path(__file__).resolve().parent
)
MEIPASS_DIR: Path = (
    Path(getattr(sys, "_MEIPASS", REPO_ROOT)).resolve() if IS_FROZEN else REPO_ROOT
)
ASSETS_DIR: Path = REPO_ROOT / "assets"
AUDIO_CRATE_DIR: Path = REPO_ROOT / "audio-engine"
LOCALHOST: str = "127.0.0.1"

MIN_SF2_BYTES: int = 20 * 1024 * 1024
MIN_TASK_BYTES: int = 5 * 1024 * 1024
ENGINE_READY_TIMEOUT_S: float = 12.0

# Pre-encoded OSC 1.0 packets for stdlib-only clean teardown:
RAW_OSC_EMPTY_CHORD: bytes = b"/synth/chord\x00\x00\x00\x00,\x00\x00\x00"
RAW_OSC_PANIC: bytes = b"/synth/panic\x00\x00\x00\x00,\x00\x00\x00"
RAW_OSC_QUIT: bytes = b"/synth/quit\x00,\x00\x00\x00"


def report_startup_error(user_message: str, detail: str | None = None) -> None:
    """Write `conduct-error.log` (UTC ISO-8601) and show native Windows `MessageBoxW` when frozen."""
    log_path = REPO_ROOT / "conduct-error.log"
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    log_body = f"[{ts_utc}] {user_message}\n"
    if detail:
        log_body += f"{detail.rstrip()}\n"
    log_body += "-" * 60 + "\n"

    try:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(log_body)
    except OSError:
        pass

    print(f"[Conduct] ERROR: {user_message}", file=sys.stderr)
    if detail and not IS_FROZEN:
        print(detail, file=sys.stderr)

    if IS_FROZEN and os.name == "nt":
        try:
            import ctypes

            dialog_text = (
                f"{user_message}\n\nDetails were saved to:\n{log_path}"
            )
            # MB_OK | MB_ICONERROR = 0x00000010
            ctypes.windll.user32.MessageBoxW(0, dialog_text, "Conduct", 0x10)
        except Exception:
            pass


def find_venv_python(repo_root: Path = REPO_ROOT) -> Path | None:
    if IS_FROZEN:
        return None
    candidates = (
        repo_root / "vision" / ".venv" / "Scripts" / "python.exe",
        repo_root / "vision" / ".venv" / "bin" / "python",
    )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def is_running_in_venv(venv_python: Path) -> bool:
    try:
        return Path(sys.executable).resolve() == venv_python.resolve()
    except OSError:
        return False


def _candidate_asset_dirs(explicit_dir: Path | None = None) -> tuple[Path, ...]:
    if explicit_dir is not None:
        return (explicit_dir,)
    if IS_FROZEN:
        return (REPO_ROOT / "assets", MEIPASS_DIR / "assets")
    return (ASSETS_DIR,)


def verify_required_assets(
    assets_dir: Path | None = None,
) -> tuple[Path, Path]:
    for base in _candidate_asset_dirs(assets_dir):
        sf2_path = base / "GeneralUser-GS.sf2"
        task_path = base / "hand_landmarker.task"
        if (
            sf2_path.is_file()
            and sf2_path.stat().st_size >= MIN_SF2_BYTES
            and task_path.is_file()
            and task_path.stat().st_size >= MIN_TASK_BYTES
        ):
            return sf2_path.resolve(), task_path.resolve()

    if IS_FROZEN:
        raise FileNotFoundError(
            "Required SoundFont or hand-tracking model files are missing from `assets/`.\n"
            "Please make sure you extracted the entire Conduct zip folder before running Conduct.exe."
        )
    raise FileNotFoundError(
        "Missing or incomplete required assets in `assets/`.\n"
        "Download and verify them safely first with:\n"
        "  python3.11 scripts/fetch_assets.py"
    )


def resolve_audio_engine_binary(crate_dir: Path = AUDIO_CRATE_DIR) -> Path:
    exe_name = "audio-engine.exe" if os.name == "nt" else "audio-engine"
    if IS_FROZEN:
        for folder in (REPO_ROOT, MEIPASS_DIR):
            cand = folder / exe_name
            if cand.is_file():
                return cand.resolve()
        return REPO_ROOT / exe_name
    return crate_dir / "target" / "release" / exe_name


def audio_engine_needs_build(crate_dir: Path = AUDIO_CRATE_DIR) -> bool:
    bin_path = resolve_audio_engine_binary(crate_dir)
    if IS_FROZEN:
        return not bin_path.is_file()
    if not bin_path.is_file():
        return True

    bin_mtime = bin_path.stat().st_mtime
    watched_files = [crate_dir / "Cargo.toml", crate_dir / "Cargo.lock"]
    src_dir = crate_dir / "src"
    if src_dir.is_dir():
        watched_files.extend(src_dir.rglob("*.rs"))

    for src in watched_files:
        if src.is_file() and src.stat().st_mtime > bin_mtime:
            return True
    return False


def ensure_audio_engine_built(crate_dir: Path = AUDIO_CRATE_DIR) -> Path:
    bin_path = resolve_audio_engine_binary(crate_dir)
    if IS_FROZEN:
        if not bin_path.is_file():
            raise RuntimeError(
                f"Bundled audio engine `{bin_path.name}` was not found beside Conduct.exe.\n"
                "Please extract all files from Conduct-Windows-x64.zip into one folder."
            )
        return bin_path

    if audio_engine_needs_build(crate_dir):
        print("[launcher] Building Rust audio-engine (--release)...")
        manifest = crate_dir / "Cargo.toml"
        res = subprocess.run(
            ["cargo", "build", "--release", "--manifest-path", str(manifest)],
            cwd=str(REPO_ROOT),
            check=False,
        )
        if res.returncode != 0 or not bin_path.is_file():
            raise RuntimeError(
                "Failed building `audio-engine` (--release). Ensure Rust/Cargo is installed."
            )
    return bin_path


def send_udp_shutdown(osc_port: int) -> None:
    """Send zero-dependency raw OSC mute + panic + quit packets to `127.0.0.1:<osc_port>`."""
    assert 1 <= osc_port <= 65535
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((LOCALHOST, 0))
        sock.sendto(RAW_OSC_EMPTY_CHORD, (LOCALHOST, osc_port))
        sock.sendto(RAW_OSC_PANIC, (LOCALHOST, osc_port))
        sock.sendto(RAW_OSC_QUIT, (LOCALHOST, osc_port))
    except OSError:
        pass
    finally:
        sock.close()


def _release_stale_osc_listener_if_any(osc_port: int) -> None:
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.bind((LOCALHOST, osc_port))
        return
    except OSError:
        pass
    finally:
        probe.close()

    send_udp_shutdown(osc_port)
    time.sleep(0.12)


def start_audio_engine_process(
    bin_path: Path,
    *,
    sf2_path: Path,
    osc_port: int,
    wave_port: int,
    debug: bool = False,
) -> subprocess.Popen[str]:
    _release_stale_osc_listener_if_any(osc_port)

    cmd = [
        str(bin_path),
        "--soundfont",
        str(sf2_path),
        "--osc-port",
        str(osc_port),
        "--wave-port",
        str(wave_port),
    ]
    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(
            subprocess, "CREATE_NO_WINDOW", 0x08000000
        )

    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        creationflags=creationflags,
    )

    ready_queue: queue.Queue[tuple[bool, str, tuple[str, ...]]] = queue.Queue(maxsize=4)

    def drain_output() -> None:
        assert proc.stdout is not None
        signaled = False
        startup_lines: list[str] = []
        midi_lines: list[str] = []
        for _ in range(1_000_000):
            line = proc.stdout.readline()
            if not line:
                break
            stripped = line.rstrip()
            if (
                debug
                or "[ERROR]" in stripped
                or "interrupted" in stripped
                or "Rebuilt" in stripped
            ):
                print(f"  {stripped}")
            if not signaled:
                if stripped.startswith("MIDI_PORT|") and len(midi_lines) < 64:
                    midi_lines.append(stripped)
                startup_lines.append(stripped)
                if "[READY]" in stripped:
                    signaled = True
                    ready_queue.put((True, stripped, tuple(midi_lines)))
        if not signaled:
            ready_queue.put((False, "\n".join(startup_lines[-8:]), ()))

    reader = threading.Thread(target=drain_output, name="audio-log-drain", daemon=True)
    reader.start()

    try:
        ok, info, midi_port_lines = ready_queue.get(timeout=ENGINE_READY_TIMEOUT_S)
    except queue.Empty as exc:
        stop_audio_engine_process(proc, osc_port=osc_port)
        raise RuntimeError(
            f"Audio engine timed out waiting for WASAPI output device on 127.0.0.1:{osc_port}."
        ) from exc

    if not ok:
        stop_audio_engine_process(proc, osc_port=osc_port)
        raise RuntimeError(
            f"Audio engine could not start (check speakers/headphones connection):\n{info}"
        )

    os.environ["CONDUCT_MIDI_PORTS"] = "\n".join(midi_port_lines)
    return proc


def stop_audio_engine_process(
    proc: subprocess.Popen[str] | None, *, osc_port: int
) -> None:
    if proc is None:
        return

    send_udp_shutdown(osc_port)

    if proc.poll() is not None:
        return

    try:
        proc.wait(timeout=1.5)
        return
    except subprocess.TimeoutExpired:
        pass

    try:
        if os.name == "nt" and hasattr(signal, "CTRL_BREAK_EVENT") and not IS_FROZEN:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            proc.terminate()
        proc.wait(timeout=1.0)
        return
    except (OSError, subprocess.TimeoutExpired):
        pass

    try:
        proc.terminate()
        proc.wait(timeout=0.8)
    except (OSError, subprocess.TimeoutExpired):
        try:
            proc.kill()
            proc.wait(timeout=0.8)
        except OSError:
            pass


def parse_launcher_args(
    argv: Sequence[str] | None = None,
) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Launch Two-Handed Webcam Chord Gesture Synth (Rust Audio + Python Vision HUD)."
    )
    parser.add_argument(
        "--osc-port",
        type=int,
        default=9000,
        help="Localhost UDP port for OSC synth commands (default: 9000).",
    )
    parser.add_argument(
        "--wave-port",
        type=int,
        default=9001,
        help="Localhost UDP port for /vis/wave oscilloscope telemetry (default: 9001).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify assets, venv, and binary status without starting audio or webcam.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Start Rust audio-engine, verify [READY] + HUD initialization headlessly, and shut down cleanly.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable diagnostic console logs in both Rust and Python.",
    )
    return parser.parse_known_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # 1. In dev mode only, re-enter `vision/.venv` if invoked from system/uv python
    if not IS_FROZEN:
        venv_python = find_venv_python()
        if venv_python is not None and not is_running_in_venv(venv_python):
            return subprocess.call(
                [str(venv_python), str(Path(__file__).resolve()), *raw_argv]
            )

    args, extra_vision_args = parse_launcher_args(raw_argv)
    if not (1 <= args.osc_port <= 65535 and 1 <= args.wave_port <= 65535):
        report_startup_error("UDP ports must be within 1..=65535.")
        return 1

    try:
        sf2_path, task_path = verify_required_assets()
    except FileNotFoundError as exc:
        report_startup_error(str(exc))
        return 1

    if args.dry_run:
        needs_build = audio_engine_needs_build()
        print(f"[DRY-RUN] Assets verified: {sf2_path.name}, {task_path.name}")
        print(f"[DRY-RUN] Python interpreter: {sys.executable} (frozen={IS_FROZEN})")
        print(
            f"[DRY-RUN] Audio engine binary: {resolve_audio_engine_binary()} "
            f"({'needs build' if needs_build else 'up-to-date'})"
        )
        print(
            f"[DRY-RUN] Would bind 127.0.0.1:{args.osc_port} (OSC) & 127.0.0.1:{args.wave_port} (wave)."
        )
        return 0

    try:
        bin_path = ensure_audio_engine_built()
    except RuntimeError as exc:
        report_startup_error(str(exc))
        return 1

    audio_proc: subprocess.Popen[str] | None = None
    try:
        print("[Conduct] Starting Rust SoundFont audio engine...")
        audio_proc = start_audio_engine_process(
            bin_path,
            sf2_path=sf2_path,
            osc_port=args.osc_port,
            wave_port=args.wave_port,
            debug=bool(args.debug),
        )

        vision_argv = [
            "--model",
            str(task_path),
            "--osc-port",
            str(args.osc_port),
            "--wave-port",
            str(args.wave_port),
            *extra_vision_args,
        ]
        if args.debug:
            vision_argv.append("--debug")
        if args.check:
            vision_argv.append("--check-init")

        if not IS_FROZEN and str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from vision.gestures import main as run_vision_main

        print("[Conduct] Ready — opening camera HUD (press 'q' or Esc to close).")
        return run_vision_main(vision_argv)
    except KeyboardInterrupt:
        return 0
    except RuntimeError as exc:
        friendly = str(exc)
        if "webcam" in friendly.lower() or "camera" in friendly.lower():
            friendly = (
                f"{friendly}\n\n"
                "Please ensure a webcam is connected, not in use by another app, "
                "and allowed under Windows Settings > Privacy & Security > Camera."
            )
        report_startup_error(friendly, traceback.format_exc())
        return 1
    except Exception as exc:
        report_startup_error(
            f"Unexpected startup failure: {exc}", traceback.format_exc()
        )
        return 1
    finally:
        stop_audio_engine_process(audio_proc, osc_port=args.osc_port)


if __name__ == "__main__":
    raise SystemExit(main())
