# Conduct — Two-Handed Webcam Chord Gesture Synth

A real-time two-handed webcam chord synthesizer combining a **Python Vision Front End** (**OpenCV** + **MediaPipe Tasks `HandLandmarker`**) with a **low-latency polyphonic Rust SoundFont Audio Engine**, bridged over **localhost UDP OSC** and backed by a **hardened, zero-dependency asset verification pipeline**.

---

## 🎹 Features

- **🖐️ Two-Handed Vision Front End (`vision/`)**:
  1. 📷 **Real-Time Hand Tracking**: Dual-hand landmark detection powered by OpenCV and MediaPipe Tasks `HandLandmarker` (`float16`).
  2. 🎼 **Deterministic Chord Gesture Recognition**: Maps two-handed gestures to structured chord triggers and expressive modulation.
  3. ✨ **Minimal Glowing-Dot HUD**: Clean visual feedback overlay rendered with OpenCV, NumPy, and Pillow.
  4. 📡 **Localhost UDP OSC Bridge**: Streams gesture/chord control messages out on `127.0.0.1:9000` and receives live waveform telemetry back on `127.0.0.1:9001`.

- **🔊 Low-Latency Rust Audio Engine (`audio-engine/`)**:
  - Built in **Rust (Edition 2021)** for deterministic, low-latency polyphonic SoundFont (`.sf2`) playback
  - Automatic detection of `assets/GeneralUser-GS.sf2` whether launched from the repository root or `audio-engine/`
  - Clean Phase 0 binary crate scaffold ready for polyphonic synthesis and OSC integration

- **🛡️ Hardened Asset Fetcher (`scripts/fetch_assets.py`)**:
  - Pure Python standard library — zero third-party install required to bootstrap assets
  - **Strict Allowlist & TLS 1.2+**: Downloads *only* from pinned official HTTPS URLs (`GeneralUser-GS.sf2` & `hand_landmarker.task`) and blocks untrusted redirect hosts or forbidden binary suffixes
  - **Atomic Staging & Verification**: Streams into `.part` files with bounded chunk loops, `fsync`, size bounds, magic-byte header validation (`RIFF...sfbk` for `.sf2`, ZIP bundle header for `.task`), `0644` permissions, and SHA-256 digest reporting
  - **Idempotent & Dry-Run Ready**: Skips already-verified files automatically and supports `--dry-run` and `--force`

---

## 🛠️ Tech Stack & Architecture

```
conduct/
├── audio-engine/                    # Rust Low-Latency SoundFont Audio Engine
│   ├── src/main.rs                  # Audio engine entrypoint & SoundFont check (Phase 0 scaffold)
│   ├── Cargo.toml                   # Rust 2021 binary crate manifest
│   └── Cargo.lock                   # Reproducible dependency lockfile
├── vision/                          # Python Vision & OSC Front End
│   ├── requirements.txt             # OpenCV, MediaPipe, NumPy, Pillow, python-osc
│   └── README.md                    # Isolated virtual environment setup guide
├── scripts/                         # Bootstrap & Verification Utilities
│   └── fetch_assets.py              # Hardened HTTPS downloader for .sf2 & .task assets
├── tests/                           # Automated Test Suite
│   └── test_fetch_assets.py         # Unit tests for URL pinning, magic bytes & atomic staging (5 tests)
└── assets/                          # Ignored local binary assets (populated via fetch_assets.py)
```

---

## 🚀 Getting Started

### 1. Download Verified Binary Assets

Conduct requires the **GeneralUser-GS SoundFont** (`GeneralUser-GS.sf2`) and **MediaPipe Hand Landmarker model** (`hand_landmarker.task`). Both are excluded from Git and fetched safely via the standard-library script:

```bash
# Preview planned downloads without writing to disk
python scripts/fetch_assets.py --dry-run

# Download, verify magic bytes + SHA-256, and stage into assets/
python scripts/fetch_assets.py
```

> **Note**: `scripts/fetch_assets.py` is **idempotent** — re-running it validates existing cached assets and skips redundant network downloads. Pass `--force` to re-download from scratch.

---

### 2. Set Up the Vision Front End

Never install packages globally. Create an isolated virtual environment inside `vision/.venv` from the repository root:

#### Windows PowerShell (with `uv` + Python 3.11)
```powershell
uv venv vision/.venv --python 3.11
uv pip install --python vision/.venv/Scripts/python.exe -r vision/requirements.txt
```

#### Windows PowerShell (standard `venv` + `pip`)
```powershell
python3.11 -m venv vision/.venv
.\vision\.venv\Scripts\python.exe -m pip install --upgrade pip
.\vision\.venv\Scripts\pip.exe install -r vision/requirements.txt
```

#### macOS / Linux
```bash
python3 -m venv vision/.venv
./vision/.venv/bin/python -m pip install --upgrade pip
./vision/.venv/bin/pip install -r vision/requirements.txt
```

---

### 3. Build & Run the Rust Audio Engine

From the project root:

```bash
# Run the Rust test suite
cargo test --manifest-path audio-engine/Cargo.toml

# Run the audio engine
cargo run --manifest-path audio-engine/Cargo.toml
```

Run the Python asset-safety test suite:

```bash
python -m unittest discover -s tests -v
```

---

### 4. Local UDP OSC Ports
- **Vision → Audio Engine (Control Out)**: `127.0.0.1:9000`
- **Audio Engine → Vision (Waveform Telemetry In)**: `127.0.0.1:9001`
