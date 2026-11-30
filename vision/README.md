# Gesture Synth — Vision Front End (`vision/`)

Real-time two-handed webcam tracking (OpenCV + MediaPipe Tasks `HandLandmarker`), deterministic chord gesture recognition, minimal glowing-dot HUD, and localhost UDP OSC streaming (`127.0.0.1:9000` out, `127.0.0.1:9001` waveform in).

## Isolated `.venv` Setup

Never install packages globally. Create an isolated virtual environment inside `vision/.venv` from the repository root:

### Option A: Windows PowerShell (with `uv` + Python 3.11)
```powershell
uv venv vision/.venv --python 3.11
uv pip install --python vision/.venv/Scripts/python.exe -r vision/requirements.txt
```

### Option B: Standard `venv` + `pip` (Windows PowerShell)
```powershell
python3.11 -m venv vision/.venv
.\vision\.venv\Scripts\python.exe -m pip install --upgrade pip
.\vision\.venv\Scripts\pip.exe install -r vision/requirements.txt
```

### Option C: macOS / Linux
```bash
python3 -m venv vision/.venv
./vision/.venv/bin/python -m pip install --upgrade pip
./vision/.venv/bin/pip install -r vision/requirements.txt
```
