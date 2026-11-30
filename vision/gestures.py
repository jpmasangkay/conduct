#!/usr/bin/env python3
"""Conduct — Two-Handed Webcam Chord & Theremin Instrument (Vision + Live HUD).

Phase 5 architecture:
  - Decoupled 3-stage pipeline for smooth 30-60+ FPS UI & waveform rendering:
      1. `LatestFrameGrabber` thread (`CAP_DSHOW` MJPG + automatic high-FPS fallback).
      2. `HandTrackingWorker` thread (`HandLandmarker` `VIDEO` mode at `480x270` RGB).
      3. Main ~60 FPS OpenCV + Pillow HUD loop (`vision/hud.py`) + `/vis/wave` listener.
  - Beginner-friendly defaults: Diatonic In-Key Lock ON, Fixed Volume (`0.95`) ON,
    forgiving `0.35..1.0` dynamic Hand-Y volume range, clickable corner controls,
    and zero console/debug clutter unless `--debug` is passed (`i` toggles compact stats).
"""

from __future__ import annotations

import argparse
from collections.abc import Generator, Sequence
import contextlib
from dataclasses import dataclass
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Literal

# Silence C++ TensorFlow Lite / MediaPipe / absl stderr chatter before importing mediapipe
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
from mediapipe.tasks.python import BaseOptions  # noqa: E402
from mediapipe.tasks.python.vision import (  # noqa: E402
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
import numpy as np  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Explicit upper bounds & timing invariants (TigerStyle)
NUM_HAND_LANDMARKS: int = 21
MAX_DETECTED_HANDS: int = 2
FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
FINGER_MOTION_THRESHOLD: float = 0.55  # Palm-scales/sec settle gate across all 5 fingers
FINGER_JITTER_DEADZONE: float = 0.012  # Palm-scales (~1px noise immunity, passes slow curls)
FINGER_SPEED_TAU_S: float = 0.008  # Crisp EMA decay (zero hangover once fingers stop)
MAX_TRACKED_FINGER_SPEED: float = 3.2  # Cap per-frame impulse so fast snaps settle immediately
MAX_MOTION_HOLD_MS: float = 320.0  # Tremor safety cap on steady valid shapes
CHORD_TO_CHORD_DWELL_MS: float = 145.0
MUTE_TO_CHORD_DWELL_MS: float = 95.0
CHORD_TO_MUTE_DWELL_MS: float = 115.0
RIGHT_VOICING_DWELL_MS: float = 125.0
TWO_HAND_COALESCE_MS: float = 45.0
DEFAULT_GRACE_PERIOD_MS: float = 120.0  # Within 80..150 ms specification
EMA_SMOOTH_ALPHA: float = 0.22
DEFAULT_FIXED_VOLUME: float = 0.75
VOLUME_STEP: float = 0.05
DEFAULT_DYNAMIC_VOLUME_FLOOR: float = 0.08  # Expressive Hand-Y volume swell range (0.08..1.00)
DYNAMIC_VOLUME_GAMMA: float = 1.45  # Smooth perceptual swell curve
DEFAULT_FIXED_FILTER: float = 0.50  # Neutral analog filter midpoint (1200 Hz, Q=0.85)
ACCIDENTAL_SHARP_ENTER_Y: float = 0.28
ACCIDENTAL_SHARP_EXIT_Y: float = 0.34
ACCIDENTAL_FLAT_ENTER_Y: float = 0.72
ACCIDENTAL_FLAT_EXIT_Y: float = 0.66
CONSOLE_HEARTBEAT_S: float = 0.40
MAX_CLI_CAMERA_INDEX: int = 16
DEFAULT_INFER_WIDTH: int = 384
DEFAULT_TARGET_FPS: int = 30
TARGET_UI_FPS: float = 60.0

ScaleDegree = Literal["I", "II", "III", "IV", "V", "VI", "VII"]
LeftShape = ScaleDegree | Literal["MUTE", "TRANSITION"]
ChordQuality = Literal["Major", "Minor"]
VoicingKind = Literal["Root", "1st Inv", "7th", "Dom7/Dim7"]
HandSide = Literal["Left", "Right"]

DIATONIC_MAJOR_DEGREES: frozenset[str] = frozenset({"I", "IV", "V"})

NO_MIDI_LOOPBACK_MESSAGE: str = (
    "Built-in instruments in Conduct already work with no setup. "
    "To send notes into FL Studio or Ableton, install the free loopMIDI tool "
    "(or enable Windows 11 MIDI Loopback) and restart Conduct."
)
_MIDI_DIALOG_LOCK = threading.Lock()
_MIDI_DIALOG_OPEN: bool = False


def show_no_midi_loopback_dialog() -> None:
    """Display non-blocking native Windows info dialog when no virtual loopback/hardware MIDI port exists."""
    global _MIDI_DIALOG_OPEN
    if os.name != "nt":
        print(f"[Conduct] {NO_MIDI_LOOPBACK_MESSAGE}")
        return

    with _MIDI_DIALOG_LOCK:
        if _MIDI_DIALOG_OPEN:
            return
        _MIDI_DIALOG_OPEN = True

    def _worker() -> None:
        global _MIDI_DIALOG_OPEN
        try:
            import ctypes

            # MB_OK | MB_ICONINFORMATION = 0x00000040
            ctypes.windll.user32.MessageBoxW(0, NO_MIDI_LOOPBACK_MESSAGE, "Conduct", 0x40)
        except Exception:
            pass
        finally:
            with _MIDI_DIALOG_LOCK:
                _MIDI_DIALOG_OPEN = False

    threading.Thread(target=_worker, name="conduct-midi-info", daemon=True).start()


@contextlib.contextmanager
def _maybe_silence_c_stderr(enabled: bool) -> Generator[None, None, None]:
    """Suppress C++ native TFLite/MediaPipe init warnings on fd 2 unless `--debug` or `--noconsole`."""
    if not enabled or getattr(sys, "frozen", False):
        yield
        return
    saved_fd: int | None = None
    devnull_fd: int | None = None
    try:
        saved_fd = os.dup(2)
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, 2)
    except OSError:
        saved_fd = None
    try:
        yield
    finally:
        if saved_fd is not None:
            try:
                os.dup2(saved_fd, 2)
            except OSError:
                pass
            try:
                os.close(saved_fd)
            except OSError:
                pass
        if devnull_fd is not None:
            try:
                os.close(devnull_fd)
            except OSError:
                pass


@dataclass(frozen=True)
class Point2D:
    """Normalized `[0..1]` image-space landmark coordinate."""

    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True)
class FingerFlags:
    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool

    @property
    def non_thumb_count(self) -> int:
        return int(self.index) + int(self.middle) + int(self.ring) + int(self.pinky)

    @property
    def total_count(self) -> int:
        return int(self.thumb) + self.non_thumb_count

    def compact_str(self) -> str:
        return (
            f"{'T' if self.thumb else '-'}"
            f"{'I' if self.index else '-'}"
            f"{'M' if self.middle else '-'}"
            f"{'R' if self.ring else '-'}"
            f"{'P' if self.pinky else '-'}"
        )


@dataclass(frozen=True)
class LeftHandReading:
    degree: ScaleDegree | None  # None => Fist/Mute OR non-canonical TRANSITION
    quality: ChordQuality
    tilt_deg: float
    fingers: FingerFlags
    landmarks: tuple[Point2D, ...]
    is_transition: bool = False
    palm_y: float = 0.50


@dataclass(frozen=True)
class RightHandReading:
    voicing: VoicingKind | None
    octave_shift: int  # -1 when thumb extended, 0 when tucked
    raw_volume: float  # 0.0..=1.0 raw sensor height
    raw_filter: float  # 0.0..=1.0 from wrist tilt
    tilt_deg: float
    palm_y: float
    fingers: FingerFlags
    landmarks: tuple[Point2D, ...]
    is_transition: bool = False


@dataclass(frozen=True)
class StabilizedGestureState:
    degree: ScaleDegree | None
    quality: ChordQuality
    voicing: VoicingKind
    octave_shift: int
    volume: float
    filter_cutoff: float
    left_present: bool
    right_present: bool
    in_grace_period: bool
    accidental_shift: int = 0  # -1 (flat), 0 (natural), +1 (sharp)

    def format_voicing_label(self) -> str:
        if self.voicing == "Root":
            base = f"{self.quality} Triad"
        elif self.voicing == "1st Inv":
            base = f"{self.quality} 1st Inv"
        elif self.voicing == "7th":
            base = "Maj7" if self.quality == "Major" else "Min7"
        elif self.voicing == "Dom7/Dim7":
            base = "Dom7" if self.quality == "Major" else "Dim7"
        else:
            raise AssertionError(f"Unreachable voicing: {self.voicing!r}")

        if self.octave_shift < 0:
            return f"{base} (-8ve)"
        return base

    def summary_text(self) -> str:
        if self.degree is None:
            return "MUTED"
        acc = "\u266f" if self.accidental_shift > 0 else ("\u266d" if self.accidental_shift < 0 else "")
        return f"{self.degree}{acc}  {self.format_voicing_label()}"


def clamp_unit(val: float) -> float:
    if not math.isfinite(val):
        return 0.0
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


def resolve_model_path(explicit: Path | None = None) -> Path:
    """Locate `assets/hand_landmarker.task` in dev mode or packaged PyInstaller frozen mode."""
    if explicit is not None:
        if explicit.is_file():
            return explicit.resolve()
        raise FileNotFoundError(f"Explicit model file not found: {explicit}")

    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        meipass = Path(getattr(sys, "_MEIPASS", exe_dir)).resolve()
        candidates.append(exe_dir / "assets" / "hand_landmarker.task")
        candidates.append(meipass / "assets" / "hand_landmarker.task")

    script_repo_root = Path(__file__).resolve().parent.parent
    candidates.extend(
        (
            Path("assets/hand_landmarker.task"),
            Path("../assets/hand_landmarker.task"),
            script_repo_root / "assets" / "hand_landmarker.task",
        )
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        "Could not locate assets/hand_landmarker.task. "
        "Ensure the `assets/` folder is present or run `python3.11 scripts/fetch_assets.py`."
    )


def cover_crop_bgr(
    frame: np.ndarray, target_w: int, target_h: int
) -> np.ndarray:
    """Apply a distortion-free center cover crop to `(target_w, target_h)` (zero-op when already native size)."""
    assert target_w > 0 and target_h > 0
    src_h, src_w = frame.shape[:2]
    assert src_w > 0 and src_h > 0
    if src_w == target_w and src_h == target_h:
        return frame

    target_aspect = target_w / target_h
    src_aspect = src_w / src_h

    if abs(src_aspect - target_aspect) < 1e-3:
        cropped = frame
    elif src_aspect > target_aspect:
        crop_w = max(1, int(round(src_h * target_aspect)))
        x0 = (src_w - crop_w) // 2
        cropped = frame[:, x0 : x0 + crop_w]
    else:
        crop_h = max(1, int(round(src_w / target_aspect)))
        y0 = (src_h - crop_h) // 2
        cropped = frame[y0 : y0 + crop_h, :]

    ch, cw = cropped.shape[:2]
    if cw == target_w and ch == target_h:
        return cropped
    return cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def _metric_xy(pt: Point2D, aspect_w_over_h: float) -> tuple[float, float]:
    return (pt.x * aspect_w_over_h, pt.y)


def _dist2d(
    a: tuple[float, float], b: tuple[float, float]
) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _cos_bend_angle(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> float:
    v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
    v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-7 or n2 < 1e-7:
        return -1.0
    return (v1x * v2x + v1y * v2y) / (n1 * n2)


@dataclass(frozen=True)
class _HandMotionFeatures:
    """Palm-frame 2D tips, radial tip-to-wrist distances, and lateral thumb abduction metrics.

    Invariant to whole-hand translation, camera zoom, AND wrist rotation/tilt so moving
    your arm or tilting your wrist never blocks chord changes while any finger motion spikes.
    """

    palm_frame_tips: tuple[tuple[float, float], ...]
    radial_dists: tuple[float, ...]
    thumb_to_index_mcp: float
    thumb_to_pinky_mcp: float


def compute_palm_relative_fingertips(
    landmarks: Sequence[Point2D],
    aspect_ratio: float = 16.0 / 9.0,
) -> tuple[tuple[float, float], ...]:
    """Return the 5 fingertips `(4, 8, 12, 16, 20)` in palm-frame normalized coordinates."""
    return compute_hand_motion_features(landmarks, aspect_ratio).palm_frame_tips


def compute_hand_motion_features(
    landmarks: Sequence[Point2D],
    aspect_ratio: float = 16.0 / 9.0,
) -> _HandMotionFeatures:
    """Extract rotation/translation/scale-invariant 5-finger motion features."""
    assert len(landmarks) == NUM_HAND_LANDMARKS
    pts = [_metric_xy(lm, aspect_ratio) for lm in landmarks]
    wx, wy = pts[0]
    im_x, im_y = pts[5]
    mm_x, mm_y = pts[9]
    pm_x, pm_y = pts[17]

    palm_width = max(1e-6, _dist2d((im_x, im_y), (pm_x, pm_y)))
    palm_len = max(1e-6, _dist2d((wx, wy), (mm_x, mm_y)))
    palm_scale = max(1e-5, 0.5 * (palm_width + palm_len))

    # Palm orthonormal basis aligned to wrist -> middle MCP (cancels wrist tilt rotation!)
    ux = (mm_x - wx) / palm_len
    uy = (mm_y - wy) / palm_len
    rx = -uy
    ry = ux

    tips_local: list[tuple[float, float]] = []
    radials: list[float] = []
    for idx in FINGERTIP_INDICES:
        dx = (pts[idx][0] - wx) / palm_scale
        dy = (pts[idx][1] - wy) / palm_scale
        lx = dx * rx + dy * ry
        ly = dx * ux + dy * uy
        tips_local.append((lx, ly))
        radials.append(math.hypot(dx, dy))

    thumb_tip = pts[4]
    t_idx = _dist2d(thumb_tip, (im_x, im_y)) / palm_scale
    t_pnk = _dist2d(thumb_tip, (pm_x, pm_y)) / palm_scale

    return _HandMotionFeatures(
        palm_frame_tips=tuple(tips_local),
        radial_dists=tuple(radials),
        thumb_to_index_mcp=t_idx,
        thumb_to_pinky_mcp=t_pnk,
    )


def detect_extended_fingers(
    landmarks: Sequence[Point2D],
    aspect_ratio: float = 16.0 / 9.0,
    *,
    prev_flags: FingerFlags | None = None,
) -> FingerFlags:
    """Scale-invariant and rotation-tolerant 5-finger extension detector with per-finger curl hysteresis."""
    assert len(landmarks) == NUM_HAND_LANDMARKS, (
        f"Expected {NUM_HAND_LANDMARKS} landmarks, got {len(landmarks)}"
    )
    assert aspect_ratio > 0.1

    pts = [_metric_xy(lm, aspect_ratio) for lm in landmarks]
    wrist = pts[0]
    index_mcp = pts[5]
    middle_mcp = pts[9]
    pinky_mcp = pts[17]

    palm_width = max(1e-6, _dist2d(index_mcp, pinky_mcp))
    palm_len = max(1e-6, _dist2d(wrist, middle_mcp))
    palm_scale = 0.5 * (palm_width + palm_len)

    def is_non_thumb_extended(
        mcp_i: int,
        pip_i: int,
        dip_i: int,
        tip_i: int,
        was_ext: bool | None,
    ) -> bool:
        mcp = pts[mcp_i]
        pip = pts[pip_i]
        dip = pts[dip_i]
        tip = pts[tip_i]

        wrist_to_tip = _dist2d(wrist, tip)
        wrist_to_pip = _dist2d(wrist, pip)
        mcp_to_tip = _dist2d(mcp, tip)
        mcp_to_pip = max(1e-6, _dist2d(mcp, pip))

        cos_pip = _cos_bend_angle(mcp, pip, tip)
        cos_dip = _cos_bend_angle(pip, dip, tip)

        if was_ext is None:
            return (
                wrist_to_tip > wrist_to_pip * 1.10
                and mcp_to_tip > mcp_to_pip * 1.32
                and mcp_to_tip > palm_scale * 0.55
                and cos_pip > 0.35
                and cos_dip > 0.15
            )
        if was_ext:
            # Retract threshold (relaxed so holding an extended finger never flickers)
            return (
                wrist_to_tip > wrist_to_pip * 1.05
                and mcp_to_tip > mcp_to_pip * 1.22
                and mcp_to_tip > palm_scale * 0.48
                and cos_pip > 0.22
                and cos_dip > 0.05
            )
        # Extend threshold (crisp so partially uncurling fingers don't misfire)
        return (
            wrist_to_tip > wrist_to_pip * 1.12
            and mcp_to_tip > mcp_to_pip * 1.35
            and mcp_to_tip > palm_scale * 0.57
            and cos_pip > 0.38
            and cos_dip > 0.18
        )

    thumb_mcp = pts[2]
    thumb_ip = pts[3]
    thumb_tip = pts[4]

    tip_to_pinky_norm = _dist2d(thumb_tip, pinky_mcp) / palm_width
    ip_to_pinky_norm = _dist2d(thumb_ip, pinky_mcp) / palm_width
    tip_to_index_norm = _dist2d(thumb_tip, index_mcp) / palm_width
    tip_to_middle_norm = _dist2d(thumb_tip, middle_mcp) / palm_width
    cos_thumb_ip = _cos_bend_angle(thumb_mcp, thumb_ip, thumb_tip)

    was_thumb = prev_flags.thumb if prev_flags is not None else None
    if was_thumb is None:
        thumb_extended = (
            tip_to_pinky_norm >= 1.22
            and tip_to_pinky_norm > ip_to_pinky_norm * 1.04
            and tip_to_index_norm >= 0.62
            and tip_to_middle_norm >= 0.78
            and cos_thumb_ip > 0.35
        )
    elif was_thumb:
        thumb_extended = (
            tip_to_pinky_norm >= 1.14
            and tip_to_pinky_norm > ip_to_pinky_norm * 1.00
            and tip_to_index_norm >= 0.54
            and tip_to_middle_norm >= 0.70
            and cos_thumb_ip > 0.22
        )
    else:
        thumb_extended = (
            tip_to_pinky_norm >= 1.24
            and tip_to_pinky_norm > ip_to_pinky_norm * 1.05
            and tip_to_index_norm >= 0.64
            and tip_to_middle_norm >= 0.80
            and cos_thumb_ip > 0.38
        )

    return FingerFlags(
        thumb=thumb_extended,
        index=is_non_thumb_extended(
            5, 6, 7, 8, prev_flags.index if prev_flags is not None else None
        ),
        middle=is_non_thumb_extended(
            9, 10, 11, 12, prev_flags.middle if prev_flags is not None else None
        ),
        ring=is_non_thumb_extended(
            13, 14, 15, 16, prev_flags.ring if prev_flags is not None else None
        ),
        pinky=is_non_thumb_extended(
            17, 18, 19, 20, prev_flags.pinky if prev_flags is not None else None
        ),
    )


def compute_wrist_tilt_deg(
    landmarks: Sequence[Point2D],
    aspect_ratio: float = 16.0 / 9.0,
) -> float:
    assert len(landmarks) == NUM_HAND_LANDMARKS
    w_x, w_y = _metric_xy(landmarks[0], aspect_ratio)
    m_x, m_y = _metric_xy(landmarks[9], aspect_ratio)
    dx = m_x - w_x
    dy_up = w_y - m_y
    return math.degrees(math.atan2(dx, max(1e-5, dy_up)))


def canonical_left_shape(fingers: FingerFlags) -> LeftShape:
    """Strict canonical 5-finger Left-hand bitmask matcher (never falls back to raw finger counts).

    Any non-canonical mid-transition pattern returns `'TRANSITION'` so the stabilizer holds
    the currently committed chord instead of firing stray intermediate chords or accidental mutes.
    """
    t = fingers.thumb
    i = fingers.index
    m = fingers.middle
    r = fingers.ring
    p = fingers.pinky

    if not t and not i and not m and not r and not p:
        return "MUTE"
    if i and not m and not r and not p:
        return "I"
    if i and m and not r and not p:
        return "II"
    if i and m and r and not p:
        return "III"
    if i and m and r and p:
        return "V" if t else "IV"
    if i and not m and not r and p:
        return "VII" if t else "VI"
    return "TRANSITION"


def canonical_right_voicing(fingers: FingerFlags) -> VoicingKind | None:
    """Strict canonical 4-finger Right-hand voicing matcher (returns `None` on non-canonical states)."""
    i = fingers.index
    m = fingers.middle
    r = fingers.ring
    p = fingers.pinky
    if i and not m and not r and not p:
        return "Root"
    if i and m and not r and not p:
        return "1st Inv"
    if i and m and r and not p:
        return "7th"
    if i and m and r and p:
        return "Dom7/Dim7"
    return None


def classify_left_hand(
    landmarks: Sequence[Point2D],
    *,
    aspect_ratio: float = 16.0 / 9.0,
    diatonic_lock: bool = False,
    prev_quality: ChordQuality = "Major",
    prev_fingers: FingerFlags | None = None,
) -> LeftHandReading:
    """Classify Left Hand strictly via canonical 5-finger shape masks, wrist tilt, and palm Y."""
    fingers = detect_extended_fingers(
        landmarks, aspect_ratio, prev_flags=prev_fingers
    )
    shape = canonical_left_shape(fingers)
    is_transition = shape == "TRANSITION"
    degree: ScaleDegree | None = (
        None if shape in ("MUTE", "TRANSITION") else shape
    )

    inward_tilt_deg = compute_wrist_tilt_deg(landmarks, aspect_ratio)
    palm_indices = (0, 5, 9, 13, 17)
    palm_y = sum(landmarks[idx].y for idx in palm_indices) / len(palm_indices)

    if diatonic_lock and degree is not None:
        quality: ChordQuality = (
            "Major" if degree in DIATONIC_MAJOR_DEGREES else "Minor"
        )
    else:
        if prev_quality == "Major":
            quality = "Minor" if inward_tilt_deg < -9.0 else "Major"
        else:
            quality = "Major" if inward_tilt_deg > -5.0 else "Minor"

    return LeftHandReading(
        degree=degree,
        quality=quality,
        tilt_deg=inward_tilt_deg,
        fingers=fingers,
        landmarks=tuple(landmarks),
        is_transition=is_transition,
        palm_y=palm_y,
    )


def classify_right_hand(
    landmarks: Sequence[Point2D],
    *,
    aspect_ratio: float = 16.0 / 9.0,
    prev_fingers: FingerFlags | None = None,
) -> RightHandReading:
    """Classify Right Hand via strict canonical voicing masks, thumb `-8ve`, height Y, and tilt."""
    fingers = detect_extended_fingers(
        landmarks, aspect_ratio, prev_flags=prev_fingers
    )
    voicing = canonical_right_voicing(fingers)
    is_transition = voicing is None
    octave_shift = -1 if fingers.thumb else 0

    palm_indices = (0, 5, 9, 13, 17)
    palm_y = sum(landmarks[i].y for i in palm_indices) / len(palm_indices)
    raw_volume = clamp_unit((0.82 - palm_y) / (0.82 - 0.18))

    screen_tilt_deg = compute_wrist_tilt_deg(landmarks, aspect_ratio)
    raw_filter = clamp_unit((screen_tilt_deg + 32.0) / 64.0)

    return RightHandReading(
        voicing=voicing,
        octave_shift=octave_shift,
        raw_volume=raw_volume,
        raw_filter=raw_filter,
        tilt_deg=screen_tilt_deg,
        palm_y=palm_y,
        fingers=fingers,
        landmarks=tuple(landmarks),
        is_transition=is_transition,
    )


def assign_mirrored_hands(
    raw_categories: Sequence[str],
    hand_landmarks_list: Sequence[Sequence[Point2D]],
    *,
    swap_hands: bool = False,
) -> dict[HandSide, tuple[Point2D, ...]]:
    """Map `HandLandmarker` detections on a mirrored frame to physical `Left` and `Right` hands."""
    count = min(MAX_DETECTED_HANDS, len(raw_categories), len(hand_landmarks_list))
    if count == 0:
        return {}

    parsed: list[tuple[HandSide, float, tuple[Point2D, ...]]] = []
    palm_indices = (0, 5, 9, 13, 17)

    for i in range(count):
        lms = tuple(hand_landmarks_list[i])
        assert len(lms) == NUM_HAND_LANDMARKS
        palm_x = sum(lms[idx].x for idx in palm_indices) / len(palm_indices)
        cat = raw_categories[i].strip().lower()

        if not swap_hands:
            side: HandSide = "Left" if cat == "right" else "Right"
        else:
            side = "Right" if cat == "right" else "Left"
        parsed.append((side, palm_x, lms))

    if len(parsed) == 1:
        side, _, lms = parsed[0]
        return {side: lms}

    (s0, x0, lms0), (s1, x1, lms1) = parsed[0], parsed[1]
    if s0 == s1:
        if x0 <= x1:
            left_lms, right_lms = lms0, lms1
        else:
            left_lms, right_lms = lms1, lms0
        if swap_hands:
            return {"Right": left_lms, "Left": right_lms}
        return {"Left": left_lms, "Right": right_lms}

    return {s0: lms0, s1: lms1}


@dataclass(frozen=True)
class _LeftCandidate:
    degree: ScaleDegree | None
    quality: ChordQuality


@dataclass(frozen=True)
class _RightCandidate:
    voicing: VoicingKind
    octave_shift: int


class _HandMotionGate:
    """All-5-finger palm-normalized velocity gate (2D palm-frame + radial + lateral thumb)."""

    def __init__(self, aspect_ratio: float = 16.0 / 9.0) -> None:
        self.aspect_ratio = aspect_ratio
        self._prev_feat: _HandMotionFeatures | None = None
        self._prev_ms: float | None = None
        self.smoothed_speed: float = 0.0

    def reset(self) -> None:
        self._prev_feat = None
        self._prev_ms = None
        self.smoothed_speed = 0.0

    def observe(
        self,
        landmarks: Sequence[Point2D],
        now_ms: float,
        *,
        tracking_updated: bool = True,
    ) -> float:
        if not tracking_updated:
            return self.smoothed_speed

        feat = compute_hand_motion_features(landmarks, self.aspect_ratio)
        if self._prev_feat is None or self._prev_ms is None:
            self._prev_feat = feat
            self._prev_ms = now_ms
            self.smoothed_speed = 0.0
            return 0.0

        dt_s = max(0.008, min(0.25, (now_ms - self._prev_ms) * 0.001))
        prev = self._prev_feat
        max_2d = max(
            math.hypot(nx - px, ny - py)
            for (nx, ny), (px, py) in zip(feat.palm_frame_tips, prev.palm_frame_tips)
        )
        max_radial = max(
            abs(nr - pr)
            for nr, pr in zip(feat.radial_dists, prev.radial_dists)
        )
        thumb_lat = max(
            abs(feat.thumb_to_index_mcp - prev.thumb_to_index_mcp),
            abs(feat.thumb_to_pinky_mcp - prev.thumb_to_pinky_mcp),
        )
        max_disp = max(max_2d, max_radial, thumb_lat)
        eff_disp = max(0.0, max_disp - FINGER_JITTER_DEADZONE)
        raw_speed = min(MAX_TRACKED_FINGER_SPEED, eff_disp / dt_s)

        alpha = 1.0 - math.exp(-dt_s / FINGER_SPEED_TAU_S)
        if raw_speed > self.smoothed_speed:
            self.smoothed_speed = max(
                raw_speed * 0.82,
                self.smoothed_speed + alpha * (raw_speed - self.smoothed_speed),
            )
        else:
            self.smoothed_speed += alpha * (raw_speed - self.smoothed_speed)

        self._prev_feat = feat
        self._prev_ms = now_ms
        return self.smoothed_speed


def map_dynamic_volume_curve(
    raw_volume: float,
    *,
    floor: float = DEFAULT_DYNAMIC_VOLUME_FLOOR,
    gamma: float = DYNAMIC_VOLUME_GAMMA,
) -> float:
    """Perceptual expressive volume swell mapping (`floor..=1.0`, default `0.08..=1.00`)."""
    u = clamp_unit(raw_volume)
    return clamp_unit(floor + (1.0 - floor) * (u**gamma))


class GestureStabilizer:
    """All-5-finger motion gate + strict canonical shape dwell + two-hand coalescing + Shift/Vol."""

    def __init__(
        self,
        *,
        chord_dwell_ms: float = CHORD_TO_CHORD_DWELL_MS,
        attack_dwell_ms: float = MUTE_TO_CHORD_DWELL_MS,
        mute_dwell_ms: float = CHORD_TO_MUTE_DWELL_MS,
        right_dwell_ms: float = RIGHT_VOICING_DWELL_MS,
        coalesce_ms: float = TWO_HAND_COALESCE_MS,
        grace_period_ms: float = DEFAULT_GRACE_PERIOD_MS,
        motion_threshold: float = FINGER_MOTION_THRESHOLD,
        max_motion_hold_ms: float = MAX_MOTION_HOLD_MS,
        ema_alpha: float = EMA_SMOOTH_ALPHA,
        dynamic_volume_floor: float = DEFAULT_DYNAMIC_VOLUME_FLOOR,
        aspect_ratio: float = 16.0 / 9.0,
    ) -> None:
        assert chord_dwell_ms >= 0.0 and attack_dwell_ms >= 0.0 and mute_dwell_ms >= 0.0
        assert 80.0 <= grace_period_ms <= 150.0
        assert 0.0 < ema_alpha <= 1.0
        assert 0.0 <= dynamic_volume_floor <= 0.90

        self.chord_dwell_ms = chord_dwell_ms
        self.attack_dwell_ms = attack_dwell_ms
        self.mute_dwell_ms = mute_dwell_ms
        self.right_dwell_ms = right_dwell_ms
        self.coalesce_ms = max(0.0, coalesce_ms)
        self.grace_period_ms = grace_period_ms
        self.motion_threshold = motion_threshold
        self.max_motion_hold_ms = max_motion_hold_ms
        self.ema_alpha = ema_alpha
        self.dynamic_volume_floor = dynamic_volume_floor

        self._left_stable = _LeftCandidate(degree=None, quality="Major")
        self._left_pending = self._left_stable
        self._left_first_seen_ms: float = 0.0
        self._left_settled_since_ms: float = 0.0
        self._left_ready_since_ms: float | None = None
        self._left_motion = _HandMotionGate(aspect_ratio=aspect_ratio)
        self._prev_left_fingers: FingerFlags | None = None

        self._right_stable = _RightCandidate(voicing="Root", octave_shift=0)
        self._right_pending = self._right_stable
        self._right_first_seen_ms: float = 0.0
        self._right_settled_since_ms: float = 0.0
        self._right_ready_since_ms: float | None = None
        self._right_motion = _HandMotionGate(aspect_ratio=aspect_ratio)
        self._prev_right_fingers: FingerFlags | None = None
        self._right_has_locked: bool = False

        self._last_left_seen_ms: float | None = None
        self._last_right_seen_ms: float | None = None

        self._smoothed_left_y: float = 0.50
        self._left_y_initialized: bool = False
        self._accidental_shift: int = 0

        self._smoothed_volume: float = DEFAULT_FIXED_VOLUME
        self._smoothed_filter: float = DEFAULT_FIXED_FILTER
        self._volume_initialized: bool = False
        self._filter_initialized: bool = False

    @property
    def last_quality(self) -> ChordQuality:
        return self._left_stable.quality

    @property
    def prev_left_fingers(self) -> FingerFlags | None:
        return self._prev_left_fingers

    @property
    def prev_right_fingers(self) -> FingerFlags | None:
        return self._prev_right_fingers

    @property
    def accidental_shift(self) -> int:
        return self._accidental_shift

    def _required_left_dwell_ms(self, cand: _LeftCandidate) -> float:
        if self._left_stable.degree is None and cand.degree is not None:
            return self.attack_dwell_ms
        if self._left_stable.degree is not None and cand.degree is None:
            return self.mute_dwell_ms
        return self.chord_dwell_ms

    def update(
        self,
        left: LeftHandReading | None,
        right: RightHandReading | None,
        *,
        now_ms: float,
        volume_dynamic: bool = True,
        filter_dynamic: bool = True,
        left_hand_only: bool = False,
        accidental_shift_enabled: bool = False,
        tracking_updated: bool = True,
    ) -> StabilizedGestureState:
        # 1. Right-hand expression (continuous & ungated) + 5-finger motion-gated voicing dwell
        right_wants_commit = False
        right_rem_ms: float | None = None

        if right is not None and not left_hand_only:
            self._last_right_seen_ms = now_ms
            r_flipped = (
                self._prev_right_fingers is not None
                and right.fingers != self._prev_right_fingers
            )
            self._prev_right_fingers = right.fingers
            r_speed = self._right_motion.observe(
                right.landmarks, now_ms, tracking_updated=tracking_updated
            )

            if volume_dynamic:
                mapped_vol = map_dynamic_volume_curve(
                    right.raw_volume, floor=self.dynamic_volume_floor
                )
                if not self._volume_initialized:
                    self._smoothed_volume = mapped_vol
                    self._volume_initialized = True
                else:
                    self._smoothed_volume += self.ema_alpha * (
                        mapped_vol - self._smoothed_volume
                    )

            if filter_dynamic:
                if not self._filter_initialized:
                    self._smoothed_filter = right.raw_filter
                    self._filter_initialized = True
                else:
                    self._smoothed_filter += self.ema_alpha * (
                        right.raw_filter - self._smoothed_filter
                    )

            if right.is_transition or right.voicing is None:
                # Non-canonical right-hand state: hold committed voicing & reset settle timer
                self._right_settled_since_ms = now_ms
                self._right_ready_since_ms = None
            else:
                r_cand = _RightCandidate(
                    voicing=right.voicing, octave_shift=right.octave_shift
                )
                if not self._right_has_locked:
                    self._right_stable = r_cand
                    self._right_pending = r_cand
                    self._right_first_seen_ms = now_ms
                    self._right_settled_since_ms = now_ms
                    self._right_ready_since_ms = None
                    self._right_has_locked = True
                elif r_cand == self._right_stable:
                    self._right_pending = r_cand
                    self._right_first_seen_ms = now_ms
                    self._right_settled_since_ms = now_ms
                    self._right_ready_since_ms = None
                elif r_cand != self._right_pending or r_flipped:
                    self._right_pending = r_cand
                    self._right_first_seen_ms = now_ms
                    self._right_settled_since_ms = now_ms
                    self._right_ready_since_ms = None
                else:
                    if r_speed > self.motion_threshold:
                        self._right_settled_since_ms = now_ms
                        if (now_ms - self._right_first_seen_ms) >= self.max_motion_hold_ms:
                            right_wants_commit = True
                    else:
                        elapsed_r = now_ms - self._right_settled_since_ms
                        if elapsed_r >= self.right_dwell_ms:
                            right_wants_commit = True
                        else:
                            right_rem_ms = self.right_dwell_ms - elapsed_r
        elif left_hand_only:
            self._right_stable = _RightCandidate(voicing="Root", octave_shift=0)
            self._right_pending = self._right_stable
            self._right_ready_since_ms = None
            self._right_motion.reset()
            self._prev_right_fingers = None
            self._right_has_locked = False
            self._smoothed_volume = DEFAULT_FIXED_VOLUME
            self._smoothed_filter = DEFAULT_FIXED_FILTER
            self._volume_initialized = False
            self._filter_initialized = False
        else:
            if (
                self._last_right_seen_ms is None
                or (now_ms - self._last_right_seen_ms) > self.grace_period_ms
            ):
                self._right_stable = _RightCandidate(voicing="Root", octave_shift=0)
                self._right_pending = self._right_stable
                self._right_ready_since_ms = None
                self._right_motion.reset()
                self._prev_right_fingers = None
                self._right_has_locked = False
                if volume_dynamic:
                    self._smoothed_volume += self.ema_alpha * (
                        DEFAULT_FIXED_VOLUME - self._smoothed_volume
                    )
                if filter_dynamic:
                    self._smoothed_filter += self.ema_alpha * (
                        DEFAULT_FIXED_FILTER - self._smoothed_filter
                    )

        if not volume_dynamic:
            self._smoothed_volume = DEFAULT_FIXED_VOLUME
        if not filter_dynamic:
            self._smoothed_filter = DEFAULT_FIXED_FILTER

        # 2. Left-hand canonical chord degree, quality & optional Accidental Shift
        in_grace = False
        left_wants_commit = False
        left_rem_ms: float | None = None

        if left is not None:
            self._last_left_seen_ms = now_ms
            l_flipped = (
                self._prev_left_fingers is not None
                and left.fingers != self._prev_left_fingers
            )
            self._prev_left_fingers = left.fingers
            l_speed = self._left_motion.observe(
                left.landmarks, now_ms, tracking_updated=tracking_updated
            )

            # Smooth Left palm Y and update Accidental Shift only when settled
            if not self._left_y_initialized:
                self._smoothed_left_y = left.palm_y
                self._left_y_initialized = True
            else:
                self._smoothed_left_y += 0.28 * (left.palm_y - self._smoothed_left_y)

            if not accidental_shift_enabled:
                self._accidental_shift = 0
            elif l_speed <= self.motion_threshold and not left.is_transition:
                ly = self._smoothed_left_y
                if self._accidental_shift == 0:
                    if ly < ACCIDENTAL_SHARP_ENTER_Y:
                        self._accidental_shift = +1
                    elif ly > ACCIDENTAL_FLAT_ENTER_Y:
                        self._accidental_shift = -1
                elif self._accidental_shift > 0:
                    if ly > ACCIDENTAL_FLAT_ENTER_Y:
                        self._accidental_shift = -1
                    elif ly > ACCIDENTAL_SHARP_EXIT_Y:
                        self._accidental_shift = 0
                else:
                    if ly < ACCIDENTAL_SHARP_ENTER_Y:
                        self._accidental_shift = +1
                    elif ly < ACCIDENTAL_FLAT_EXIT_Y:
                        self._accidental_shift = 0

            if left.is_transition:
                # Non-canonical mid-transition bitmask: strictly HOLD committed chord!
                self._left_settled_since_ms = now_ms
                self._left_first_seen_ms = now_ms
                self._left_ready_since_ms = None
            else:
                l_cand = _LeftCandidate(degree=left.degree, quality=left.quality)
                if l_cand == self._left_stable:
                    self._left_pending = l_cand
                    self._left_first_seen_ms = now_ms
                    self._left_settled_since_ms = now_ms
                    self._left_ready_since_ms = None
                elif l_cand != self._left_pending or l_flipped:
                    self._left_pending = l_cand
                    self._left_first_seen_ms = now_ms
                    self._left_settled_since_ms = now_ms
                    self._left_ready_since_ms = None
                    if (
                        self._required_left_dwell_ms(l_cand) <= 0.0
                        and l_speed <= self.motion_threshold
                    ):
                        left_wants_commit = True
                else:
                    req_ms = self._required_left_dwell_ms(l_cand)
                    if l_speed > self.motion_threshold:
                        self._left_settled_since_ms = now_ms
                        if (now_ms - self._left_first_seen_ms) >= self.max_motion_hold_ms:
                            left_wants_commit = True
                    else:
                        elapsed_l = now_ms - self._left_settled_since_ms
                        if elapsed_l >= req_ms:
                            left_wants_commit = True
                        else:
                            left_rem_ms = req_ms - elapsed_l
        else:
            if (
                self._left_stable.degree is not None
                and self._last_left_seen_ms is not None
                and (now_ms - self._last_left_seen_ms) < self.grace_period_ms
            ):
                in_grace = True
            else:
                self._left_stable = _LeftCandidate(
                    degree=None, quality=self._left_stable.quality
                )
                self._left_pending = self._left_stable
                self._left_ready_since_ms = None
                self._left_motion.reset()
                self._prev_left_fingers = None
                self._left_y_initialized = False
                self._accidental_shift = 0

        # 3. Two-hand coalescing (up to 45 ms) so simultaneous chord + voicing changes commit cleanly together
        if left_wants_commit:
            if self._left_ready_since_ms is None:
                self._left_ready_since_ms = now_ms
            wait_for_right = (
                right_rem_ms is not None
                and 0.0 < right_rem_ms <= self.coalesce_ms
                and (now_ms - self._left_ready_since_ms) < self.coalesce_ms
            )
            if not wait_for_right:
                self._left_stable = self._left_pending
                self._left_ready_since_ms = None

        if right_wants_commit:
            if self._right_ready_since_ms is None:
                self._right_ready_since_ms = now_ms
            wait_for_left = (
                left_rem_ms is not None
                and 0.0 < left_rem_ms <= self.coalesce_ms
                and (now_ms - self._right_ready_since_ms) < self.coalesce_ms
            )
            if not wait_for_left:
                self._right_stable = self._right_pending
                self._right_ready_since_ms = None

        vol_out = clamp_unit(self._smoothed_volume)
        flt_out = clamp_unit(self._smoothed_filter)
        assert 0.0 <= vol_out <= 1.0
        assert 0.0 <= flt_out <= 1.0

        return StabilizedGestureState(
            degree=self._left_stable.degree,
            quality=self._left_stable.quality,
            voicing=self._right_stable.voicing,
            octave_shift=self._right_stable.octave_shift,
            volume=vol_out,
            filter_cutoff=flt_out,
            left_present=left is not None,
            right_present=right is not None,
            in_grace_period=in_grace,
            accidental_shift=self._accidental_shift if self._left_stable.degree is not None else 0,
        )


def _probe_capture_stream(cap: cv2.VideoCapture) -> tuple[bool, int, int]:
    """Verify the capture stream delivers valid frames and return `(ok, actual_w, actual_h)`."""
    for _ in range(3):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            h, w = frame.shape[:2]
            return (True, w, h)
    return (False, 0, 0)


def open_webcam(
    camera_index: int,
    req_width: int,
    req_height: int,
    req_fps: int = DEFAULT_TARGET_FPS,
    *,
    low_res: bool = False,
) -> cv2.VideoCapture:
    """Open webcam keeping native `1280x720` sharp HD capture regardless of indoor exposure FPS.

    Never downgrades to blurry `640x480` due to `< 20 FPS` indoor lighting; falls back to `640x480`
    ONLY if `1280x720` literally fails to open on legacy VGA hardware or `--low-res` is passed.
    """
    assert 0 <= camera_index <= MAX_CLI_CAMERA_INDEX
    mjpg = float(cv2.VideoWriter.fourcc(*"MJPG"))

    primary_w = 640 if low_res else req_width
    primary_h = 480 if low_res else req_height

    backends: list[int | None] = []
    if os.name == "nt":
        if hasattr(cv2, "CAP_DSHOW"):
            backends.append(cv2.CAP_DSHOW)
        if hasattr(cv2, "CAP_MSMF"):
            backends.append(cv2.CAP_MSMF)
    backends.append(None)

    fallback_cap: cv2.VideoCapture | None = None

    for backend in backends:
        cap = (
            cv2.VideoCapture(camera_index, backend)
            if backend is not None
            else cv2.VideoCapture(camera_index)
        )
        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FOURCC, mjpg)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(primary_w))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(primary_h))
        cap.set(cv2.CAP_PROP_FPS, float(req_fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)

        ok, actual_w, _ = _probe_capture_stream(cap)
        if not ok:
            cap.release()
            continue

        if low_res or actual_w >= min(960, req_width):
            if fallback_cap is not None:
                fallback_cap.release()
            return cap

        # Driver opened but gave sub-HD width; hold as fallback while checking if next backend gives real 720p!
        if fallback_cap is None:
            fallback_cap = cap
        else:
            cap.release()

    if fallback_cap is not None:
        return fallback_cap

    # Last-resort fallback if 720p failed to open altogether on a legacy 480p-only webcam
    if not low_res and (primary_w != 640 or primary_h != 480):
        for backend in backends:
            cap = (
                cv2.VideoCapture(camera_index, backend)
                if backend is not None
                else cv2.VideoCapture(camera_index)
            )
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, mjpg)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640.0)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480.0)
            cap.set(cv2.CAP_PROP_FPS, float(req_fps))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
            ok, _, _ = _probe_capture_stream(cap)
            if ok:
                return cap
            cap.release()

    raise RuntimeError(
        f"Could not open webcam index {camera_index}. "
        "Check camera permissions or try `--camera 1`."
    )


class LatestFrameGrabber:
    """Dedicated webcam reader thread keeping ONLY the latest mirrored + cover-cropped frame."""

    def __init__(
        self, cap: cv2.VideoCapture, target_w: int, target_h: int
    ) -> None:
        self._cap = cap
        self._target_w = target_w
        self._target_h = target_h
        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._stop_event = threading.Event()

        self._latest_bgr: np.ndarray | None = None
        self._frame_seq: int = 0
        self._capture_fps: float = 30.0
        self._failed: bool = False

        self._thread = threading.Thread(
            target=self._run, name="webcam-capture", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        prev_t = time.perf_counter()
        # Bounded loop (~46h at 60 fps)
        for _ in range(10_000_000):
            if self._stop_event.is_set():
                break
            ok, raw = self._cap.read()
            if not ok or raw is None:
                with self._lock:
                    self._failed = True
                self._new_frame_event.set()
                break

            now_t = time.perf_counter()
            dt = max(1e-4, now_t - prev_t)
            prev_t = now_t

            mirrored = cv2.flip(raw, 1)
            cropped = cover_crop_bgr(mirrored, self._target_w, self._target_h)

            with self._lock:
                self._latest_bgr = cropped
                self._frame_seq += 1
                self._capture_fps = 0.88 * self._capture_fps + 0.12 * (1.0 / dt)
            self._new_frame_event.set()

    def wait_for_frame(self, timeout_s: float = 0.02) -> bool:
        return self._new_frame_event.wait(timeout=timeout_s)

    def snapshot(self) -> tuple[int, np.ndarray | None, float, bool]:
        with self._lock:
            return (
                self._frame_seq,
                self._latest_bgr,
                self._capture_fps,
                self._failed,
            )

    def stop(self) -> None:
        self._stop_event.set()
        self._new_frame_event.set()
        self._thread.join(timeout=1.5)
        self._cap.release()


class HandTrackingWorker:
    """Dedicated background worker running `HandLandmarker` at `480x270` without blocking UI rendering."""

    def __init__(
        self,
        *,
        grabber: LatestFrameGrabber,
        model_path: Path,
        infer_w: int,
        infer_h: int,
        debug: bool = False,
    ) -> None:
        self._grabber = grabber
        self._model_path = model_path
        self._infer_w = infer_w
        self._infer_h = infer_h
        self._debug = debug

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._raw_cats: tuple[str, ...] = ()
        self._lm_tuples: tuple[tuple[Point2D, ...], ...] = ()
        self._det_seq: int = 0
        self._infer_fps: float = 30.0
        self._ready_event = threading.Event()
        self._init_error: Exception | None = None

        self._thread = threading.Thread(
            target=self._run, name="hand-landmarker", daemon=True
        )

    def start(self) -> None:
        self._thread.start()
        self._ready_event.wait(timeout=10.0)
        if self._init_error is not None:
            raise RuntimeError(
                f"HandLandmarker worker failed to initialize: {self._init_error}"
            ) from self._init_error

    def _run(self) -> None:
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self._model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=MAX_DETECTED_HANDS,
            min_hand_detection_confidence=0.52,
            min_hand_presence_confidence=0.52,
            min_tracking_confidence=0.48,
        )
        try:
            with _maybe_silence_c_stderr(not self._debug):
                landmarker = HandLandmarker.create_from_options(options)
        except Exception as exc:
            self._init_error = exc
            self._ready_event.set()
            return

        self._ready_event.set()
        t0 = time.perf_counter()
        last_ts_ms = 0
        last_seq = -1
        prev_infer_t = t0

        try:
            with landmarker:
                for _ in range(10_000_000):
                    if self._stop_event.is_set():
                        break

                    seq, frame_bgr, _, failed = self._grabber.snapshot()
                    if failed:
                        break
                    if frame_bgr is None or seq == last_seq:
                        time.sleep(0.004)
                        continue
                    last_seq = seq

                    small_bgr = cv2.resize(
                        frame_bgr,
                        (self._infer_w, self._infer_h),
                        interpolation=cv2.INTER_AREA,
                    )
                    rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                    now_p = time.perf_counter()
                    elapsed_ms = int((now_p - t0) * 1000.0)
                    ts_ms = max(last_ts_ms + 1, elapsed_ms)
                    last_ts_ms = ts_ms

                    result = landmarker.detect_for_video(mp_image, ts_ms)

                    cats: list[str] = []
                    lms_out: list[tuple[Point2D, ...]] = []
                    for c_list, lm_list in zip(
                        result.handedness, result.hand_landmarks
                    ):
                        if not c_list or len(lm_list) != NUM_HAND_LANDMARKS:
                            continue
                        cats.append(c_list[0].category_name)
                        lms_out.append(
                            tuple(Point2D(lm.x, lm.y, lm.z) for lm in lm_list)
                        )

                    done_t = time.perf_counter()
                    dt = max(1e-4, done_t - prev_infer_t)
                    prev_infer_t = done_t

                    with self._lock:
                        self._raw_cats = tuple(cats)
                        self._lm_tuples = tuple(lms_out)
                        self._det_seq += 1
                        self._infer_fps = 0.88 * self._infer_fps + 0.12 * (1.0 / dt)
        finally:
            pass

    def latest_detections(
        self,
    ) -> tuple[int, tuple[str, ...], tuple[tuple[Point2D, ...], ...], float]:
        with self._lock:
            return (self._det_seq, self._raw_cats, self._lm_tuples, self._infer_fps)

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=1.5)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Two-Handed Webcam Chord Gesture Synth (MediaPipe Tasks + OSC HUD)."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Viewport width in pixels (default: 1280).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Viewport height in pixels (default: 720).",
    )
    parser.add_argument(
        "--infer-width",
        type=int,
        default=DEFAULT_INFER_WIDTH,
        help="Downscaled RGB width for HandLandmarker worker (default: 384 -> 384x216).",
    )
    parser.add_argument(
        "--low-res",
        action="store_true",
        help="Explicitly capture webcam at 640x480 instead of sharp native 1280x720.",
    )
    parser.add_argument(
        "--key",
        type=str,
        default="C",
        help="Initial musical key C..B (default: C; cycle live with '[' / ']' or click Key pill).",
    )
    parser.add_argument(
        "--preset",
        type=int,
        default=0,
        help="Initial synth preset index 0..6 (default: 0 Warm Synth; switch with 1..7 or top-right bars).",
    )
    parser.add_argument(
        "--osc-port",
        type=int,
        default=9000,
        help="Localhost UDP port for Rust audio-engine commands (default: 9000).",
    )
    parser.add_argument(
        "--wave-port",
        type=int,
        default=9001,
        help="Localhost UDP port for /vis/wave oscilloscope telemetry (default: 9001).",
    )
    parser.add_argument(
        "--no-osc",
        action="store_true",
        help="Disable outbound UDP OSC streaming (vision-only mode).",
    )
    parser.add_argument(
        "--one-hand",
        action="store_true",
        help="Start in Left-Hand-Only mode (toggle live with 'm' or click Mode pill).",
    )
    parser.add_argument(
        "--free-tilt",
        action="store_true",
        help="Start with free left-wrist Major/Minor tilt unlocked (default starts In-Key locked).",
    )
    parser.add_argument(
        "--dynamic-vol",
        action="store_true",
        help="Start with Right-hand Y dynamic volume enabled (default starts Fixed at 0.95).",
    )
    parser.add_argument(
        "--hide-guide",
        action="store_true",
        help="Start with the `?` Visual Gesture Guide closed.",
    )
    parser.add_argument(
        "--swap-hands",
        action="store_true",
        help="Invert Left/Right hand mapping (toggle live with 'h').",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional explicit path to hand_landmarker.task.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print live chord/OSC console logs and show initial inspector stats.",
    )
    parser.add_argument(
        "--check-init",
        action="store_true",
        help="Verify model loading, HUD sprites, and harmony engine without opening a webcam, then exit.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    from vision.harmony import (
        MUSICAL_KEYS,
        PRESET_NAMES,
        MidiPortEntry,
        SynthOscBridge,
        ThereminState,
        build_voiced_chord,
        compute_theremin_state,
        discover_soundfont_files,
        format_soundfont_hud_label,
        parse_key_index,
        parse_midi_port_lines,
        step_key_index,
        usable_daw_midi_ports,
    )
    from vision.hud import GestureSynthHud, HudUiState, WaveOscReceiver
    from vision.looper import LiveChordLooper, LooperSnapshot
    from vision.songbook import (
        DEFAULT_FREE_PLAY_BPM,
        MAX_GROOVE_BPM,
        MIN_GROOVE_BPM,
        ChordRecorder,
        GrooveEngine,
        GrooveKind,
        PracticeSession,
        PracticeSnapshot,
        SongSpec,
        cycle_groove_kind,
        default_groove_for_preset,
        discover_songs,
        format_groove_hud_label,
        preset_index_for_name,
        prompt_import_chordpro_async,
        prompt_open_soundfont_async,
        step_requires_free_tilt,
    )

    args = parse_args(argv)
    if not (0 <= args.camera <= MAX_CLI_CAMERA_INDEX):
        print(
            f"[ERROR] --camera must be within 0..={MAX_CLI_CAMERA_INDEX}.",
            file=sys.stderr,
        )
        return 1
    if not (320 <= args.width <= 3840 and 240 <= args.height <= 2160):
        print("[ERROR] --width/--height out of valid viewport bounds.", file=sys.stderr)
        return 1
    if not (160 <= args.infer_width <= args.width):
        print("[ERROR] --infer-width must be between 160 and --width.", file=sys.stderr)
        return 1
    if not (0 <= args.preset < len(PRESET_NAMES)):
        print(
            f"[ERROR] --preset must be within 0..={len(PRESET_NAMES) - 1}.",
            file=sys.stderr,
        )
        return 1
    if not (1 <= args.osc_port <= 65535 and 1 <= args.wave_port <= 65535):
        print("[ERROR] UDP ports must be within 1..=65535.", file=sys.stderr)
        return 1

    try:
        key_index = parse_key_index(args.key)
        model_path = resolve_model_path(args.model)
    except (ValueError, FileNotFoundError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    aspect_ratio = args.width / args.height
    infer_w = args.infer_width
    infer_h = max(120, int(round(infer_w / aspect_ratio)))

    if args.check_init:
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=MAX_DETECTED_HANDS,
        )
        with _maybe_silence_c_stderr(not args.debug):
            with HandLandmarker.create_from_options(options) as landmarker:
                dummy = np.zeros((infer_h, infer_w, 3), dtype=np.uint8)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy)
                _ = landmarker.detect_for_video(mp_img, 1)
        hud = GestureSynthHud(width=args.width, height=args.height)
        test_canvas = np.zeros((args.height, args.width, 3), dtype=np.uint8)
        sample_chord = build_voiced_chord(
            key_index=key_index,
            degree="III",
            quality="Major",
            voicing="1st Inv",
            octave_shift=-1,
        )
        sample_state = StabilizedGestureState(
            degree="III",
            quality="Major",
            voicing="1st Inv",
            octave_shift=-1,
            volume=0.95,
            filter_cutoff=0.68,
            left_present=True,
            right_present=True,
            in_grace_period=False,
        )
        built_in_songs = discover_songs()
        if len(built_in_songs) < 10:
            print(
                f"[ERROR] Expected >=10 built-in songs in songs/, found {len(built_in_songs)}.",
                file=sys.stderr,
            )
            return 1
        sample_practice = PracticeSession(built_in_songs[0], now_s=1.0).update(
            sample_state, now_s=1.05, left_hand_only=True, diatonic_lock=True
        )
        hud.render_frame(
            test_canvas,
            hand_landmarks_by_side={},
            state=sample_state,
            voiced=sample_chord,
            wave_samples=np.zeros(128, dtype=np.float32),
            preset_index=0,
            left_hand_only=False,
            diatonic_lock=True,
            accidental_shift_enabled=False,
            vol_dynamic=False,
            flt_dynamic=True,
            practice=sample_practice,
            songs=built_in_songs,
            looper_snap=None,
            groove_label="Groove: Sustain",
            groove_active=False,
            ui=HudUiState(show_guide=True),
            now_s=1.0,
        )
        print(
            f"[OK] Conduct HUD ({args.width}x{args.height}) + Worker ({infer_w}x{infer_h}) + {len(built_in_songs)} songs ready."
        )
        return 0

    try:
        cap = open_webcam(
            args.camera, args.width, args.height, low_res=bool(args.low_res)
        )
    except RuntimeError as exc:
        if getattr(sys, "frozen", False):
            raise
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    grabber = LatestFrameGrabber(cap, args.width, args.height)
    tracker = HandTrackingWorker(
        grabber=grabber,
        model_path=model_path,
        infer_w=infer_w,
        infer_h=infer_h,
        debug=bool(args.debug),
    )

    osc_bridge: SynthOscBridge | None = (
        None if args.no_osc else SynthOscBridge(port=args.osc_port)
    )
    wave_receiver: WaveOscReceiver | None = None
    if not args.no_osc:
        try:
            wave_receiver = WaveOscReceiver(port=args.wave_port)
        except OSError as exc:
            if args.debug:
                print(
                    f"[WARN] Could not bind /vis/wave port {args.wave_port} ({exc}); waveform idle.",
                    file=sys.stderr,
                )

    hud = GestureSynthHud(width=args.width, height=args.height)
    ui_state = HudUiState(
        show_guide=not bool(args.hide_guide),
        show_inspector=bool(args.debug),
        preset_banner_until=3.0,
    )
    stabilizer = GestureStabilizer(aspect_ratio=aspect_ratio)
    groove_engine = GrooveEngine()
    looper = LiveChordLooper()
    preset_index = int(args.preset)
    groove_mode: GrooveKind = default_groove_for_preset(preset_index)
    groove_user_overridden: bool = False
    free_play_bpm: int = DEFAULT_FREE_PLAY_BPM
    prev_upper_notes: tuple[int, ...] | None = None
    last_det_seq: int = -1

    # Beginner-friendly defaults: In-Key lock ON, Shift Off, comfortable Fixed 75% volume ON!
    master_volume = DEFAULT_FIXED_VOLUME
    play_mode: str = "Chords"  # 'Chords' | 'Theremin'
    theremin_scale_snap: bool = True
    theremin_pitch_ema: float = 0.50
    theremin_expr_ema: float = 0.0
    theremin_vib_ema: float = 0.0
    theremin_prev_snapped_midi: int = -1
    theremin_last_gate_ms: float = -1e9
    left_hand_only = bool(args.one_hand)
    diatonic_lock = not bool(args.free_tilt)
    accidental_shift_enabled = False
    vol_dynamic = bool(args.dynamic_vol)
    flt_dynamic = True
    swap_hands = bool(args.swap_hands)
    local_audio_enabled = True

    def _discover_usable_midi_ports() -> tuple[MidiPortEntry, ...]:
        env_raw = os.environ.get("CONDUCT_MIDI_PORTS")
        if env_raw is not None:
            return usable_daw_midi_ports(parse_midi_port_lines(env_raw.splitlines()))
        if args.no_osc:
            return ()
        exe_name = "audio-engine.exe" if os.name == "nt" else "audio-engine"
        candidates = (
            _REPO_ROOT / "audio-engine" / "target" / "release" / exe_name,
            Path(sys.executable).resolve().parent / exe_name,
        )
        for cand in candidates:
            if cand.is_file():
                cflags = (
                    getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                    if os.name == "nt"
                    else 0
                )
                try:
                    out = subprocess.run(
                        [str(cand), "--list-midi"],
                        capture_output=True,
                        text=True,
                        timeout=2.0,
                        check=False,
                        creationflags=cflags,
                    )
                    if out.returncode == 0:
                        return usable_daw_midi_ports(
                            parse_midi_port_lines(out.stdout.splitlines())
                        )
                except OSError:
                    pass
                break
        return ()

    daw_midi_ports = _discover_usable_midi_ports()
    midi_choice_pos: int = -1  # -1 = MIDI Off, 0..len-1 = daw_midi_ports[pos]

    def current_midi_hud_label() -> str:
        if midi_choice_pos < 0 or midi_choice_pos >= len(daw_midi_ports):
            return "MIDI: Off"
        short_name = daw_midi_ports[midi_choice_pos].name
        if len(short_name) > 18:
            short_name = short_name[:17].rstrip() + "\u2026"
        return f"MIDI: {short_name}"

    def cycle_midi_port() -> None:
        nonlocal midi_choice_pos, local_audio_enabled
        if not daw_midi_ports:
            midi_choice_pos = -1
            local_audio_enabled = True
            if osc_bridge is not None:
                osc_bridge.send_midi_port(-1)
                osc_bridge.send_local_audio(True)
            show_no_midi_loopback_dialog()
            return

        midi_choice_pos += 1
        if midi_choice_pos >= len(daw_midi_ports):
            midi_choice_pos = -1
            if osc_bridge is not None:
                osc_bridge.send_midi_port(-1)
        else:
            if osc_bridge is not None:
                osc_bridge.send_midi_port(daw_midi_ports[midi_choice_pos].index)

    def toggle_local_synth_audio() -> None:
        nonlocal local_audio_enabled
        local_audio_enabled = not local_audio_enabled
        if osc_bridge is not None:
            osc_bridge.send_local_audio(local_audio_enabled)

    def select_preset_live(new_idx: int, now_elapsed: float) -> None:
        nonlocal preset_index, groove_mode
        if not (0 <= new_idx < len(PRESET_NAMES)):
            return
        preset_index = new_idx
        ui_state.preset_banner_until = now_elapsed + 2.2
        if osc_bridge is not None:
            osc_bridge.send_preset(preset_index)
        if practice_session is None and not groove_user_overridden:
            groove_mode = default_groove_for_preset(preset_index)

    def toggle_play_mode_live() -> None:
        nonlocal play_mode, theremin_expr_ema, theremin_vib_ema, theremin_prev_snapped_midi
        play_mode = "Theremin" if play_mode == "Chords" else "Chords"
        theremin_expr_ema = 0.0
        theremin_vib_ema = 0.0
        theremin_prev_snapped_midi = -1
        if play_mode == "Theremin":
            # Keep active live chord loop running smoothly underneath the Theremin solo!
            if not looper.is_playing:
                groove_engine.reset_and_silence(osc_bridge)
                if osc_bridge is not None:
                    osc_bridge.silence_all_notes()
        else:
            if osc_bridge is not None:
                osc_bridge.send_lead_note(-1)
            if not looper.is_playing:
                groove_engine.reset_and_silence(osc_bridge)

    def cycle_groove_live() -> None:
        nonlocal groove_mode, groove_user_overridden
        groove_mode = cycle_groove_kind(groove_mode)
        groove_user_overridden = True

    def toggle_loop_live(now_elapsed: float) -> None:
        prev_phase = looper.phase
        new_phase = looper.press_toggle(now_elapsed)
        if prev_phase == "playing" and new_phase == "paused":
            groove_engine.reset_and_silence(osc_bridge)

    def clear_loop_live() -> None:
        looper.clear()
        groove_engine.reset_and_silence(osc_bridge)

    def save_loop_live() -> None:
        nonlocal songs_catalog
        if not looper.has_loop:
            return
        cur_bpm = (
            practice_session.song.bpm
            if practice_session is not None
            else free_play_bpm
        )
        saved = looper.save_as_song(
            key_name=MUSICAL_KEYS[key_index],
            preset_name=PRESET_NAMES[preset_index],
            bpm=cur_bpm,
            groove=groove_mode,
        )
        if saved is not None:
            songs_catalog = list(discover_songs())

    def step_free_play_bpm(delta: int) -> None:
        nonlocal free_play_bpm
        free_play_bpm = max(
            MIN_GROOVE_BPM, min(MAX_GROOVE_BPM, free_play_bpm + delta)
        )

    def toggle_theremin_snap_live(now_elapsed: float) -> None:
        nonlocal theremin_scale_snap
        theremin_scale_snap = not theremin_scale_snap
        if theremin_scale_snap and osc_bridge is not None:
            osc_bridge.update_lead_controls(
                pitch_bend=0.0,
                expression=theremin_expr_ema,
                vibrato=theremin_vib_ema,
                now_s=now_elapsed,
            )

    songs_catalog: list[SongSpec] = list(discover_songs())
    soundfont_catalog: list[Path] = list(discover_soundfont_files())
    active_sf2_path: Path | None = (
        soundfont_catalog[0] if soundfont_catalog else None
    )
    selected_sf2_queue: queue.Queue[Path] = queue.Queue(maxsize=4)
    practice_session: PracticeSession | None = None
    recorder = ChordRecorder()
    imported_song_queue: queue.Queue[SongSpec] = queue.Queue(maxsize=8)

    def load_song_into_practice(
        song: SongSpec, *, now_elapsed: float, tutorial_defaults: bool = False
    ) -> None:
        nonlocal play_mode, key_index, preset_index, diatonic_lock, left_hand_only
        nonlocal practice_session, groove_mode, groove_user_overridden, prev_upper_notes
        if looper.phase != "idle":
            looper.clear()
            groove_engine.reset_and_silence(osc_bridge)
        if play_mode != "Chords":
            play_mode = "Chords"
            groove_engine.reset_and_silence(osc_bridge)
            if osc_bridge is not None:
                osc_bridge.silence_all_notes()
        key_index = song.key_index
        preset_index = preset_index_for_name(song.recommended_preset)
        groove_mode = song.groove
        groove_user_overridden = False
        prev_upper_notes = None
        ui_state.preset_banner_until = now_elapsed + 2.2
        if osc_bridge is not None:
            osc_bridge.send_preset(preset_index)

        if tutorial_defaults or song.difficulty == "Tutorial":
            diatonic_lock = True
            left_hand_only = True
        elif not step_requires_free_tilt(song):
            diatonic_lock = True

        practice_session = PracticeSession(
            song, mode="Wait-for-Me", tempo_multiplier=1.0, now_s=now_elapsed
        )

    def find_starter_tutorial() -> SongSpec | None:
        for s in songs_catalog:
            if s.id == "01_complicated_tutorial" or s.difficulty == "Tutorial":
                return s
        return songs_catalog[0] if songs_catalog else None

    def start_complicated_tutorial(now_elapsed: float) -> None:
        tut = find_starter_tutorial()
        if tut is not None:
            load_song_into_practice(tut, now_elapsed=now_elapsed, tutorial_defaults=True)
        # Keep edge-docked side guides visible so emerald target cues highlight live!
        ui_state.show_guide = True
        ui_state.show_songbook = False

    def toggle_chord_recorder(now_elapsed: float) -> None:
        nonlocal songs_catalog
        if play_mode != "Chords":
            return
        if not recorder.recording:
            recorder.start()
        else:
            cur_bpm = (
                practice_session.song.bpm
                if practice_session is not None
                else free_play_bpm
            )
            saved = recorder.stop_and_save(
                now_s=now_elapsed,
                key_name=MUSICAL_KEYS[key_index],
                preset_name=PRESET_NAMES[preset_index],
                bpm=cur_bpm,
                groove=groove_mode,
            )
            if saved is not None:
                songs_catalog = list(discover_songs())
                load_song_into_practice(saved, now_elapsed=now_elapsed)

    window_title = "Conduct"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_title, args.width, args.height)
    cv2.setMouseCallback(window_title, ui_state.on_mouse)

    display_buf = np.empty((args.height, args.width, 3), dtype=np.uint8)
    mono_t0 = time.monotonic()
    prev_ui_t = time.perf_counter()
    render_fps = 60.0
    min_frame_dt = 1.0 / TARGET_UI_FPS
    last_logged_notes: tuple[int, ...] | None = None

    def step_master_volume(delta: float, now_elapsed: float) -> None:
        nonlocal master_volume
        master_volume = round(clamp_unit(master_volume + delta) * 20.0) / 20.0
        ui_state.volume_banner_until = now_elapsed + 1.8

    if osc_bridge is not None:
        osc_bridge.send_preset(preset_index)
        osc_bridge.update_expression(
            volume=master_volume,
            filter_cutoff=DEFAULT_FIXED_FILTER,
            now_s=0.0,
        )

    try:
        grabber.start()
        tracker.start()

        for _ in range(10_000_000):
            loop_start = time.perf_counter()
            elapsed_s = time.monotonic() - mono_t0
            dt_ui = max(1e-4, loop_start - prev_ui_t)
            prev_ui_t = loop_start
            render_fps = 0.90 * render_fps + 0.10 * (1.0 / dt_ui)

            _, latest_bgr, capture_fps, cam_failed = grabber.snapshot()
            if cam_failed:
                print("[WARN] Webcam disconnected; closing Conduct.", file=sys.stderr)
                break
            if latest_bgr is None:
                grabber.wait_for_frame(timeout_s=0.02)
                continue

            np.copyto(display_buf, latest_bgr)
            canvas = display_buf
            det_seq, raw_cats, lm_tuples, infer_fps = tracker.latest_detections()
            tracking_updated = det_seq != last_det_seq
            last_det_seq = det_seq

            assigned = assign_mirrored_hands(
                raw_cats, lm_tuples, swap_hands=swap_hands
            )

            left_reading = (
                classify_left_hand(
                    assigned["Left"],
                    aspect_ratio=aspect_ratio,
                    diatonic_lock=diatonic_lock,
                    prev_quality=stabilizer.last_quality,
                    prev_fingers=stabilizer.prev_left_fingers,
                )
                if "Left" in assigned
                else None
            )
            right_reading_any = (
                classify_right_hand(
                    assigned["Right"],
                    aspect_ratio=aspect_ratio,
                    prev_fingers=stabilizer.prev_right_fingers,
                )
                if "Right" in assigned
                else None
            )
            right_reading = None if left_hand_only else right_reading_any

            now_ms = elapsed_s * 1000.0
            raw_state = stabilizer.update(
                left_reading,
                right_reading,
                now_ms=now_ms,
                volume_dynamic=vol_dynamic,
                filter_dynamic=flt_dynamic,
                left_hand_only=left_hand_only,
                accidental_shift_enabled=accidental_shift_enabled,
                tracking_updated=tracking_updated,
            )

            effective_vol = (
                clamp_unit(raw_state.volume * (master_volume / DEFAULT_FIXED_VOLUME))
                if vol_dynamic
                else master_volume
            )
            state = StabilizedGestureState(
                degree=raw_state.degree,
                quality=raw_state.quality,
                voicing=raw_state.voicing,
                octave_shift=raw_state.octave_shift,
                volume=effective_vol,
                filter_cutoff=raw_state.filter_cutoff,
                left_present=raw_state.left_present,
                right_present=raw_state.right_present,
                in_grace_period=raw_state.in_grace_period,
                accidental_shift=raw_state.accidental_shift,
            )

            # Drain any async ChordPro imports or custom .sf2 selections before practice/groove tick
            for _ in range(4):
                try:
                    imp_song = imported_song_queue.get_nowait()
                except queue.Empty:
                    break
                songs_catalog = list(discover_songs())
                load_song_into_practice(imp_song, now_elapsed=elapsed_s)
                ui_state.show_songbook = False

            for _ in range(4):
                try:
                    picked_sf2 = selected_sf2_queue.get_nowait()
                except queue.Empty:
                    break
                soundfont_catalog = list(discover_soundfont_files([picked_sf2]))
                active_sf2_path = picked_sf2
                if osc_bridge is not None:
                    osc_bridge.send_soundfont(picked_sf2)
                ui_state.show_sf2_menu = False

            practice_snap: PracticeSnapshot | None = None
            if practice_session is not None and play_mode == "Chords":
                practice_snap = practice_session.update(
                    state,
                    now_s=elapsed_s,
                    left_hand_only=left_hand_only,
                    diatonic_lock=diatonic_lock,
                )

            active_slash_bass_pc: int | None = None
            if practice_snap is not None and state.degree is not None:
                cur_step = practice_snap.current_step
                if (
                    cur_step.slash_bass_pc is not None
                    and state.degree == cur_step.roman
                ):
                    active_slash_bass_pc = (
                        cur_step.slash_bass_pc
                        + (key_index - practice_snap.song.key_index)
                    ) % 12

            voiced = build_voiced_chord(
                key_index=key_index,
                degree=state.degree,
                quality=state.quality,
                voicing=state.voicing,
                octave_shift=state.octave_shift,
                accidental_shift=state.accidental_shift,
                prev_upper_notes=prev_upper_notes,
                slash_bass_pc=active_slash_bass_pc,
            )
            if len(voiced.upper_notes) >= 3:
                prev_upper_notes = voiced.upper_notes

            active_bpm = (
                practice_snap.effective_bpm
                if practice_snap is not None
                else free_play_bpm
            )

            # Live chord looper captures chords in Chord Mode and ticks continuously across BOTH modes!
            if play_mode == "Chords":
                looper.observe_live_chord(
                    midi_notes=voiced.midi_notes,
                    chord_symbol=voiced.chord_symbol,
                    degree=state.degree,
                    quality=state.quality,
                    voicing=state.voicing,
                    octave_shift=state.octave_shift,
                    accidental_shift=state.accidental_shift,
                    now_s=elapsed_s,
                )
            looper_snap: LooperSnapshot = looper.tick(elapsed_s)

            theremin_state: ThereminState | None = None
            if play_mode == "Theremin":
                pitch_hand_lms = assigned.get("Right") or (
                    assigned.get("Left") if left_hand_only else None
                )
                if pitch_hand_lms is not None:
                    palm_ids = (0, 5, 9, 13, 17)
                    py = sum(pitch_hand_lms[i].y for i in palm_ids) / len(palm_ids)
                    raw_p = clamp_unit((0.82 - py) / (0.82 - 0.16))
                    theremin_pitch_ema += 0.34 * (raw_p - theremin_pitch_ema)
                    tilt_abs = abs(compute_wrist_tilt_deg(pitch_hand_lms, aspect_ratio))
                    raw_vib = clamp_unit((tilt_abs - 8.0) / 28.0)
                    theremin_vib_ema += 0.25 * (raw_vib - theremin_vib_ema)

                if left_hand_only:
                    single_lms = pitch_hand_lms
                    if single_lms is not None:
                        sf = detect_extended_fingers(single_lms, aspect_ratio)
                        if sf.total_count > 0:
                            theremin_last_gate_ms = now_ms
                            theremin_expr_ema += 0.30 * (0.88 - theremin_expr_ema)
                        else:
                            theremin_expr_ema += 0.35 * (0.0 - theremin_expr_ema)
                    elif (now_ms - theremin_last_gate_ms) > DEFAULT_GRACE_PERIOD_MS:
                        theremin_expr_ema += 0.30 * (0.0 - theremin_expr_ema)
                else:
                    if (
                        left_reading is not None
                        and left_reading.fingers.total_count > 0
                        and right_reading_any is not None
                    ):
                        theremin_last_gate_ms = now_ms
                        palm_ids = (0, 5, 9, 13, 17)
                        ly = sum(left_reading.landmarks[i].y for i in palm_ids) / len(
                            palm_ids
                        )
                        y_lvl = clamp_unit((0.84 - ly) / (0.84 - 0.20))
                        open_gain = min(
                            1.0, 0.45 + 0.55 * (left_reading.fingers.total_count / 4.0)
                        )
                        target_expr = clamp_unit((0.24 + 0.76 * y_lvl) * open_gain)
                        theremin_expr_ema += 0.30 * (target_expr - theremin_expr_ema)
                    elif (
                        left_reading is not None
                        and left_reading.fingers.total_count == 0
                    ) or (now_ms - theremin_last_gate_ms) > DEFAULT_GRACE_PERIOD_MS:
                        theremin_expr_ema += 0.35 * (0.0 - theremin_expr_ema)

                lead_active = theremin_expr_ema >= 0.04 and (
                    (now_ms - theremin_last_gate_ms) <= DEFAULT_GRACE_PERIOD_MS
                )
                theremin_state = compute_theremin_state(
                    key_index=key_index,
                    pitch_norm=theremin_pitch_ema,
                    expression=theremin_expr_ema,
                    vibrato=theremin_vib_ema,
                    active=lead_active,
                    scale_snap=theremin_scale_snap,
                    prev_snapped_midi=theremin_prev_snapped_midi,
                )
                theremin_prev_snapped_midi = theremin_state.snapped_midi

                # Keep looped chord backing playing smoothly underneath the live Theremin solo!
                if looper_snap.phase == "playing":
                    groove_engine.tick(
                        midi_notes=looper_snap.active_midi_notes,
                        mode=groove_mode,
                        bpm=active_bpm,
                        now_s=elapsed_s,
                        osc_bridge=osc_bridge,
                        key_index=key_index,
                    )

                if osc_bridge is not None:
                    osc_bridge.send_lead_note(theremin_state.midi_note)
                    osc_bridge.update_lead_controls(
                        pitch_bend=theremin_state.pitch_bend,
                        expression=theremin_state.expression,
                        vibrato=theremin_state.vibrato,
                        now_s=elapsed_s,
                    )
                    osc_bridge.update_expression(
                        volume=master_volume,
                        filter_cutoff=state.filter_cutoff,
                        now_s=elapsed_s,
                    )
            else:
                canon_step: int | None = None
                if (
                    practice_snap is not None
                    and practice_snap.song.id == "09_canon_in_d"
                    and practice_snap.is_matching
                ):
                    canon_step = practice_snap.step_index
                effective_chord_notes = (
                    looper_snap.active_midi_notes
                    if looper_snap.phase == "playing"
                    else voiced.midi_notes
                )
                groove_engine.tick(
                    midi_notes=effective_chord_notes,
                    mode=groove_mode,
                    bpm=active_bpm,
                    now_s=elapsed_s,
                    osc_bridge=osc_bridge,
                    canon_motif_step=canon_step,
                    key_index=key_index,
                )
                if osc_bridge is not None:
                    osc_bridge.update_expression(
                        volume=state.volume,
                        filter_cutoff=state.filter_cutoff,
                        now_s=elapsed_s,
                    )

            if play_mode == "Chords" and recorder.recording:
                recorder.observe_chord(
                    symbol=voiced.chord_symbol,
                    degree=state.degree,
                    quality=state.quality,
                    voicing=state.voicing,
                    octave_shift=state.octave_shift,
                    now_s=elapsed_s,
                )

            if args.debug and voiced.midi_notes != last_logged_notes:
                print(
                    f"[DEBUG] Key={voiced.key_name} {state.summary_text()} "
                    f"({voiced.chord_symbol}: {list(voiced.midi_notes)}) "
                    f"vol={state.volume:.2f} flt={state.filter_cutoff:.2f}"
                )
                last_logged_notes = voiced.midi_notes

            wave_samples = (
                wave_receiver.poll_waveform()
                if wave_receiver is not None
                else np.zeros(128, dtype=np.float32)
            )

            visible_hands: dict[str, Sequence[Point2D]] = {}
            if "Left" in assigned:
                visible_hands["Left"] = assigned["Left"]
            if "Right" in assigned and (play_mode == "Theremin" or not left_hand_only):
                visible_hands["Right"] = assigned["Right"]

            hitboxes = hud.render_frame(
                canvas,
                hand_landmarks_by_side=visible_hands,
                state=state,
                voiced=voiced,
                wave_samples=wave_samples,
                preset_index=preset_index,
                master_volume=master_volume,
                left_hand_only=left_hand_only,
                diatonic_lock=diatonic_lock,
                accidental_shift_enabled=accidental_shift_enabled,
                vol_dynamic=vol_dynamic,
                flt_dynamic=flt_dynamic,
                midi_label=current_midi_hud_label(),
                midi_active=(midi_choice_pos >= 0),
                local_audio_enabled=local_audio_enabled,
                play_mode=play_mode,
                theremin_state=theremin_state,
                practice=practice_snap,
                songs=songs_catalog,
                recording_active=recorder.recording,
                recorded_count=recorder.recorded_count,
                looper_snap=looper_snap,
                groove_label=format_groove_hud_label(groove_mode),
                groove_active=(groove_mode != "sustain"),
                free_play_bpm=free_play_bpm,
                sf2_label=format_soundfont_hud_label(active_sf2_path),
                soundfonts=soundfont_catalog,
                active_sf2_path=active_sf2_path,
                ui=ui_state,
                now_s=elapsed_s,
                capture_fps=capture_fps,
                render_fps=render_fps,
                infer_fps=infer_fps,
            )

            cv2.imshow(window_title, canvas)

            for cx, cy in ui_state.drain_clicks():
                matched_action: str | None = None
                for hb in reversed(hitboxes):
                    if hb.contains(cx, cy):
                        matched_action = hb.action_id
                        break

                if matched_action == "key_prev":
                    key_index = step_key_index(key_index, -1)
                elif matched_action == "key_next":
                    key_index = step_key_index(key_index, +1)
                elif matched_action == "start_tutorial":
                    start_complicated_tutorial(elapsed_s)
                elif matched_action == "toggle_songs":
                    ui_state.show_songbook = not ui_state.show_songbook
                    if ui_state.show_songbook:
                        ui_state.show_sf2_menu = False
                elif matched_action == "toggle_sf2_menu":
                    ui_state.show_sf2_menu = not ui_state.show_sf2_menu
                    if ui_state.show_sf2_menu:
                        ui_state.show_songbook = False
                elif matched_action == "browse_sf2":
                    prompt_open_soundfont_async(
                        lambda p: selected_sf2_queue.put_nowait(p)
                        if not selected_sf2_queue.full()
                        else None,
                        initial_dir=(
                            active_sf2_path.parent
                            if active_sf2_path is not None
                            else None
                        ),
                    )
                elif matched_action == "stop_song":
                    practice_session = None
                    prev_upper_notes = None
                    if not groove_user_overridden:
                        groove_mode = default_groove_for_preset(preset_index)
                elif matched_action == "cycle_groove":
                    cycle_groove_live()
                elif matched_action == "toggle_loop":
                    toggle_loop_live(elapsed_s)
                elif matched_action == "clear_loop":
                    clear_loop_live()
                elif matched_action == "save_loop":
                    save_loop_live()
                elif matched_action == "bpm_down":
                    step_free_play_bpm(-4)
                elif matched_action == "bpm_up":
                    step_free_play_bpm(+4)
                elif matched_action == "toggle_practice_mode":
                    if practice_session is not None:
                        practice_session.cycle_mode(elapsed_s)
                elif matched_action == "cycle_tempo_speed":
                    if practice_session is not None:
                        practice_session.cycle_tempo_speed()
                elif matched_action == "songs_prev_page":
                    ui_state.songbook_page = max(0, ui_state.songbook_page - 1)
                elif matched_action == "songs_next_page":
                    ui_state.songbook_page += 1
                elif matched_action == "import_chordpro":
                    prompt_import_chordpro_async(
                        lambda s: imported_song_queue.put_nowait(s)
                        if not imported_song_queue.full()
                        else None
                    )
                elif matched_action == "toggle_rec":
                    toggle_chord_recorder(elapsed_s)
                elif matched_action == "toggle_play_mode":
                    toggle_play_mode_live()
                elif matched_action == "toggle_theremin_snap":
                    toggle_theremin_snap_live(elapsed_s)
                elif matched_action == "toggle_mode":
                    left_hand_only = not left_hand_only
                elif matched_action == "toggle_diatonic":
                    diatonic_lock = not diatonic_lock
                elif matched_action == "toggle_shift":
                    accidental_shift_enabled = not accidental_shift_enabled
                elif matched_action == "vol_down":
                    step_master_volume(-VOLUME_STEP, elapsed_s)
                elif matched_action == "vol_up":
                    step_master_volume(+VOLUME_STEP, elapsed_s)
                elif matched_action == "toggle_vol":
                    vol_dynamic = not vol_dynamic
                    ui_state.volume_banner_until = elapsed_s + 1.8
                elif matched_action == "toggle_flt":
                    flt_dynamic = not flt_dynamic
                elif matched_action == "cycle_midi":
                    cycle_midi_port()
                elif matched_action == "toggle_local_audio":
                    toggle_local_synth_audio()
                elif matched_action == "toggle_guide":
                    ui_state.show_guide = not ui_state.show_guide
                elif matched_action is not None and matched_action.startswith(
                    "select_song_"
                ):
                    s_idx = int(matched_action.split("_", 2)[2])
                    if 0 <= s_idx < len(songs_catalog):
                        load_song_into_practice(
                            songs_catalog[s_idx], now_elapsed=elapsed_s
                        )
                        ui_state.show_songbook = False
                elif matched_action is not None and matched_action.startswith(
                    "select_sf2_"
                ):
                    sf_idx = int(matched_action.split("_", 2)[2])
                    if 0 <= sf_idx < len(soundfont_catalog):
                        active_sf2_path = soundfont_catalog[sf_idx]
                        if osc_bridge is not None:
                            osc_bridge.send_soundfont(active_sf2_path)
                        ui_state.show_sf2_menu = False
                elif matched_action is not None and matched_action.startswith("preset_"):
                    new_idx = int(matched_action.split("_", 1)[1])
                    select_preset_live(new_idx, elapsed_s)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("["):
                key_index = step_key_index(key_index, -1)
            elif key == ord("]"):
                key_index = step_key_index(key_index, +1)
            elif ord("1") <= key <= ord("7"):
                select_preset_live(key - ord("1"), elapsed_s)
            elif key in (ord("-"), ord("_")):
                step_master_volume(-VOLUME_STEP, elapsed_s)
            elif key in (ord("+"), ord("=")):
                step_master_volume(+VOLUME_STEP, elapsed_s)
            elif key == ord("t"):
                toggle_play_mode_live()
            elif key == ord("b"):
                cycle_groove_live()
            elif key == ord("l"):
                toggle_loop_live(elapsed_s)
            elif key == ord("L"):
                clear_loop_live()
            elif key == ord("S"):
                save_loop_live()
            elif key == ord("x"):
                accidental_shift_enabled = not accidental_shift_enabled
            elif key in (ord(","), ord("<")):
                step_free_play_bpm(-4)
            elif key in (ord("."), ord(">")):
                step_free_play_bpm(+4)
            elif key == ord("k"):
                toggle_theremin_snap_live(elapsed_s)
            elif key == ord("s"):
                ui_state.show_songbook = not ui_state.show_songbook
                if ui_state.show_songbook:
                    ui_state.show_sf2_menu = False
            elif key == ord("u"):
                ui_state.show_sf2_menu = not ui_state.show_sf2_menu
                if ui_state.show_sf2_menu:
                    ui_state.show_songbook = False
            elif key == ord("r"):
                toggle_chord_recorder(elapsed_s)
            elif key == ord("m"):
                left_hand_only = not left_hand_only
            elif key == ord("d"):
                diatonic_lock = not diatonic_lock
            elif key == ord("v"):
                vol_dynamic = not vol_dynamic
                ui_state.volume_banner_until = elapsed_s + 1.8
            elif key == ord("f"):
                flt_dynamic = not flt_dynamic
            elif key == ord("o"):
                cycle_midi_port()
            elif key == ord("a"):
                toggle_local_synth_audio()
            elif key == ord("h"):
                swap_hands = not swap_hands
            elif key in (ord("?"), ord("/"), ord("g")):
                ui_state.show_guide = not ui_state.show_guide
            elif key == ord("i"):
                ui_state.show_inspector = not ui_state.show_inspector

            if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
                break

            spent = time.perf_counter() - loop_start
            if spent < min_frame_dt:
                time.sleep(min_frame_dt - spent)
    except KeyboardInterrupt:
        pass
    finally:
        if osc_bridge is not None:
            osc_bridge.panic_and_close()
        if wave_receiver is not None:
            wave_receiver.close()
        tracker.stop()
        grabber.stop()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
