#!/usr/bin/env python3
"""Two-Handed Webcam Chord Gesture Synth — Vision Pipeline & Live Instrument App.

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
DEFAULT_DEBOUNCE_FRAMES: int = 3
DEFAULT_GRACE_PERIOD_MS: float = 120.0  # Within 80..150 ms specification
EMA_SMOOTH_ALPHA: float = 0.22
DEFAULT_FIXED_VOLUME: float = 0.75
VOLUME_STEP: float = 0.05
DEFAULT_DYNAMIC_VOLUME_FLOOR: float = 0.35
DEFAULT_FIXED_FILTER: float = 0.68
CONSOLE_HEARTBEAT_S: float = 0.40
MAX_CLI_CAMERA_INDEX: int = 16
DEFAULT_INFER_WIDTH: int = 384
DEFAULT_TARGET_FPS: int = 30
TARGET_UI_FPS: float = 60.0

ScaleDegree = Literal["I", "II", "III", "IV", "V", "VI", "VII"]
ChordQuality = Literal["Major", "Minor"]
VoicingKind = Literal["Root", "1st Inv", "7th", "Dom7/Dim7"]
HandSide = Literal["Left", "Right"]

DIATONIC_MAJOR_DEGREES: frozenset[str] = frozenset({"I", "IV", "V"})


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
    degree: ScaleDegree | None  # None => Fist / Mute
    quality: ChordQuality
    tilt_deg: float
    fingers: FingerFlags
    landmarks: tuple[Point2D, ...]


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
        return f"{self.degree}  {self.format_voicing_label()}"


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
    """Apply a distortion-free center cover crop to `(target_w, target_h)`."""
    assert target_w > 0 and target_h > 0
    src_h, src_w = frame.shape[:2]
    assert src_w > 0 and src_h > 0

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


def detect_extended_fingers(
    landmarks: Sequence[Point2D],
    aspect_ratio: float = 16.0 / 9.0,
) -> FingerFlags:
    """Scale-invariant and rotation-tolerant 5-finger extension detector."""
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

    def is_non_thumb_extended(mcp_i: int, pip_i: int, dip_i: int, tip_i: int) -> bool:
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

        return (
            wrist_to_tip > wrist_to_pip * 1.10
            and mcp_to_tip > mcp_to_pip * 1.32
            and mcp_to_tip > palm_scale * 0.55
            and cos_pip > 0.35
            and cos_dip > 0.15
        )

    thumb_mcp = pts[2]
    thumb_ip = pts[3]
    thumb_tip = pts[4]

    tip_to_pinky_norm = _dist2d(thumb_tip, pinky_mcp) / palm_width
    ip_to_pinky_norm = _dist2d(thumb_ip, pinky_mcp) / palm_width
    tip_to_index_norm = _dist2d(thumb_tip, index_mcp) / palm_width
    tip_to_middle_norm = _dist2d(thumb_tip, middle_mcp) / palm_width
    cos_thumb_ip = _cos_bend_angle(thumb_mcp, thumb_ip, thumb_tip)

    thumb_extended = (
        tip_to_pinky_norm >= 1.22
        and tip_to_pinky_norm > ip_to_pinky_norm * 1.04
        and tip_to_index_norm >= 0.62
        and tip_to_middle_norm >= 0.78
        and cos_thumb_ip > 0.35
    )

    return FingerFlags(
        thumb=thumb_extended,
        index=is_non_thumb_extended(5, 6, 7, 8),
        middle=is_non_thumb_extended(9, 10, 11, 12),
        ring=is_non_thumb_extended(13, 14, 15, 16),
        pinky=is_non_thumb_extended(17, 18, 19, 20),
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


def classify_left_hand(
    landmarks: Sequence[Point2D],
    *,
    aspect_ratio: float = 16.0 / 9.0,
    diatonic_lock: bool = False,
    prev_quality: ChordQuality = "Major",
) -> LeftHandReading:
    """Classify Left Hand into scale degree (`Mute` or `I`..`VII`) and `Major`/`Minor`."""
    fingers = detect_extended_fingers(landmarks, aspect_ratio)

    degree: ScaleDegree | None
    if (
        fingers.index
        and fingers.pinky
        and not fingers.middle
        and not fingers.ring
    ):
        degree = "VII" if fingers.thumb else "VI"
    else:
        total = fingers.total_count
        if total == 0:
            degree = None
        elif total == 1:
            degree = "I"
        elif total == 2:
            degree = "II"
        elif total == 3:
            degree = "III"
        elif total == 4:
            degree = "IV"
        else:
            degree = "V"

    inward_tilt_deg = compute_wrist_tilt_deg(landmarks, aspect_ratio)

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
    )


def classify_right_hand(
    landmarks: Sequence[Point2D],
    *,
    aspect_ratio: float = 16.0 / 9.0,
) -> RightHandReading:
    """Classify Right Hand into voicing, `-8ve` thumb shift, normalized Y height, and tilt filter."""
    fingers = detect_extended_fingers(landmarks, aspect_ratio)
    non_thumb = fingers.non_thumb_count

    voicing: VoicingKind | None
    if non_thumb == 0:
        voicing = None
    elif non_thumb == 1:
        voicing = "Root"
    elif non_thumb == 2:
        voicing = "1st Inv"
    elif non_thumb == 3:
        voicing = "7th"
    else:
        voicing = "Dom7/Dim7"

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
class _ChordCandidate:
    degree: ScaleDegree | None
    quality: ChordQuality
    voicing: VoicingKind
    octave_shift: int


class GestureStabilizer:
    """Deterministic 3-frame chord debouncer, hand-loss grace timer, and forgiving expression smoother."""

    def __init__(
        self,
        *,
        debounce_frames: int = DEFAULT_DEBOUNCE_FRAMES,
        grace_period_ms: float = DEFAULT_GRACE_PERIOD_MS,
        ema_alpha: float = EMA_SMOOTH_ALPHA,
        dynamic_volume_floor: float = DEFAULT_DYNAMIC_VOLUME_FLOOR,
    ) -> None:
        assert debounce_frames >= 1
        assert 80.0 <= grace_period_ms <= 150.0
        assert 0.0 < ema_alpha <= 1.0
        assert 0.0 <= dynamic_volume_floor <= 0.90

        self.debounce_frames = debounce_frames
        self.grace_period_ms = grace_period_ms
        self.ema_alpha = ema_alpha
        self.dynamic_volume_floor = dynamic_volume_floor

        self._stable = _ChordCandidate(
            degree=None, quality="Major", voicing="Root", octave_shift=0
        )
        self._pending = self._stable
        self._pending_streak: int = 0

        self._last_left_seen_ms: float | None = None
        self._last_right_seen_ms: float | None = None
        self._last_right_voicing: VoicingKind = "Root"
        self._last_right_octave: int = 0

        self._smoothed_volume: float = DEFAULT_FIXED_VOLUME
        self._smoothed_filter: float = DEFAULT_FIXED_FILTER
        self._volume_initialized: bool = False
        self._filter_initialized: bool = False

    @property
    def last_quality(self) -> ChordQuality:
        return self._stable.quality

    def update(
        self,
        left: LeftHandReading | None,
        right: RightHandReading | None,
        *,
        now_ms: float,
        volume_dynamic: bool = True,
        filter_dynamic: bool = True,
        left_hand_only: bool = False,
    ) -> StabilizedGestureState:
        if right is not None and not left_hand_only:
            self._last_right_seen_ms = now_ms
            if right.voicing is not None:
                self._last_right_voicing = right.voicing
            self._last_right_octave = right.octave_shift

            if volume_dynamic:
                # Map comfortable chest-to-head range into [dynamic_volume_floor .. 1.0]
                mapped_vol = self.dynamic_volume_floor + (
                    1.0 - self.dynamic_volume_floor
                ) * clamp_unit(right.raw_volume)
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

            cand_voicing = self._last_right_voicing
            cand_octave = self._last_right_octave
        elif left_hand_only:
            cand_voicing = "Root"
            cand_octave = 0
            self._smoothed_volume = DEFAULT_FIXED_VOLUME
            self._smoothed_filter = DEFAULT_FIXED_FILTER
            self._volume_initialized = False
            self._filter_initialized = False
        else:
            if (
                self._last_right_seen_ms is not None
                and (now_ms - self._last_right_seen_ms) <= self.grace_period_ms
            ):
                cand_voicing = self._last_right_voicing
                cand_octave = self._last_right_octave
            else:
                cand_voicing = "Root"
                cand_octave = 0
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

        in_grace = False
        if left is not None:
            self._last_left_seen_ms = now_ms
            candidate = _ChordCandidate(
                degree=left.degree,
                quality=left.quality,
                voicing=cand_voicing,
                octave_shift=cand_octave,
            )
            self._push_candidate(candidate)
        else:
            if (
                self._stable.degree is not None
                and self._last_left_seen_ms is not None
                and (now_ms - self._last_left_seen_ms) < self.grace_period_ms
            ):
                in_grace = True
            else:
                self._stable = _ChordCandidate(
                    degree=None,
                    quality=self._stable.quality,
                    voicing=cand_voicing,
                    octave_shift=cand_octave,
                )
                self._pending = self._stable
                self._pending_streak = self.debounce_frames

        vol_out = clamp_unit(self._smoothed_volume)
        flt_out = clamp_unit(self._smoothed_filter)
        assert 0.0 <= vol_out <= 1.0
        assert 0.0 <= flt_out <= 1.0

        return StabilizedGestureState(
            degree=self._stable.degree,
            quality=self._stable.quality,
            voicing=self._stable.voicing,
            octave_shift=self._stable.octave_shift,
            volume=vol_out,
            filter_cutoff=flt_out,
            left_present=left is not None,
            right_present=right is not None,
            in_grace_period=in_grace,
        )

    def _push_candidate(self, candidate: _ChordCandidate) -> None:
        if candidate == self._pending:
            self._pending_streak = min(self.debounce_frames, self._pending_streak + 1)
        else:
            self._pending = candidate
            self._pending_streak = 1

        if self._pending_streak >= self.debounce_frames:
            self._stable = candidate


def _probe_capture_fps(cap: cv2.VideoCapture, sample_frames: int = 5) -> float:
    """Measure real frame delivery rate over a short warmup burst."""
    ok, _ = cap.read()
    if not ok:
        return 0.0
    t_start = time.perf_counter()
    got = 0
    for _ in range(sample_frames):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        got += 1
    elapsed = max(1e-3, time.perf_counter() - t_start)
    return got / elapsed


def open_webcam(
    camera_index: int,
    req_width: int,
    req_height: int,
    req_fps: int = DEFAULT_TARGET_FPS,
) -> cv2.VideoCapture:
    """Open webcam at 25-30+ FPS: tries `CAP_DSHOW` MJPG 720p, falls back to 640x480@30 or `CAP_MSMF` if capped < 20 FPS."""
    assert 0 <= camera_index <= MAX_CLI_CAMERA_INDEX
    mjpg = float(cv2.VideoWriter.fourcc(*"MJPG"))

    attempts: list[tuple[str, int | None, int, int]] = []
    if os.name == "nt":
        if hasattr(cv2, "CAP_DSHOW"):
            attempts.append(("DSHOW-720p", cv2.CAP_DSHOW, req_width, req_height))
            attempts.append(("DSHOW-480p", cv2.CAP_DSHOW, 640, 480))
        if hasattr(cv2, "CAP_MSMF"):
            attempts.append(("MSMF-720p", cv2.CAP_MSMF, req_width, req_height))
    attempts.append(("DEFAULT", None, req_width, req_height))

    best_cap: cv2.VideoCapture | None = None
    best_fps: float = -1.0

    for _label, backend, w, h in attempts:
        cap = (
            cv2.VideoCapture(camera_index, backend)
            if backend is not None
            else cv2.VideoCapture(camera_index)
        )
        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FOURCC, mjpg)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(w))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(h))
        cap.set(cv2.CAP_PROP_FPS, float(req_fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)

        measured_fps = _probe_capture_fps(cap, sample_frames=4)
        if measured_fps >= 20.0:
            if best_cap is not None:
                best_cap.release()
            return cap

        if measured_fps > best_fps:
            if best_cap is not None:
                best_cap.release()
            best_cap = cap
            best_fps = measured_fps
        else:
            cap.release()

    if best_cap is not None and best_fps > 0.0:
        return best_cap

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
                        self._infer_fps = 0.88 * self._infer_fps + 0.12 * (1.0 / dt)
        finally:
            pass

    def latest_detections(
        self,
    ) -> tuple[tuple[str, ...], tuple[tuple[Point2D, ...], ...], float]:
        with self._lock:
            return (self._raw_cats, self._lm_tuples, self._infer_fps)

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
        SynthOscBridge,
        build_voiced_chord,
        parse_key_index,
        step_key_index,
    )
    from vision.hud import GestureSynthHud, HudUiState, WaveOscReceiver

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
        hud.render_frame(
            test_canvas,
            hand_landmarks_by_side={},
            state=sample_state,
            voiced=sample_chord,
            wave_samples=np.zeros(128, dtype=np.float32),
            preset_index=0,
            left_hand_only=False,
            diatonic_lock=True,
            vol_dynamic=False,
            flt_dynamic=True,
            ui=HudUiState(),
            now_s=1.0,
        )
        print(
            f"[OK] Gesture Synth HUD ({args.width}x{args.height}) + Worker ({infer_w}x{infer_h}) ready."
        )
        return 0

    try:
        cap = open_webcam(args.camera, args.width, args.height)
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
    stabilizer = GestureStabilizer()

    # Beginner-friendly defaults: In-Key lock ON + comfortable Fixed 75% volume ON!
    preset_index = int(args.preset)
    master_volume = DEFAULT_FIXED_VOLUME
    left_hand_only = bool(args.one_hand)
    diatonic_lock = not bool(args.free_tilt)
    vol_dynamic = bool(args.dynamic_vol)
    flt_dynamic = True
    swap_hands = bool(args.swap_hands)
    auto_dismiss_armed = ui_state.show_guide
    first_chord_since: float | None = None

    window_title = "Gesture Synth"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_title, args.width, args.height)
    cv2.setMouseCallback(window_title, ui_state.on_mouse)

    display_buf = np.empty((args.height, args.width, 3), dtype=np.uint8)
    t0 = time.perf_counter()
    prev_ui_t = t0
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
            elapsed_s = loop_start - t0
            dt_ui = max(1e-4, loop_start - prev_ui_t)
            prev_ui_t = loop_start
            render_fps = 0.90 * render_fps + 0.10 * (1.0 / dt_ui)

            _, latest_bgr, capture_fps, cam_failed = grabber.snapshot()
            if cam_failed:
                print("[WARN] Webcam disconnected; closing Gesture Synth.", file=sys.stderr)
                break
            if latest_bgr is None:
                grabber.wait_for_frame(timeout_s=0.02)
                continue

            np.copyto(display_buf, latest_bgr)
            canvas = display_buf
            raw_cats, lm_tuples, infer_fps = tracker.latest_detections()
            assigned = assign_mirrored_hands(
                raw_cats, lm_tuples, swap_hands=swap_hands
            )

            left_reading = (
                classify_left_hand(
                    assigned["Left"],
                    aspect_ratio=aspect_ratio,
                    diatonic_lock=diatonic_lock,
                    prev_quality=stabilizer.last_quality,
                )
                if "Left" in assigned
                else None
            )
            right_reading = (
                classify_right_hand(
                    assigned["Right"],
                    aspect_ratio=aspect_ratio,
                )
                if ("Right" in assigned and not left_hand_only)
                else None
            )

            raw_state = stabilizer.update(
                left_reading,
                right_reading,
                now_ms=elapsed_s * 1000.0,
                volume_dynamic=vol_dynamic,
                filter_dynamic=flt_dynamic,
                left_hand_only=left_hand_only,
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
            )

            if auto_dismiss_armed and ui_state.show_guide:
                if state.degree is not None:
                    if first_chord_since is None:
                        first_chord_since = elapsed_s
                    elif (elapsed_s - first_chord_since) >= 0.85:
                        ui_state.show_guide = False
                        auto_dismiss_armed = False
                else:
                    first_chord_since = None

            voiced = build_voiced_chord(
                key_index=key_index,
                degree=state.degree,
                quality=state.quality,
                voicing=state.voicing,
                octave_shift=state.octave_shift,
            )

            if osc_bridge is not None:
                osc_bridge.send_chord(voiced.midi_notes)
                osc_bridge.update_expression(
                    volume=state.volume,
                    filter_cutoff=state.filter_cutoff,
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
            if "Right" in assigned and not left_hand_only:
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
                vol_dynamic=vol_dynamic,
                flt_dynamic=flt_dynamic,
                ui=ui_state,
                now_s=elapsed_s,
                capture_fps=capture_fps,
                render_fps=render_fps,
                infer_fps=infer_fps,
            )

            cv2.imshow(window_title, canvas)

            for cx, cy in ui_state.drain_clicks():
                matched_action: str | None = None
                for hb in hitboxes:
                    if hb.action_id != "dismiss_guide" and hb.contains(cx, cy):
                        matched_action = hb.action_id
                        break
                if matched_action is None:
                    for hb in hitboxes:
                        if hb.action_id == "dismiss_guide" and hb.contains(cx, cy):
                            matched_action = "dismiss_guide"
                            break

                if matched_action == "key_prev":
                    key_index = step_key_index(key_index, -1)
                elif matched_action == "key_next":
                    key_index = step_key_index(key_index, +1)
                elif matched_action == "toggle_mode":
                    left_hand_only = not left_hand_only
                elif matched_action == "toggle_diatonic":
                    diatonic_lock = not diatonic_lock
                elif matched_action == "vol_down":
                    step_master_volume(-VOLUME_STEP, elapsed_s)
                elif matched_action == "vol_up":
                    step_master_volume(+VOLUME_STEP, elapsed_s)
                elif matched_action == "toggle_vol":
                    vol_dynamic = not vol_dynamic
                    ui_state.volume_banner_until = elapsed_s + 1.8
                elif matched_action == "toggle_flt":
                    flt_dynamic = not flt_dynamic
                elif matched_action == "toggle_guide":
                    ui_state.show_guide = not ui_state.show_guide
                    auto_dismiss_armed = False
                elif matched_action == "dismiss_guide":
                    ui_state.show_guide = False
                    auto_dismiss_armed = False
                elif matched_action is not None and matched_action.startswith("preset_"):
                    new_idx = int(matched_action.split("_", 1)[1])
                    if 0 <= new_idx < len(PRESET_NAMES):
                        preset_index = new_idx
                        ui_state.preset_banner_until = elapsed_s + 2.2
                        if osc_bridge is not None:
                            osc_bridge.send_preset(preset_index)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("["):
                key_index = step_key_index(key_index, -1)
            elif key == ord("]"):
                key_index = step_key_index(key_index, +1)
            elif ord("1") <= key <= ord("7"):
                preset_index = key - ord("1")
                ui_state.preset_banner_until = elapsed_s + 2.2
                if osc_bridge is not None:
                    osc_bridge.send_preset(preset_index)
            elif key in (ord("-"), ord("_")):
                step_master_volume(-VOLUME_STEP, elapsed_s)
            elif key in (ord("+"), ord("=")):
                step_master_volume(+VOLUME_STEP, elapsed_s)
            elif key == ord("m"):
                left_hand_only = not left_hand_only
            elif key == ord("d"):
                diatonic_lock = not diatonic_lock
            elif key == ord("v"):
                vol_dynamic = not vol_dynamic
                ui_state.volume_banner_until = elapsed_s + 1.8
            elif key == ord("f"):
                flt_dynamic = not flt_dynamic
            elif key == ord("h"):
                swap_hands = not swap_hands
            elif key in (ord("?"), ord("/"), ord("g"), ord(" ")):
                if key == ord(" ") and not ui_state.show_guide:
                    pass
                else:
                    ui_state.show_guide = not ui_state.show_guide
                    auto_dismiss_armed = False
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
