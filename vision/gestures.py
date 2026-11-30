#!/usr/bin/env python3
"""Phase 3: Two-Handed Gesture & Chord Classifier (OpenCV + MediaPipe Tasks).

Uses `mediapipe.tasks.python.vision.HandLandmarker` in `VIDEO` mode (never the
deprecated `mediapipe.solutions` API) with:
  - Horizontal mirror flip (`cv2.flip(frame, 1)`) and distortion-free 16:9 cover crop.
  - Scale-invariant, aspect-corrected 21-landmark finger & thumb classification.
  - Left hand -> Scale degree (`Mute`, `I`..`VII`) + wrist-tilt `Major` / `Minor`
    (with optional diatonic lock toggle `d`).
  - Right hand -> Voicing (`Root`, `1st Inv`, `7th`, `Dom7/Dim7`), thumb `-8ve`
    toggle, EMA-smoothed Y-height volume, and EMA-smoothed wrist-tilt filter.
  - 3-frame state debouncing + 120 ms hand-loss grace period before muting.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import time
from typing import Literal, Sequence

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Explicit upper bounds & timing invariants (TigerStyle)
NUM_HAND_LANDMARKS: int = 21
MAX_DETECTED_HANDS: int = 2
DEFAULT_DEBOUNCE_FRAMES: int = 3
DEFAULT_GRACE_PERIOD_MS: float = 120.0  # Within 80..150 ms specification
EMA_SMOOTH_ALPHA: float = 0.22
DEFAULT_FIXED_VOLUME: float = 0.80
DEFAULT_FIXED_FILTER: float = 0.65
CONSOLE_HEARTBEAT_S: float = 0.35
MAX_CLI_CAMERA_INDEX: int = 16
DEFAULT_INFER_WIDTH: int = 640
DEFAULT_TARGET_FPS: int = 30

ScaleDegree = Literal["I", "II", "III", "IV", "V", "VI", "VII"]
ChordQuality = Literal["Major", "Minor"]
VoicingKind = Literal["Root", "1st Inv", "7th", "Dom7/Dim7"]
HandSide = Literal["Left", "Right"]

DIATONIC_MAJOR_DEGREES: frozenset[str] = frozenset({"I", "IV", "V"})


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
    tilt_deg: float  # Positive = inward (toward body center), Negative = outward
    fingers: FingerFlags
    landmarks: tuple[Point2D, ...]


@dataclass(frozen=True)
class RightHandReading:
    voicing: VoicingKind | None  # None when 0 non-thumb fingers extended
    octave_shift: int  # -1 when thumb extended, 0 when tucked
    raw_volume: float  # 0.0..=1.0 from palm Y height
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
    """Locate `assets/hand_landmarker.task` from either repo root or `vision/`."""
    if explicit is not None:
        if explicit.is_file():
            return explicit.resolve()
        raise FileNotFoundError(f"Explicit model file not found: {explicit}")

    script_repo_root = Path(__file__).resolve().parent.parent
    candidates = (
        Path("assets/hand_landmarker.task"),
        Path("../assets/hand_landmarker.task"),
        script_repo_root / "assets" / "hand_landmarker.task",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        "Could not locate assets/hand_landmarker.task. "
        "Run `python3.11 scripts/fetch_assets.py` first."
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
    """Convert normalized `[0..1]` coordinates into isotropic aspect-corrected 2D space."""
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
    """Cosine of angle between segment `p0->p1` and segment `p1->p2` (`1.0` = straight)."""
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

    # Scale-invariant thumb extension:
    # Compare thumb-tip (4) distance to pinky MCP (17), index MCP (5), and middle MCP (9)
    # normalized by palm_width, plus outward progression beyond thumb IP (3) and IP straightness.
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
    """Signed angle (degrees) from vertical of vector `wrist[0] -> middle_mcp[9]` in mirrored screen space.

    `0°` = straight up (`-Y`), `+deg` = tilted right (`+X`), `-deg` = tilted left (`-X`).
    """
    assert len(landmarks) == NUM_HAND_LANDMARKS
    w_x, w_y = _metric_xy(landmarks[0], aspect_ratio)
    m_x, m_y = _metric_xy(landmarks[9], aspect_ratio)
    dx = m_x - w_x
    dy_up = w_y - m_y  # Positive when fingers point upward in image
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

    # Check dedicated rock/ILY shapes BEFORE generic finger counts!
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

    # For physical Left hand on the left of the mirrored image:
    # +screen_tilt_deg = inward tilt (toward body center) -> Major
    # -screen_tilt_deg = outward tilt (away from body)    -> Minor
    inward_tilt_deg = compute_wrist_tilt_deg(landmarks, aspect_ratio)

    if diatonic_lock and degree is not None:
        quality: ChordQuality = (
            "Major" if degree in DIATONIC_MAJOR_DEGREES else "Minor"
        )
    else:
        # Hysteresis around -7° so a relaxed upright/inward forearm stays Major
        # and a deliberate outward tilt (< -9°) switches cleanly to Minor without chatter.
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
    """Classify Right Hand into voicing, `-8ve` thumb shift, normalized Y volume, and tilt filter."""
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

    # Palm center Y from wrist + MCP knuckles (0 = top of screen = loud, 1 = bottom = quiet)
    palm_indices = (0, 5, 9, 13, 17)
    palm_y = sum(landmarks[i].y for i in palm_indices) / len(palm_indices)
    raw_volume = clamp_unit((0.82 - palm_y) / (0.82 - 0.18))

    # Right wrist screen tilt: inward (-32°) -> closed warm 0.0, outward (+32°) -> bright 1.0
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
    """Map `HandLandmarker` detections on a horizontally mirrored frame to physical `Left` and `Right` hands.

    Empirical MediaPipe Tasks invariant: `HandLandmarker` classifies unmirrored anatomical handedness,
    so on a `cv2.flip(frame, 1)` mirrored frame:
      - MediaPipe `"Right"` -> user's physical `"Left"` hand (left side of mirrored screen)
      - MediaPipe `"Left"`  -> user's physical `"Right"` hand (right side of mirrored screen)
    If two hands are detected with identical category labels, disambiguates deterministically by palm X.
    """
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

    # Two hands: if labels collide (or spatially cross significantly), disambiguate by mirrored X!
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
    """Deterministic 3-frame chord debouncer, hand-loss grace timer, and EMA expression smoother."""

    def __init__(
        self,
        *,
        debounce_frames: int = DEFAULT_DEBOUNCE_FRAMES,
        grace_period_ms: float = DEFAULT_GRACE_PERIOD_MS,
        ema_alpha: float = EMA_SMOOTH_ALPHA,
    ) -> None:
        assert debounce_frames >= 1
        assert 80.0 <= grace_period_ms <= 150.0, (
            f"grace_period_ms ({grace_period_ms}) must be within 80..=150 ms"
        )
        assert 0.0 < ema_alpha <= 1.0

        self.debounce_frames = debounce_frames
        self.grace_period_ms = grace_period_ms
        self.ema_alpha = ema_alpha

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
        # 1. Right-hand expression & voicing tracking
        if right is not None and not left_hand_only:
            self._last_right_seen_ms = now_ms
            if right.voicing is not None:
                self._last_right_voicing = right.voicing
            self._last_right_octave = right.octave_shift

            if volume_dynamic:
                if not self._volume_initialized:
                    self._smoothed_volume = right.raw_volume
                    self._volume_initialized = True
                else:
                    self._smoothed_volume += self.ema_alpha * (
                        right.raw_volume - self._smoothed_volume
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
            # Right hand absent: hold last right voicing within grace window, else Root base octave
            # and smoothly glide dynamic volume/filter back to audible defaults (0.80 / 0.65).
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

        # 2. Left-hand degree + grace period + 3-frame debounce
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
                # Hold active chord through brief tracking dropouts (< 120 ms)
                in_grace = True
            else:
                # Grace window expired -> mute immediately and reset streak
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


def open_webcam(
    camera_index: int,
    req_width: int,
    req_height: int,
    req_fps: int = DEFAULT_TARGET_FPS,
) -> cv2.VideoCapture:
    """Open webcam preferring DirectShow (`cv2.CAP_DSHOW`) + MJPG 30 FPS on Windows."""
    assert 0 <= camera_index <= MAX_CLI_CAMERA_INDEX

    cap: cv2.VideoCapture | None = None
    if os.name == "nt" and hasattr(cv2, "CAP_DSHOW"):
        dshow_cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if dshow_cap.isOpened():
            cap = dshow_cap
        else:
            dshow_cap.release()

    if cap is None:
        fallback_cap = cv2.VideoCapture(camera_index)
        if fallback_cap.isOpened():
            cap = fallback_cap
        else:
            fallback_cap.release()

    if cap is None:
        raise RuntimeError(
            f"Could not open webcam index {camera_index}. "
            "Check camera permissions or try `--camera 1`."
        )

    # Request MJPG before resolution/FPS so DirectShow unlocks full-rate 720p@30fps USB modes
    mjpg_fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    cap.set(cv2.CAP_PROP_FOURCC, float(mjpg_fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(req_width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(req_height))
    cap.set(cv2.CAP_PROP_FPS, float(req_fps))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
    return cap


def _draw_phase4_hud(
    canvas: np.ndarray,
    *,
    left: LeftHandReading | None,
    right: RightHandReading | None,
    state: StabilizedGestureState,
    key_name: str,
    preset_index: int,
    preset_name: str,
    chord_symbol: str,
    midi_notes: tuple[int, ...],
    fps: float,
    left_hand_only: bool,
    diatonic_lock: bool,
    vol_dynamic: bool,
    flt_dynamic: bool,
    swap_hands: bool,
) -> None:
    """Phase 4 verification overlay: landmark dots + live harmony & OSC telemetry."""
    h, w = canvas.shape[:2]

    for reading, core_bgr, halo_bgr in (
        (left, (180, 235, 255), (70, 145, 210)),
        (right, (255, 235, 190), (190, 140, 75)),
    ):
        if reading is None:
            continue
        pts_px = [
            (
                max(0, min(w - 1, int(round(lm.x * w)))),
                max(0, min(h - 1, int(round(lm.y * h)))),
            )
            for lm in reading.landmarks
        ]
        cv2.line(canvas, pts_px[0], pts_px[9], halo_bgr, 1, cv2.LINE_AA)
        for px, py in pts_px:
            cv2.circle(canvas, (px, py), 6, halo_bgr, 1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 3, core_bgr, -1, cv2.LINE_AA)

    banner_h = 108
    overlay = canvas[:banner_h, :].copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 18, 24), -1)
    cv2.addWeighted(overlay, 0.78, canvas[:banner_h, :], 0.22, 0.0, canvas[:banner_h, :])

    font = cv2.FONT_HERSHEY_SIMPLEX
    mode_label = "1-Hand" if left_hand_only else "2-Hand"
    cv2.putText(
        canvas,
        f"Key: {key_name:<2} ([/]) | Preset {preset_index + 1}: {preset_name:<12} (1-5) "
        f"| Mode: {mode_label} (m) | FPS: {fps:4.1f}",
        (16, 26),
        font,
        0.56,
        (140, 225, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"[d] Diatonic={'LOCK' if diatonic_lock else 'FREE'} "
        f"| [v] Vol={'DYN' if vol_dynamic else 'FIX'} ({state.volume:.2f}) "
        f"| [f] Flt={'DYN' if flt_dynamic else 'FIX'} ({state.filter_cutoff:.2f}) "
        f"| [h] Swap={swap_hands} | [q/Esc] Quit",
        (16, 52),
        font,
        0.50,
        (205, 210, 220),
        1,
        cv2.LINE_AA,
    )

    left_txt = (
        f"LEFT: {left.degree or 'Mute':<4} {left.quality:<5} "
        f"({left.fingers.compact_str()}, {left.tilt_deg:+4.0f}d)"
        if left is not None
        else ("LEFT: [grace hold]" if state.in_grace_period else "LEFT: [none]")
    )
    right_txt = (
        "RIGHT: [1-Hand Mode: fixed Root Triad]"
        if left_hand_only
        else (
            f"RIGHT: {right.voicing or 'Hold':<9} {'-8ve' if right.octave_shift < 0 else 'Base':<4} "
            f"({right.fingers.compact_str()}, y={right.palm_y:.2f}, {right.tilt_deg:+4.0f}d)"
            if right is not None
            else "RIGHT: [none -> Root fallback]"
        )
    )
    cv2.putText(
        canvas,
        f"{left_txt}   |   {right_txt}",
        (16, 80),
        font,
        0.52,
        (235, 225, 185),
        1,
        cv2.LINE_AA,
    )
    notes_str = ",".join(str(n) for n in midi_notes) if midi_notes else "mute"
    cv2.putText(
        canvas,
        f"OSC -> 127.0.0.1:9000 | Chord: {chord_symbol:<8} MIDI: [{notes_str}]",
        (16, 101),
        font,
        0.48,
        (170, 235, 185),
        1,
        cv2.LINE_AA,
    )

    # Bottom centered debounced chord readout pill
    readout = (
        f"{state.summary_text()}  [{chord_symbol}]"
        if state.degree is not None
        else "MUTED"
    )
    (tw, th), _ = cv2.getTextSize(readout, font, 0.90, 2)
    bx0 = max(12, (w - tw) // 2 - 22)
    bx1 = min(w - 12, (w + tw) // 2 + 22)
    by0 = h - th - 42
    by1 = h - 14
    pill = canvas[by0:by1, bx0:bx1].copy()
    cv2.rectangle(pill, (0, 0), (bx1 - bx0, by1 - by0), (18, 18, 26), -1)
    cv2.addWeighted(pill, 0.78, canvas[by0:by1, bx0:bx1], 0.22, 0.0, canvas[by0:by1, bx0:bx1])

    color = (120, 215, 255) if state.quality == "Major" else (180, 165, 235)
    if state.degree is None:
        color = (145, 145, 155)
    cv2.putText(
        canvas,
        readout,
        ((w - tw) // 2, h - 26),
        font,
        0.90,
        color,
        2,
        cv2.LINE_AA,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Two-Handed Webcam Chord Gesture Synth (MediaPipe Tasks + OSC Bridge)."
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
        help="Cover-cropped viewport width in pixels (default: 1280).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Cover-cropped viewport height in pixels (default: 720).",
    )
    parser.add_argument(
        "--infer-width",
        type=int,
        default=DEFAULT_INFER_WIDTH,
        help="Downscaled RGB width for HandLandmarker inference (default: 640).",
    )
    parser.add_argument(
        "--key",
        type=str,
        default="C",
        help="Initial musical key C..B (default: C; cycle live with '[' and ']').",
    )
    parser.add_argument(
        "--preset",
        type=int,
        default=0,
        help="Initial synth preset index 0..4 (default: 0 Warm Synth; switch live with 1..5).",
    )
    parser.add_argument(
        "--osc-port",
        type=int,
        default=9000,
        help="Localhost UDP port for Rust audio-engine (default: 9000).",
    )
    parser.add_argument(
        "--no-osc",
        action="store_true",
        help="Disable outbound UDP OSC streaming (vision-only dry mode).",
    )
    parser.add_argument(
        "--one-hand",
        action="store_true",
        help="Start in Left-Hand-Only mode (toggle live with 'm').",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional explicit path to hand_landmarker.task.",
    )
    parser.add_argument(
        "--diatonic-lock",
        action="store_true",
        help="Start with diatonic Major/Minor scale lock enabled (toggle live with 'd').",
    )
    parser.add_argument(
        "--swap-hands",
        action="store_true",
        help="Invert Left/Right hand mapping (useful if virtual webcam pre-mirrors frames; toggle with 'h').",
    )
    parser.add_argument(
        "--check-init",
        action="store_true",
        help="Verify model loading, harmony engine, and HandLandmarker VIDEO initialization, then exit.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    # Local import avoids circular module coupling when harmony imports gesture types
    from vision.harmony import (
        MUSICAL_KEYS,
        PRESET_NAMES,
        SynthOscBridge,
        build_voiced_chord,
        parse_key_index,
        step_key_index,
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
        print(
            "[ERROR] --infer-width must be between 160 and --width.",
            file=sys.stderr,
        )
        return 1
    if not (0 <= args.preset < len(PRESET_NAMES)):
        print("[ERROR] --preset must be within 0..=4.", file=sys.stderr)
        return 1
    if not (1 <= args.osc_port <= 65535):
        print("[ERROR] --osc-port must be within 1..=65535.", file=sys.stderr)
        return 1

    try:
        key_index = parse_key_index(args.key)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    try:
        model_path = resolve_model_path(args.model)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_hands=MAX_DETECTED_HANDS,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.50,
    )

    aspect_ratio = args.width / args.height
    infer_w = args.infer_width
    infer_h = max(120, int(round(infer_w / aspect_ratio)))

    if args.check_init:
        with HandLandmarker.create_from_options(options) as landmarker:
            dummy = np.zeros((infer_h, infer_w, 3), dtype=np.uint8)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy)
            _ = landmarker.detect_for_video(mp_img, 1)
        sample_chord = build_voiced_chord(
            key_index=key_index,
            degree="III",
            quality="Major",
            voicing="1st Inv",
            octave_shift=-1,
        )
        print(
            f"[OK] HandLandmarker VIDEO ({infer_w}x{infer_h}) + Harmony ready | "
            f"sample {sample_chord.key_name} III -> {sample_chord.subtitle} = {list(sample_chord.midi_notes)}"
        )
        return 0

    try:
        cap = open_webcam(args.camera, args.width, args.height)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    osc_bridge: SynthOscBridge | None = (
        None if args.no_osc else SynthOscBridge(port=args.osc_port)
    )

    window_title = "Gesture Synth - Phase 4 Live Chord Synth"
    stabilizer = GestureStabilizer()

    preset_index = int(args.preset)
    left_hand_only = bool(args.one_hand)
    diatonic_lock = bool(args.diatonic_lock)
    vol_dynamic = True
    flt_dynamic = True
    swap_hands = bool(args.swap_hands)

    t0 = time.perf_counter()
    last_ts_ms = 0
    prev_frame_t = t0
    fps_ema = 30.0

    last_logged_notes: tuple[int, ...] | None = None
    last_logged_vol = -1.0
    last_logged_flt = -1.0
    last_console_t = 0.0

    if osc_bridge is not None:
        osc_bridge.send_preset(preset_index)
        osc_bridge.update_expression(
            volume=DEFAULT_FIXED_VOLUME,
            filter_cutoff=DEFAULT_FIXED_FILTER,
            now_s=0.0,
        )

    print(
        f"Phase 4 Live Chord Synth active | camera={args.camera} | display={args.width}x{args.height} "
        f"| infer={infer_w}x{infer_h} | OSC={'OFF' if osc_bridge is None else f'127.0.0.1:{args.osc_port}'}"
    )
    print(
        "Shortcuts: [/] Key | [1-5] Preset | [m] 2-Hand/1-Hand | [d] Diatonic Lock | "
        "[v] Vol | [f] Filter | [h] Swap | [q/Esc] Quit"
    )

    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_title, args.width, args.height)

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            for _ in range(10_000_000):
                ok, raw_frame = cap.read()
                if not ok or raw_frame is None:
                    print("[WARN] Webcam frame read failed; exiting.", file=sys.stderr)
                    break

                now_perf = time.perf_counter()
                elapsed_s = now_perf - t0
                dt = max(1e-4, now_perf - prev_frame_t)
                prev_frame_t = now_perf
                fps_ema = 0.90 * fps_ema + 0.10 * (1.0 / dt)

                # 1. Mirror horizontally FIRST, cover-crop to full 1280x720 display,
                #    and downscale to 640x360 RGB for low-latency MediaPipe inference.
                mirrored = cv2.flip(raw_frame, 1)
                cropped_bgr = cover_crop_bgr(mirrored, args.width, args.height)
                if infer_w == args.width and infer_h == args.height:
                    infer_bgr = cropped_bgr
                else:
                    infer_bgr = cv2.resize(
                        cropped_bgr, (infer_w, infer_h), interpolation=cv2.INTER_AREA
                    )
                rgb_frame = cv2.cvtColor(infer_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # 2. Strictly monotonic integer millisecond timestamp for VIDEO mode
                elapsed_ms = int(elapsed_s * 1000.0)
                ts_ms = max(last_ts_ms + 1, elapsed_ms)
                last_ts_ms = ts_ms

                result = landmarker.detect_for_video(mp_image, ts_ms)

                raw_cats: list[str] = []
                lm_tuples: list[tuple[Point2D, ...]] = []
                for cats, lms in zip(result.handedness, result.hand_landmarks):
                    if not cats or len(lms) != NUM_HAND_LANDMARKS:
                        continue
                    raw_cats.append(cats[0].category_name)
                    lm_tuples.append(
                        tuple(Point2D(lm.x, lm.y, lm.z) for lm in lms)
                    )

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

                state = stabilizer.update(
                    left_reading,
                    right_reading,
                    now_ms=float(ts_ms),
                    volume_dynamic=vol_dynamic,
                    filter_dynamic=flt_dynamic,
                    left_hand_only=left_hand_only,
                )

                voiced = build_voiced_chord(
                    key_index=key_index,
                    degree=state.degree,
                    quality=state.quality,
                    voicing=state.voicing,
                    octave_shift=state.octave_shift,
                )

                # 3. Deduplicated OSC chord & delta/rate-limited expression updates
                if osc_bridge is not None:
                    osc_bridge.send_chord(voiced.midi_notes)
                    osc_bridge.update_expression(
                        volume=state.volume,
                        filter_cutoff=state.filter_cutoff,
                        now_s=elapsed_s,
                    )

                # 4. Throttled console telemetry
                expr_shifted = (
                    abs(state.volume - last_logged_vol) >= 0.05
                    or abs(state.filter_cutoff - last_logged_flt) >= 0.05
                )
                if voiced.midi_notes != last_logged_notes or (
                    expr_shifted and (now_perf - last_console_t) >= CONSOLE_HEARTBEAT_S
                ):
                    print(
                        f"[SYNTH] Key={voiced.key_name:<2} | {state.summary_text():<24} "
                        f"({voiced.chord_symbol:<7} notes={list(voiced.midi_notes)}) | "
                        f"vol={state.volume:.2f} flt={state.filter_cutoff:.2f}"
                    )
                    last_logged_notes = voiced.midi_notes
                    last_logged_vol = state.volume
                    last_logged_flt = state.filter_cutoff
                    last_console_t = now_perf

                # 5. Live preview HUD
                _draw_phase4_hud(
                    cropped_bgr,
                    left=left_reading,
                    right=right_reading,
                    state=state,
                    key_name=MUSICAL_KEYS[key_index],
                    preset_index=preset_index,
                    preset_name=PRESET_NAMES[preset_index],
                    chord_symbol=voiced.chord_symbol,
                    midi_notes=voiced.midi_notes,
                    fps=fps_ema,
                    left_hand_only=left_hand_only,
                    diatonic_lock=diatonic_lock,
                    vol_dynamic=vol_dynamic,
                    flt_dynamic=flt_dynamic,
                    swap_hands=swap_hands,
                )
                cv2.imshow(window_title, cropped_bgr)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("["):
                    key_index = step_key_index(key_index, -1)
                    print(f"[KEY] Musical key -> {MUSICAL_KEYS[key_index]}")
                elif key == ord("]"):
                    key_index = step_key_index(key_index, +1)
                    print(f"[KEY] Musical key -> {MUSICAL_KEYS[key_index]}")
                elif ord("1") <= key <= ord("5"):
                    preset_index = key - ord("1")
                    if osc_bridge is not None:
                        osc_bridge.send_preset(preset_index)
                    print(
                        f"[PRESET] [{preset_index + 1}] {PRESET_NAMES[preset_index]}"
                    )
                elif key == ord("m"):
                    left_hand_only = not left_hand_only
                    print(
                        f"[MODE] {'Left-Hand-Only (1-Hand)' if left_hand_only else 'Two-Handed (2-Hand)'}"
                    )
                elif key == ord("d"):
                    diatonic_lock = not diatonic_lock
                    print(
                        f"[TOGGLE] Diatonic scale lock: {'ON' if diatonic_lock else 'OFF'}"
                    )
                elif key == ord("v"):
                    vol_dynamic = not vol_dynamic
                    print(
                        f"[TOGGLE] Right-hand Volume: {'DYNAMIC' if vol_dynamic else 'FIXED'}"
                    )
                elif key == ord("f"):
                    flt_dynamic = not flt_dynamic
                    print(
                        f"[TOGGLE] Right-hand Filter: {'DYNAMIC' if flt_dynamic else 'FIXED'}"
                    )
                elif key == ord("h"):
                    swap_hands = not swap_hands
                    print(f"[TOGGLE] Swap Left/Right hands: {swap_hands}")

                if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        print("\nInterrupted by Ctrl+C; sending /synth/panic and closing cleanly.")
    finally:
        if osc_bridge is not None:
            osc_bridge.panic_and_close()
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
