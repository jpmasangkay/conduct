"""Deterministic unit tests for Phase 3 gesture classifier (`vision/gestures.py`)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from vision.gestures import (  # noqa: E402
    GestureStabilizer,
    Point2D,
    assign_mirrored_hands,
    classify_left_hand,
    classify_right_hand,
    cover_crop_bgr,
)

ASPECT = 16.0 / 9.0


def build_synthetic_hand(
    *,
    thumb: bool = False,
    index: bool = False,
    middle: bool = False,
    ring: bool = False,
    pinky: bool = False,
    center_x: float = 0.30,
    wrist_y: float = 0.65,
    scale: float = 0.12,
    tilt_deg: float = 0.0,
    thumb_side: float = 1.0,  # +1.0 = thumb on right (mirrored Left palm), -1.0 = thumb on left (mirrored Right palm)
) -> tuple[Point2D, ...]:
    """Synthesize a realistic 21-landmark hand skeleton in isotropic metric space, then normalize to [0..1]."""
    rad = math.radians(tilt_deg)
    cos_t = math.cos(rad)
    sin_t = math.sin(rad)

    wx = center_x * ASPECT
    wy = wrist_y

    def place(local_x: float, local_y_up: float) -> Point2D:
        # Rotate (local_x, -local_y_up) clockwise by tilt_deg (+tilt tilts top of hand right/+X)
        rx = local_x * cos_t + local_y_up * sin_t
        ry = local_x * sin_t - local_y_up * cos_t
        return Point2D(x=(wx + rx) / ASPECT, y=wy + ry, z=0.0)

    pts: list[Point2D] = [Point2D(0.0, 0.0)] * 21
    pts[0] = place(0.0, 0.0)  # Wrist

    # Thumb chain (1..4)
    s = scale
    pts[1] = place(thumb_side * 0.32 * s, 0.25 * s)
    pts[2] = place(thumb_side * 0.56 * s, 0.52 * s)
    if thumb:
        pts[3] = place(thumb_side * 0.88 * s, 0.78 * s)
        pts[4] = place(thumb_side * 1.22 * s, 1.02 * s)
    else:
        # Tucked across the palm toward index/middle MCP
        pts[3] = place(thumb_side * 0.38 * s, 0.72 * s)
        pts[4] = place(thumb_side * 0.08 * s, 0.74 * s)

    # Four fingers: x offsets ordered from thumb side (+thumb_side) to pinky side (-thumb_side)
    finger_specs = (
        (5, 6, 7, 8, thumb_side * 0.44, index),
        (9, 10, 11, 12, 0.00, middle),
        (13, 14, 15, 16, -thumb_side * 0.36, ring),
        (17, 18, 19, 20, -thumb_side * 0.70, pinky),
    )

    for mcp_i, pip_i, dip_i, tip_i, x_off, is_ext in finger_specs:
        pts[mcp_i] = place(x_off * s, 1.00 * s)
        if is_ext:
            pts[pip_i] = place(x_off * 1.04 * s, 1.42 * s)
            pts[dip_i] = place(x_off * 1.07 * s, 1.74 * s)
            pts[tip_i] = place(x_off * 1.10 * s, 2.02 * s)
        else:
            # Curled finger folding back toward palm
            pts[pip_i] = place(x_off * 0.98 * s, 1.24 * s)
            pts[dip_i] = place(x_off * 0.92 * s, 1.04 * s)
            pts[tip_i] = place(x_off * 0.88 * s, 0.86 * s)

    return tuple(pts)


class GestureClassifierTests(unittest.TestCase):
    def test_left_hand_all_degrees_and_scale_invariance(self) -> None:
        cases = (
            (dict(), None),
            (dict(index=True), "I"),
            (dict(index=True, middle=True), "II"),
            (dict(index=True, middle=True, ring=True), "III"),
            (dict(index=True, middle=True, ring=True, pinky=True, thumb=False), "IV"),
            (dict(index=True, middle=True, ring=True, pinky=True, thumb=True), "V"),
            (dict(index=True, pinky=True, thumb=False), "VI"),
            (dict(index=True, pinky=True, thumb=True), "VII"),
        )

        # Verify identical degree classification across 3x camera distance change (scale 0.06 vs 0.18)
        for scale in (0.06, 0.12, 0.18):
            for flags, expected_degree in cases:
                lms = build_synthetic_hand(
                    scale=scale, tilt_deg=8.0, thumb_side=1.0, **flags
                )
                reading = classify_left_hand(lms, aspect_ratio=ASPECT)
                self.assertEqual(
                    reading.degree,
                    expected_degree,
                    f"Failed at scale={scale} for flags={flags}",
                )
                self.assertEqual(reading.quality, "Major")

    def test_left_hand_wrist_tilt_major_minor_and_diatonic_lock(self) -> None:
        inward = build_synthetic_hand(
            index=True, middle=True, ring=True, tilt_deg=18.0, thumb_side=1.0
        )
        outward = build_synthetic_hand(
            index=True, middle=True, ring=True, tilt_deg=-22.0, thumb_side=1.0
        )

        r_in = classify_left_hand(inward, aspect_ratio=ASPECT, diatonic_lock=False)
        r_out = classify_left_hand(outward, aspect_ratio=ASPECT, diatonic_lock=False)
        self.assertEqual((r_in.degree, r_in.quality), ("III", "Major"))
        self.assertEqual((r_out.degree, r_out.quality), ("III", "Minor"))

        # With diatonic_lock=True, III is always Minor (iii) and IV is always Major (IV)
        r_iii_locked = classify_left_hand(
            inward, aspect_ratio=ASPECT, diatonic_lock=True
        )
        self.assertEqual(r_iii_locked.quality, "Minor")

        iv_outward = build_synthetic_hand(
            index=True,
            middle=True,
            ring=True,
            pinky=True,
            tilt_deg=-25.0,
            thumb_side=1.0,
        )
        r_iv_locked = classify_left_hand(
            iv_outward, aspect_ratio=ASPECT, diatonic_lock=True
        )
        self.assertEqual((r_iv_locked.degree, r_iv_locked.quality), ("IV", "Major"))

    def test_right_hand_voicings_octave_volume_and_filter(self) -> None:
        voicing_cases = (
            (dict(index=True), "Root"),
            (dict(index=True, middle=True), "1st Inv"),
            (dict(index=True, middle=True, ring=True), "7th"),
            (dict(index=True, middle=True, ring=True, pinky=True), "Dom7/Dim7"),
        )
        for flags, expected_voicing in voicing_cases:
            tucked = build_synthetic_hand(
                center_x=0.72, thumb=False, thumb_side=-1.0, **flags
            )
            extended = build_synthetic_hand(
                center_x=0.72, thumb=True, thumb_side=-1.0, **flags
            )
            r_tucked = classify_right_hand(tucked, aspect_ratio=ASPECT)
            r_ext = classify_right_hand(extended, aspect_ratio=ASPECT)
            self.assertEqual(r_tucked.voicing, expected_voicing)
            self.assertEqual(r_tucked.octave_shift, 0)
            self.assertEqual(r_ext.voicing, expected_voicing)
            self.assertEqual(r_ext.octave_shift, -1)

        # High hand (small Y) => louder than low hand (large Y)
        high_hand = build_synthetic_hand(
            center_x=0.72, wrist_y=0.32, index=True, tilt_deg=-28.0, thumb_side=-1.0
        )
        low_hand = build_synthetic_hand(
            center_x=0.72, wrist_y=0.84, index=True, tilt_deg=28.0, thumb_side=-1.0
        )
        r_high = classify_right_hand(high_hand, aspect_ratio=ASPECT)
        r_low = classify_right_hand(low_hand, aspect_ratio=ASPECT)
        self.assertGreater(r_high.raw_volume, 0.80)
        self.assertLess(r_low.raw_volume, 0.20)
        self.assertLess(r_high.raw_filter, 0.20)
        self.assertGreater(r_low.raw_filter, 0.80)

    def test_handedness_mapping_and_same_label_disambiguation(self) -> None:
        left_lms = build_synthetic_hand(center_x=0.25, index=True, thumb_side=1.0)
        right_lms = build_synthetic_hand(center_x=0.75, index=True, thumb_side=-1.0)

        # Standard mirrored MediaPipe Tasks output: "Right" -> physical Left, "Left" -> physical Right
        normal = assign_mirrored_hands(["Right", "Left"], [left_lms, right_lms])
        self.assertEqual(normal["Left"], left_lms)
        self.assertEqual(normal["Right"], right_lms)

        # Duplicate MediaPipe labels must disambiguate cleanly by palm X position
        collided = assign_mirrored_hands(["Right", "Right"], [right_lms, left_lms])
        self.assertEqual(collided["Left"], left_lms)
        self.assertEqual(collided["Right"], right_lms)

    def test_three_frame_debounce_and_grace_period_mute(self) -> None:
        stab = GestureStabilizer(debounce_frames=3, grace_period_ms=120.0)
        left_i = classify_left_hand(
            build_synthetic_hand(index=True, tilt_deg=10.0), aspect_ratio=ASPECT
        )
        left_v = classify_left_hand(
            build_synthetic_hand(
                thumb=True, index=True, middle=True, ring=True, pinky=True, tilt_deg=10.0
            ),
            aspect_ratio=ASPECT,
        )
        right_inv = classify_right_hand(
            build_synthetic_hand(
                center_x=0.72, thumb=True, index=True, middle=True, thumb_side=-1.0
            ),
            aspect_ratio=ASPECT,
        )

        # Frames 1 & 2: still debouncing (remain Muted)
        s1 = stab.update(left_i, right_inv, now_ms=0.0)
        s2 = stab.update(left_i, right_inv, now_ms=33.0)
        self.assertIsNone(s1.degree)
        self.assertIsNone(s2.degree)

        # Frame 3: 3 consecutive frames reached -> locks onto I Major 1st Inv (-8ve)
        s3 = stab.update(left_i, right_inv, now_ms=66.0)
        self.assertEqual(s3.degree, "I")
        self.assertEqual(s3.voicing, "1st Inv")
        self.assertEqual(s3.octave_shift, -1)
        self.assertEqual(s3.summary_text(), "I  Major 1st Inv (-8ve)")

        # Single-frame glitch to V must NOT change active chord
        s_glitch = stab.update(left_v, right_inv, now_ms=100.0)
        self.assertEqual(s_glitch.degree, "I")

        # Hand briefly leaves frame for 90 ms (< 120 ms grace) -> holds I
        s_grace = stab.update(None, None, now_ms=190.0)
        self.assertEqual(s_grace.degree, "I")
        self.assertTrue(s_grace.in_grace_period)

        # Hand still gone at 230 ms (>= 120 ms since last seen at 100 ms) -> Mutes cleanly
        s_muted = stab.update(None, None, now_ms=230.0)
        self.assertIsNone(s_muted.degree)
        self.assertEqual(s_muted.summary_text(), "MUTED")

    def test_cover_crop_preserves_target_dimensions_without_stretching(self) -> None:
        # 4:3 input frame (640x480) -> 16:9 output (1280x720)
        src = np.zeros((480, 640, 3), dtype=np.uint8)
        cropped = cover_crop_bgr(src, 1280, 720)
        self.assertEqual(cropped.shape, (720, 1280, 3))


if __name__ == "__main__":
    unittest.main()
