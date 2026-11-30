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
    detect_extended_fingers,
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


def build_curling_hand(
    *,
    thumb_curl: float = 1.0,
    index_curl: float = 1.0,
    middle_curl: float = 1.0,
    ring_curl: float = 1.0,
    pinky_curl: float = 1.0,
    center_x: float = 0.30,
    wrist_y: float = 0.65,
    scale: float = 0.12,
    tilt_deg: float = 10.0,
    thumb_side: float = 1.0,
) -> tuple[Point2D, ...]:
    """Synthesize continuous finger-curl trajectories (`0.0` = extended, `1.0` = curled)."""
    ext = build_synthetic_hand(
        thumb=True,
        index=True,
        middle=True,
        ring=True,
        pinky=True,
        center_x=center_x,
        wrist_y=wrist_y,
        scale=scale,
        tilt_deg=tilt_deg,
        thumb_side=thumb_side,
    )
    cur = build_synthetic_hand(
        thumb=False,
        index=False,
        middle=False,
        ring=False,
        pinky=False,
        center_x=center_x,
        wrist_y=wrist_y,
        scale=scale,
        tilt_deg=tilt_deg,
        thumb_side=thumb_side,
    )
    joint_curl: dict[int, float] = {0: 0.0}
    for j in (1, 2, 3, 4):
        joint_curl[j] = max(0.0, min(1.0, thumb_curl))
    for joints, c_val in (
        ((5, 6, 7, 8), index_curl),
        ((9, 10, 11, 12), middle_curl),
        ((13, 14, 15, 16), ring_curl),
        ((17, 18, 19, 20), pinky_curl),
    ):
        clamped = max(0.0, min(1.0, c_val))
        joint_curl[joints[0]] = 0.0
        for j in joints[1:]:
            joint_curl[j] = clamped

    out: list[Point2D] = []
    for idx in range(21):
        t = joint_curl[idx]
        p0 = ext[idx]
        p1 = cur[idx]
        out.append(
            Point2D(
                x=p0.x + t * (p1.x - p0.x),
                y=p0.y + t * (p1.y - p0.y),
                z=0.0,
            )
        )
    return tuple(out)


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

    def test_time_dwell_and_grace_period_mute(self) -> None:
        stab = GestureStabilizer(grace_period_ms=120.0, aspect_ratio=ASPECT)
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

        # Before 95 ms Mute -> Chord attack dwell: remain Muted
        s1 = stab.update(left_i, right_inv, now_ms=0.0)
        s2 = stab.update(left_i, right_inv, now_ms=50.0)
        self.assertIsNone(s1.degree)
        self.assertIsNone(s2.degree)

        # >= 95 ms settled dwell reached -> locks onto I Major 1st Inv (-8ve)
        s3 = stab.update(left_i, right_inv, now_ms=100.0)
        self.assertEqual(s3.degree, "I")
        self.assertEqual(s3.voicing, "1st Inv")
        self.assertEqual(s3.octave_shift, -1)
        self.assertEqual(s3.summary_text(), "I  Major 1st Inv (-8ve)")

        # Single-frame glitch to V must NOT change active chord
        s_glitch = stab.update(left_v, right_inv, now_ms=133.0)
        self.assertEqual(s_glitch.degree, "I")

        # Hand briefly leaves frame for 85 ms (< 120 ms grace) -> holds I
        s_grace = stab.update(None, None, now_ms=218.0)
        self.assertEqual(s_grace.degree, "I")
        self.assertTrue(s_grace.in_grace_period)

        # Hand still gone at 260 ms (>= 120 ms since last seen at 133 ms) -> Mutes cleanly
        s_muted = stab.update(None, None, now_ms=260.0)
        self.assertIsNone(s_muted.degree)
        self.assertEqual(s_muted.summary_text(), "MUTED")

    def test_staggered_five_to_one_and_five_to_six_folds_emit_zero_stray_chords(self) -> None:
        stab = GestureStabilizer(aspect_ratio=ASPECT)
        committed: list[str] = []

        def feed(lms: tuple[Point2D, ...], t_ms: float) -> None:
            rd = classify_left_hand(
                lms,
                aspect_ratio=ASPECT,
                prev_fingers=stab.prev_left_fingers,
            )
            st = stab.update(rd, None, now_ms=t_ms, left_hand_only=True)
            if st.degree is not None and (not committed or committed[-1] != st.degree):
                committed.append(st.degree)

        # 1. Establish open 5-finger chord V (0..120 ms)
        open_v = build_curling_hand(
            thumb_curl=0.0, index_curl=0.0, middle_curl=0.0, ring_curl=0.0, pinky_curl=0.0
        )
        for step_i in range(8):
            feed(open_v, step_i * 20.0)
        self.assertEqual(committed, ["V"])

        # 2. Staggered sequential curl 5 -> 4 -> 3 -> 2 -> 1 across 160..340 ms:
        #    pinky folds first, then ring, then middle, then thumb (passing raw IV, III, II)
        raw_seen: set[str | None] = set()
        for idx, t_ms in enumerate(range(160, 360, 20)):
            u = (idx + 1) / 10.0  # 0.1 .. 1.0 over 200 ms
            lms = build_curling_hand(
                index_curl=0.0,
                pinky_curl=min(1.0, u * 1.9),
                ring_curl=min(1.0, max(0.0, (u - 0.18) * 1.9)),
                middle_curl=min(1.0, max(0.0, (u - 0.36) * 1.9)),
                thumb_curl=min(1.0, max(0.0, (u - 0.52) * 2.1)),
            )
            raw_seen.add(classify_left_hand(lms, aspect_ratio=ASPECT).degree)
            feed(lms, float(t_ms))

        # Confirm the raw un-stabilized trajectory DID pass through intermediate chords
        self.assertTrue(raw_seen.intersection({"IV", "III", "II"}))

        # 3. Settle on 1-finger chord I for 160 ms (360..520 ms) -> jumps cleanly V -> I!
        settled_i = build_curling_hand(
            thumb_curl=1.0, index_curl=0.0, middle_curl=1.0, ring_curl=1.0, pinky_curl=1.0
        )
        for t_ms in range(360, 540, 20):
            feed(settled_i, float(t_ms))

        self.assertEqual(
            committed,
            ["V", "I"],
            f"Expected direct V -> I with zero intermediate chords, got {committed}",
        )

        # 4. Unfold back to V and settle, then fold V -> VI (Index + Pinky rock horns)
        for t_ms in range(560, 760, 20):
            feed(open_v, float(t_ms))
        self.assertEqual(committed, ["V", "I", "V"])

        for idx, t_ms in enumerate(range(760, 920, 20)):
            u = (idx + 1) / 8.0
            lms_vi = build_curling_hand(
                index_curl=0.0,
                pinky_curl=0.0,
                middle_curl=min(1.0, u * 1.6),
                ring_curl=min(1.0, max(0.0, (u - 0.20) * 1.7)),
                thumb_curl=min(1.0, max(0.0, (u - 0.35) * 1.9)),
            )
            feed(lms_vi, float(t_ms))

        settled_vi = build_curling_hand(
            thumb_curl=1.0, index_curl=0.0, middle_curl=1.0, ring_curl=1.0, pinky_curl=0.0
        )
        for t_ms in range(920, 1100, 20):
            feed(settled_vi, float(t_ms))

        self.assertEqual(committed, ["V", "I", "V", "VI"])

    def test_whole_hand_translation_does_not_block_chord_changes(self) -> None:
        stab = GestureStabilizer(aspect_ratio=ASPECT)
        # Lock onto I while centered at x=0.20
        for t_ms in (0.0, 50.0, 110.0):
            lms_i = build_synthetic_hand(center_x=0.20, index=True, tilt_deg=10.0)
            st = stab.update(
                classify_left_hand(lms_i, aspect_ratio=ASPECT),
                None,
                now_ms=t_ms,
                left_hand_only=True,
            )
        self.assertEqual(st.degree, "I")

        # Now hold IV steadily in the hand while sweeping the whole arm fast across X (0.22 -> 0.72)
        for step_i, t_ms in enumerate((140.0, 180.0, 220.0, 260.0, 300.0)):
            cx = 0.22 + step_i * 0.125
            lms_iv = build_synthetic_hand(
                center_x=cx,
                index=True,
                middle=True,
                ring=True,
                pinky=True,
                tilt_deg=10.0,
            )
            st = stab.update(
                classify_left_hand(lms_iv, aspect_ratio=ASPECT),
                None,
                now_ms=t_ms,
                left_hand_only=True,
            )
        # 300 - 140 = 160 ms >= 140 ms dwell -> commits cleanly despite rapid arm translation!
        self.assertEqual(st.degree, "IV")

    def test_fps_invariant_dwell_at_15fps_and_60fps_and_curl_hysteresis(self) -> None:
        lms_i = build_synthetic_hand(index=True, tilt_deg=10.0)
        rd_i = classify_left_hand(lms_i, aspect_ratio=ASPECT)

        for dt_ms in (66.7, 16.7):  # 15 FPS vs 60 FPS
            stab = GestureStabilizer(aspect_ratio=ASPECT)
            t_ms = 0.0
            commit_t: float | None = None
            for _ in range(20):
                st = stab.update(rd_i, None, now_ms=t_ms, left_hand_only=True)
                if st.degree == "I":
                    commit_t = t_ms
                    break
                t_ms += dt_ms
            self.assertIsNotNone(commit_t)
            assert commit_t is not None
            self.assertGreaterEqual(commit_t, 95.0)
            self.assertLessEqual(commit_t, 95.0 + dt_ms + 1.0)

        # Per-finger hysteresis: borderline mid-curl holds previous state instead of flickering
        ext_flags = detect_extended_fingers(lms_i, aspect_ratio=ASPECT)
        self.assertTrue(ext_flags.index)
        borderline = build_curling_hand(index_curl=0.43)
        held_ext = detect_extended_fingers(
            borderline, aspect_ratio=ASPECT, prev_flags=ext_flags
        )
        curled_flags = detect_extended_fingers(
            build_curling_hand(index_curl=1.0), aspect_ratio=ASPECT
        )
        held_curled = detect_extended_fingers(
            borderline, aspect_ratio=ASPECT, prev_flags=curled_flags
        )
        self.assertTrue(held_ext.index)
        self.assertFalse(held_curled.index)

    def test_cover_crop_preserves_target_dimensions_and_fast_paths_native_hd(self) -> None:
        # Native 1280x720 frame returns exact buffer with zero resize blur
        native_hd = np.zeros((720, 1280, 3), dtype=np.uint8)
        same = cover_crop_bgr(native_hd, 1280, 720)
        self.assertIs(same, native_hd)

        # 4:3 input frame (640x480) -> 16:9 output (1280x720)
        src = np.zeros((480, 640, 3), dtype=np.uint8)
        cropped = cover_crop_bgr(src, 1280, 720)
        self.assertEqual(cropped.shape, (720, 1280, 3))


if __name__ == "__main__":
    unittest.main()
