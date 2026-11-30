"""Unit tests for Phase 4 Music Theory & OSC Bridge (`vision/harmony.py`)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from vision.gestures import (  # noqa: E402
    DEFAULT_FIXED_FILTER,
    DEFAULT_FIXED_VOLUME,
    GestureStabilizer,
    classify_left_hand,
    classify_right_hand,
)
from vision.harmony import (  # noqa: E402
    DEGREE_SEMITONES,
    MUSICAL_KEYS,
    SynthOscBridge,
    build_voiced_chord,
    parse_key_index,
    step_key_index,
)
from tests.test_gestures import ASPECT, build_synthetic_hand  # noqa: E402


class FakeOscSender:
    def __init__(self) -> None:
        self.messages: list[tuple[str, object]] = []

    def send_message(self, address: str, value: object) -> None:
        self.messages.append((address, value))


class HarmonyAndOscTests(unittest.TestCase):
    def test_all_twelve_keys_and_cyclic_stepping(self) -> None:
        self.assertEqual(len(MUSICAL_KEYS), 12)
        for idx, key_name in enumerate(MUSICAL_KEYS):
            self.assertEqual(parse_key_index(key_name), idx)
            voiced = build_voiced_chord(
                key_index=idx,
                degree="I",
                quality="Major",
                voicing="Root",
                octave_shift=0,
            )
            # Root triad + bass: (48+idx, 60+idx, 64+idx, 67+idx)
            self.assertEqual(
                voiced.midi_notes,
                (48 + idx, 60 + idx, 64 + idx, 67 + idx),
            )

        # Enharmonic aliases and wraparound '[' / ']' stepping
        self.assertEqual(parse_key_index("Db"), parse_key_index("C#"))
        self.assertEqual(parse_key_index("Gb"), parse_key_index("F#"))
        self.assertEqual(step_key_index(0, -1), 11)  # C -> B
        self.assertEqual(step_key_index(11, +1), 0)  # B -> C

    def test_voicings_inversions_seventh_chords_and_octave_shift(self) -> None:
        c_idx = parse_key_index("C")

        # Root Triad (Major & Minor)
        c_maj = build_voiced_chord(
            key_index=c_idx, degree="I", quality="Major", voicing="Root"
        )
        c_min = build_voiced_chord(
            key_index=c_idx, degree="I", quality="Minor", voicing="Root"
        )
        self.assertEqual(c_maj.midi_notes, (48, 60, 64, 67))
        self.assertEqual(c_min.midi_notes, (48, 60, 63, 67))

        # 1st Inversion: root moved +12 semitones, 3rd placed in the bass!
        # Phase 4 gate case: Key=C, III -> Major 1st Inv (-8ve) => E/G# (-8ve) = (44, 56, 59, 64)
        iii_inv_low = build_voiced_chord(
            key_index=c_idx,
            degree="III",
            quality="Major",
            voicing="1st Inv",
            octave_shift=-1,
        )
        self.assertEqual(iii_inv_low.chord_symbol, "E/G#")
        self.assertEqual(iii_inv_low.subtitle, "Major 1st Inv (-8ve)")
        self.assertEqual(iii_inv_low.midi_notes, (44, 56, 59, 64))

        # Base octave comparison (+12 semitones higher than -8ve)
        iii_inv_base = build_voiced_chord(
            key_index=c_idx,
            degree="III",
            quality="Major",
            voicing="1st Inv",
            octave_shift=0,
        )
        self.assertEqual(
            tuple(n - 12 for n in iii_inv_base.midi_notes),
            iii_inv_low.midi_notes,
        )

        # Maj7 vs Min7
        c_maj7 = build_voiced_chord(
            key_index=c_idx, degree="I", quality="Major", voicing="7th"
        )
        a_min7 = build_voiced_chord(
            key_index=c_idx, degree="VI", quality="Minor", voicing="7th"
        )
        self.assertEqual(c_maj7.midi_notes, (48, 60, 64, 67, 71))
        self.assertEqual(c_maj7.subtitle, "Maj7")
        self.assertEqual(a_min7.midi_notes, (57, 69, 72, 76, 79))
        self.assertEqual(a_min7.subtitle, "Min7")

        # Dom7 vs Dim7
        g_dom7 = build_voiced_chord(
            key_index=c_idx, degree="V", quality="Major", voicing="Dom7/Dim7"
        )
        b_dim7 = build_voiced_chord(
            key_index=c_idx, degree="VII", quality="Minor", voicing="Dom7/Dim7"
        )
        self.assertEqual(g_dom7.midi_notes, (55, 67, 71, 74, 77))
        self.assertEqual(g_dom7.subtitle, "Dom7")
        self.assertEqual(b_dim7.midi_notes, (59, 71, 74, 77, 80))
        self.assertEqual(b_dim7.subtitle, "Dim7")

        # All 12 keys x all 7 degrees x all voicings stay within valid MIDI 36..83
        for k_idx in range(12):
            for deg in DEGREE_SEMITONES:
                for qual in ("Major", "Minor"):
                    for voic in ("Root", "1st Inv", "7th", "Dom7/Dim7"):
                        for oct_s in (0, -1):
                            vc = build_voiced_chord(
                                key_index=k_idx,
                                degree=deg,  # type: ignore[arg-type]
                                quality=qual,  # type: ignore[arg-type]
                                voicing=voic,  # type: ignore[arg-type]
                                octave_shift=oct_s,
                            )
                            self.assertTrue(all(36 <= n <= 83 for n in vc.midi_notes))

    def test_mute_returns_empty_midi_tuple(self) -> None:
        muted = build_voiced_chord(
            key_index=parse_key_index("F#"),
            degree=None,
            quality="Major",
            voicing="Root",
        )
        self.assertEqual(muted.midi_notes, ())
        self.assertEqual(muted.chord_symbol, "Mute")

    def test_osc_bridge_deduplicates_rate_limits_and_panics_on_close(self) -> None:
        with self.assertRaises(ValueError):
            SynthOscBridge(host="0.0.0.0", port=9000)

        fake = FakeOscSender()
        bridge = SynthOscBridge(
            sender=fake, expr_min_delta=0.01, expr_min_interval_s=0.02
        )

        # Deduplicated preset & chord sends
        self.assertTrue(bridge.send_preset(2))
        self.assertFalse(bridge.send_preset(2))
        self.assertTrue(bridge.send_chord((48, 60, 64, 67)))
        self.assertFalse(bridge.send_chord((48, 60, 64, 67)))

        # Initial expression sends immediately; tiny/sub-interval updates are suppressed
        self.assertEqual(
            bridge.update_expression(volume=0.80, filter_cutoff=0.50, now_s=0.0),
            (True, True),
        )
        self.assertEqual(
            bridge.update_expression(volume=0.804, filter_cutoff=0.503, now_s=0.05),
            (False, False),
        )
        self.assertEqual(
            bridge.update_expression(volume=0.90, filter_cutoff=0.70, now_s=0.005),
            (False, False),  # Rate-limited (< 20 ms)
        )
        self.assertEqual(
            bridge.update_expression(volume=0.90, filter_cutoff=0.70, now_s=0.03),
            (True, True),
        )

        # Clean shutdown always sends /synth/chord [] then /synth/panic
        bridge.panic_and_close()
        self.assertEqual(fake.messages[-2], ("/synth/chord", []))
        self.assertEqual(fake.messages[-1], ("/synth/panic", []))

    def test_one_hand_mode_and_missing_right_hand_volume_recovery(self) -> None:
        stab = GestureStabilizer(debounce_frames=3, grace_period_ms=120.0, ema_alpha=0.5)
        left_i = classify_left_hand(
            build_synthetic_hand(index=True, tilt_deg=10.0), aspect_ratio=ASPECT
        )
        quiet_right = classify_right_hand(
            build_synthetic_hand(
                center_x=0.72, wrist_y=0.90, index=True, middle=True, thumb_side=-1.0
            ),
            aspect_ratio=ASPECT,
        )

        # Drive volume low with right hand near bottom of screen -> clamped cleanly to forgiving 0.35 floor
        for t in (0.0, 33.0, 66.0):
            s = stab.update(left_i, quiet_right, now_ms=t)
        self.assertGreaterEqual(s.volume, 0.35)
        self.assertLessEqual(s.volume, 0.42)
        self.assertEqual(s.voicing, "1st Inv")

        # Toggle 1-Hand Mode -> immediate audible fallback (0.80) + Root triad
        s_one = stab.update(left_i, quiet_right, now_ms=100.0, left_hand_only=True)
        self.assertAlmostEqual(s_one.volume, DEFAULT_FIXED_VOLUME)
        self.assertAlmostEqual(s_one.filter_cutoff, DEFAULT_FIXED_FILTER)

        # In 2-Hand Mode, if right hand leaves frame past grace window, volume glides back up toward 0.80
        _ = stab.update(left_i, quiet_right, now_ms=130.0, left_hand_only=False)
        for t in (300.0, 340.0, 380.0, 420.0):
            s_rec = stab.update(left_i, None, now_ms=t, left_hand_only=False)
        self.assertGreater(s_rec.volume, 0.70)


if __name__ == "__main__":
    unittest.main()
