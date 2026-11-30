"""Unit tests for Phase 4 Music Theory & OSC Bridge (`vision/harmony.py`)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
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
    MidiPortEntry,
    SynthOscBridge,
    build_theremin_scale_rail,
    build_voiced_chord,
    compute_theremin_state,
    diatonic_scale_chord_labels,
    discover_soundfont_files,
    format_soundfont_hud_label,
    parse_key_index,
    parse_midi_port_lines,
    step_key_index,
    usable_daw_midi_ports,
    verify_soundfont_header,
)
from tests.test_gestures import ASPECT, build_synthetic_hand  # noqa: E402


class FakeOscSender:
    def __init__(self) -> None:
        self.messages: list[tuple[str, object]] = []

    def send_message(self, address: str, value: object) -> None:
        self.messages.append((address, value))


class HarmonyAndOscTests(unittest.TestCase):
    def test_all_twelve_keys_tight_register_and_cyclic_stepping(self) -> None:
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
            # Bass stays in C3..B3 (48..59) and upper voices wrap cleanly into C4..C5 (60..72)
            self.assertEqual(voiced.midi_notes[0], 48 + idx)
            self.assertTrue(all(60 <= n <= 72 for n in voiced.upper_notes))
            expected_pcs = {(idx + iv) % 12 for iv in (0, 4, 7)}
            self.assertEqual({n % 12 for n in voiced.upper_notes}, expected_pcs)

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

        # Explicit 1st Inversion: root moved +12 semitones, 3rd placed in the bass!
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

        # Maj7 vs Min7 (wrapped into tight C4..C5 register!)
        c_maj7 = build_voiced_chord(
            key_index=c_idx, degree="I", quality="Major", voicing="7th"
        )
        a_min7 = build_voiced_chord(
            key_index=c_idx, degree="VI", quality="Minor", voicing="7th"
        )
        self.assertEqual(c_maj7.midi_notes, (48, 60, 64, 67, 71))
        self.assertEqual(c_maj7.subtitle, "Maj7")
        self.assertEqual(a_min7.midi_notes, (57, 60, 64, 67, 69))
        self.assertEqual(a_min7.subtitle, "Min7")

        # Dom7 vs Dim7 (wrapped into tight C4..C5 register!)
        g_dom7 = build_voiced_chord(
            key_index=c_idx, degree="V", quality="Major", voicing="Dom7/Dim7"
        )
        b_dim7 = build_voiced_chord(
            key_index=c_idx, degree="VII", quality="Minor", voicing="Dom7/Dim7"
        )
        self.assertEqual(g_dom7.midi_notes, (55, 62, 65, 67, 71))
        self.assertEqual(g_dom7.subtitle, "Dom7")
        self.assertEqual(b_dim7.midi_notes, (59, 62, 65, 68, 71))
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
                            if voic != "1st Inv":
                                lo = 60 + oct_s * 12
                                hi = 72 + oct_s * 12
                                self.assertTrue(all(lo <= u <= hi for u in vc.upper_notes))

    def test_smooth_voice_leading_across_progressions_and_slash_bass(self) -> None:
        # 1. Avril Lavigne "Complicated" (Dm -> Bb -> F -> C in Key of F):
        #    Upper voices stay in 60..72 and move <= 4 semitones total per chord change!
        f_idx = parse_key_index("F")
        prog_f = (("VI", "Minor"), ("IV", "Major"), ("I", "Major"), ("V", "Major"))
        prev_up: tuple[int, ...] | None = None
        uppers_f: list[tuple[int, ...]] = []
        for deg, qual in prog_f:
            vc = build_voiced_chord(
                key_index=f_idx,
                degree=deg,  # type: ignore[arg-type]
                quality=qual,  # type: ignore[arg-type]
                voicing="Root",
                prev_upper_notes=prev_up,
            )
            self.assertTrue(all(60 <= u <= 72 for u in vc.upper_notes))
            if prev_up is not None:
                dist = sum(abs(a - b) for a, b in zip(vc.upper_notes, prev_up))
                self.assertLessEqual(dist, 4, f"Unexpected octave jump: {prev_up} -> {vc.upper_notes}")
            prev_up = vc.upper_notes
            uppers_f.append(vc.upper_notes)
        # Dm (62, 65, 69) -> Bb (62, 65, 70) holds 2 common tones!
        self.assertEqual(uppers_f[0], (62, 65, 69))
        self.assertEqual(uppers_f[1], (62, 65, 70))

        # 2. Pachelbel Canon in D with explicit slash bass (D -> A/C# -> Bm -> F#m/A -> G -> D/F#)
        d_idx = parse_key_index("D")
        a_slash_cs = build_voiced_chord(
            key_index=d_idx,
            degree="V",
            quality="Major",
            voicing="Root",
            prev_upper_notes=(62, 66, 69),
            slash_bass_pc=parse_key_index("C#"),
        )
        self.assertEqual(a_slash_cs.chord_symbol, "A/C#")
        self.assertEqual(a_slash_cs.midi_notes[0], 49)  # C#3 in bass!
        self.assertEqual(a_slash_cs.upper_notes, (61, 64, 69))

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

    def test_midi_port_parsing_daw_filtering_and_osc_routing(self) -> None:
        raw_lines = (
            "MIDI_PORT|0|loopback|loopMIDI Port",
            "MIDI_PORT|1|hardware|Focusrite USB MIDI",
            "MIDI_PORT|2|wavetable|Microsoft GS Wavetable Synth",
            "unrelated log line",
        )
        parsed = parse_midi_port_lines(raw_lines)
        self.assertEqual(
            parsed,
            (
                MidiPortEntry(index=0, kind="loopback", name="loopMIDI Port"),
                MidiPortEntry(index=1, kind="hardware", name="Focusrite USB MIDI"),
                MidiPortEntry(
                    index=2, kind="wavetable", name="Microsoft GS Wavetable Synth"
                ),
            ),
        )
        usable = usable_daw_midi_ports(parsed)
        self.assertEqual(len(usable), 2)
        self.assertEqual(usable[0].name, "loopMIDI Port")

        fake = FakeOscSender()
        bridge = SynthOscBridge(sender=fake)
        self.assertTrue(bridge.send_midi_port(0))
        self.assertFalse(bridge.send_midi_port(0))
        self.assertTrue(bridge.send_local_audio(False))
        self.assertFalse(bridge.send_local_audio(False))
        self.assertTrue(bridge.send_local_audio(True))
        self.assertIn(("/synth/midi_port", 0), fake.messages)
        self.assertIn(("/synth/local_audio", 0), fake.messages)
        self.assertIn(("/synth/local_audio", 1), fake.messages)

    def test_theremin_scale_snap_glide_and_mode_switch_silence(self) -> None:
        c_idx = parse_key_index("C")
        rail = build_theremin_scale_rail(c_idx)
        self.assertEqual(len(rail), 15)
        self.assertEqual(rail[0][:2], (60, "C4"))
        self.assertEqual(rail[7][:2], (72, "C5"))
        self.assertEqual(rail[14][:2], (84, "C6"))

        # Scale-Snap mode: snaps cleanly to Major scale notes with 0.0 pitch bend
        snap_mid = compute_theremin_state(
            key_index=c_idx,
            pitch_norm=0.50,
            expression=0.85,
            vibrato=0.20,
            active=True,
            scale_snap=True,
        )
        self.assertTrue(snap_mid.active)
        self.assertEqual(snap_mid.midi_note, 72)
        self.assertEqual(snap_mid.display_note, "C5")
        self.assertAlmostEqual(snap_mid.pitch_bend, 0.0)

        # Glide mode: holds center anchor (72 = C5) and sweeps ±12st across -1.0..+1.0
        glide_low = compute_theremin_state(
            key_index=c_idx,
            pitch_norm=0.0,
            expression=0.90,
            vibrato=0.0,
            active=True,
            scale_snap=False,
        )
        glide_high = compute_theremin_state(
            key_index=c_idx,
            pitch_norm=1.0,
            expression=0.90,
            vibrato=0.0,
            active=True,
            scale_snap=False,
        )
        self.assertEqual(glide_low.midi_note, 72)
        self.assertAlmostEqual(glide_low.pitch_bend, -1.0)
        self.assertEqual(glide_high.midi_note, 72)
        self.assertAlmostEqual(glide_high.pitch_bend, 1.0)

        # Closed fist / inactive left hand silences lead cleanly
        muted = compute_theremin_state(
            key_index=c_idx,
            pitch_norm=0.5,
            expression=0.8,
            vibrato=0.2,
            active=False,
            scale_snap=True,
        )
        self.assertFalse(muted.active)
        self.assertEqual(muted.midi_note, -1)

        # Mode switch silence sends /synth/chord [] and /synth/lead_note -1
        fake = FakeOscSender()
        bridge = SynthOscBridge(sender=fake)
        bridge.send_chord((48, 60, 64, 67))
        bridge.send_lead_note(72)
        bridge.update_lead_controls(
            pitch_bend=0.5, expression=0.8, vibrato=0.4, now_s=1.0
        )
        bridge.silence_all_notes()
        self.assertIn(("/synth/chord", []), fake.messages)
        self.assertIn(("/synth/lead_note", -1), fake.messages)
        self.assertIn(("/synth/lead_pitch", 0.0), fake.messages)

    def test_soundfont_discovery_header_validation_and_osc_swap(self) -> None:
        sf_list = discover_soundfont_files()
        self.assertGreaterEqual(len(sf_list), 1)
        self.assertEqual(sf_list[0].name, "GeneralUser-GS.sf2")
        self.assertEqual(format_soundfont_hud_label(sf_list[0]), "SF2: GeneralUser")

        with tempfile.TemporaryDirectory() as tmp:
            bad_sf2 = Path(tmp) / "fake.sf2"
            bad_sf2.write_bytes(b"NOT_A_SOUNDFONT" * 1024)
            self.assertFalse(verify_soundfont_header(bad_sf2))

            good_hdr_sf2 = Path(tmp) / "custom_synth.sf2"
            good_hdr_sf2.write_bytes(b"RIFF\x00\x20\x00\x00sfbk" + b"\x00" * 9000)
            self.assertTrue(verify_soundfont_header(good_hdr_sf2))

            fake = FakeOscSender()
            bridge = SynthOscBridge(sender=fake)
            self.assertTrue(bridge.send_soundfont(good_hdr_sf2))
            self.assertFalse(bridge.send_soundfont(good_hdr_sf2))
            self.assertEqual(
                fake.messages[-1],
                ("/synth/soundfont", str(good_hdr_sf2.resolve())),
            )

    def test_one_hand_mode_and_missing_right_hand_volume_recovery(self) -> None:
        stab = GestureStabilizer(grace_period_ms=120.0, ema_alpha=0.5, aspect_ratio=ASPECT)
        left_i = classify_left_hand(
            build_synthetic_hand(index=True, tilt_deg=10.0), aspect_ratio=ASPECT
        )
        quiet_right = classify_right_hand(
            build_synthetic_hand(
                center_x=0.72, wrist_y=0.90, index=True, middle=True, thumb_side=-1.0
            ),
            aspect_ratio=ASPECT,
        )

        # Drive volume low with right hand near bottom of screen -> expressive 0.08 floor
        for t in (0.0, 50.0, 110.0):
            s = stab.update(left_i, quiet_right, now_ms=t)
        self.assertGreaterEqual(s.volume, 0.08)
        self.assertLessEqual(s.volume, 0.14)
        self.assertEqual(s.voicing, "1st Inv")

        # Toggle 1-Hand Mode -> immediate audible fallback (0.75) + Root triad
        s_one = stab.update(left_i, quiet_right, now_ms=140.0, left_hand_only=True)
        self.assertAlmostEqual(s_one.volume, DEFAULT_FIXED_VOLUME)
        self.assertAlmostEqual(s_one.filter_cutoff, DEFAULT_FIXED_FILTER)

        # In 2-Hand Mode, if right hand leaves frame past grace window, volume glides back up toward 0.75
        _ = stab.update(left_i, quiet_right, now_ms=160.0, left_hand_only=False)
        for t in (300.0, 340.0, 380.0, 420.0, 460.0):
            s_rec = stab.update(left_i, None, now_ms=t, left_hand_only=False)
        self.assertGreater(s_rec.volume, 0.70)

        # Verify /synth/strum and /synth/arp_note OSC helpers + mute release arming
        fake = FakeOscSender()
        bridge = SynthOscBridge(sender=fake)
        bridge.send_chord(())
        fake.messages.clear()
        self.assertTrue(bridge.send_strum(84, up_stroke=True))
        self.assertEqual(fake.messages[-1], ("/synth/strum", [84, -1]))
        self.assertTrue(bridge.send_arp_note(62, 76, 340, companion=True))
        self.assertEqual(fake.messages[-1], ("/synth/arp_note", [62, 76, 340, 1]))
        # Subsequent mute MUST emit /synth/chord [] to clear active arp/companion gates!
        self.assertTrue(bridge.send_chord(()))
        self.assertEqual(fake.messages[-1], ("/synth/chord", []))

    def test_accidental_shift_and_dynamic_key_chord_labels(self) -> None:
        c_idx = parse_key_index("C")
        iv_nat = build_voiced_chord(
            key_index=c_idx, degree="IV", quality="Major", voicing="Root", accidental_shift=0
        )
        iv_sharp = build_voiced_chord(
            key_index=c_idx, degree="IV", quality="Major", voicing="Root", accidental_shift=+1
        )
        self.assertEqual(iv_sharp.chord_symbol, "F#")
        self.assertEqual(iv_sharp.accidental_shift, +1)
        self.assertEqual(
            iv_sharp.midi_notes,
            tuple(n + 1 for n in iv_nat.midi_notes),
        )

        vii_flat = build_voiced_chord(
            key_index=c_idx, degree="VII", quality="Major", voicing="Root", accidental_shift=-1
        )
        self.assertEqual(vii_flat.chord_symbol, "Bb")
        self.assertEqual(vii_flat.accidental_shift, -1)
        self.assertEqual(vii_flat.midi_notes[0] % 12, 10)  # Bb

        # Dynamic side-guide chord names across keys C, A, F, D
        c_lbls = diatonic_scale_chord_labels(parse_key_index("C"), diatonic_lock=True)
        self.assertEqual(
            [c_lbls[d] for d in ("I", "II", "III", "IV", "V", "VI", "VII")],
            ["C", "Dm", "Em", "F", "G", "Am", "B\u00b0"],
        )
        a_lbls = diatonic_scale_chord_labels(parse_key_index("A"), diatonic_lock=True)
        self.assertEqual(
            [a_lbls[d] for d in ("I", "II", "III", "IV", "V", "VI", "VII")],
            ["A", "Bm", "C#m", "D", "E", "F#m", "G#\u00b0"],
        )
        f_lbls = diatonic_scale_chord_labels(parse_key_index("F"), diatonic_lock=True)
        self.assertEqual(
            [f_lbls[d] for d in ("I", "II", "III", "IV", "V", "VI", "VII")],
            ["F", "Gm", "Am", "Bb", "C", "Dm", "E\u00b0"],
        )
        d_lbls = diatonic_scale_chord_labels(parse_key_index("D"), diatonic_lock=True)
        self.assertEqual(
            [d_lbls[d] for d in ("I", "II", "III", "IV", "V", "VI", "VII")],
            ["D", "Em", "F#m", "G", "A", "Bm", "C#\u00b0"],
        )
        # Free-tilt mode displays clean root names without fixed m/° suffixes
        a_free = diatonic_scale_chord_labels(parse_key_index("A"), diatonic_lock=False)
        self.assertEqual(a_free["VI"], "F#")


if __name__ == "__main__":
    unittest.main()
