"""Unit tests for Phase 8 Songbook, Avril Lavigne Tutorial, ChordPro Importer & Hand Recorder."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tests.test_harmony import FakeOscSender  # noqa: E402
from vision.gestures import StabilizedGestureState  # noqa: E402
from vision.harmony import SynthOscBridge, parse_key_index  # noqa: E402
from vision.songbook import (  # noqa: E402
    WAIT_FOR_ME_HOLD_S,
    ChordRecorder,
    GrooveEngine,
    PracticeSession,
    cycle_groove_kind,
    default_groove_for_bpm,
    default_groove_for_preset,
    discover_songs,
    format_groove_hud_label,
    format_hand_cue,
    import_chordpro_text,
    parse_song_dict,
)


def _state_for(
    degree: str | None,
    quality: str = "Major",
    voicing: str = "Root",
    octave: int = 0,
) -> StabilizedGestureState:
    return StabilizedGestureState(
        degree=degree,  # type: ignore[arg-type]
        quality=quality,  # type: ignore[arg-type]
        voicing=voicing,  # type: ignore[arg-type]
        octave_shift=octave,
        volume=0.75,
        filter_cutoff=0.68,
        left_present=degree is not None,
        right_present=False,
        in_grace_period=False,
    )


class SongbookTests(unittest.TestCase):
    def test_builtin_avril_lavigne_songbook_valid_and_lyric_free(self) -> None:
        songs = discover_songs(REPO_ROOT / "songs")
        self.assertGreaterEqual(len(songs), 10)

        # First 8 songs must be the Avril Lavigne collection led by Complicated Starter Tutorial
        complicated = songs[0]
        self.assertEqual(complicated.id, "01_complicated_tutorial")
        self.assertEqual(complicated.artist, "Avril Lavigne")
        self.assertEqual(complicated.difficulty, "Tutorial")
        self.assertEqual(complicated.key, "F")
        self.assertEqual(complicated.bpm, 78)
        self.assertEqual(complicated.recommended_preset, "Clean Guitar")

        # Intro loop: Dm (6m) -> Bb (4M) -> F (1M) -> C (5M)
        first_four = [(st.symbol, st.degree, st.quality) for st in complicated.steps[:4]]
        self.assertEqual(
            first_four,
            [
                ("Dm", 6, "Minor"),
                ("Bb", 4, "Major"),
                ("F", 1, "Major"),
                ("C", 5, "Major"),
            ],
        )
        self.assertEqual(
            format_hand_cue(complicated.steps[0], left_hand_only=True, diatonic_lock=True),
            "Left: Index + Pinky (VI - Dm)",
        )

        avril_count = sum(1 for s in songs[:8] if s.artist == "Avril Lavigne")
        self.assertEqual(avril_count, 8)

        # Verify raw JSON files contain zero lyrics keys
        for path in sorted((REPO_ROOT / "songs").glob("*.json")):
            raw_obj = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("lyrics", raw_obj)
            for st in raw_obj["steps"]:
                self.assertNotIn("lyric", st)
                self.assertNotIn("lyrics", st)
                self.assertNotIn("text", st)

        # Schema validator rejects unexpected/lyrics fields at boundary
        with self.assertRaises(ValueError):
            parse_song_dict(
                {
                    "id": "bad",
                    "title": "Bad",
                    "artist": "Test",
                    "difficulty": "Easy",
                    "recommended_preset": "Clean Guitar",
                    "key": "C",
                    "bpm": 80,
                    "beats_per_bar": 4,
                    "lyrics": "forbidden",
                    "steps": [],
                }
            )

    def test_wait_for_me_and_tempo_practice_modes(self) -> None:
        songs = discover_songs(REPO_ROOT / "songs")
        comp = songs[0]
        session = PracticeSession(comp, mode="Wait-for-Me", now_s=0.0)

        # Step 0 targets VI (Dm): holding wrong chord I does not advance
        snap0 = session.update(_state_for("I", "Major"), now_s=0.10)
        self.assertEqual(snap0.step_index, 0)
        self.assertFalse(snap0.is_matching)

        # Universal 650 ms Wait-for-Me hold: still on step 0 at 450 ms, advances cleanly past 650 ms!
        self.assertAlmostEqual(WAIT_FOR_ME_HOLD_S, 0.65)
        s_mid1 = session.update(_state_for("VI", "Minor"), now_s=0.32)
        s_mid2 = session.update(_state_for("VI", "Minor"), now_s=0.54)
        self.assertTrue(s_mid1.is_matching)
        self.assertTrue(s_mid2.is_matching)
        self.assertEqual(s_mid2.step_index, 0)
        self.assertGreater(s_mid2.progress, 0.50)

        s_adv = session.update(_state_for("VI", "Minor"), now_s=0.78)
        self.assertEqual(s_adv.step_index, 1)
        self.assertEqual(s_adv.current_step.symbol, "Bb")

        # Switch to Tempo mode and cycle speed (100% -> 125% -> 50% -> 75%)
        session.set_mode("Tempo", now_s=1.0)
        self.assertEqual(session.cycle_tempo_speed(), 1.25)
        # At 78 * 1.25 = 98 BPM, 4 beats = ~2.45 s; step across in <=0.25s dt ticks
        t = 1.0
        for _ in range(12):
            t += 0.22
            t_snap = session.update(_state_for(None), now_s=t)
        self.assertGreaterEqual(t_snap.step_index, 2)

    def test_chordpro_importer_strips_all_lyrics_and_parses_voicings(self) -> None:
        sample_chordpro = """
        {title: Custom Pop Progression}
        {artist: Studio Test}
        {key: C}
        {tempo: 96}
        {start_of_verse}
        [Am]Secret lyric words that must never be saved [G/B]walking bass line
        [Fmaj7]More sung words here [E7]turnaround tension [Bdim7]leading tone
        """
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            spec = import_chordpro_text(sample_chordpro, songs_dir=tmp_dir)
            self.assertEqual(spec.title, "Custom Pop Progression")
            self.assertEqual(spec.key, "C")
            self.assertEqual(spec.bpm, 96)
            self.assertEqual(len(spec.steps), 5)

            symbols = [st.symbol for st in spec.steps]
            voicings = [st.voicing for st in spec.steps]
            self.assertEqual(symbols, ["Am", "G/B", "Fmaj7", "E7", "Bdim7"])
            self.assertEqual(
                voicings,
                ["Root", "1st Inv", "7th", "Dom7/Dim7", "Dom7/Dim7"],
            )

            assert spec.source_path is not None
            saved_text = spec.source_path.read_text(encoding="utf-8")
            self.assertNotIn("Secret lyric", saved_text)
            self.assertNotIn("walking bass", saved_text)
            self.assertNotIn("More sung words", saved_text)

    def test_chord_recorder_quantizes_and_saves_numbered_takes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rec = ChordRecorder()
            rec.start()
            self.assertTrue(rec.recording)

            rec.observe_chord(
                symbol="Dm",
                degree="VI",
                quality="Minor",
                voicing="Root",
                octave_shift=0,
                now_s=0.0,
            )
            rec.observe_chord(
                symbol="Dm",
                degree="VI",
                quality="Minor",
                voicing="Root",
                octave_shift=0,
                now_s=1.8,
            )
            rec.observe_chord(
                symbol="Bb",
                degree="IV",
                quality="Major",
                voicing="Root",
                octave_shift=0,
                now_s=1.85,
            )
            rec.observe_chord(
                symbol="Bb",
                degree="IV",
                quality="Major",
                voicing="Root",
                octave_shift=0,
                now_s=3.6,
            )

            saved = rec.stop_and_save(
                now_s=3.7,
                key_name="F",
                preset_name="Clean Guitar",
                bpm=80,
                songs_dir=tmp_dir,
            )
            self.assertFalse(rec.recording)
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertEqual(saved.id, "my_take_001")
            self.assertEqual([st.symbol for st in saved.steps], ["Dm", "Bb"])
            self.assertEqual(saved.groove, "pop_strum")
            self.assertTrue((tmp_dir / "my_take_001.json").is_file())

    def test_universal_groove_engine_and_smart_song_defaults(self) -> None:
        songs = {s.id: s for s in discover_songs(REPO_ROOT / "songs")}
        self.assertEqual(songs["01_complicated_tutorial"].groove, "pop_strum")
        self.assertEqual(songs["03_when_youre_gone"].groove, "ballad_arp")
        self.assertEqual(songs["09_canon_in_d"].groove, "classic_arp")
        canon_steps = songs["09_canon_in_d"].steps
        self.assertEqual(
            [st.symbol for st in canon_steps],
            ["D", "A/C#", "Bm", "F#m/A", "G", "D/F#", "G", "A"],
        )
        self.assertEqual(canon_steps[1].slash_bass_pc, parse_key_index("C#"))
        self.assertEqual(canon_steps[3].slash_bass_pc, parse_key_index("A"))
        self.assertEqual(canon_steps[5].slash_bass_pc, parse_key_index("F#"))

        # Smart groove auto-assignment on ChordPro imports (<=78 BPM -> ballad_arp, >78 BPM -> pop_strum)
        self.assertEqual(default_groove_for_bpm(72), "ballad_arp")
        self.assertEqual(default_groove_for_bpm(92), "pop_strum")
        with tempfile.TemporaryDirectory() as tmp:
            slow_spec = import_chordpro_text(
                "{title: Slow Ballad}\n{tempo: 70}\n[C] [Am] [F] [G]",
                songs_dir=Path(tmp),
            )
            fast_spec = import_chordpro_text(
                "{title: Upbeat Acoustic}\n{tempo: 98}\n[G] [D] [Em] [C]",
                songs_dir=Path(tmp),
            )
            self.assertEqual(slow_spec.groove, "ballad_arp")
            self.assertEqual(fast_spec.groove, "pop_strum")

        # Smart preset defaults: sustained presets -> sustain, E.Piano -> ballad_arp, Clean Guitar -> pop_strum
        self.assertEqual(default_groove_for_preset(0), "sustain")
        self.assertEqual(default_groove_for_preset(1), "ballad_arp")
        self.assertEqual(default_groove_for_preset(2), "pop_strum")
        self.assertEqual(default_groove_for_preset(3), "sustain")
        self.assertEqual(default_groove_for_preset(4), "sustain")
        self.assertEqual(default_groove_for_preset(5), "sustain")
        self.assertEqual(default_groove_for_preset(6), "sustain")

        # 5-mode universal cycle: sustain -> synth_pulse -> pop_strum -> ballad_arp -> classic_arp -> sustain
        g = cycle_groove_kind("sustain")
        self.assertEqual(g, "synth_pulse")
        self.assertEqual(format_groove_hud_label(g), "Groove: Synth Pulse")
        g = cycle_groove_kind(g)
        self.assertEqual(g, "pop_strum")
        self.assertEqual(format_groove_hud_label(g), "Groove: Pop Strum")
        g = cycle_groove_kind(g)
        self.assertEqual(g, "ballad_arp")
        g = cycle_groove_kind(g)
        self.assertEqual(g, "classic_arp")
        self.assertEqual(cycle_groove_kind(g), "sustain")
        # Legacy JSON value "off" migrates cleanly to "sustain" during schema parsing
        legacy_song = parse_song_dict(
            {
                "id": "legacy_test",
                "title": "Legacy",
                "artist": "Test",
                "difficulty": "Easy",
                "recommended_preset": "Warm Synth",
                "key": "C",
                "bpm": 82,
                "beats_per_bar": 4,
                "groove": "off",
                "steps": [
                    {
                        "section": "Verse",
                        "symbol": "C",
                        "degree": 1,
                        "quality": "Major",
                        "voicing": "Root",
                        "octave": 0,
                        "beats": 4,
                    }
                ],
            }
        )
        self.assertEqual(legacy_song.groove, "sustain")

        # Exercise GrooveEngine across Free Play (including Synth Pulse) & Canon in D + clean mute stop
        fake = FakeOscSender()
        bridge = SynthOscBridge(sender=fake)
        ge = GrooveEngine()
        chord_d = (50, 62, 66, 69)

        # 0. Synth Pulse: continuous rhythmic 8th-note gated chord pulses while held + beat-1 resync on change
        for i in range(18):
            ge.tick(
                midi_notes=chord_d,
                mode="synth_pulse",
                bpm=120,
                now_s=i * 0.12,
                osc_bridge=bridge,
            )
        pulse_msgs = [m for m in fake.messages if m[0] == "/synth/arp_note"]
        # At 120 BPM (0.25s 8th-note slots) across 2.04s => 9 slots x 4 notes = 36 gated pulses!
        self.assertGreaterEqual(len(pulse_msgs), 24)
        # Immediate chord change resyncs to beat 1 cleanly firing the new chord's notes immediately
        fake.messages.clear()
        ge.tick(
            midi_notes=(48, 60, 64, 67),
            mode="synth_pulse",
            bpm=120,
            now_s=2.25,
            osc_bridge=bridge,
        )
        resync_notes = [m[1][0] for m in fake.messages if m[0] == "/synth/arp_note"]  # type: ignore[index]
        self.assertEqual(resync_notes, [48, 60, 64, 67])

        # 1. Pop Strum: sends initial chord then Down/Up /synth/strum accents across a bar
        fake.messages.clear()
        for i in range(25):
            ge.tick(
                midi_notes=chord_d,
                mode="pop_strum",
                bpm=120,
                now_s=3.0 + i * 0.10,
                osc_bridge=bridge,
            )
        strum_msgs = [m for m in fake.messages if m[0] == "/synth/strum"]
        self.assertGreaterEqual(len(strum_msgs), 5)
        directions = {m[1][1] for m in strum_msgs}  # type: ignore[index]
        self.assertEqual(directions, {1, -1})

        # 2. Ballad Arp: releases static block chord and steps bass -> 5th -> root -> 3rd
        fake.messages.clear()
        for i in range(6):
            ge.tick(
                midi_notes=(48, 60, 64, 67),
                mode="ballad_arp",
                bpm=100,
                now_s=6.0 + i * 0.31,
                osc_bridge=bridge,
            )
        arp_notes = [m[1][0] for m in fake.messages if m[0] == "/synth/arp_note"]  # type: ignore[index]
        self.assertEqual(arp_notes[:4], [48, 67, 60, 64])

        # 3. Classic Arp + Canon in D companion motif (Channel 2 flag = 1)
        fake.messages.clear()
        for i in range(4):
            ge.tick(
                midi_notes=chord_d,
                mode="classic_arp",
                bpm=72,
                now_s=9.0 + i * 0.43,
                osc_bridge=bridge,
                canon_motif_step=0,
                key_index=parse_key_index("D"),
            )
        companion_hits = [
            m for m in fake.messages if m[0] == "/synth/arp_note" and m[1][3] == 1  # type: ignore[index]
        ]
        self.assertGreaterEqual(len(companion_hits), 1)
        self.assertEqual(companion_hits[0][1][0], 78)  # F#5 public-domain Canon opening!  # type: ignore[index]

        # 4. Mute stops immediately with /synth/chord [] and emits zero stray notes afterward
        fake.messages.clear()
        ge.tick(midi_notes=(), mode="classic_arp", bpm=72, now_s=11.0, osc_bridge=bridge)
        self.assertEqual(fake.messages, [("/synth/chord", [])])
        ge.tick(midi_notes=(), mode="classic_arp", bpm=72, now_s=11.5, osc_bridge=bridge)
        self.assertEqual(fake.messages, [("/synth/chord", [])])


if __name__ == "__main__":
    unittest.main()
