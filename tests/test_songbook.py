"""Unit tests for Phase 8 Songbook, Avril Lavigne Tutorial, ChordPro Importer & Hand Recorder."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from vision.gestures import StabilizedGestureState  # noqa: E402
from vision.songbook import (  # noqa: E402
    ChordRecorder,
    PracticeSession,
    discover_songs,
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

        # Hold matching VI (Dm) across >= 250 ms -> advances automatically to step 1 (IV - Bb)!
        s_mid = session.update(_state_for("VI", "Minor"), now_s=0.25)
        self.assertTrue(s_mid.is_matching)
        self.assertEqual(s_mid.step_index, 0)

        s_adv = session.update(_state_for("VI", "Minor"), now_s=0.40)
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
            self.assertTrue((tmp_dir / "my_take_001.json").is_file())


if __name__ == "__main__":
    unittest.main()
