"""Unit tests for the built-in Live Chord Looper (`vision/looper.py`) + Theremin overdub."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tests.test_harmony import FakeOscSender  # noqa: E402
from vision.harmony import SynthOscBridge  # noqa: E402
from vision.looper import MAX_LOOP_DURATION_S, LiveChordLooper  # noqa: E402
from vision.songbook import GrooveEngine, discover_songs  # noqa: E402


class LiveChordLooperTests(unittest.TestCase):
    def test_one_button_cycle_arms_starts_on_first_chord_loops_pauses_and_clears(self) -> None:
        looper = LiveChordLooper()
        self.assertEqual(looper.phase, "idle")

        # 1. Idle -> Armed (ignores silence before first chord!)
        self.assertEqual(looper.press_toggle(now_s=1.0), "armed")
        looper.observe_live_chord(
            midi_notes=(),
            chord_symbol="Mute",
            degree=None,
            quality="Major",
            voicing="Root",
            octave_shift=0,
            now_s=1.5,
        )
        self.assertEqual(looper.phase, "armed")

        # 2. First non-empty chord starts recording cleanly!
        c_notes = (48, 60, 64, 67)
        g_notes = (55, 62, 67, 71)
        am_notes = (57, 60, 64, 69)
        looper.observe_live_chord(
            midi_notes=c_notes,
            chord_symbol="C",
            degree="I",
            quality="Major",
            voicing="Root",
            octave_shift=0,
            now_s=2.0,
        )
        self.assertEqual(looper.phase, "recording")

        looper.observe_live_chord(
            midi_notes=g_notes,
            chord_symbol="G",
            degree="V",
            quality="Major",
            voicing="Root",
            octave_shift=0,
            now_s=3.0,
        )
        looper.observe_live_chord(
            midi_notes=am_notes,
            chord_symbol="Am",
            degree="VI",
            quality="Minor",
            voicing="Root",
            octave_shift=0,
            now_s=4.0,
        )

        # 3. Second press closes 3.0 s loop and begins seamless playback immediately!
        self.assertEqual(looper.press_toggle(now_s=5.0), "playing")
        s_play = looper.tick(5.0)
        self.assertEqual(s_play.phase, "playing")
        self.assertAlmostEqual(s_play.duration_s, 3.0, places=3)
        self.assertEqual(s_play.active_midi_notes, c_notes)
        self.assertEqual(s_play.active_symbol, "C")

        # Verify seamless wraparound across cycle 1 and cycle 2
        self.assertEqual(looper.tick(5.2).active_midi_notes, c_notes)
        self.assertEqual(looper.tick(6.2).active_midi_notes, g_notes)
        self.assertEqual(looper.tick(7.2).active_midi_notes, am_notes)
        wrap = looper.tick(8.1)  # 3.1 s elapsed -> 0.1 s into loop -> back to C!
        self.assertEqual(wrap.active_midi_notes, c_notes)
        self.assertEqual(wrap.active_symbol, "C")

        # 4. Third press pauses cleanly (zero notes), fourth press resumes cleanly!
        self.assertEqual(looper.press_toggle(now_s=8.5), "paused")
        s_pause = looper.tick(8.5)
        self.assertEqual(s_pause.phase, "paused")
        self.assertEqual(s_pause.active_midi_notes, ())
        self.assertEqual(looper.press_toggle(now_s=9.0), "playing")
        s_resume = looper.tick(9.0)
        self.assertEqual(s_resume.phase, "playing")
        self.assertEqual(s_resume.active_midi_notes, c_notes)

        # 5. Clear resets to idle
        looper.clear()
        self.assertEqual(looper.phase, "idle")
        self.assertFalse(looper.has_loop)

    def test_max_duration_cap_and_save_as_song_atomic_roundtrip(self) -> None:
        looper = LiveChordLooper()
        looper.press_toggle(0.0)
        looper.observe_live_chord(
            midi_notes=(57, 60, 64, 69),
            chord_symbol="Am",
            degree="VI",
            quality="Minor",
            voicing="Root",
            octave_shift=0,
            now_s=1.0,
        )
        looper.observe_live_chord(
            midi_notes=(53, 60, 65, 69),
            chord_symbol="F",
            degree="IV",
            quality="Major",
            voicing="Root",
            octave_shift=0,
            now_s=3.0,
        )
        # Advancing past MAX_LOOP_DURATION_S (32 s) auto-closes recording cleanly into playback!
        snap = looper.tick(1.0 + MAX_LOOP_DURATION_S + 0.5)
        self.assertEqual(snap.phase, "playing")
        self.assertLessEqual(snap.duration_s, MAX_LOOP_DURATION_S + 1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            saved = looper.save_as_song(
                key_name="C",
                preset_name="Warm Synth",
                bpm=86,
                groove="synth_pulse",
                songs_dir=tmp_dir,
            )
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertEqual(saved.id, "my_loop_001")
            self.assertEqual([st.symbol for st in saved.steps], ["Am", "F"])
            self.assertEqual(saved.groove, "synth_pulse")
            reloaded = discover_songs(tmp_dir)
            self.assertEqual(len(reloaded), 1)
            self.assertEqual(reloaded[0].id, "my_loop_001")

    def test_theremin_overdub_coexists_with_playing_chord_loop(self) -> None:
        looper = LiveChordLooper()
        looper.press_toggle(0.0)
        looper.observe_live_chord(
            midi_notes=(48, 60, 64, 67),
            chord_symbol="C",
            degree="I",
            quality="Major",
            voicing="Root",
            octave_shift=0,
            now_s=0.0,
        )
        looper.observe_live_chord(
            midi_notes=(57, 60, 64, 69),
            chord_symbol="Am",
            degree="VI",
            quality="Minor",
            voicing="Root",
            octave_shift=0,
            now_s=1.0,
        )
        looper.press_toggle(2.0)
        self.assertEqual(looper.phase, "playing")

        fake = FakeOscSender()
        bridge = SynthOscBridge(sender=fake)
        ge = GrooveEngine()

        # Simulate Theremin overdub: loop ticks chords + Synth Pulse while Theremin plays lead melody!
        lead_notes = (72, 74, 76, 79, 81, 84)
        for i, ln in enumerate(lead_notes):
            t_s = 2.0 + i * 0.25
            snap = looper.tick(t_s)
            self.assertEqual(snap.phase, "playing")
            ge.tick(
                midi_notes=snap.active_midi_notes,
                mode="synth_pulse",
                bpm=120,
                now_s=t_s,
                osc_bridge=bridge,
            )
            bridge.send_lead_note(ln)
            bridge.update_lead_controls(
                pitch_bend=0.0, expression=0.85, vibrato=0.15, now_s=t_s
            )

        pulse_msgs = [m for m in fake.messages if m[0] == "/synth/arp_note"]
        lead_msgs = [m for m in fake.messages if m[0] == "/synth/lead_note"]
        self.assertGreaterEqual(len(pulse_msgs), 20)
        self.assertEqual([m[1] for m in lead_msgs], list(lead_notes))
        # Ensure chord loop never sent empty mute while actively looping underneath Theremin!
        mute_msgs = [m for m in fake.messages if m[0] == "/synth/chord" and len(m[1]) == 0]  # type: ignore[arg-type]
        self.assertEqual(mute_msgs, [])


if __name__ == "__main__":
    unittest.main()
