"""Unit tests for Phase 5 HUD renderer (`vision/hud.py`) and launcher (`run.py`)."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import unittest

import numpy as np
from pythonosc.osc_message_builder import OscMessageBuilder
from pythonosc.osc_packet import OscPacket

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import run as launcher  # noqa: E402
from tests.test_gestures import build_synthetic_hand  # noqa: E402
from vision.gestures import StabilizedGestureState  # noqa: E402
from vision.harmony import (  # noqa: E402
    build_voiced_chord,
    compute_theremin_state,
    parse_key_index,
)
from vision.hud import (  # noqa: E402
    GestureSynthHud,
    HudUiState,
    decode_vis_wave_datagram,
)
from vision.songbook import PracticeSession, discover_songs  # noqa: E402


class HudAndLauncherTests(unittest.TestCase):
    def test_vis_wave_fast_decoder_roundtrips_128_floats(self) -> None:
        builder = OscMessageBuilder(address="/vis/wave")
        expected = np.sin(np.linspace(0.0, 6.28, num=128, dtype=np.float32)) * 0.65
        for val in expected:
            builder.add_arg(float(val), arg_type="f")
        wire = builder.build().dgram

        decoded = decode_vis_wave_datagram(wire)
        self.assertIsNotNone(decoded)
        assert decoded is not None
        self.assertEqual(decoded.shape, (128,))
        np.testing.assert_allclose(decoded, expected, atol=1e-5)

        self.assertIsNone(decode_vis_wave_datagram(b"invalid-packet"))

    def test_hud_renders_hitboxes_waveform_and_cached_sprites_quickly(self) -> None:
        hud = GestureSynthHud(width=1280, height=720)
        ui = HudUiState(show_guide=True, preset_banner_until=5.0)

        left_lms = build_synthetic_hand(
            center_x=0.28, index=True, middle=True, ring=True, tilt_deg=12.0
        )
        right_lms = build_synthetic_hand(
            center_x=0.72, thumb=True, index=True, middle=True, thumb_side=-1.0
        )
        voiced = build_voiced_chord(
            key_index=parse_key_index("C"),
            degree="III",
            quality="Major",
            voicing="1st Inv",
            octave_shift=-1,
        )
        state = StabilizedGestureState(
            degree="III",
            quality="Major",
            voicing="1st Inv",
            octave_shift=-1,
            volume=0.95,
            filter_cutoff=0.72,
            left_present=True,
            right_present=True,
            in_grace_period=False,
        )
        wave = np.sin(np.linspace(0.0, 12.0, num=128, dtype=np.float32)) * 0.55

        # Warm cache on frame 1
        canvas = np.full((720, 1280, 3), 48, dtype=np.uint8)
        hitboxes = hud.render_frame(
            canvas,
            hand_landmarks_by_side={"Left": left_lms, "Right": right_lms},
            state=state,
            voiced=voiced,
            wave_samples=wave,
            preset_index=0,
            left_hand_only=False,
            diatonic_lock=True,
            vol_dynamic=False,
            flt_dynamic=True,
            groove_label="Groove: Pop Strum",
            groove_active=True,
            free_play_bpm=82,
            ui=ui,
            now_s=1.0,
        )

        action_ids = {hb.action_id for hb in hitboxes}
        for expected_id in (
            "key_prev",
            "key_next",
            "toggle_play_mode",
            "toggle_mode",
            "toggle_diatonic",
            "vol_down",
            "toggle_vol",
            "vol_up",
            "toggle_flt",
            "toggle_songs",
            "toggle_rec",
            "cycle_groove",
            "bpm_down",
            "bpm_up",
            "toggle_sf2_menu",
            "cycle_midi",
            "toggle_local_audio",
            "toggle_guide",
            "start_tutorial",
            "dismiss_guide",
            "preset_0",
            "preset_1",
            "preset_2",
            "preset_6",
        ):
            self.assertIn(expected_id, action_ids)

        # Verify Theremin mode HUD renders right-edge pitch rail + toggle_theremin_snap pill cleanly
        t_state = compute_theremin_state(
            key_index=parse_key_index("F"),
            pitch_norm=0.58,
            expression=0.82,
            vibrato=0.15,
            active=True,
            scale_snap=True,
        )
        t_canvas = np.full((720, 1280, 3), 32, dtype=np.uint8)
        t_hitboxes = hud.render_frame(
            t_canvas,
            hand_landmarks_by_side={"Left": left_lms, "Right": right_lms},
            state=state,
            voiced=voiced,
            wave_samples=wave,
            preset_index=0,
            play_mode="Theremin",
            theremin_state=t_state,
            ui=HudUiState(show_guide=False),
            now_s=2.0,
        )
        self.assertIn("toggle_theremin_snap", {hb.action_id for hb in t_hitboxes})

        # Verify Practice Strip + Songbook Drawer render cleanly
        songs = discover_songs()
        prac = PracticeSession(songs[0], now_s=1.0).update(state, now_s=1.1)
        p_canvas = np.full((720, 1280, 3), 32, dtype=np.uint8)
        p_hbs = hud.render_frame(
            p_canvas,
            hand_landmarks_by_side={},
            state=state,
            voiced=voiced,
            wave_samples=wave,
            preset_index=2,
            practice=prac,
            songs=songs,
            ui=HudUiState(show_guide=False, show_songbook=False),
            now_s=2.5,
        )
        self.assertIn("toggle_practice_mode", {hb.action_id for hb in p_hbs})
        d_hbs = hud.render_frame(
            p_canvas,
            hand_landmarks_by_side={},
            state=state,
            voiced=voiced,
            wave_samples=wave,
            preset_index=2,
            practice=prac,
            songs=songs,
            ui=HudUiState(show_guide=False, show_songbook=True),
            now_s=2.6,
        )
        self.assertIn("select_song_0", {hb.action_id for hb in d_hbs})
        self.assertIn("import_chordpro", {hb.action_id for hb in d_hbs})

        # Measure steady-state cached render time (guide closed, active chord + wave + 42 dots)
        ui.show_guide = False
        t0 = time.perf_counter()
        for _ in range(5):
            canvas2 = np.full((720, 1280, 3), 48, dtype=np.uint8)
            hud.render_frame(
                canvas2,
                hand_landmarks_by_side={"Left": left_lms, "Right": right_lms},
                state=state,
                voiced=voiced,
                wave_samples=wave,
                preset_index=1,
                left_hand_only=False,
                diatonic_lock=True,
                vol_dynamic=False,
                flt_dynamic=True,
                ui=ui,
                now_s=1.5,
            )
        avg_ms = ((time.perf_counter() - t0) / 5.0) * 1000.0
        # Must easily sustain 60+ FPS (< 16.6 ms; typically ~2..5 ms)
        self.assertLess(avg_ms, 15.0, f"HUD render too slow: {avg_ms:.2f} ms/frame")

    def test_launcher_raw_osc_packets_and_dry_run(self) -> None:
        chord_pkt = OscPacket(launcher.RAW_OSC_EMPTY_CHORD)
        self.assertEqual(chord_pkt.messages[0].message.address, "/synth/chord")
        self.assertEqual(chord_pkt.messages[0].message.params, [])

        panic_pkt = OscPacket(launcher.RAW_OSC_PANIC)
        self.assertEqual(panic_pkt.messages[0].message.address, "/synth/panic")
        self.assertEqual(panic_pkt.messages[0].message.params, [])

        quit_pkt = OscPacket(launcher.RAW_OSC_QUIT)
        self.assertEqual(quit_pkt.messages[0].message.address, "/synth/quit")
        self.assertEqual(quit_pkt.messages[0].message.params, [])

        rc = launcher.main(["--dry-run"])
        self.assertEqual(rc, 0)

    def test_conduct_icon_readme_and_sf2_drawer(self) -> None:
        import tempfile
        from scripts.build_windows import (
            APP_NAME,
            ZIP_FILENAME,
            build_readme_text,
            generate_app_icon,
        )

        self.assertEqual(APP_NAME, "Conduct")
        self.assertEqual(ZIP_FILENAME, "Conduct-Windows-x64.zip")
        readme = build_readme_text()
        self.assertIn("Conduct.exe", readme)
        self.assertIn("Complicated", readme)
        self.assertIn("conduct-error.log", readme)

        with tempfile.TemporaryDirectory() as tmp:
            ico = generate_app_icon(Path(tmp) / "conduct.ico")
            self.assertTrue(ico.is_file())
            self.assertGreater(ico.stat().st_size, 1024)

        hud = GestureSynthHud(width=1280, height=720)
        voiced = build_voiced_chord(
            key_index=parse_key_index("F"),
            degree="VI",
            quality="Minor",
            voicing="Root",
        )
        state = StabilizedGestureState(
            degree="VI",
            quality="Minor",
            voicing="Root",
            octave_shift=0,
            volume=0.75,
            filter_cutoff=0.68,
            left_present=True,
            right_present=False,
            in_grace_period=False,
        )
        canvas = np.full((720, 1280, 3), 32, dtype=np.uint8)
        sf_hbs = hud.render_frame(
            canvas,
            hand_landmarks_by_side={},
            state=state,
            voiced=voiced,
            wave_samples=np.zeros(128, dtype=np.float32),
            preset_index=2,
            soundfonts=[REPO_ROOT / "assets" / "GeneralUser-GS.sf2"],
            active_sf2_path=REPO_ROOT / "assets" / "GeneralUser-GS.sf2",
            ui=HudUiState(show_guide=False, show_sf2_menu=True),
            now_s=1.0,
        )
        sf_ids = {hb.action_id for hb in sf_hbs}
        self.assertIn("browse_sf2", sf_ids)
        self.assertIn("select_sf2_0", sf_ids)


if __name__ == "__main__":
    unittest.main()
