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
from vision.harmony import build_voiced_chord, parse_key_index  # noqa: E402
from vision.hud import (  # noqa: E402
    GestureSynthHud,
    HudUiState,
    decode_vis_wave_datagram,
)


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
            ui=ui,
            now_s=1.0,
        )

        action_ids = {hb.action_id for hb in hitboxes}
        for expected_id in (
            "key_prev",
            "key_next",
            "toggle_mode",
            "toggle_diatonic",
            "vol_down",
            "toggle_vol",
            "vol_up",
            "toggle_flt",
            "toggle_guide",
            "dismiss_guide",
            "preset_0",
            "preset_1",
            "preset_2",
            "preset_6",
        ):
            self.assertIn(expected_id, action_ids)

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


if __name__ == "__main__":
    unittest.main()
