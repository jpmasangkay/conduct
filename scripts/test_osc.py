#!/usr/bin/env python3
"""Phase 2 verification script: Bidirectional OSC chord sender & `/vis/wave` receiver.

Sends a 4-chord C Major progression (`I -> V -> vi -> IV`) plus volume, preset,
and filter sweeps to the Rust audio engine on `127.0.0.1:9000`, while listening
on `127.0.0.1:9001` to verify live `/vis/wave` waveform telemetry packets.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import threading
import time
from typing import Sequence

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import BlockingOSCUDPServer
from pythonosc.udp_client import SimpleUDPClient

LOCALHOST: str = "127.0.0.1"
DEFAULT_OSC_OUT_PORT: int = 9000
DEFAULT_WAVE_IN_PORT: int = 9001

# Explicit upper bounds (TigerStyle)
MAX_CHORD_STEPS: int = 16
MAX_TICKS_PER_CHORD: int = 500
MAX_WAVE_SAMPLES_EXPECTED: int = 256
MIN_WAVE_SAMPLES_EXPECTED: int = 64


@dataclass(frozen=True)
class ChordStep:
    roman: str
    name: str
    notes: tuple[int, ...]
    preset: int
    filter_start: float
    filter_peak: float
    filter_end: float


PROGRESSION: tuple[ChordStep, ...] = (
    ChordStep("I", "C Major", (48, 60, 64, 67, 72), 0, 0.18, 0.90, 0.35),
    ChordStep("V", "G Major", (43, 59, 62, 67, 71), 0, 0.35, 0.98, 0.25),
    ChordStep("vi", "A minor", (45, 60, 64, 69, 72), 1, 0.20, 0.95, 0.30),
    ChordStep("IV", "F Major", (41, 60, 65, 69, 72), 1, 0.30, 1.00, 0.15),
)


class WaveTelemetryCollector:
    """Thread-safe bounded accumulator for `/vis/wave` telemetry verification."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.packet_count: int = 0
        self.last_sample_len: int = 0
        self.invalid_packets: int = 0
        self.max_abs_sample: float = 0.0
        self.latest_rms: float = 0.0

    def handle_wave(self, address: str, *args: object) -> None:
        assert address == "/vis/wave"
        n = len(args)
        if not (MIN_WAVE_SAMPLES_EXPECTED <= n <= MAX_WAVE_SAMPLES_EXPECTED):
            with self._lock:
                self.invalid_packets += 1
            return

        peak = 0.0
        sum_sq = 0.0
        for val in args:
            if not isinstance(val, (float, int)) or not math.isfinite(float(val)):
                with self._lock:
                    self.invalid_packets += 1
                return
            fval = float(val)
            abs_v = abs(fval)
            if abs_v > peak:
                peak = abs_v
            sum_sq += fval * fval

        rms = math.sqrt(sum_sq / n)
        with self._lock:
            self.packet_count += 1
            self.last_sample_len = n
            if peak > self.max_abs_sample:
                self.max_abs_sample = peak
            self.latest_rms = rms

    def snapshot(self) -> tuple[int, int, int, float, float]:
        with self._lock:
            return (
                self.packet_count,
                self.last_sample_len,
                self.invalid_packets,
                self.max_abs_sample,
                self.latest_rms,
            )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trigger a 4-chord OSC progression on 127.0.0.1:9000 and verify /vis/wave on 127.0.0.1:9001."
    )
    parser.add_argument(
        "--osc-port",
        type=int,
        default=DEFAULT_OSC_OUT_PORT,
        help="Target UDP port for Rust audio engine OSC input (default: 9000).",
    )
    parser.add_argument(
        "--wave-port",
        type=int,
        default=DEFAULT_WAVE_IN_PORT,
        help="Local UDP port to listen for /vis/wave telemetry (default: 9001).",
    )
    parser.add_argument(
        "--chord-seconds",
        type=float,
        default=1.5,
        help="Duration of each chord in seconds (default: 1.5).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned OSC messages without opening UDP sockets.",
    )
    return parser.parse_args(argv)


def run_dry_preview(args: argparse.Namespace) -> int:
    print(
        f"[DRY-RUN] Would bind /vis/wave listener on {LOCALHOST}:{args.wave_port} "
        f"and send OSC commands to {LOCALHOST}:{args.osc_port}:"
    )
    for idx, step in enumerate(PROGRESSION, start=1):
        print(
            f"  [{idx}/{len(PROGRESSION)}] /synth/preset {step.preset} | "
            f"/synth/chord {list(step.notes)} ({step.roman}: {step.name}) | "
            f"/synth/filter {step.filter_start:.2f} -> {step.filter_peak:.2f} -> {step.filter_end:.2f}"
        )
    print("  [END] /synth/chord [] -> /synth/panic")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not (1 <= args.osc_port <= 65535 and 1 <= args.wave_port <= 65535):
        raise SystemExit("UDP ports must be within 1..=65535.")
    if not (0.2 <= args.chord_seconds <= 10.0):
        raise SystemExit("--chord-seconds must be within 0.2..=10.0.")

    if args.dry_run:
        return run_dry_preview(args)

    collector = WaveTelemetryCollector()
    dispatcher = Dispatcher()
    dispatcher.map("/vis/wave", collector.handle_wave)

    server = BlockingOSCUDPServer((LOCALHOST, args.wave_port), dispatcher)
    server.timeout = 0.05
    assert server.server_address[0] == LOCALHOST

    stop_event = threading.Event()

    def recv_loop() -> None:
        # Bounded to at most 20,000 poll cycles (~1,000 seconds max lifetime).
        for _ in range(20_000):
            if stop_event.is_set():
                break
            server.handle_request()

    recv_thread = threading.Thread(target=recv_loop, name="wave-listener", daemon=True)
    recv_thread.start()

    client = SimpleUDPClient(LOCALHOST, args.osc_port)
    # Bind sender socket explicitly to 127.0.0.1 ephemeral port (never 0.0.0.0).
    client._sock.bind((LOCALHOST, 0))

    tick_dt = 0.025
    ticks_per_chord = min(MAX_TICKS_PER_CHORD, max(4, int(round(args.chord_seconds / tick_dt))))

    print(
        f"Listening for /vis/wave on {LOCALHOST}:{args.wave_port} | "
        f"Sending OSC chords to {LOCALHOST}:{args.osc_port}"
    )

    start_wall = time.perf_counter()
    current_preset = -1

    try:
        client.send_message("/synth/volume", 0.82)
        prev_pkts = 0

        for idx, step in enumerate(PROGRESSION[:MAX_CHORD_STEPS], start=1):
            if step.preset != current_preset:
                client.send_message("/synth/preset", step.preset)
                current_preset = step.preset

            client.send_message("/synth/chord", list(step.notes))

            for tick in range(ticks_per_chord):
                phase = tick / max(1, ticks_per_chord - 1)
                if phase <= 0.5:
                    u = phase * 2.0
                    w = 0.5 * (1.0 - math.cos(math.pi * u))
                    cutoff = step.filter_start + w * (step.filter_peak - step.filter_start)
                else:
                    u = (phase - 0.5) * 2.0
                    w = 0.5 * (1.0 - math.cos(math.pi * u))
                    cutoff = step.filter_peak + w * (step.filter_end - step.filter_peak)

                client.send_message("/synth/filter", float(cutoff))
                time.sleep(tick_dt)

            total_pkts, sample_len, bad_pkts, max_abs, latest_rms = collector.snapshot()
            delta_pkts = total_pkts - prev_pkts
            prev_pkts = total_pkts
            print(
                f"  [{idx}/{len(PROGRESSION)}] {step.roman:<3} ({step.name:<7}) preset={step.preset} | "
                f"/vis/wave +{delta_pkts:>2} pkts (total={total_pkts:>3}, samples={sample_len}, "
                f"peak={max_abs:.3f}, rms={latest_rms:.3f}, invalid={bad_pkts})"
            )

        # Smooth chord release followed by clean panic reset
        client.send_message("/synth/chord", [])
        time.sleep(0.45)
        client.send_message("/synth/panic", [])
        time.sleep(0.10)
    finally:
        try:
            client.send_message("/synth/panic", [])
        except OSError:
            pass
        stop_event.set()
        recv_thread.join(timeout=1.0)
        server.server_close()
        client._sock.close()

    elapsed = max(1e-3, time.perf_counter() - start_wall)
    total_pkts, sample_len, bad_pkts, max_abs, _ = collector.snapshot()
    pkt_rate_hz = total_pkts / elapsed

    print("\n--- Phase 2 OSC Bridge Summary ---")
    print(f"  Received /vis/wave packets : {total_pkts} ({pkt_rate_hz:.1f} pkt/s)")
    print(f"  Samples per packet         : {sample_len}")
    print(f"  Peak waveform amplitude    : {max_abs:.4f}")
    print(f"  Malformed packets          : {bad_pkts}")

    if total_pkts == 0:
        print(
            "\n[FAIL] Zero /vis/wave packets received on 127.0.0.1:9001. "
            "Ensure `cargo run` is running in Terminal 1 first!"
        )
        return 1
    if bad_pkts > 0 or not (96 <= sample_len <= 128):
        print("\n[FAIL] Waveform packet validation failed.")
        return 1
    if max_abs < 0.005:
        print(
            "\n[FAIL] Waveform packets arrived, but audio amplitude remained near zero."
        )
        return 1

    print("\n[PASS] Bidirectional OSC commands and live waveform telemetry verified!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
