"""Built-In Live Chord Looper with Theremin Overdub & Atomic Song Persistence.

Simple 1-button cycle (`l` key or `Loop` HUD pill):
  1. `idle` -> `armed`: waits for the very first held chord (zero dead air at loop start).
  2. `armed` -> `recording`: triggered automatically on the first chord; captures timestamped
     chord changes, voicings, accidental shifts, and mutes up to `32.0 s` / `256` events.
  3. `recording` -> `playing`: closes loop cleanly and immediately replays continuously,
     driving `GrooveEngine` even after switching to `Theremin` mode (`t`) for live soloing!
  4. `playing` <-> `paused`: toggles playback cleanly (`Shift+L` or `×` clears & silences).
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Literal

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision.gestures import ChordQuality, ScaleDegree, VoicingKind, clamp_unit  # noqa: E402
from vision.harmony import PRESET_NAMES  # noqa: E402
from vision.songbook import (  # noqa: E402
    ROMAN_TO_DEGREE_INT,
    GrooveKind,
    SongSpec,
    _VOICING_INTERNAL_TO_SCHEMA,
    _atomic_write_json,
    default_groove_for_bpm,
    load_song_file,
    resolve_songs_dir,
)

# Explicit upper bounds (TigerStyle)
MAX_LOOP_DURATION_S: float = 32.0
MIN_LOOP_DURATION_S: float = 0.25
MAX_LOOP_EVENTS: int = 256

LooperPhase = Literal["idle", "armed", "recording", "playing", "paused"]


@dataclass(frozen=True)
class LoopEvent:
    time_s: float
    midi_notes: tuple[int, ...]
    chord_symbol: str
    degree: ScaleDegree | None
    quality: ChordQuality
    voicing: VoicingKind
    octave_shift: int
    accidental_shift: int = 0


@dataclass(frozen=True)
class LooperSnapshot:
    phase: LooperPhase
    duration_s: float
    progress: float  # 0.0..=1.0 playhead (playing/paused) or fill ratio (recording)
    active_midi_notes: tuple[int, ...]
    active_symbol: str
    event_count: int


class LiveChordLooper:
    """Deterministic timestamped live chord looper supporting background Theremin overdubs."""

    def __init__(self) -> None:
        self._phase: LooperPhase = "idle"
        self._events: list[LoopEvent] = []
        self._event_times: list[float] = []
        self._rec_start_s: float = 0.0
        self._loop_duration_s: float = 0.0
        self._play_anchor_s: float = 0.0
        self._paused_pos_s: float = 0.0

    @property
    def phase(self) -> LooperPhase:
        return self._phase

    @property
    def has_loop(self) -> bool:
        return len(self._events) > 0 and self._loop_duration_s >= MIN_LOOP_DURATION_S

    @property
    def is_playing(self) -> bool:
        return self._phase == "playing"

    def press_toggle(self, now_s: float) -> LooperPhase:
        """Advance the 1-button loop cycle cleanly (`idle -> armed`, `recording -> playing`, `playing <-> paused`)."""
        assert math.isfinite(now_s)
        if self._phase == "idle":
            self._events.clear()
            self._event_times.clear()
            self._loop_duration_s = 0.0
            self._phase = "armed"
        elif self._phase == "armed":
            self._phase = "idle"
        elif self._phase == "recording":
            self._close_recording_into_playback(now_s)
        elif self._phase == "playing":
            if self._loop_duration_s > 0.0:
                self._paused_pos_s = (now_s - self._play_anchor_s) % self._loop_duration_s
            else:
                self._paused_pos_s = 0.0
            self._phase = "paused"
        elif self._phase == "paused":
            self._play_anchor_s = now_s - self._paused_pos_s
            self._phase = "playing"
        return self._phase

    def clear(self) -> None:
        """Stop playback, wipe recorded loop events, and return to `idle`."""
        self._phase = "idle"
        self._events.clear()
        self._event_times.clear()
        self._rec_start_s = 0.0
        self._loop_duration_s = 0.0
        self._play_anchor_s = 0.0
        self._paused_pos_s = 0.0

    def _close_recording_into_playback(self, now_s: float) -> None:
        if not self._events:
            self._phase = "idle"
            return
        dur = max(MIN_LOOP_DURATION_S, min(MAX_LOOP_DURATION_S, now_s - self._rec_start_s))
        self._loop_duration_s = dur
        self._play_anchor_s = now_s
        self._paused_pos_s = 0.0
        self._phase = "playing"

    def observe_live_chord(
        self,
        *,
        midi_notes: tuple[int, ...],
        chord_symbol: str,
        degree: ScaleDegree | None,
        quality: ChordQuality,
        voicing: VoicingKind,
        octave_shift: int,
        accidental_shift: int = 0,
        now_s: float,
    ) -> None:
        """Record live chord events when `armed` (starts on 1st chord) or `recording`."""
        assert math.isfinite(now_s)
        if self._phase == "armed":
            if len(midi_notes) == 0:
                return
            self._phase = "recording"
            self._rec_start_s = now_s
            ev = LoopEvent(
                time_s=0.0,
                midi_notes=midi_notes,
                chord_symbol=chord_symbol,
                degree=degree,
                quality=quality,
                voicing=voicing,
                octave_shift=octave_shift,
                accidental_shift=accidental_shift,
            )
            self._events = [ev]
            self._event_times = [0.0]
            return

        if self._phase != "recording":
            return

        elapsed = max(0.0, now_s - self._rec_start_s)
        if elapsed >= MAX_LOOP_DURATION_S:
            self._close_recording_into_playback(self._rec_start_s + MAX_LOOP_DURATION_S)
            return

        if not self._events or self._events[-1].midi_notes != midi_notes:
            if len(self._events) < MAX_LOOP_EVENTS:
                ev = LoopEvent(
                    time_s=elapsed,
                    midi_notes=midi_notes,
                    chord_symbol=chord_symbol if midi_notes else "Mute",
                    degree=degree if midi_notes else None,
                    quality=quality,
                    voicing=voicing,
                    octave_shift=octave_shift,
                    accidental_shift=accidental_shift if midi_notes else 0,
                )
                self._events.append(ev)
                self._event_times.append(elapsed)

    def tick(self, now_s: float) -> LooperSnapshot:
        """Evaluate current loop playhead and return active looped chord snapshot."""
        assert math.isfinite(now_s)
        if self._phase == "idle":
            return LooperSnapshot("idle", 0.0, 0.0, (), "", 0)

        if self._phase == "armed":
            return LooperSnapshot("armed", 0.0, 0.0, (), "Wait 1st chord", 0)

        if self._phase == "recording":
            elapsed = max(0.0, now_s - self._rec_start_s)
            if elapsed >= MAX_LOOP_DURATION_S:
                self._close_recording_into_playback(self._rec_start_s + MAX_LOOP_DURATION_S)
            else:
                last = self._events[-1] if self._events else None
                return LooperSnapshot(
                    phase="recording",
                    duration_s=elapsed,
                    progress=clamp_unit(elapsed / MAX_LOOP_DURATION_S),
                    active_midi_notes=last.midi_notes if last is not None else (),
                    active_symbol=last.chord_symbol if last is not None else "",
                    event_count=len(self._events),
                )

        if self._phase == "paused":
            prog = (
                clamp_unit(self._paused_pos_s / self._loop_duration_s)
                if self._loop_duration_s > 0.0
                else 0.0
            )
            return LooperSnapshot(
                phase="paused",
                duration_s=self._loop_duration_s,
                progress=prog,
                active_midi_notes=(),
                active_symbol="Paused",
                event_count=len(self._events),
            )

        # Playing
        assert self._phase == "playing"
        if not self._events or self._loop_duration_s <= 0.0:
            self._phase = "idle"
            return LooperSnapshot("idle", 0.0, 0.0, (), "", 0)

        pos_s = max(0.0, (now_s - self._play_anchor_s) % self._loop_duration_s)
        idx = max(0, bisect_right(self._event_times, pos_s) - 1)
        active_ev = self._events[idx]
        return LooperSnapshot(
            phase="playing",
            duration_s=self._loop_duration_s,
            progress=clamp_unit(pos_s / self._loop_duration_s),
            active_midi_notes=active_ev.midi_notes,
            active_symbol=active_ev.chord_symbol,
            event_count=len(self._events),
        )

    def save_as_song(
        self,
        *,
        key_name: str,
        preset_name: str,
        bpm: int = 82,
        groove: GrooveKind | None = None,
        songs_dir: Path | None = None,
    ) -> SongSpec | None:
        """Persist the recorded loop atomically as `songs/my_loop_NNN.json`."""
        if not self.has_loop:
            return None

        step_dicts: list[dict[str, object]] = []
        for idx, ev in enumerate(self._events):
            if ev.degree is None or not ev.midi_notes:
                continue
            next_t = (
                self._events[idx + 1].time_s
                if idx + 1 < len(self._events)
                else self._loop_duration_s
            )
            dur_s = max(0.25, next_t - ev.time_s)
            raw_beats = round(dur_s * (bpm / 60.0))
            beats = max(1, min(16, raw_beats if raw_beats > 0 else 2))
            step_dicts.append(
                {
                    "section": "Loop",
                    "symbol": ev.chord_symbol,
                    "degree": ROMAN_TO_DEGREE_INT[ev.degree],
                    "quality": "major" if ev.quality == "Major" else "minor",
                    "voicing": _VOICING_INTERNAL_TO_SCHEMA[ev.voicing],
                    "octave": ev.octave_shift,
                    "beats": beats,
                }
            )

        if not step_dicts:
            return None

        target_dir = resolve_songs_dir(songs_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        loop_num = 1
        dest_path = target_dir / "my_loop_001.json"
        for n in range(1, 1000):
            cand = target_dir / f"my_loop_{n:03d}.json"
            if not cand.exists():
                loop_num = n
                dest_path = cand
                break

        saved_groove: GrooveKind = (
            groove
            if (groove is not None and groove != "sustain")
            else default_groove_for_bpm(bpm)
        )
        payload: dict[str, object] = {
            "id": f"my_loop_{loop_num:03d}",
            "title": f"My Loop #{loop_num:03d}",
            "artist": "Conduct Live Looper",
            "difficulty": "Easy",
            "recommended_preset": preset_name if preset_name in PRESET_NAMES else "Warm Synth",
            "groove": saved_groove,
            "key": key_name,
            "bpm": max(30, min(260, bpm)),
            "beats_per_bar": 4,
            "steps": step_dicts,
        }
        _atomic_write_json(dest_path, payload)
        return load_song_file(dest_path)
