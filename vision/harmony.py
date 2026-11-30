"""Phase 4: Music Theory Chord Builder & Localhost OSC Synth Bridge.

Translates stabilized gesture tuples `(key, degree, quality, voicing, octave_shift)`
into musical MIDI note tuples (with supporting bass notes centered in C2..B5) across
all 12 keys, and streams deduplicated/rate-limited OSC updates to `127.0.0.1:9000`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Protocol, Sequence

from pythonosc.udp_client import SimpleUDPClient

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision.gestures import ChordQuality, ScaleDegree, VoicingKind, clamp_unit

LOCALHOST: str = "127.0.0.1"
DEFAULT_OSC_PORT: int = 9000

# All 12 chromatic keys in circle-of-semitones order (switchable via '[' and ']')
MUSICAL_KEYS: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "Eb",
    "E",
    "F",
    "F#",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)

_KEY_ALIASES: dict[str, int] = {
    "c": 0,
    "c#": 1,
    "db": 1,
    "d": 2,
    "d#": 3,
    "eb": 3,
    "e": 4,
    "f": 5,
    "f#": 6,
    "gb": 6,
    "g": 7,
    "g#": 8,
    "ab": 8,
    "a": 9,
    "a#": 10,
    "bb": 10,
    "b": 11,
}

# Major-scale degree semitone offsets relative to key tonic
DEGREE_SEMITONES: dict[ScaleDegree, int] = {
    "I": 0,
    "II": 2,
    "III": 4,
    "IV": 5,
    "V": 7,
    "VI": 9,
    "VII": 11,
}

# 7 GM presets matching audio-engine/src/engine.rs
PRESET_NAMES: tuple[str, ...] = (
    "Warm Synth",
    "Electric Piano",
    "Clean Guitar",
    "Strings",
    "Bright Synth",
    "Retro Synth",
    "Horns",
)

# Upper-structure intervals (in semitones above chord_root in C4..B4) before bass addition:
#   - Root Triad:    [0, 4, 7] (Major) / [0, 3, 7] (Minor)
#   - 1st Inversion: [4, 7, 12] (Major, root moved +12) / [3, 7, 12] (Minor, root moved +12)
#   - 7th:           [0, 4, 7, 11] (Maj7) / [0, 3, 7, 10] (Min7)
#   - Dom7/Dim7:     [0, 4, 7, 10] (Dom7) / [0, 3, 6, 9] (Dim7)
_UPPER_INTERVALS: dict[tuple[ChordQuality, VoicingKind], tuple[int, ...]] = {
    ("Major", "Root"): (0, 4, 7),
    ("Minor", "Root"): (0, 3, 7),
    ("Major", "1st Inv"): (4, 7, 12),
    ("Minor", "1st Inv"): (3, 7, 12),
    ("Major", "7th"): (0, 4, 7, 11),
    ("Minor", "7th"): (0, 3, 7, 10),
    ("Major", "Dom7/Dim7"): (0, 4, 7, 10),
    ("Minor", "Dom7/Dim7"): (0, 3, 6, 9),
}

BASE_CHORD_ROOT_MIDI: int = 60  # C4; keeps upper voices in C4..B5 and bass in C3..Eb4 (C2..Eb3 with -8ve)
EXPR_MIN_DELTA: float = 0.008
EXPR_MIN_INTERVAL_S: float = 1.0 / 60.0


@dataclass(frozen=True)
class VoicedChord:
    key_name: str
    degree: ScaleDegree | None
    quality: ChordQuality
    voicing: VoicingKind
    octave_shift: int
    midi_notes: tuple[int, ...]
    chord_symbol: str
    subtitle: str


def parse_key_index(key_name: str) -> int:
    """Parse a musical key string (`'C'`..`'B'`, including flat/sharp aliases) into semitone `0..11`."""
    cleaned = key_name.strip().lower()
    if cleaned not in _KEY_ALIASES:
        valid = ", ".join(MUSICAL_KEYS)
        raise ValueError(f"Unknown musical key {key_name!r}. Valid keys: {valid}")
    idx = _KEY_ALIASES[cleaned]
    assert 0 <= idx < 12
    return idx


def step_key_index(current_index: int, delta: int) -> int:
    """Cycle musical key index cleanly modulo 12."""
    assert -12 <= delta <= 12
    nxt = (current_index + delta) % len(MUSICAL_KEYS)
    assert 0 <= nxt < len(MUSICAL_KEYS)
    return nxt


def format_voicing_subtitle(
    quality: ChordQuality, voicing: VoicingKind, octave_shift: int
) -> str:
    """Format the crisp chord subtitle (e.g. `'Major 1st Inv (-8ve)'` or `'Min7'`)."""
    if voicing == "Root":
        base = f"{quality} Triad"
    elif voicing == "1st Inv":
        base = f"{quality} 1st Inv"
    elif voicing == "7th":
        base = "Maj7" if quality == "Major" else "Min7"
    elif voicing == "Dom7/Dim7":
        base = "Dom7" if quality == "Major" else "Dim7"
    else:
        raise ValueError(f"Unsupported voicing: {voicing!r}")

    if octave_shift < 0:
        return f"{base} (-8ve)"
    return base


_SHARP_PC_NAMES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)
_FLAT_MAJOR_ROOTS: frozenset[int] = frozenset({3, 5, 8, 10})  # Eb, F, Ab, Bb
_FLAT_MINOR_ROOTS: frozenset[int] = frozenset({0, 2, 3, 5, 7, 8, 10})  # Cm, Dm, Ebm, Fm, Gm, Abm, Bbm


def _format_chord_symbol(
    root_pc: int, quality: ChordQuality, voicing: VoicingKind
) -> str:
    pc = root_pc % 12
    root_name = MUSICAL_KEYS[pc]
    use_flats = (
        pc in _FLAT_MAJOR_ROOTS if quality == "Major" else pc in _FLAT_MINOR_ROOTS
    )
    bass_table = MUSICAL_KEYS if use_flats else _SHARP_PC_NAMES

    if voicing == "Root":
        return root_name if quality == "Major" else f"{root_name}m"
    if voicing == "1st Inv":
        third_offset = 4 if quality == "Major" else 3
        bass_name = bass_table[(pc + third_offset) % 12]
        qual_suffix = "" if quality == "Major" else "m"
        return f"{root_name}{qual_suffix}/{bass_name}"
    if voicing == "7th":
        return f"{root_name}maj7" if quality == "Major" else f"{root_name}m7"
    if voicing == "Dom7/Dim7":
        return f"{root_name}7" if quality == "Major" else f"{root_name}dim7"
    raise AssertionError(f"Unreachable voicing: {voicing!r}")


def build_voiced_chord(
    *,
    key_index: int,
    degree: ScaleDegree | None,
    quality: ChordQuality,
    voicing: VoicingKind,
    octave_shift: int = 0,
    include_bass: bool = True,
) -> VoicedChord:
    """Build exact sorted MIDI notes (`0..=127`) for `(key, degree, quality, voicing, octave_shift)`."""
    if not (0 <= key_index < len(MUSICAL_KEYS)):
        raise ValueError(f"key_index {key_index} out of bounds 0..11")
    if octave_shift not in (-1, 0):
        raise ValueError(f"octave_shift {octave_shift} must be 0 or -1")

    key_name = MUSICAL_KEYS[key_index]
    subtitle = format_voicing_subtitle(quality, voicing, octave_shift)

    if degree is None:
        return VoicedChord(
            key_name=key_name,
            degree=None,
            quality=quality,
            voicing=voicing,
            octave_shift=octave_shift,
            midi_notes=(),
            chord_symbol="Mute",
            subtitle="Muted",
        )

    if degree not in DEGREE_SEMITONES:
        raise ValueError(f"Invalid scale degree: {degree!r}")

    intervals = _UPPER_INTERVALS.get((quality, voicing))
    if intervals is None:
        raise ValueError(f"Unsupported (quality, voicing): {(quality, voicing)!r}")

    root_pc = (key_index + DEGREE_SEMITONES[degree]) % 12
    chord_root_midi = BASE_CHORD_ROOT_MIDI + root_pc + (octave_shift * 12)

    upper_notes = [chord_root_midi + iv for iv in intervals]
    if include_bass:
        # Place bass 1 octave below the lowest upper voice (preserves true 1st inversion
        # with the 3rd in the bass while giving root-position/7th chords a warm root bass!).
        bass_note = upper_notes[0] - 12
        all_notes = [bass_note, *upper_notes]
    else:
        all_notes = upper_notes

    dedup_sorted = tuple(sorted({n for n in all_notes if 0 <= n <= 127}))
    assert len(dedup_sorted) >= 3, "Active chord must contain at least 3 valid MIDI notes"
    assert all(0 <= n <= 127 for n in dedup_sorted)

    return VoicedChord(
        key_name=key_name,
        degree=degree,
        quality=quality,
        voicing=voicing,
        octave_shift=octave_shift,
        midi_notes=dedup_sorted,
        chord_symbol=_format_chord_symbol(root_pc, quality, voicing),
        subtitle=subtitle,
    )


OscArgPayload = int | float | list[int]


class OscSenderProtocol(Protocol):
    def send_message(self, address: str, value: OscArgPayload) -> None: ...


class SynthOscBridge:
    """Localhost-only OSC transmitter that deduplicates chords and delta/rate-limits expression."""

    def __init__(
        self,
        *,
        host: str = LOCALHOST,
        port: int = DEFAULT_OSC_PORT,
        sender: OscSenderProtocol | None = None,
        expr_min_delta: float = EXPR_MIN_DELTA,
        expr_min_interval_s: float = EXPR_MIN_INTERVAL_S,
    ) -> None:
        if host != LOCALHOST:
            raise ValueError(
                f"Strict safety violation: OSC bridge must target {LOCALHOST}, got {host!r}"
            )
        if not (1 <= port <= 65535):
            raise ValueError(f"UDP port out of bounds: {port}")

        self._owned_client: SimpleUDPClient | None = None
        if sender is not None:
            self._sender: OscSenderProtocol = sender
        else:
            client = SimpleUDPClient(LOCALHOST, port)
            # Bind local ephemeral socket strictly to 127.0.0.1 (never 0.0.0.0)
            client._sock.bind((LOCALHOST, 0))
            self._owned_client = client
            self._sender = client

        self._expr_min_delta = max(0.0, expr_min_delta)
        self._expr_min_interval_s = max(0.0, expr_min_interval_s)

        self._last_notes: tuple[int, ...] | None = None
        self._last_preset: int | None = None
        self._last_volume: float | None = None
        self._last_volume_t: float = -1e9
        self._last_filter: float | None = None
        self._last_filter_t: float = -1e9
        self._closed: bool = False

    @property
    def last_notes(self) -> tuple[int, ...] | None:
        return self._last_notes

    def send_preset(self, preset_index: int) -> bool:
        """Send `/synth/preset` (`0..=6`) only when changed."""
        if not (0 <= preset_index < len(PRESET_NAMES)):
            raise ValueError(
                f"preset_index {preset_index} out of range 0..{len(PRESET_NAMES) - 1}"
            )
        if self._closed or preset_index == self._last_preset:
            return False
        self._sender.send_message("/synth/preset", preset_index)
        self._last_preset = preset_index
        return True

    def send_chord(self, midi_notes: Sequence[int]) -> bool:
        """Send `/synth/chord` only when the active MIDI note tuple actually changes."""
        clean_tuple = tuple(n for n in midi_notes if 0 <= n <= 127)
        if self._closed or clean_tuple == self._last_notes:
            return False
        self._sender.send_message("/synth/chord", list(clean_tuple))
        self._last_notes = clean_tuple
        return True

    def update_expression(
        self,
        *,
        volume: float,
        filter_cutoff: float,
        now_s: float,
    ) -> tuple[bool, bool]:
        """Delta-filter and rate-limit `/synth/volume` and `/synth/filter` updates."""
        if self._closed:
            return (False, False)
        assert math.isfinite(now_s)

        v = clamp_unit(volume)
        f = clamp_unit(filter_cutoff)
        sent_v = False
        sent_f = False

        if self._last_volume is None or (
            abs(v - self._last_volume) >= self._expr_min_delta
            and (now_s - self._last_volume_t) >= self._expr_min_interval_s
        ):
            self._sender.send_message("/synth/volume", float(v))
            self._last_volume = v
            self._last_volume_t = now_s
            sent_v = True

        if self._last_filter is None or (
            abs(f - self._last_filter) >= self._expr_min_delta
            and (now_s - self._last_filter_t) >= self._expr_min_interval_s
        ):
            self._sender.send_message("/synth/filter", float(f))
            self._last_filter = f
            self._last_filter_t = now_s
            sent_f = True

        return (sent_v, sent_f)

    def panic_and_close(self) -> None:
        """Guarantee clean note release + `/synth/panic` and close owned socket on exit."""
        if self._closed:
            return
        try:
            self._sender.send_message("/synth/chord", [])
            self._sender.send_message("/synth/panic", [])
            self._last_notes = ()
        except OSError:
            pass
        finally:
            self._closed = True
            if self._owned_client is not None:
                try:
                    self._owned_client._sock.close()
                except OSError:
                    pass
