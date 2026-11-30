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

# Chord pitch-class intervals (semitones above chord root) used for tight C4..C5 voice leading:
_CHORD_INTERVALS: dict[tuple[ChordQuality, VoicingKind], tuple[int, ...]] = {
    ("Major", "Root"): (0, 4, 7),
    ("Minor", "Root"): (0, 3, 7),
    ("Major", "1st Inv"): (0, 4, 7),
    ("Minor", "1st Inv"): (0, 3, 7),
    ("Major", "7th"): (0, 4, 7, 11),
    ("Minor", "7th"): (0, 3, 7, 10),
    ("Major", "Dom7/Dim7"): (0, 4, 7, 10),
    ("Minor", "Dom7/Dim7"): (0, 3, 6, 9),
}

# Explicit 1st-inversion upper layout (3rd on bottom of upper structure when Right hand asks for 1st Inv):
_EXPLICIT_FIRST_INV_INTERVALS: dict[ChordQuality, tuple[int, ...]] = {
    "Major": (4, 7, 12),
    "Minor": (3, 7, 12),
}

BASS_REGISTER_BASE_MIDI: int = 48  # C3..B3 (C2..B2 with -8ve)
UPPER_REGISTER_BASE_MIDI: int = 60  # Tight C4..C5 (60..72) voice-led upper register
UPPER_REGISTER_MAX_OFFSET: int = 12  # C5 = 60 + 12 = 72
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
    upper_notes: tuple[int, ...] = ()
    accidental_shift: int = 0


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
_FLAT_PC_NAMES: tuple[str, ...] = (
    "C",
    "Db",
    "D",
    "Eb",
    "E",
    "F",
    "Gb",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)
_FLAT_MAJOR_ROOTS: frozenset[int] = frozenset({3, 5, 8, 10})  # Eb, F, Ab, Bb
_FLAT_MINOR_ROOTS: frozenset[int] = frozenset({0, 2, 3, 5, 7, 8, 10})  # Cm, Dm, Ebm, Fm, Gm, Abm, Bbm


def diatonic_scale_chord_labels(
    key_index: int, *, diatonic_lock: bool = True
) -> dict[ScaleDegree, str]:
    """Return dynamic key-aware chord/note labels for `I..VII` (e.g., Key A: `A, Bm, C#m, D, E, F#m, G#°`)."""
    assert 0 <= key_index < 12
    table = _FLAT_PC_NAMES if key_index in _FLAT_MAJOR_ROOTS else _SHARP_PC_NAMES
    out: dict[ScaleDegree, str] = {}
    for deg, st in DEGREE_SEMITONES.items():
        name = table[(key_index + st) % 12]
        if not diatonic_lock:
            out[deg] = name
        elif deg in ("I", "IV", "V"):
            out[deg] = name
        elif deg == "VII":
            out[deg] = f"{name}\u00b0"
        else:
            out[deg] = f"{name}m"
    return out


def _format_chord_symbol(
    root_pc: int,
    quality: ChordQuality,
    voicing: VoicingKind,
    *,
    slash_bass_pc: int | None = None,
    accidental_shift: int = 0,
) -> str:
    pc = root_pc % 12
    if accidental_shift > 0:
        root_name = _SHARP_PC_NAMES[pc]
        bass_table = _SHARP_PC_NAMES
    elif accidental_shift < 0:
        root_name = _FLAT_PC_NAMES[pc]
        bass_table = _FLAT_PC_NAMES
    else:
        root_name = MUSICAL_KEYS[pc]
        use_flats = (
            pc in _FLAT_MAJOR_ROOTS if quality == "Major" else pc in _FLAT_MINOR_ROOTS
        )
        bass_table = _FLAT_PC_NAMES if use_flats else _SHARP_PC_NAMES

    if slash_bass_pc is not None:
        bass_pc = slash_bass_pc % 12
        bass_name = bass_table[bass_pc]
        if voicing == "7th":
            core = f"{root_name}maj7" if quality == "Major" else f"{root_name}m7"
        elif voicing == "Dom7/Dim7":
            core = f"{root_name}7" if quality == "Major" else f"{root_name}dim7"
        else:
            core = root_name if quality == "Major" else f"{root_name}m"
        return core if bass_pc == pc else f"{core}/{bass_name}"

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


def _voice_leading_distance(
    cand: tuple[int, ...], prev: Sequence[int]
) -> int:
    """Compute total semitone movement between `cand` and `prev` upper chord structures."""
    assert len(cand) >= 3 and len(prev) >= 3
    if len(cand) == len(prev):
        return sum(abs(a - b) for a, b in zip(cand, prev))
    nearest_sum = sum(min(abs(c - p) for p in prev) for c in cand)
    outer_anchor = abs(cand[0] - prev[0]) + abs(cand[-1] - prev[-1])
    return nearest_sum + outer_anchor


def _select_tight_upper_voicing(
    *,
    root_pc: int,
    intervals: tuple[int, ...],
    octave_shift: int,
    prev_upper_notes: Sequence[int] | None,
) -> tuple[int, ...]:
    """Generate inversions inside tight C4..C5 (`60..72`, `-12` for `-8ve`) and pick smoothest."""
    oct_offset = octave_shift * 12
    low_midi = UPPER_REGISTER_BASE_MIDI + oct_offset
    high_midi = low_midi + UPPER_REGISTER_MAX_OFFSET

    pcs = tuple(sorted({(root_pc + iv) % 12 for iv in intervals}))
    v0 = tuple(low_midi + pc for pc in pcs)

    candidates: list[tuple[int, ...]] = [v0]
    if v0[0] + 12 <= high_midi:
        candidates.append((*v0[1:], v0[0] + 12))

    assert all(
        low_midi <= n <= high_midi for cand in candidates for n in cand
    ), "All tight upper-register candidates must stay within C4..C5 (or C3..C4 with -8ve)"

    if prev_upper_notes is None or len(prev_upper_notes) < 3:
        return v0

    return min(
        candidates,
        key=lambda cand: _voice_leading_distance(cand, prev_upper_notes),
    )


def build_voiced_chord(
    *,
    key_index: int,
    degree: ScaleDegree | None,
    quality: ChordQuality,
    voicing: VoicingKind,
    octave_shift: int = 0,
    include_bass: bool = True,
    prev_upper_notes: Sequence[int] | None = None,
    slash_bass_pc: int | None = None,
    accidental_shift: int = 0,
) -> VoicedChord:
    """Build smooth voice-led MIDI notes (`C3..B3` bass + `C4..C5` upper voices) across all 12 keys."""
    if not (0 <= key_index < len(MUSICAL_KEYS)):
        raise ValueError(f"key_index {key_index} out of bounds 0..11")
    if octave_shift not in (-1, 0):
        raise ValueError(f"octave_shift {octave_shift} must be 0 or -1")
    if accidental_shift not in (-1, 0, 1):
        raise ValueError(f"accidental_shift {accidental_shift} must be -1, 0, or +1")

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
            upper_notes=(),
            accidental_shift=0,
        )

    if degree not in DEGREE_SEMITONES:
        raise ValueError(f"Invalid scale degree: {degree!r}")

    intervals = _CHORD_INTERVALS.get((quality, voicing))
    if intervals is None:
        raise ValueError(f"Unsupported (quality, voicing): {(quality, voicing)!r}")

    root_pc = (key_index + DEGREE_SEMITONES[degree] + accidental_shift) % 12
    eff_slash_bass_pc = (
        (slash_bass_pc + accidental_shift) % 12 if slash_bass_pc is not None else None
    )
    oct_offset = octave_shift * 12

    if voicing == "1st Inv" and eff_slash_bass_pc is None:
        # Explicit Right-hand 1st Inversion: place 3rd in C3..B3 bass and 1st-inv triad above
        third_offset = 4 if quality == "Major" else 3
        bass_pc = (root_pc + third_offset) % 12
        chord_root_midi = UPPER_REGISTER_BASE_MIDI + root_pc + oct_offset
        upper_tuple = tuple(
            chord_root_midi + iv for iv in _EXPLICIT_FIRST_INV_INTERVALS[quality]
        )
    else:
        bass_pc = (
            (eff_slash_bass_pc % 12) if eff_slash_bass_pc is not None else root_pc
        )
        upper_tuple = _select_tight_upper_voicing(
            root_pc=root_pc,
            intervals=intervals,
            octave_shift=octave_shift,
            prev_upper_notes=prev_upper_notes,
        )

    if include_bass:
        bass_note = BASS_REGISTER_BASE_MIDI + bass_pc + oct_offset
        all_notes: list[int] = [bass_note, *upper_tuple]
    else:
        all_notes = list(upper_tuple)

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
        chord_symbol=_format_chord_symbol(
            root_pc,
            quality,
            voicing,
            slash_bass_pc=eff_slash_bass_pc,
            accidental_shift=accidental_shift,
        ),
        subtitle=subtitle,
        upper_notes=upper_tuple,
        accidental_shift=accidental_shift,
    )


@dataclass(frozen=True)
class MidiPortEntry:
    index: int
    kind: str  # 'loopback' | 'hardware' | 'wavetable'
    name: str


def parse_midi_port_lines(lines: Sequence[str]) -> tuple[MidiPortEntry, ...]:
    """Parse `MIDI_PORT|<index>|<kind>|<name>` lines emitted by `audio-engine`."""
    entries: list[MidiPortEntry] = []
    for raw in lines:
        line = raw.strip()
        if not line.startswith("MIDI_PORT|"):
            continue
        parts = line.split("|", 3)
        if len(parts) != 4:
            continue
        try:
            idx = int(parts[1])
        except ValueError:
            continue
        entries.append(MidiPortEntry(index=idx, kind=parts[2].strip(), name=parts[3].strip()))
    return tuple(entries)


def usable_daw_midi_ports(ports: Sequence[MidiPortEntry]) -> tuple[MidiPortEntry, ...]:
    """Return virtual loopback and external hardware MIDI ports (excluding built-in GS Wavetable)."""
    return tuple(p for p in ports if p.kind in ("loopback", "hardware"))


# 2-octave Major scale semitone offsets (15 notes: I..I'+I'') for Phase 7 Theremin mode
MAJOR_SCALE_SEMITONES_2OCT: tuple[int, ...] = (
    0,
    2,
    4,
    5,
    7,
    9,
    11,
    12,
    14,
    16,
    17,
    19,
    21,
    23,
    24,
)
THEREMIN_SPAN_SEMITONES: int = 24
THEREMIN_SNAP_HYSTERESIS_ST: float = 0.22


@dataclass(frozen=True)
class ThereminState:
    active: bool
    midi_note: int  # -1 when silent; snapped MIDI note or Glide center anchor
    pitch_bend: float  # -1.0..=1.0 (±12 semitones)
    expression: float  # 0.0..=1.0
    vibrato: float  # 0.0..=1.0
    pitch_norm: float  # 0.0..=1.0 position on 2-octave pitch rail
    snapped_midi: int  # Nearest scale note (highlighted on pitch rail)
    display_note: str  # e.g. 'A4' or 'Mute'
    scale_snap: bool


def theremin_base_midi(key_index: int) -> int:
    """Return lower tonic MIDI note for the 2-octave Theremin rail (`55..66`, keeping high note <= `90`)."""
    assert 0 <= key_index < 12
    return (60 + key_index) if key_index <= 6 else (48 + key_index)


def midi_note_label(midi_note: int, *, prefer_flats: bool = False) -> str:
    """Format a MIDI note `0..=127` as scientific pitch (e.g., `60 -> 'C4'`, `70 -> 'Bb4'`)."""
    clamped = max(0, min(127, midi_note))
    pc = clamped % 12
    octave = (clamped // 12) - 1
    table = MUSICAL_KEYS if prefer_flats else _SHARP_PC_NAMES
    return f"{table[pc]}{octave}"


def build_theremin_scale_rail(
    key_index: int,
) -> tuple[tuple[int, str, float], ...]:
    """Return `(midi_note, note_label, norm_pos_0_to_1)` for all 15 Major scale notes across 2 octaves."""
    base = theremin_base_midi(key_index)
    use_flats = key_index in _FLAT_MAJOR_ROOTS
    out: list[tuple[int, str, float]] = []
    for st in MAJOR_SCALE_SEMITONES_2OCT:
        m = base + st
        out.append((m, midi_note_label(m, prefer_flats=use_flats), st / 24.0))
    return tuple(out)


def compute_theremin_state(
    *,
    key_index: int,
    pitch_norm: float,
    expression: float,
    vibrato: float,
    active: bool,
    scale_snap: bool = True,
    prev_snapped_midi: int = -1,
) -> ThereminState:
    """Map normalized Theremin hand coordinates into deterministic lead MIDI + pitch-bend parameters."""
    if not (0 <= key_index < 12):
        raise ValueError(f"key_index {key_index} out of bounds 0..11")

    p_norm = clamp_unit(pitch_norm)
    expr = clamp_unit(expression) if active else 0.0
    vib = clamp_unit(vibrato) if active else 0.0
    is_sounding = active and expr >= 0.02

    base = theremin_base_midi(key_index)
    use_flats = key_index in _FLAT_MAJOR_ROOTS
    semitone_pos = p_norm * float(THEREMIN_SPAN_SEMITONES)

    # Nearest Major-scale step (with hysteresis against boundary chatter)
    nearest_st = min(
        MAJOR_SCALE_SEMITONES_2OCT, key=lambda s: abs(s - semitone_pos)
    )
    prev_st = prev_snapped_midi - base
    if (
        prev_st in MAJOR_SCALE_SEMITONES_2OCT
        and prev_st != nearest_st
        and abs(semitone_pos - prev_st)
        <= (abs(semitone_pos - nearest_st) + THEREMIN_SNAP_HYSTERESIS_ST)
    ):
        snapped_st = prev_st
    else:
        snapped_st = nearest_st

    snapped_midi = base + snapped_st

    if scale_snap:
        out_note = snapped_midi if is_sounding else -1
        out_bend = 0.0
        label = (
            midi_note_label(snapped_midi, prefer_flats=use_flats)
            if is_sounding
            else "Mute"
        )
    else:
        # Continuous 2-octave Theremin glide anchored at midpoint (`base + 12`) with ±12st RPN bend!
        anchor_midi = base + 12
        out_note = anchor_midi if is_sounding else -1
        out_bend = max(-1.0, min(1.0, (semitone_pos - 12.0) / 12.0))
        chromatic_nearest = base + round(semitone_pos)
        label = (
            midi_note_label(chromatic_nearest, prefer_flats=use_flats)
            if is_sounding
            else "Mute"
        )

    return ThereminState(
        active=is_sounding,
        midi_note=out_note,
        pitch_bend=out_bend,
        expression=expr,
        vibrato=vib,
        pitch_norm=p_norm,
        snapped_midi=snapped_midi,
        display_note=label,
        scale_snap=scale_snap,
    )


MIN_CUSTOM_SF2_BYTES: int = 8 * 1024
MAX_CUSTOM_SF2_BYTES: int = 512 * 1024 * 1024
MAX_DISCOVERED_SF2: int = 64


def verify_soundfont_header(path: Path) -> bool:
    """Verify `.sf2` file bounds (`8 KiB ..= 512 MiB`) and exact `RIFF....sfbk` magic header."""
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
        if not (MIN_CUSTOM_SF2_BYTES <= size <= MAX_CUSTOM_SF2_BYTES):
            return False
        with path.open("rb") as f:
            hdr = f.read(12)
        return len(hdr) == 12 and hdr[:4] == b"RIFF" and hdr[8:12] == b"sfbk"
    except OSError:
        return False


def discover_soundfont_files(
    extra_paths: Sequence[Path] = (),
) -> tuple[Path, ...]:
    """Scan `assets/` and `assets/soundfonts/` (dev + frozen) for verified `.sf2` SoundFonts."""
    roots: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        meipass = Path(getattr(sys, "_MEIPASS", exe_dir)).resolve()
        roots.extend(
            (
                exe_dir / "assets",
                exe_dir / "assets" / "soundfonts",
                meipass / "assets",
                meipass / "assets" / "soundfonts",
            )
        )
    roots.extend(
        (
            _REPO_ROOT / "assets",
            _REPO_ROOT / "assets" / "soundfonts",
        )
    )

    found: list[Path] = []
    seen: set[Path] = set()
    candidates: list[Path] = []
    for folder in roots:
        if folder.is_dir():
            candidates.extend(sorted(folder.glob("*.sf2"))[:MAX_DISCOVERED_SF2])
            candidates.extend(sorted(folder.glob("*.SF2"))[:MAX_DISCOVERED_SF2])
    candidates.extend(extra_paths)

    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        if verify_soundfont_header(resolved):
            seen.add(resolved)
            found.append(resolved)
            if len(found) >= MAX_DISCOVERED_SF2:
                break

    found.sort(key=lambda p: (0 if p.name.lower().startswith("generaluser") else 1, p.name.lower()))
    return tuple(found)


def format_soundfont_hud_label(path: Path | None) -> str:
    if path is None:
        return "SF2: Built-In"
    stem = path.stem
    if stem.lower() == "generaluser-gs":
        stem = "GeneralUser"
    if len(stem) > 16:
        stem = stem[:15].rstrip() + "\u2026"
    return f"SF2: {stem}"


OscArgPayload = int | float | str | list[int]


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
        self._last_lead_note: int = -1
        self._last_lead_pitch: float | None = None
        self._last_lead_pitch_t: float = -1e9
        self._last_lead_expr: float | None = None
        self._last_lead_expr_t: float = -1e9
        self._last_lead_vib: float | None = None
        self._last_lead_vib_t: float = -1e9
        self._last_preset: int | None = None
        self._last_soundfont: str | None = None
        self._last_midi_port: int = -1
        self._last_local_audio: bool = True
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

    def send_midi_port(self, port_index: int) -> bool:
        """Select external MIDI output port (`-1` = Off, `0..N` = sorted port index)."""
        if port_index < -1 or port_index > 64:
            raise ValueError(f"port_index {port_index} out of bounds -1..64")
        if self._closed or port_index == self._last_midi_port:
            return False
        self._sender.send_message("/synth/midi_port", port_index)
        self._last_midi_port = port_index
        return True

    def send_local_audio(self, enabled: bool) -> bool:
        """Enable (`1`) or mute (`0`) built-in SoundFont audio."""
        if self._closed or enabled == self._last_local_audio:
            return False
        self._sender.send_message("/synth/local_audio", 1 if enabled else 0)
        self._last_local_audio = enabled
        return True

    def send_soundfont(self, sf2_path: Path | str) -> bool:
        """Request background `.sf2` SoundFont hot-swap (`/synth/soundfont <path>`)."""
        resolved_str = str(Path(sf2_path).resolve())
        if self._closed or resolved_str == self._last_soundfont:
            return False
        self._sender.send_message("/synth/soundfont", resolved_str)
        self._last_soundfont = resolved_str
        return True

    def send_chord(self, midi_notes: Sequence[int]) -> bool:
        """Send `/synth/chord` only when the active MIDI note tuple actually changes."""
        clean_tuple = tuple(n for n in midi_notes if 0 <= n <= 127)
        if self._closed or clean_tuple == self._last_notes:
            return False
        self._sender.send_message("/synth/chord", list(clean_tuple))
        self._last_notes = clean_tuple
        return True

    def send_strum(self, velocity: int = 82, *, up_stroke: bool = False) -> bool:
        """Send `/synth/strum [velocity, direction]` to re-articulate the currently held chord."""
        if self._closed:
            return False
        vel = max(1, min(127, velocity))
        direction = -1 if up_stroke else 1
        self._sender.send_message("/synth/strum", [vel, direction])
        return True

    def send_arp_note(
        self,
        note: int,
        velocity: int = 78,
        duration_ms: int = 320,
        *,
        companion: bool = False,
    ) -> bool:
        """Send `/synth/arp_note [note, vel, duration_ms, companion]` and arm clean mute release."""
        if self._closed or not (0 <= note <= 127):
            return False
        vel = max(1, min(127, velocity))
        dur = max(20, min(8000, duration_ms))
        self._sender.send_message(
            "/synth/arp_note", [note, vel, dur, 1 if companion else 0]
        )
        if self._last_notes == ():
            # Mark active arpeggio voices so a subsequent send_chord(()) transmits /synth/chord []
            self._last_notes = None
        return True

    def send_lead_note(self, midi_note: int) -> bool:
        """Send `/synth/lead_note` (`0..=127` or `-1` for note off) only when changed."""
        clean_note = midi_note if 0 <= midi_note <= 127 else -1
        if self._closed or clean_note == self._last_lead_note:
            return False
        self._sender.send_message("/synth/lead_note", clean_note)
        self._last_lead_note = clean_note
        return True

    def update_lead_controls(
        self,
        *,
        pitch_bend: float,
        expression: float,
        vibrato: float,
        now_s: float,
    ) -> None:
        """Delta/rate-limit `/synth/lead_pitch`, `/synth/lead_expr`, and `/synth/lead_vibrato`."""
        if self._closed:
            return
        assert math.isfinite(now_s)

        bend = max(-1.0, min(1.0, float(pitch_bend))) if math.isfinite(pitch_bend) else 0.0
        expr = clamp_unit(expression)
        vib = clamp_unit(vibrato)

        if (
            self._last_lead_pitch is None
            or (bend == 0.0 and self._last_lead_pitch != 0.0)
            or (
                abs(bend - self._last_lead_pitch) >= 0.0025
                and (now_s - self._last_lead_pitch_t) >= self._expr_min_interval_s
            )
        ):
            self._sender.send_message("/synth/lead_pitch", float(bend))
            self._last_lead_pitch = bend
            self._last_lead_pitch_t = now_s

        if (
            self._last_lead_expr is None
            or (expr == 0.0 and self._last_lead_expr != 0.0)
            or (
                abs(expr - self._last_lead_expr) >= self._expr_min_delta
                and (now_s - self._last_lead_expr_t) >= self._expr_min_interval_s
            )
        ):
            self._sender.send_message("/synth/lead_expr", float(expr))
            self._last_lead_expr = expr
            self._last_lead_expr_t = now_s

        if (
            self._last_lead_vib is None
            or (vib == 0.0 and self._last_lead_vib != 0.0)
            or (
                abs(vib - self._last_lead_vib) >= self._expr_min_delta
                and (now_s - self._last_lead_vib_t) >= self._expr_min_interval_s
            )
        ):
            self._sender.send_message("/synth/lead_vibrato", float(vib))
            self._last_lead_vib = vib
            self._last_lead_vib_t = now_s

    def silence_all_notes(self) -> None:
        """Cleanly silence both chord and Theremin lead voices when switching modes."""
        if self._closed:
            return
        if self._last_notes != ():
            self._sender.send_message("/synth/chord", [])
            self._last_notes = ()
        if self._last_lead_note != -1:
            self._sender.send_message("/synth/lead_note", -1)
            self._last_lead_note = -1
        if self._last_lead_pitch not in (None, 0.0):
            self._sender.send_message("/synth/lead_pitch", 0.0)
            self._last_lead_pitch = 0.0
        if self._last_lead_vib not in (None, 0.0):
            self._sender.send_message("/synth/lead_vibrato", 0.0)
            self._last_lead_vib = 0.0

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
            if self._last_lead_note != -1:
                self._sender.send_message("/synth/lead_note", -1)
                self._last_lead_note = -1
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
