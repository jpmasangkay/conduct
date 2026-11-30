"""Phase 8: Songbook Engine, Avril Lavigne Guided Practice, ChordPro Importer & Hand Recorder.

Strict safety & copyright invariants:
  - Stores ONLY chord progressions, section labels, keys, BPMs, and presets — NEVER song lyrics.
  - Zero-trust boundary parsing into immutable refined dataclasses (`SongStep`, `SongSpec`).
  - Explicit upper bounds on file sizes, line counts, step counts, and discovered songs.
  - Atomic `.part` + `fsync` + `replace` persistence for imported ChordPro songs & recorded takes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
from typing import Literal

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision.gestures import (  # noqa: E402
    DIATONIC_MAJOR_DEGREES,
    ChordQuality,
    ScaleDegree,
    StabilizedGestureState,
    VoicingKind,
    clamp_unit,
)
from vision.harmony import (  # noqa: E402
    DEGREE_SEMITONES,
    MUSICAL_KEYS,
    PRESET_NAMES,
    SynthOscBridge,
    parse_key_index,
    verify_soundfont_header,
)

# Explicit upper bounds (TigerStyle)
MAX_SONG_FILE_BYTES: int = 256 * 1024
MAX_CHORDPRO_CHARS: int = 256 * 1024
MAX_CHORDPRO_LINES: int = 4096
MAX_SONG_STEPS: int = 512
MAX_DISCOVERED_SONGS: int = 128
MAX_RECORDER_STEPS: int = 256
WAIT_FOR_ME_HOLD_S: float = 0.65
MIN_RECORDED_HOLD_S: float = 0.28

PracticeMode = Literal["Wait-for-Me", "Tempo"]
TEMPO_SPEED_OPTIONS: tuple[float, ...] = (0.50, 0.75, 1.00, 1.25)

GrooveKind = Literal["sustain", "synth_pulse", "pop_strum", "ballad_arp", "classic_arp"]
GROOVE_ORDER: tuple[GrooveKind, ...] = (
    "sustain",
    "synth_pulse",
    "pop_strum",
    "ballad_arp",
    "classic_arp",
)
GROOVE_LABELS: dict[GrooveKind, str] = {
    "sustain": "Sustain",
    "synth_pulse": "Synth Pulse",
    "pop_strum": "Pop Strum",
    "ballad_arp": "Ballad Arp",
    "classic_arp": "Classic Arp",
}
DEFAULT_FREE_PLAY_BPM: int = 82
MIN_GROOVE_BPM: int = 40
MAX_GROOVE_BPM: int = 220


def default_groove_for_bpm(bpm: int) -> GrooveKind:
    """Assign smart default groove (`ballad_arp` if `BPM <= 78`, else `pop_strum`)."""
    return "ballad_arp" if bpm <= 78 else "pop_strum"


def default_groove_for_preset(preset_index: int) -> GrooveKind:
    """Smart preset groove default: `Sustain` on synths/strings/horns, `Pop Strum` on guitar, `Ballad Arp` on EP."""
    if preset_index == 2:  # Clean Guitar
        return "pop_strum"
    if preset_index == 1:  # Electric Piano
        return "ballad_arp"
    return "sustain"


def cycle_groove_kind(current: GrooveKind) -> GrooveKind:
    """Cycle cleanly through `Sustain -> Synth Pulse -> Pop Strum -> Ballad Arp -> Classic Arp`."""
    try:
        idx = GROOVE_ORDER.index(current)
    except ValueError:
        idx = 0
    return GROOVE_ORDER[(idx + 1) % len(GROOVE_ORDER)]


def format_groove_hud_label(mode: GrooveKind) -> str:
    return f"Groove: {GROOVE_LABELS[mode]}"

DEGREE_INT_TO_ROMAN: dict[int, ScaleDegree] = {
    1: "I",
    2: "II",
    3: "III",
    4: "IV",
    5: "V",
    6: "VI",
    7: "VII",
}
ROMAN_TO_DEGREE_INT: dict[ScaleDegree, int] = {
    v: k for k, v in DEGREE_INT_TO_ROMAN.items()
}

_VOICING_SCHEMA_TO_INTERNAL: dict[str, VoicingKind] = {
    "root": "Root",
    "1st inv": "1st Inv",
    "1st_inv": "1st Inv",
    "first_inversion": "1st Inv",
    "7th": "7th",
    "maj7": "7th",
    "min7": "7th",
    "dom7": "Dom7/Dim7",
    "dim7": "Dom7/Dim7",
    "dom7/dim7": "Dom7/Dim7",
}
_VOICING_INTERNAL_TO_SCHEMA: dict[VoicingKind, str] = {
    "Root": "root",
    "1st Inv": "1st_inv",
    "7th": "7th",
    "Dom7/Dim7": "dom7",
}

_LEFT_DEGREE_CUES: dict[ScaleDegree, str] = {
    "I": "1 Finger",
    "II": "2 Fingers",
    "III": "3 Fingers",
    "IV": "4 Fingers",
    "V": "5 Fingers",
    "VI": "Index + Pinky",
    "VII": "Index + Pinky + Thumb",
}

_RIGHT_VOICING_CUES: dict[VoicingKind, str] = {
    "Root": "1 Finger (Root)",
    "1st Inv": "2 Fingers (1st Inv)",
    "7th": "3 Fingers (7th)",
    "Dom7/Dim7": "4 Fingers (Dom7/Dim7)",
}

_ALLOWED_SONG_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "title",
        "artist",
        "difficulty",
        "recommended_preset",
        "groove",
        "key",
        "bpm",
        "beats_per_bar",
        "steps",
    }
)
_ALLOWED_STEP_KEYS: frozenset[str] = frozenset(
    {"section", "symbol", "degree", "quality", "voicing", "octave", "beats"}
)


@dataclass(frozen=True)
class SongStep:
    section: str
    symbol: str
    degree: int
    roman: ScaleDegree
    quality: ChordQuality
    voicing: VoicingKind
    octave: int
    beats: float
    slash_bass_pc: int | None = None


@dataclass(frozen=True)
class SongSpec:
    id: str
    title: str
    artist: str
    difficulty: str
    recommended_preset: str
    key: str
    key_index: int
    bpm: int
    beats_per_bar: int
    steps: tuple[SongStep, ...]
    groove: GrooveKind = "pop_strum"
    source_path: Path | None = None


@dataclass(frozen=True)
class PracticeSnapshot:
    song: SongSpec
    step_index: int
    total_steps: int
    current_step: SongStep
    upcoming_steps: tuple[SongStep, ...]
    mode: PracticeMode
    tempo_multiplier: float
    effective_bpm: int
    is_matching: bool
    progress: float  # 0.0..=1.0 hold progress (Wait-for-Me) or beat progress (Tempo)
    hand_cue: str


def resolve_songs_dir(explicit: Path | None = None) -> Path:
    """Resolve `songs/` directory in dev mode or PyInstaller frozen portable mode."""
    if explicit is not None:
        return explicit.resolve()

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        meipass = Path(getattr(sys, "_MEIPASS", exe_dir)).resolve()
        if (exe_dir / "songs").is_dir():
            return (exe_dir / "songs").resolve()
        if (meipass / "songs").is_dir():
            return (meipass / "songs").resolve()
        return (exe_dir / "songs").resolve()

    return (_REPO_ROOT / "songs").resolve()


def preset_index_for_name(name: str) -> int:
    cleaned = name.strip().lower()
    for idx, p_name in enumerate(PRESET_NAMES):
        if p_name.lower() == cleaned:
            return idx
    return 0


def _atomic_write_json(dest: Path, payload: dict[str, object]) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    serialized = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
    with part_path.open("w", encoding="utf-8") as f:
        f.write(serialized)
        f.flush()
        os.fsync(f.fileno())
    part_path.replace(dest)
    assert dest.is_file()
    return dest


def parse_song_dict(
    raw: object, *, source_path: Path | None = None
) -> SongSpec:
    """Parse and validate a raw JSON object into a refined `SongSpec` (forbidding lyrics fields)."""
    if not isinstance(raw, dict):
        raise ValueError("Song JSON root must be an object.")

    unexpected_top = set(raw.keys()) - _ALLOWED_SONG_KEYS
    if unexpected_top:
        raise ValueError(
            f"Unsupported or disallowed song fields (lyrics forbidden): {sorted(unexpected_top)}"
        )

    song_id = str(raw.get("id", "")).strip()
    title = str(raw.get("title", "")).strip()
    artist = str(raw.get("artist", "Unknown")).strip() or "Unknown"
    difficulty = str(raw.get("difficulty", "Easy")).strip() or "Easy"
    rec_preset = str(raw.get("recommended_preset", "Warm Synth")).strip()
    key_raw = str(raw.get("key", "C")).strip()

    if not song_id or not title:
        raise ValueError("Song requires non-empty 'id' and 'title'.")
    if difficulty not in ("Tutorial", "Easy", "Medium", "Hard"):
        raise ValueError(f"Invalid difficulty {difficulty!r}.")
    if rec_preset not in PRESET_NAMES:
        rec_preset = PRESET_NAMES[0]

    key_index = parse_key_index(key_raw)
    canonical_key = MUSICAL_KEYS[key_index]

    bpm_raw = raw.get("bpm", 80)
    beats_bar_raw = raw.get("beats_per_bar", 4)
    if not isinstance(bpm_raw, (int, float)) or not (30 <= int(bpm_raw) <= 260):
        raise ValueError(f"Song bpm {bpm_raw!r} out of bounds 30..=260.")
    if not isinstance(beats_bar_raw, int) or not (2 <= beats_bar_raw <= 12):
        raise ValueError(f"beats_per_bar {beats_bar_raw!r} out of bounds 2..=12.")

    bpm_int = int(bpm_raw)
    groove_raw = raw.get("groove")
    if groove_raw is None:
        song_groove: GrooveKind = default_groove_for_bpm(bpm_int)
    else:
        g_clean = str(groove_raw).strip().lower()
        if g_clean in ("off", "sustain"):
            song_groove = "sustain"
        elif g_clean == "synth_pulse":
            song_groove = "synth_pulse"
        elif g_clean == "pop_strum":
            song_groove = "pop_strum"
        elif g_clean == "ballad_arp":
            song_groove = "ballad_arp"
        elif g_clean == "classic_arp":
            song_groove = "classic_arp"
        else:
            raise ValueError(f"Unsupported song groove {groove_raw!r}.")

    raw_steps = raw.get("steps")
    if not isinstance(raw_steps, list) or not (1 <= len(raw_steps) <= MAX_SONG_STEPS):
        raise ValueError(f"Song 'steps' must contain 1..={MAX_SONG_STEPS} chord steps.")

    steps: list[SongStep] = []
    for idx, item in enumerate(raw_steps):
        if not isinstance(item, dict):
            raise ValueError(f"Step {idx} must be an object.")
        extra_step_keys = set(item.keys()) - _ALLOWED_STEP_KEYS
        if extra_step_keys:
            raise ValueError(
                f"Step {idx} contains disallowed fields (lyrics forbidden): {sorted(extra_step_keys)}"
            )

        section = str(item.get("section", "Part")).strip()[:32] or "Part"
        symbol = str(item.get("symbol", "")).strip()[:16]
        deg = item.get("degree")
        if not isinstance(deg, int) or deg not in DEGREE_INT_TO_ROMAN:
            raise ValueError(f"Step {idx} degree {deg!r} must be in 1..=7.")
        roman = DEGREE_INT_TO_ROMAN[deg]

        qual_str = str(item.get("quality", "major")).strip().lower()
        if qual_str == "major":
            quality: ChordQuality = "Major"
        elif qual_str == "minor":
            quality = "Minor"
        else:
            raise ValueError(f"Step {idx} invalid quality {qual_str!r}.")

        voic_str = str(item.get("voicing", "root")).strip().lower()
        voicing = _VOICING_SCHEMA_TO_INTERNAL.get(voic_str)
        if voicing is None:
            raise ValueError(f"Step {idx} invalid voicing {voic_str!r}.")

        octave = item.get("octave", 0)
        if not isinstance(octave, int) or octave not in (-1, 0):
            raise ValueError(f"Step {idx} octave {octave!r} must be 0 or -1.")

        beats_val = item.get("beats", 4)
        if not isinstance(beats_val, (int, float)) or not (
            0.5 <= float(beats_val) <= 32.0
        ):
            raise ValueError(f"Step {idx} beats {beats_val!r} out of bounds 0.5..=32.0.")
        if not symbol:
            raise ValueError(f"Step {idx} requires non-empty chord symbol.")

        slash_bass_pc: int | None = None
        if "/" in symbol:
            _, bass_part = symbol.split("/", 1)
            try:
                slash_bass_pc = parse_key_index(bass_part)
            except ValueError:
                slash_bass_pc = None

        steps.append(
            SongStep(
                section=section,
                symbol=symbol,
                degree=deg,
                roman=roman,
                quality=quality,
                voicing=voicing,
                octave=octave,
                beats=float(beats_val),
                slash_bass_pc=slash_bass_pc,
            )
        )

    assert 1 <= len(steps) <= MAX_SONG_STEPS
    return SongSpec(
        id=song_id,
        title=title,
        artist=artist,
        difficulty=difficulty,
        recommended_preset=rec_preset,
        key=canonical_key,
        key_index=key_index,
        bpm=bpm_int,
        beats_per_bar=beats_bar_raw,
        steps=tuple(steps),
        groove=song_groove,
        source_path=source_path,
    )


def load_song_file(path: Path) -> SongSpec:
    stat = path.stat()
    if stat.st_size > MAX_SONG_FILE_BYTES:
        raise ValueError(f"Song file {path.name} exceeds {MAX_SONG_FILE_BYTES} bytes.")
    raw_text = path.read_text(encoding="utf-8")
    parsed = json.loads(raw_text)
    return parse_song_dict(parsed, source_path=path.resolve())


def discover_songs(songs_dir: Path | None = None) -> tuple[SongSpec, ...]:
    """Load and validate all `*.json` songs in `songs/`, sorted lexicographically (`01_...` first)."""
    folder = resolve_songs_dir(songs_dir)
    if not folder.is_dir():
        return ()

    loaded: list[SongSpec] = []
    for path in sorted(folder.glob("*.json"))[:MAX_DISCOVERED_SONGS]:
        try:
            loaded.append(load_song_file(path))
        except (OSError, ValueError):
            continue
    return tuple(loaded)


def format_hand_cue(
    step: SongStep,
    *,
    left_hand_only: bool = True,
    diatonic_lock: bool = True,
) -> str:
    """Format plain-English hand cue, e.g., `'Left: Index + Pinky (VI - Dm)'`."""
    finger_cue = _LEFT_DEGREE_CUES[step.roman]
    roman_disp = step.roman if step.quality == "Major" else step.roman.lower()
    base = f"Left: {finger_cue} ({step.roman} - {step.symbol})"

    expected_diatonic_qual: ChordQuality = (
        "Major" if step.roman in DIATONIC_MAJOR_DEGREES else "Minor"
    )
    if not diatonic_lock and step.quality != expected_diatonic_qual:
        tilt_hint = "tilt palm in" if step.quality == "Minor" else "keep palm upright"
        base = f"{base} [{tilt_hint}]"
    elif diatonic_lock and step.quality != expected_diatonic_qual:
        # Remind user if a song contains a borrowed chord (e.g. III Major)
        base = f"Left: {finger_cue} ({roman_disp} - {step.symbol}, press d for tilt)"

    if not left_hand_only and (step.voicing != "Root" or step.octave < 0):
        r_cue = _RIGHT_VOICING_CUES[step.voicing]
        if step.octave < 0:
            r_cue += " + Thumb"
        return f"{base}  \u2022  Right: {r_cue}"

    return base


def step_requires_free_tilt(song: SongSpec) -> bool:
    """Return True if any step in `song` uses a borrowed non-diatonic Major/Minor chord."""
    for st in song.steps:
        expected: ChordQuality = (
            "Major" if st.roman in DIATONIC_MAJOR_DEGREES else "Minor"
        )
        if st.quality != expected:
            return True
    return False


class PracticeSession:
    """Interactive song practice state machine supporting `Wait-for-Me` (250 ms hold) and `Tempo`."""

    def __init__(
        self,
        song: SongSpec,
        *,
        mode: PracticeMode = "Wait-for-Me",
        tempo_multiplier: float = 1.0,
        now_s: float = 0.0,
    ) -> None:
        self.song = song
        self.mode: PracticeMode = mode
        self.tempo_multiplier: float = (
            tempo_multiplier if tempo_multiplier in TEMPO_SPEED_OPTIONS else 1.0
        )
        self.step_index: int = 0
        self._last_tick_s: float = now_s
        self._match_accum_s: float = 0.0
        self._beat_elapsed_s: float = 0.0
        self._is_matching: bool = False

    def set_mode(self, mode: PracticeMode, now_s: float) -> None:
        self.mode = mode
        self._last_tick_s = now_s
        self._match_accum_s = 0.0
        self._beat_elapsed_s = 0.0

    def cycle_mode(self, now_s: float) -> PracticeMode:
        nxt: PracticeMode = (
            "Tempo" if self.mode == "Wait-for-Me" else "Wait-for-Me"
        )
        self.set_mode(nxt, now_s)
        return nxt

    def cycle_tempo_speed(self) -> float:
        try:
            idx = TEMPO_SPEED_OPTIONS.index(self.tempo_multiplier)
        except ValueError:
            idx = 2
        self.tempo_multiplier = TEMPO_SPEED_OPTIONS[(idx + 1) % len(TEMPO_SPEED_OPTIONS)]
        return self.tempo_multiplier

    def step_by(self, delta: int, now_s: float) -> None:
        n = len(self.song.steps)
        self.step_index = (self.step_index + delta) % n
        self._last_tick_s = now_s
        self._match_accum_s = 0.0
        self._beat_elapsed_s = 0.0

    def _matches_step(
        self,
        state: StabilizedGestureState,
        step: SongStep,
        *,
        left_hand_only: bool,
        diatonic_lock: bool,
    ) -> bool:
        if state.degree != step.roman:
            return False
        # When In-Key Lock is ON, match degree directly unless free tilt is unlocked
        if not diatonic_lock and state.quality != step.quality:
            return False
        if not left_hand_only and step.voicing != "Root":
            if state.voicing != step.voicing:
                return False
        return True

    def update(
        self,
        state: StabilizedGestureState,
        *,
        now_s: float,
        left_hand_only: bool = True,
        diatonic_lock: bool = True,
    ) -> PracticeSnapshot:
        assert math.isfinite(now_s)
        dt = max(0.0, min(0.25, now_s - self._last_tick_s))
        self._last_tick_s = now_s

        steps = self.song.steps
        n_steps = len(steps)
        target = steps[self.step_index]
        matched = self._matches_step(
            state,
            target,
            left_hand_only=left_hand_only,
            diatonic_lock=diatonic_lock,
        )
        self._is_matching = matched

        eff_bpm = max(20, round(self.song.bpm * self.tempo_multiplier))
        step_dur_s = max(0.25, target.beats * (60.0 / float(eff_bpm)))

        if self.mode == "Wait-for-Me":
            if matched:
                self._match_accum_s += dt
                if self._match_accum_s >= WAIT_FOR_ME_HOLD_S:
                    self.step_index = (self.step_index + 1) % n_steps
                    self._match_accum_s = 0.0
                    target = steps[self.step_index]
                    matched = self._matches_step(
                        state,
                        target,
                        left_hand_only=left_hand_only,
                        diatonic_lock=diatonic_lock,
                    )
                    self._is_matching = matched
            else:
                self._match_accum_s = max(0.0, self._match_accum_s - dt * 2.0)
            progress = clamp_unit(self._match_accum_s / WAIT_FOR_ME_HOLD_S)
        else:
            self._beat_elapsed_s += dt
            if self._beat_elapsed_s >= step_dur_s:
                self._beat_elapsed_s -= step_dur_s
                self.step_index = (self.step_index + 1) % n_steps
                target = steps[self.step_index]
                step_dur_s = max(0.25, target.beats * (60.0 / float(eff_bpm)))
            progress = clamp_unit(self._beat_elapsed_s / step_dur_s)

        upcoming = tuple(
            steps[(self.step_index + offset) % n_steps]
            for offset in range(1, min(4, n_steps))
        )
        cue = format_hand_cue(
            target,
            left_hand_only=left_hand_only,
            diatonic_lock=diatonic_lock,
        )
        return PracticeSnapshot(
            song=self.song,
            step_index=self.step_index,
            total_steps=n_steps,
            current_step=target,
            upcoming_steps=upcoming,
            mode=self.mode,
            tempo_multiplier=self.tempo_multiplier,
            effective_bpm=eff_bpm,
            is_matching=self._is_matching,
            progress=progress,
            hand_cue=cue,
        )


# ---------------------------------------------------------------------------
# ChordPro / Plain-Text Lyric-Stripping Importer
# ---------------------------------------------------------------------------

_CHORD_TOKEN_RE = re.compile(
    r"^([A-G])([#b]?)(m|min|maj7|m7|min7|7|dim7|dim|sus2|sus4|add9)?(?:/([A-G][#b]?))?$"
)
_DIRECTIVE_RE = re.compile(r"^\{\s*([a-zA-Z_]+)\s*(?::\s*(.*?))?\s*\}$")
_BRACKET_TAG_RE = re.compile(r"\[([^\[\]]{1,24})\]")
_SECTION_NAMES: frozenset[str] = frozenset(
    {
        "intro",
        "verse",
        "verse 1",
        "verse 2",
        "verse 3",
        "pre-chorus",
        "prechorus",
        "chorus",
        "post-chorus",
        "bridge",
        "outro",
        "interlude",
        "solo",
        "refrain",
    }
)


@dataclass(frozen=True)
class _ParsedChordSymbol:
    symbol: str
    root_pc: int
    quality: ChordQuality
    voicing: VoicingKind


def parse_chord_token(token: str) -> _ParsedChordSymbol | None:
    """Parse a single chord symbol like `'Am'`, `'G/B'`, `'Fmaj7'`, `'E7'`, `'Bdim7'`."""
    cleaned = token.strip()
    m = _CHORD_TOKEN_RE.match(cleaned)
    if m is None:
        return None
    letter, acc, qual_tok, slash_bass = m.groups()
    root_str = f"{letter}{acc}"
    try:
        root_pc = parse_key_index(root_str)
    except ValueError:
        return None

    q_tok = qual_tok or ""
    if q_tok in ("m", "min"):
        quality: ChordQuality = "Minor"
        voicing: VoicingKind = "Root"
    elif q_tok == "maj7":
        quality = "Major"
        voicing = "7th"
    elif q_tok in ("m7", "min7"):
        quality = "Minor"
        voicing = "7th"
    elif q_tok == "7":
        quality = "Major"
        voicing = "Dom7/Dim7"
    elif q_tok in ("dim", "dim7"):
        quality = "Minor"
        voicing = "Dom7/Dim7"
    else:
        quality = "Major"
        voicing = "Root"

    if slash_bass is not None:
        try:
            bass_pc = parse_key_index(slash_bass)
            third_iv = 4 if quality == "Major" else 3
            if (root_pc + third_iv) % 12 == bass_pc and voicing == "Root":
                voicing = "1st Inv"
        except ValueError:
            pass

    return _ParsedChordSymbol(
        symbol=cleaned,
        root_pc=root_pc,
        quality=quality,
        voicing=voicing,
    )


def _infer_best_major_key(chords: Sequence[_ParsedChordSymbol]) -> int:
    """Infer the best-fitting Major key (`0..11`) from diatonic triad/7th membership."""
    best_key = 0
    best_score = -1
    for cand_key in range(12):
        score = 0
        for idx, ch in enumerate(chords):
            rel = (ch.root_pc - cand_key) % 12
            weight = 3 if idx == 0 else 2
            if rel in (0, 5, 7) and ch.quality == "Major":
                score += weight
            elif rel in (2, 4, 9) and ch.quality == "Minor":
                score += weight
            elif rel == 11 and ch.quality == "Minor":
                score += 1
        if score > best_score:
            best_score = score
            best_key = cand_key
    return best_key


def _map_pc_to_scale_degree(root_pc: int, key_index: int) -> int:
    rel = (root_pc - key_index) % 12
    best_deg = 1
    best_dist = 99
    for roman, st in DEGREE_SEMITONES.items():
        dist = min((rel - st) % 12, (st - rel) % 12)
        if dist < best_dist:
            best_dist = dist
            best_deg = ROMAN_TO_DEGREE_INT[roman]
    return best_deg


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return (slug[:40] or "imported_song")


def import_chordpro_text(
    raw_text: str,
    *,
    songs_dir: Path | None = None,
    fallback_title: str = "Imported Progression",
) -> SongSpec:
    """Parse ChordPro or plain-text chord sheets, strip ALL lyrics, and save atomically to `songs/*.json`."""
    if len(raw_text) > MAX_CHORDPRO_CHARS:
        raise ValueError("ChordPro input exceeds maximum safe length (256 KiB).")

    title = fallback_title.strip() or "Imported Progression"
    artist = "Imported ChordPro"
    explicit_key: int | None = None
    bpm = 84
    current_section = "Progression"

    extracted: list[tuple[str, _ParsedChordSymbol]] = []
    lines = raw_text.splitlines()[:MAX_CHORDPRO_LINES]

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        dir_match = _DIRECTIVE_RE.match(line)
        if dir_match is not None:
            d_name = dir_match.group(1).lower()
            d_val = (dir_match.group(2) or "").strip()
            if d_name in ("title", "t") and d_val:
                title = d_val[:64]
            elif d_name in ("artist", "subtitle", "st") and d_val:
                artist = d_val[:64]
            elif d_name == "key" and d_val:
                key_clean = d_val.rstrip("mM") if len(d_val) > 1 and d_val.endswith("m") else d_val
                try:
                    explicit_key = parse_key_index(key_clean)
                    if d_val.endswith("m") and not d_val.endswith("maj"):
                        # Relative Major of minor key (+3 semitones)
                        explicit_key = (explicit_key + 3) % 12
                except ValueError:
                    pass
            elif d_name in ("tempo", "bpm") and d_val:
                try:
                    bpm = max(30, min(260, int(float(d_val))))
                except ValueError:
                    pass
            elif d_name in ("start_of_chorus", "soc"):
                current_section = "Chorus"
            elif d_name in ("start_of_verse", "sov"):
                current_section = "Verse"
            elif d_name in ("start_of_bridge", "sob"):
                current_section = "Bridge"
            elif d_name == "comment" and d_val.lower() in _SECTION_NAMES:
                current_section = d_val.title()[:24]
            continue

        # Check bracketed tags `[Am]lyric...` or `[Chorus]` (all lyric prose outside `[...]` is discarded!)
        tags = _BRACKET_TAG_RE.findall(line)
        if tags:
            if len(tags) == 1 and line == f"[{tags[0]}]" and tags[0].strip().lower() in _SECTION_NAMES:
                current_section = tags[0].strip().title()[:24]
                continue
            for tag in tags:
                parsed_ch = parse_chord_token(tag)
                if parsed_ch is not None and len(extracted) < MAX_SONG_STEPS:
                    extracted.append((current_section, parsed_ch))
            continue

        # Plain-text chord-only lines (e.g. `Dm   Bb   F   C`); if ANY token is prose/lyrics, discard whole line!
        tokens = [tok for tok in re.split(r"[\s|,\-]+", line) if tok]
        if 1 <= len(tokens) <= 16:
            parsed_line = [parse_chord_token(tok) for tok in tokens]
            if all(p is not None for p in parsed_line):
                for p in parsed_line:
                    assert p is not None
                    if len(extracted) < MAX_SONG_STEPS:
                        extracted.append((current_section, p))

    if not extracted:
        raise ValueError(
            "No valid chord symbols found (expected ChordPro `[Am] [F] [C] [G]` or chord-only lines)."
        )

    key_idx = (
        explicit_key
        if explicit_key is not None
        else _infer_best_major_key([ch for _, ch in extracted])
    )
    key_name = MUSICAL_KEYS[key_idx]

    step_dicts: list[dict[str, object]] = []
    for sec, ch in extracted[:MAX_SONG_STEPS]:
        deg_int = _map_pc_to_scale_degree(ch.root_pc, key_idx)
        step_dicts.append(
            {
                "section": sec,
                "symbol": ch.symbol,
                "degree": deg_int,
                "quality": "major" if ch.quality == "Major" else "minor",
                "voicing": _VOICING_INTERNAL_TO_SCHEMA[ch.voicing],
                "octave": 0,
                "beats": 4,
            }
        )

    target_dir = resolve_songs_dir(songs_dir)
    base_slug = f"import_{_slugify(title)}"
    dest_path = target_dir / f"{base_slug}.json"
    suffix = 2
    while dest_path.exists() and suffix < 999:
        dest_path = target_dir / f"{base_slug}_{suffix}.json"
        suffix += 1

    song_payload: dict[str, object] = {
        "id": dest_path.stem,
        "title": title,
        "artist": artist,
        "difficulty": "Easy",
        "recommended_preset": "Clean Guitar",
        "groove": default_groove_for_bpm(bpm),
        "key": key_name,
        "bpm": bpm,
        "beats_per_bar": 4,
        "steps": step_dicts,
    }
    _atomic_write_json(dest_path, song_payload)
    return load_song_file(dest_path)


# ---------------------------------------------------------------------------
# Live Hand Progression Recorder (`my_take_NNN.json`)
# ---------------------------------------------------------------------------


@dataclass
class _RecordedHold:
    symbol: str
    roman: ScaleDegree
    quality: ChordQuality
    voicing: VoicingKind
    octave: int
    started_s: float
    ended_s: float


class ChordRecorder:
    """Records debounced live chord progressions in Chord Mode and saves `songs/my_take_NNN.json`."""

    def __init__(self) -> None:
        self.recording: bool = False
        self._holds: list[_RecordedHold] = []
        self._active: _RecordedHold | None = None

    @property
    def recorded_count(self) -> int:
        return len(self._holds) + (1 if self._active is not None else 0)

    def start(self) -> None:
        self.recording = True
        self._holds.clear()
        self._active = None

    def observe_chord(
        self,
        *,
        symbol: str,
        degree: ScaleDegree | None,
        quality: ChordQuality,
        voicing: VoicingKind,
        octave_shift: int,
        now_s: float,
    ) -> None:
        if not self.recording:
            return

        if degree is None:
            self._commit_active(now_s)
            return

        if (
            self._active is not None
            and self._active.roman == degree
            and self._active.quality == quality
            and self._active.voicing == voicing
            and self._active.octave == octave_shift
        ):
            self._active.ended_s = now_s
            return

        self._commit_active(now_s)
        if len(self._holds) < MAX_RECORDER_STEPS:
            self._active = _RecordedHold(
                symbol=symbol,
                roman=degree,
                quality=quality,
                voicing=voicing,
                octave=octave_shift,
                started_s=now_s,
                ended_s=now_s,
            )

    def _commit_active(self, now_s: float) -> None:
        if self._active is None:
            return
        self._active.ended_s = max(self._active.ended_s, now_s)
        if (self._active.ended_s - self._active.started_s) >= MIN_RECORDED_HOLD_S:
            if len(self._holds) < MAX_RECORDER_STEPS:
                self._holds.append(self._active)
        self._active = None

    def stop_and_save(
        self,
        *,
        now_s: float,
        key_name: str,
        preset_name: str,
        bpm: int = 84,
        groove: GrooveKind | None = None,
        songs_dir: Path | None = None,
    ) -> SongSpec | None:
        if not self.recording:
            return None
        self._commit_active(now_s)
        self.recording = False

        if not self._holds:
            return None

        target_dir = resolve_songs_dir(songs_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        take_num = 1
        dest_path = target_dir / "my_take_001.json"
        for idx in range(1, 1000):
            cand = target_dir / f"my_take_{idx:03d}.json"
            if not cand.exists():
                take_num = idx
                dest_path = cand
                break

        step_dicts: list[dict[str, object]] = []
        for hold in self._holds[:MAX_RECORDER_STEPS]:
            dur_s = max(MIN_RECORDED_HOLD_S, hold.ended_s - hold.started_s)
            raw_beats = round(dur_s * (bpm / 60.0))
            beats = max(1, min(16, raw_beats if raw_beats > 0 else 2))
            step_dicts.append(
                {
                    "section": "Take",
                    "symbol": hold.symbol,
                    "degree": ROMAN_TO_DEGREE_INT[hold.roman],
                    "quality": "major" if hold.quality == "Major" else "minor",
                    "voicing": _VOICING_INTERNAL_TO_SCHEMA[hold.voicing],
                    "octave": hold.octave,
                    "beats": beats,
                }
            )

        saved_groove: GrooveKind = (
            groove
            if (groove is not None and groove != "sustain")
            else default_groove_for_bpm(bpm)
        )
        payload: dict[str, object] = {
            "id": f"my_take_{take_num:03d}",
            "title": f"My Take #{take_num:03d}",
            "artist": "Conduct Live Recording",
            "difficulty": "Easy",
            "recommended_preset": preset_name if preset_name in PRESET_NAMES else "Warm Synth",
            "groove": saved_groove,
            "key": key_name,
            "bpm": bpm,
            "beats_per_bar": 4,
            "steps": step_dicts,
        }
        _atomic_write_json(dest_path, payload)
        return load_song_file(dest_path)


# ---------------------------------------------------------------------------
# Universal Groove & Arpeggio Engine (Free Play + All Songs)
# ---------------------------------------------------------------------------

# Classic 8-eighth-note pop/acoustic strum bar: Down - Down-Up - Up-Down-Up
_POP_STRUM_SLOTS: tuple[tuple[int, bool] | None, ...] = (
    (86, False),  # 0: Beat 1 Down (accent)
    None,         # 1: 1&
    (78, False),  # 2: Beat 2 Down
    (64, True),   # 3: 2& Up
    None,         # 4: Beat 3 (syncopated tie)
    (68, True),   # 5: 3& Up
    (80, False),  # 6: Beat 4 Down
    (62, True),   # 7: 4& Up
)

# Accented 8-eighth-note rhythmic synth pulse contour (works on every preset including VaSynth)
_SYNTH_PULSE_VELS: tuple[int, ...] = (88, 66, 82, 64, 86, 66, 80, 62)

# Public-domain Pachelbel Canon in D (ca. 1680) lyrical companion motif (in Key of D = 2):
_CANON_IN_D_MOTIF_IN_D: tuple[tuple[int, int], ...] = (
    (78, 74),  # 0: D     -> F#5, D5
    (76, 73),  # 1: A/C#  -> E5,  C#5
    (74, 71),  # 2: Bm    -> D5,  B4
    (73, 69),  # 3: F#m/A -> C#5, A4
    (71, 67),  # 4: G     -> B4,  G4
    (69, 66),  # 5: D/F#  -> A4,  F#4
    (71, 74),  # 6: G     -> B4,  D5
    (73, 76),  # 7: A     -> C#5, E5
)
MAX_GROOVE_CATCHUP_SLOTS: int = 2


class GrooveEngine:
    """Universal 60 Hz 5-mode accompaniment scheduler (`Sustain`, `Synth Pulse`, `Pop Strum`, `Ballad Arp`, `Classic Arp`)."""

    def __init__(self) -> None:
        self._active_notes: tuple[int, ...] = ()
        self._active_mode: GrooveKind = "sustain"
        self._block_chord_sounding: bool = False
        self._anchor_s: float = 0.0
        self._last_slot_count: int = -1

    def reset_and_silence(self, osc_bridge: SynthOscBridge | None = None) -> None:
        self._active_notes = ()
        self._block_chord_sounding = False
        self._last_slot_count = -1
        if osc_bridge is not None:
            osc_bridge.send_chord(())

    def tick(
        self,
        *,
        midi_notes: tuple[int, ...],
        mode: GrooveKind,
        bpm: int,
        now_s: float,
        osc_bridge: SynthOscBridge | None,
        canon_motif_step: int | None = None,
        key_index: int = 2,
    ) -> None:
        """Advance infinite sustain or hold-looping groove strictly while `midi_notes` is active."""
        assert math.isfinite(now_s)
        eff_bpm = max(30, min(260, bpm))

        if len(midi_notes) == 0:
            self._active_notes = ()
            self._active_mode = mode
            self._block_chord_sounding = False
            self._last_slot_count = -1
            if osc_bridge is not None:
                osc_bridge.send_chord(())
            return

        if mode == "sustain":
            self._active_notes = midi_notes
            self._active_mode = "sustain"
            self._block_chord_sounding = True
            self._last_slot_count = -1
            if osc_bridge is not None:
                osc_bridge.send_chord(midi_notes)
            return

        slot_dur_s = 30.0 / float(eff_bpm)
        assert slot_dur_s > 0.0

        if mode == "synth_pulse":
            gate_ms = max(90, min(1400, round(slot_dur_s * 740.0)))

            def _fire_pulse(slot_number: int) -> None:
                if osc_bridge is None:
                    return
                vel = _SYNTH_PULSE_VELS[slot_number % len(_SYNTH_PULSE_VELS)]
                for n_idx, note in enumerate(midi_notes):
                    n_vel = max(36, min(127, vel - (n_idx * 2)))
                    osc_bridge.send_arp_note(note, n_vel, gate_ms, companion=False)

            if midi_notes != self._active_notes or self._active_mode != "synth_pulse":
                if self._block_chord_sounding and osc_bridge is not None:
                    osc_bridge.send_chord(())
                    self._block_chord_sounding = False
                self._active_notes = midi_notes
                self._active_mode = "synth_pulse"
                self._anchor_s = now_s
                self._last_slot_count = 0
                _fire_pulse(0)
                return

            elapsed = max(0.0, now_s - self._anchor_s)
            slot_count = int(elapsed / slot_dur_s)
            if slot_count - self._last_slot_count > MAX_GROOVE_CATCHUP_SLOTS:
                self._last_slot_count = slot_count - 1
            for _ in range(MAX_GROOVE_CATCHUP_SLOTS):
                if self._last_slot_count >= slot_count:
                    break
                self._last_slot_count += 1
                _fire_pulse(self._last_slot_count)
            return

        if mode == "pop_strum":
            if midi_notes != self._active_notes or self._active_mode != "pop_strum":
                self._active_notes = midi_notes
                self._active_mode = "pop_strum"
                self._anchor_s = now_s
                self._last_slot_count = 0
                self._block_chord_sounding = True
                if osc_bridge is not None:
                    sent = osc_bridge.send_chord(midi_notes)
                    if not sent:
                        osc_bridge.send_strum(86, up_stroke=False)
                return

            elapsed = max(0.0, now_s - self._anchor_s)
            slot_count = int(elapsed / slot_dur_s)
            if slot_count - self._last_slot_count > MAX_GROOVE_CATCHUP_SLOTS:
                self._last_slot_count = slot_count - 1
            for _ in range(MAX_GROOVE_CATCHUP_SLOTS):
                if self._last_slot_count >= slot_count:
                    break
                self._last_slot_count += 1
                hit = _POP_STRUM_SLOTS[self._last_slot_count % len(_POP_STRUM_SLOTS)]
                if hit is not None and osc_bridge is not None:
                    vel, up_stroke = hit
                    osc_bridge.send_strum(vel, up_stroke=up_stroke)
            return

        # Arpeggio modes: "ballad_arp" (bass -> 5th -> root -> 3rd -> 5th) and "classic_arp"
        bass = midi_notes[0]
        u_low = midi_notes[1] if len(midi_notes) >= 2 else bass
        u_mid = midi_notes[2] if len(midi_notes) >= 3 else u_low
        u_high = midi_notes[-1]

        if mode == "ballad_arp":
            notes_8 = (bass, u_high, u_low, u_mid, u_high, u_low, u_mid, u_high)
            vels_8 = (82, 64, 68, 72, 66, 66, 70, 62)
            dur_ms = max(160, min(2600, round(slot_dur_s * 1750.0)))
        else:
            notes_8 = (bass, u_low, u_mid, u_high, u_mid, u_low, u_mid, u_high)
            vels_8 = (80, 64, 68, 74, 66, 62, 68, 64)
            dur_ms = max(160, min(2400, round(slot_dur_s * 1600.0)))

        def _fire_slot(slot_number: int) -> None:
            if osc_bridge is None:
                return
            s = slot_number % 8
            osc_bridge.send_arp_note(notes_8[s], vels_8[s], dur_ms, companion=False)
            if mode == "classic_arp" and canon_motif_step is not None:
                c_idx = canon_motif_step % len(_CANON_IN_D_MOTIF_IN_D)
                primary_d, echo_d = _CANON_IN_D_MOTIF_IN_D[c_idx]
                semitone_shift = ((key_index - 2 + 6) % 12) - 6
                if s in (0, 4):
                    m_note = max(36, min(96, primary_d + semitone_shift))
                    osc_bridge.send_arp_note(
                        m_note, 54, min(3200, dur_ms * 2), companion=True
                    )
                elif s in (2, 6):
                    e_note = max(36, min(96, echo_d + semitone_shift))
                    osc_bridge.send_arp_note(e_note, 44, dur_ms, companion=True)

        if midi_notes != self._active_notes or self._active_mode != mode:
            if self._block_chord_sounding and osc_bridge is not None:
                osc_bridge.send_chord(())
                self._block_chord_sounding = False
            self._active_notes = midi_notes
            self._active_mode = mode
            self._anchor_s = now_s
            self._last_slot_count = 0
            _fire_slot(0)
            return

        elapsed = max(0.0, now_s - self._anchor_s)
        slot_count = int(elapsed / slot_dur_s)
        if slot_count - self._last_slot_count > MAX_GROOVE_CATCHUP_SLOTS:
            self._last_slot_count = slot_count - 1
        for _ in range(MAX_GROOVE_CATCHUP_SLOTS):
            if self._last_slot_count >= slot_count:
                break
            self._last_slot_count += 1
            _fire_slot(self._last_slot_count)


# ---------------------------------------------------------------------------
# Non-blocking Windows Native File / Clipboard Dialog Helpers
# ---------------------------------------------------------------------------

_DIALOG_BUSY_LOCK = threading.Lock()
_DIALOG_BUSY: bool = False


def _read_windows_clipboard_text() -> str | None:
    if os.name != "nt":
        return None
    import ctypes

    CF_UNICODETEXT = 13
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    user32.GetClipboardData.restype = ctypes.c_void_p

    if not user32.OpenClipboard(0):
        return None
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return None
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            text = ctypes.wstring_at(ptr)
            return text[:MAX_CHORDPRO_CHARS]
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def open_windows_file_dialog(
    *,
    title: str,
    filter_spec: str,
    initial_dir: Path | None = None,
) -> Path | None:
    """Open native Windows `GetOpenFileNameW` dialog without `tkinter` dependencies."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class OPENFILENAMEW(ctypes.Structure):
        _fields_ = [
            ("lStructSize", wintypes.DWORD),
            ("hwndOwner", wintypes.HWND),
            ("hInstance", wintypes.HINSTANCE),
            ("lpstrFilter", wintypes.LPCWSTR),
            ("lpstrCustomFilter", wintypes.LPWSTR),
            ("nMaxCustFilter", wintypes.DWORD),
            ("nFilterIndex", wintypes.DWORD),
            ("lpstrFile", wintypes.LPWSTR),
            ("nMaxFile", wintypes.DWORD),
            ("lpstrFileTitle", wintypes.LPWSTR),
            ("nMaxFileTitle", wintypes.DWORD),
            ("lpstrInitialDir", wintypes.LPCWSTR),
            ("lpstrTitle", wintypes.LPCWSTR),
            ("Flags", wintypes.DWORD),
            ("nFileOffset", wintypes.WORD),
            ("nFileExtension", wintypes.WORD),
            ("lpstrDefExt", wintypes.LPCWSTR),
            ("lCustData", wintypes.LPARAM),
            ("lpfnHook", wintypes.LPVOID),
            ("lpTemplateName", wintypes.LPCWSTR),
            ("pvReserved", wintypes.LPVOID),
            ("dwReserved", wintypes.DWORD),
            ("FlagsEx", wintypes.DWORD),
        ]

    buf = ctypes.create_unicode_buffer(1024)
    ofn = OPENFILENAMEW()
    ofn.lStructSize = ctypes.sizeof(OPENFILENAMEW)
    ofn.hwndOwner = 0
    ofn.lpstrFilter = filter_spec
    ofn.nFilterIndex = 1
    ofn.lpstrFile = ctypes.cast(buf, wintypes.LPWSTR)
    ofn.nMaxFile = 1024
    ofn.lpstrInitialDir = str(initial_dir) if initial_dir is not None else None
    ofn.lpstrTitle = title
    # OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR = 0x00001808
    ofn.Flags = 0x00001808

    if ctypes.windll.comdlg32.GetOpenFileNameW(ctypes.byref(ofn)):
        chosen = buf.value.strip()
        if chosen:
            return Path(chosen).resolve()
    return None


def prompt_import_chordpro_async(
    on_imported: Callable[[SongSpec], None],
    *,
    songs_dir: Path | None = None,
) -> None:
    """Open native `.cho/.chopro/.txt` picker (falling back to clipboard ChordPro text) off-thread."""
    global _DIALOG_BUSY
    with _DIALOG_BUSY_LOCK:
        if _DIALOG_BUSY:
            return
        _DIALOG_BUSY = True

    def _worker() -> None:
        global _DIALOG_BUSY
        try:
            picked = open_windows_file_dialog(
                title="Import ChordPro or Chord Sheet into Conduct",
                filter_spec="ChordPro & Text Sheets (*.cho;*.chopro;*.chordpro;*.txt)\0*.cho;*.chopro;*.chordpro;*.txt\0All Files (*.*)\0*.*\0\0",
                initial_dir=resolve_songs_dir(songs_dir),
            )
            if picked is not None and picked.is_file():
                if picked.stat().st_size <= MAX_CHORDPRO_CHARS:
                    raw = picked.read_text(encoding="utf-8", errors="replace")
                    spec = import_chordpro_text(
                        raw,
                        songs_dir=songs_dir,
                        fallback_title=picked.stem.replace("_", " ").title(),
                    )
                    on_imported(spec)
                    return

            # Fallback: check if user copied ChordPro / chord progression to clipboard
            clip = _read_windows_clipboard_text()
            if clip and ("[" in clip or "{" in clip):
                spec = import_chordpro_text(
                    clip,
                    songs_dir=songs_dir,
                    fallback_title="Clipboard Progression",
                )
                on_imported(spec)
        except Exception as exc:
            if os.name == "nt":
                try:
                    import ctypes

                    ctypes.windll.user32.MessageBoxW(
                        0,
                        f"Could not import chord progression:\n{exc}",
                        "Conduct — Import Song",
                        0x30,
                    )
                except Exception:
                    pass
        finally:
            with _DIALOG_BUSY_LOCK:
                _DIALOG_BUSY = False

    threading.Thread(target=_worker, name="conduct-chordpro-import", daemon=True).start()


def prompt_open_soundfont_async(
    on_selected: Callable[[Path], None],
    *,
    initial_dir: Path | None = None,
) -> None:
    """Open native Windows `.sf2` SoundFont picker off-thread and validate `RIFF....sfbk` header."""
    global _DIALOG_BUSY
    with _DIALOG_BUSY_LOCK:
        if _DIALOG_BUSY:
            return
        _DIALOG_BUSY = True

    def _worker() -> None:
        global _DIALOG_BUSY
        try:
            picked = open_windows_file_dialog(
                title="Load Custom SoundFont (.sf2) into Conduct",
                filter_spec="SoundFont 2 Banks (*.sf2)\0*.sf2;*.SF2\0All Files (*.*)\0*.*\0\0",
                initial_dir=initial_dir or (_REPO_ROOT / "assets"),
            )
            if picked is not None:
                if not verify_soundfont_header(picked):
                    raise ValueError(
                        f"`{picked.name}` is not a valid RIFF/sfbk SoundFont (.sf2) file."
                    )
                on_selected(picked)
        except Exception as exc:
            if os.name == "nt":
                try:
                    import ctypes

                    ctypes.windll.user32.MessageBoxW(
                        0,
                        f"Could not load SoundFont:\n{exc}",
                        "Conduct — SoundFont",
                        0x30,
                    )
                except Exception:
                    pass
        finally:
            with _DIALOG_BUSY_LOCK:
                _DIALOG_BUSY = False

    threading.Thread(target=_worker, name="conduct-sf2-picker", daemon=True).start()
