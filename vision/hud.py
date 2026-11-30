"""Minimal Gesture Synth Visual HUD, Tight-ROI Compositor & Clickable Chrome.

Optimized for low-CPU 60 FPS rendering:
  - Pre-baked `uint16` integer glow dot sprite blitted strictly onto `27x27` landmark ROIs.
  - LRU-cached `uint8` BGRA rounded pill & preset-bar sprites (zero per-frame mask rebuilds).
  - C++ SIMD in-place `cv2.multiply` edge vignette on narrow top/bottom strips only.
  - Tight bounding-box half-res Gaussian waveform bloom + crisp anti-aliased core.
  - Cached Pillow serif Roman numerals (`I`–`VII`), 7 preset bars (`1`–`7`), `-` / `+` live
    volume controls, and toggleable `?` Visual Gesture Guide.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import os
from pathlib import Path
import socket
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pythonosc.osc_packet import OscPacket

from vision.gestures import Point2D, ScaleDegree, StabilizedGestureState, VoicingKind, clamp_unit
from vision.harmony import (
    PRESET_NAMES,
    ThereminState,
    VoicedChord,
    build_theremin_scale_rail,
    diatonic_scale_chord_labels,
    parse_key_index,
)
from vision.looper import LooperSnapshot
from vision.songbook import PracticeSnapshot, SongSpec

LOCALHOST: str = "127.0.0.1"
DEFAULT_WAVE_PORT: int = 9001
WAVE_EXPECTED_SAMPLES: int = 128
WAVE_RENDER_POINTS: int = 256

# Explicit upper bounds (TigerStyle)
MAX_WAVE_DATAGRAMS_PER_FRAME: int = 32
MAX_CACHED_TEXT_SPRITES: int = 256
MAX_CACHED_PILL_SPRITES: int = 128
MAX_CLICK_QUEUE: int = 16


@dataclass(frozen=True)
class HitBox:
    action_id: str
    x0: int
    y0: int
    x1: int
    y1: int

    def contains(self, x: int, y: int) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


class WaveOscReceiver:
    """Non-blocking localhost UDP receiver for `/vis/wave` 128-float packets on `127.0.0.1:9001`."""

    def __init__(self, port: int = DEFAULT_WAVE_PORT) -> None:
        if not (1 <= port <= 65535):
            raise ValueError(f"wave port out of range: {port}")
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((LOCALHOST, port))
        self._sock.setblocking(False)
        assert self._sock.getsockname()[0] == LOCALHOST

        self._smoothed: np.ndarray = np.zeros(WAVE_EXPECTED_SAMPLES, dtype=np.float32)
        self._closed = False
        self.packets_received: int = 0

    def poll_waveform(self) -> np.ndarray:
        """Drain up to `MAX_WAVE_DATAGRAMS_PER_FRAME` UDP packets without blocking; return smoothed wave."""
        if self._closed:
            return self._smoothed

        latest: np.ndarray | None = None
        for _ in range(MAX_WAVE_DATAGRAMS_PER_FRAME):
            try:
                raw, addr = self._sock.recvfrom(2048)
            except (BlockingIOError, InterruptedError, ConnectionResetError, OSError):
                break
            if addr[0] != LOCALHOST:
                continue
            parsed = decode_vis_wave_datagram(raw)
            if parsed is not None:
                latest = parsed
                self.packets_received += 1

        if latest is not None:
            if latest.shape[0] != WAVE_EXPECTED_SAMPLES:
                x_src = np.linspace(0.0, 1.0, num=latest.shape[0], dtype=np.float32)
                x_dst = np.linspace(
                    0.0, 1.0, num=WAVE_EXPECTED_SAMPLES, dtype=np.float32
                )
                latest = np.interp(x_dst, x_src, latest).astype(np.float32)
            self._smoothed = (
                np.float32(0.62) * latest + np.float32(0.38) * self._smoothed
            )
        else:
            self._smoothed *= np.float32(0.90)

        return self._smoothed

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._sock.close()
            except OSError:
                pass


def decode_vis_wave_datagram(raw: bytes) -> np.ndarray | None:
    """Fast-path binary OSC decoder for `/vis/wave` float32 slices, with `OscPacket` fallback."""
    if len(raw) < 24:
        return None

    if raw.startswith(b"/vis/wave\x00\x00\x00,"):
        comma_end = raw.find(b"\x00", 12)
        if comma_end > 13:
            count = comma_end - 13
            payload_offset = (comma_end + 4) & ~3
            expected_end = payload_offset + (count * 4)
            if (
                16 <= count <= 512
                and expected_end <= len(raw)
                and raw[13:comma_end] == (b"f" * count)
            ):
                arr = np.frombuffer(
                    raw, dtype=">f4", count=count, offset=payload_offset
                ).astype(np.float32)
                if np.all(np.isfinite(arr)):
                    return np.clip(arr, -1.0, 1.0)

    try:
        pkt = OscPacket(raw)
        for timed in pkt.messages:
            msg = timed.message
            if msg.address == "/vis/wave" and 16 <= len(msg.params) <= 512:
                vals = np.asarray(msg.params, dtype=np.float32)
                if np.all(np.isfinite(vals)):
                    return np.clip(vals, -1.0, 1.0)
    except Exception:
        return None
    return None


def _load_font(
    candidates: Sequence[str], size_px: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    win_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    search_paths: list[str] = []
    for name in candidates:
        search_paths.append(str(win_fonts / name))
        search_paths.append(name)

    for candidate in search_paths:
        try:
            return ImageFont.truetype(candidate, size=size_px)
        except OSError:
            continue
    return ImageFont.load_default()


def _build_glow_dot_u16(radius_outer: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Pre-compute integer `(premul_bgr_u16, inv_alpha_u16)` of shape `(2R+1, 2R+1, 3)` for fast ROI blits."""
    size = radius_outer * 2 + 1
    yy, xx = np.mgrid[-radius_outer : radius_outer + 1, -radius_outer : radius_outer + 1]
    dist = np.sqrt((xx * xx + yy * yy).astype(np.float32))

    halo = 0.40 * np.exp(-0.5 * ((dist / 4.8) ** 2))
    core = np.clip((3.2 - dist) / 1.35, 0.0, 1.0)
    alpha = np.clip(np.maximum(halo, core), 0.0, 1.0)
    alpha[dist > radius_outer] = 0.0

    alpha_u16 = np.round(alpha * 256.0).astype(np.uint16)[..., None]
    inv_alpha_u16 = 256 - alpha_u16

    bgr = np.zeros((size, size, 3), dtype=np.float32)
    bgr[..., 0] = 245.0 + 10.0 * core
    bgr[..., 1] = 248.0 + 7.0 * core
    bgr[..., 2] = 255.0

    premul_u16 = np.round(bgr * alpha[..., None] * 256.0).astype(np.uint16)
    return premul_u16, inv_alpha_u16


def _render_golden_hand_icon(
    *,
    thumb: bool,
    index: bool,
    middle: bool,
    ring: bool,
    pinky: bool,
    mirror_right: bool = False,
    tone: str = "gold",  # "gold" | "bright" | "emerald"
    size_px: int = 30,
) -> np.ndarray:
    """Render a crisp 2x-supersampled golden hand-gesture silhouette (`LANCZOS` downscaled to BGRA)."""
    s = 2
    dim = 64 * s
    img = Image.new("RGBA", (dim, dim), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if tone == "bright":
        fill = (255, 234, 154, 255)
        hi = (255, 250, 218, 255)
        outline = (118, 84, 22, 240)
        crease = (145, 104, 34, 210)
    elif tone == "emerald":
        fill = (128, 246, 178, 255)
        hi = (212, 255, 228, 255)
        outline = (24, 96, 56, 240)
        crease = (36, 125, 74, 210)
    else:
        fill = (240, 198, 108, 244)
        hi = (255, 232, 168, 240)
        outline = (92, 66, 22, 225)
        crease = (128, 92, 32, 200)

    def sc(v: float) -> float:
        return v * s

    # 1. Extended fingers drawn cleanly behind palm seam (Left palm facing camera: pinky left -> index right)
    finger_defs = (
        (17.5, 34.0, 14.0, 6.2, pinky),
        (25.5, 31.5, 8.5, 6.6, ring),
        (34.0, 30.5, 5.5, 6.8, middle),
        (42.5, 32.0, 9.5, 6.8, index),
    )
    for fx, base_y, tip_y, width, is_ext in finger_defs:
        hw = width * 0.5
        if is_ext:
            # Outer bronze rim + warm golden capsule + inner sheen highlight
            draw.rounded_rectangle(
                (sc(fx - hw - 1.0), sc(tip_y - 1.0), sc(fx + hw + 1.0), sc(base_y + 4.0)),
                radius=round(sc(hw + 1.0)),
                fill=outline,
            )
            draw.rounded_rectangle(
                (sc(fx - hw), sc(tip_y), sc(fx + hw), sc(base_y + 3.5)),
                radius=round(sc(hw)),
                fill=fill,
            )
            draw.rounded_rectangle(
                (sc(fx - hw * 0.45), sc(tip_y + 2.0), sc(fx + hw * 0.2), sc(base_y - 2.0)),
                radius=round(sc(hw * 0.3)),
                fill=hi,
            )

    # 2. Thumb (extended diagonally out to right of Left palm)
    if thumb:
        t_pts = [
            (sc(43.0), sc(47.0)),
            (sc(57.5), sc(29.0)),
        ]
        draw.line(t_pts, fill=outline, width=round(sc(9.2)), joint="curve")
        draw.ellipse(
            (sc(53.0), sc(24.5), sc(62.0), sc(33.5)),
            fill=outline,
        )
        draw.line(t_pts, fill=fill, width=round(sc(7.0)), joint="curve")
        draw.ellipse(
            (sc(54.0), sc(25.5), sc(61.0), sc(32.5)),
            fill=fill,
        )

    # 3. Sculpted rounded palm + wrist base
    draw.rounded_rectangle(
        (sc(13.5), sc(31.5), sc(47.5), sc(57.5)),
        radius=round(sc(11.0)),
        fill=fill,
        outline=outline,
        width=round(sc(1.4)),
    )
    draw.rounded_rectangle(
        (sc(22.0), sc(52.0), sc(39.0), sc(61.0)),
        radius=round(sc(4.5)),
        fill=fill,
        outline=outline,
        width=round(sc(1.2)),
    )
    # Soft palm sheen
    draw.ellipse(
        (sc(20.0), sc(37.0), sc(38.0), sc(51.0)),
        fill=(hi[0], hi[1], hi[2], 70),
    )

    # 4. Curled finger knuckle bumps across top of palm (makes folded fingers unmistakable!)
    for fx, base_y, _tip_y, width, is_ext in finger_defs:
        if not is_ext:
            hw = width * 0.52
            draw.rounded_rectangle(
                (sc(fx - hw), sc(base_y - 3.5), sc(fx + hw), sc(base_y + 4.5)),
                radius=round(sc(hw)),
                fill=fill,
                outline=crease,
                width=round(sc(1.3)),
            )

    # 5. Tucked thumb resting across palm when thumb=False
    if not thumb:
        draw.line(
            [(sc(45.5), sc(46.0)), (sc(33.5), sc(41.5))],
            fill=crease,
            width=round(sc(8.2)),
        )
        draw.ellipse(
            (sc(29.8), sc(37.6), sc(37.8), sc(45.6)),
            fill=crease,
        )
        draw.line(
            [(sc(45.0), sc(45.5)), (sc(34.0), sc(41.5))],
            fill=fill,
            width=round(sc(6.0)),
        )
        draw.ellipse(
            (sc(30.8), sc(38.5), sc(37.0), sc(44.7)),
            fill=fill,
        )

    if mirror_right:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    resized = img.resize((size_px, size_px), Image.Resampling.LANCZOS)
    rgba = np.array(resized, dtype=np.uint8)
    return rgba[..., [2, 1, 0, 3]].copy()


def _build_hand_icon_bank(size_px: int = 30) -> dict[tuple[str, bool, str], np.ndarray]:
    """Pre-bake all golden hand gesture silhouettes once at HUD initialization (0 ms/frame)."""
    shapes: dict[str, tuple[bool, bool, bool, bool, bool]] = {
        "I": (False, True, False, False, False),
        "II": (False, True, True, False, False),
        "III": (False, True, True, True, False),
        "IV": (False, True, True, True, True),
        "V": (True, True, True, True, True),
        "VI": (False, True, False, False, True),
        "VII": (True, True, False, False, True),
        "low": (True, True, False, False, False),
        "high": (False, True, False, False, False),
        "fist": (False, False, False, False, False),
        "open": (True, True, True, True, True),
    }
    bank: dict[tuple[str, bool, str], np.ndarray] = {}
    for key, (t, i, m, r, p) in shapes.items():
        for mirror_right in (False, True):
            for tone in ("gold", "bright", "emerald"):
                bank[(key, mirror_right, tone)] = _render_golden_hand_icon(
                    thumb=t,
                    index=i,
                    middle=m,
                    ring=r,
                    pinky=p,
                    mirror_right=mirror_right,
                    tone=tone,
                    size_px=size_px,
                )
    return bank


def _blit_bgra_sprite(
    canvas_bgr: np.ndarray,
    sprite_bgra: np.ndarray,
    x: int,
    y: int,
) -> None:
    """Alpha-composite a cached `uint8` BGRA sprite onto a tight `canvas_bgr` ROI slice."""
    h, w = canvas_bgr.shape[:2]
    sh, sw = sprite_bgra.shape[:2]

    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(w, x + sw)
    y1 = min(h, y + sh)
    if x0 >= x1 or y0 >= y1:
        return

    sx0 = x0 - x
    sy0 = y0 - y
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)

    sub_sprite = sprite_bgra[sy0:sy1, sx0:sx1]
    roi = canvas_bgr[y0:y1, x0:x1]

    alpha = sub_sprite[..., 3:4].astype(np.uint16)
    inv_alpha = 255 - alpha
    roi[:] = (
        (
            sub_sprite[..., :3].astype(np.uint16) * alpha
            + roi.astype(np.uint16) * inv_alpha
            + 127
        )
        // 255
    ).astype(np.uint8)


@dataclass
class HudUiState:
    """Interactive HUD & mouse state."""

    mouse_x: int = -1
    mouse_y: int = -1
    show_guide: bool = True
    show_songbook: bool = False
    songbook_page: int = 0
    show_sf2_menu: bool = False
    show_inspector: bool = False
    preset_banner_until: float = 0.0
    volume_banner_until: float = 0.0
    _pending_clicks: list[tuple[int, int]] | None = None

    def __post_init__(self) -> None:
        if self._pending_clicks is None:
            self._pending_clicks = []

    def on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        self.mouse_x = x
        self.mouse_y = y
        if event == cv2.EVENT_LBUTTONDOWN and self._pending_clicks is not None:
            if len(self._pending_clicks) < MAX_CLICK_QUEUE:
                self._pending_clicks.append((x, y))

    def drain_clicks(self) -> list[tuple[int, int]]:
        if not self._pending_clicks:
            return []
        out = list(self._pending_clicks)
        self._pending_clicks.clear()
        return out


class GestureSynthHud:
    """High-FPS minimal HUD renderer with cached Pillow/BGRA sprites and tight-ROI waveform."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        assert width >= 320 and height >= 240
        self._vignette_shape: tuple[int, int] = (0, 0)
        self._top_vignette_u8: np.ndarray | None = None
        self._bot_vignette_u8: np.ndarray | None = None
        self._top_vig_h: int = 0
        self._bot_vig_y0: int = 0

        self._dot_premul_u16, self._dot_inv_a_u16 = _build_glow_dot_u16(radius_outer=12)
        self._smoothed_hands: dict[str, np.ndarray] = {}

        # Precompute waveform x-interpolation & raised-cosine edge taper once
        self._wave_x_src = np.linspace(0.0, 1.0, num=WAVE_EXPECTED_SAMPLES, dtype=np.float32)
        self._wave_x_dst = np.linspace(0.0, 1.0, num=WAVE_RENDER_POINTS, dtype=np.float32)
        edge = max(4, int(WAVE_RENDER_POINTS * 0.06))
        window = np.ones(WAVE_RENDER_POINTS, dtype=np.float32)
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, num=edge, dtype=np.float32)))
        window[:edge] = ramp
        window[-edge:] = ramp[::-1]
        self._wave_window = window

        self._font_roman = _load_font(
            ("georgia.ttf", "timesbd.ttf", "times.ttf", "pala.ttf", "DejaVuSerif.ttf"),
            size_px=78,
        )
        self._font_subtitle = _load_font(
            ("segoeuib.ttf", "segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"),
            size_px=19,
        )
        self._font_pill = _load_font(
            ("segoeuib.ttf", "segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"),
            size_px=14,
        )
        self._font_tiny = _load_font(
            ("segoeuib.ttf", "segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"),
            size_px=11,
        )
        self._font_symbol_sm = _load_font(
            ("seguisym.ttf", "segoeuib.ttf", "DejaVuSans.ttf"),
            size_px=12,
        )
        self._font_symbol_lg = _load_font(
            ("seguisym.ttf", "segoeuib.ttf", "DejaVuSans.ttf"),
            size_px=38,
        )
        self._font_guide_title = _load_font(
            ("georgia.ttf", "segoeuib.ttf", "arialbd.ttf"),
            size_px=26,
        )
        self._font_guide_head = _load_font(
            ("segoeuib.ttf", "arialbd.ttf", "segoeui.ttf"),
            size_px=16,
        )
        self._font_guide_body = _load_font(
            ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"),
            size_px=15,
        )

        self._text_cache: OrderedDict[tuple[object, ...], np.ndarray] = OrderedDict()
        self._pill_cache: OrderedDict[tuple[object, ...], np.ndarray] = OrderedDict()
        self._hand_icons: dict[tuple[str, bool, str], np.ndarray] = _build_hand_icon_bank(
            size_px=30
        )
        self._guide_card_cache: tuple[int, int, np.ndarray] | None = None
        self.hitboxes: list[HitBox] = []
        self.last_layout_boxes: dict[str, tuple[int, int, int, int]] = {}

        self._ensure_vignette(width, height)

    def _ensure_vignette(self, w: int, h: int) -> None:
        if (
            self._vignette_shape == (h, w)
            and self._top_vignette_u8 is not None
            and self._bot_vignette_u8 is not None
        ):
            return

        top_h = max(1, int(h * 0.14))
        bot_y0 = min(h - 1, int(h * 0.70))
        bot_h = h - bot_y0

        top_y = np.linspace(0.0, 1.0, num=top_h, dtype=np.float32)
        top_gain = 1.0 - 0.22 * (1.0 - top_y)
        top_u8 = np.round(top_gain * 255.0).astype(np.uint8).reshape((top_h, 1, 1))
        self._top_vignette_u8 = np.broadcast_to(top_u8, (top_h, w, 3)).copy()

        bot_y = np.linspace(0.0, 1.0, num=bot_h, dtype=np.float32)
        bot_gain = 1.0 - 0.40 * (bot_y**1.35)
        bot_u8 = np.round(bot_gain * 255.0).astype(np.uint8).reshape((bot_h, 1, 1))
        self._bot_vignette_u8 = np.broadcast_to(bot_u8, (bot_h, w, 3)).copy()

        self._top_vig_h = top_h
        self._bot_vig_y0 = bot_y0
        self._vignette_shape = (h, w)

    def _get_pill_bgra(
        self,
        width: int,
        height: int,
        fill_bgr: tuple[int, int, int],
        alpha_u8: int,
        border_rgba: tuple[int, int, int, int] | None,
        radius: int,
    ) -> np.ndarray:
        key = (width, height, fill_bgr, alpha_u8, border_rgba, radius)
        cached = self._pill_cache.get(key)
        if cached is not None:
            self._pill_cache.move_to_end(key)
            return cached

        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        fill_rgba = (fill_bgr[2], fill_bgr[1], fill_bgr[0], alpha_u8)
        r = max(2, min(radius, width // 2, height // 2))
        draw.rounded_rectangle(
            (0, 0, width - 1, height - 1),
            radius=r,
            fill=fill_rgba,
            outline=border_rgba,
            width=1 if border_rgba is not None else 0,
        )
        rgba_arr = np.array(img, dtype=np.uint8)
        bgra_arr = rgba_arr[..., [2, 1, 0, 3]].copy()

        if len(self._pill_cache) >= MAX_CACHED_PILL_SPRITES:
            self._pill_cache.popitem(last=False)
        self._pill_cache[key] = bgra_arr
        return bgra_arr

    def _get_text_sprite(
        self,
        text: str,
        font_key: str,
        rgba: tuple[int, int, int, int],
        shadow: bool = True,
    ) -> np.ndarray:
        cache_key = (text, font_key, rgba, shadow)
        cached = self._text_cache.get(cache_key)
        if cached is not None:
            self._text_cache.move_to_end(cache_key)
            return cached

        font_map = {
            "roman": self._font_roman,
            "subtitle": self._font_subtitle,
            "pill": self._font_pill,
            "tiny": self._font_tiny,
            "symbol_sm": self._font_symbol_sm,
            "symbol_lg": self._font_symbol_lg,
            "guide_title": self._font_guide_title,
            "guide_head": self._font_guide_head,
            "guide_body": self._font_guide_body,
        }
        font = font_map[font_key]

        dummy = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
        d0 = ImageDraw.Draw(dummy)
        bbox = d0.textbbox((0, 0), text, font=font)
        pad = 8 if shadow else 3
        tw = max(4, round(bbox[2] - bbox[0]) + pad * 2)
        th = max(4, round(bbox[3] - bbox[1]) + pad * 2)

        img = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        ox = pad - round(bbox[0])
        oy = pad - round(bbox[1])

        if shadow:
            shadow_alpha = min(190, int(rgba[3] * 0.72))
            draw.text((ox + 2, oy + 3), text, font=font, fill=(8, 8, 14, shadow_alpha))
            if font_key == "roman":
                glow_a = min(80, int(rgba[3] * 0.30))
                for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                    draw.text(
                        (ox + dx, oy + dy),
                        text,
                        font=font,
                        fill=(rgba[0], rgba[1], rgba[2], glow_a),
                    )

        draw.text((ox, oy), text, font=font, fill=rgba)
        rgba_arr = np.array(img, dtype=np.uint8)
        bgra_arr = rgba_arr[..., [2, 1, 0, 3]].copy()

        if len(self._text_cache) >= MAX_CACHED_TEXT_SPRITES:
            self._text_cache.popitem(last=False)
        self._text_cache[cache_key] = bgra_arr
        return bgra_arr

    def render_frame(
        self,
        canvas_bgr: np.ndarray,
        *,
        hand_landmarks_by_side: dict[str, Sequence[Point2D]],
        state: StabilizedGestureState,
        voiced: VoicedChord,
        wave_samples: np.ndarray,
        preset_index: int,
        master_volume: float = 0.75,
        left_hand_only: bool = False,
        diatonic_lock: bool = True,
        accidental_shift_enabled: bool = False,
        vol_dynamic: bool = False,
        flt_dynamic: bool = True,
        midi_label: str = "MIDI: Off",
        midi_active: bool = False,
        local_audio_enabled: bool = True,
        play_mode: str = "Chords",
        theremin_state: ThereminState | None = None,
        practice: PracticeSnapshot | None = None,
        songs: Sequence[SongSpec] = (),
        recording_active: bool = False,
        recorded_count: int = 0,
        looper_snap: LooperSnapshot | None = None,
        groove_label: str = "Groove: Sustain",
        groove_active: bool = False,
        free_play_bpm: int = 82,
        sf2_label: str = "SF2: GeneralUser",
        soundfonts: Sequence[Path] = (),
        active_sf2_path: Path | None = None,
        ui: HudUiState,
        now_s: float,
        capture_fps: float = 0.0,
        render_fps: float = 0.0,
        infer_fps: float = 0.0,
    ) -> list[HitBox]:
        """Render all HUD layers inside tight ROIs onto `canvas_bgr` and return `HitBox`es."""
        h, w = canvas_bgr.shape[:2]
        self._ensure_vignette(w, h)
        assert self._top_vignette_u8 is not None and self._bot_vignette_u8 is not None
        self.last_layout_boxes = {}

        # 1. C++ SIMD in-place vignette on narrow top & bottom strips (zero float32 allocations)
        top_roi = canvas_bgr[: self._top_vig_h]
        cv2.multiply(top_roi, self._top_vignette_u8, dst=top_roi, scale=1.0 / 255.0)
        bot_roi = canvas_bgr[self._bot_vig_y0 :]
        cv2.multiply(bot_roi, self._bot_vignette_u8, dst=bot_roi, scale=1.0 / 255.0)

        # 2. Soft glowing white 21-point hand landmarks (tight 25x25 integer ROI blits)
        self._draw_glowing_landmarks(canvas_bgr, hand_landmarks_by_side)

        is_theremin = play_mode == "Theremin"
        loop_playing = looper_snap is not None and looper_snap.phase == "playing"
        wave_active = (
            (theremin_state is not None and theremin_state.active) or loop_playing
            if is_theremin
            else (state.degree is not None or loop_playing)
        )

        # 3. Tight-ROI bottom glowing magenta/purple oscilloscope ribbon
        self._draw_glowing_waveform(canvas_bgr, wave_samples, active=wave_active)
        self.last_layout_boxes["waveform"] = (0, h - 125, w, h)

        # 4. Centered serif Roman numeral (Chords) OR Theremin Pitch + Right-edge Pitch Rail
        if is_theremin and theremin_state is not None:
            self._draw_theremin_pitch_rail(
                canvas_bgr,
                key_name=voiced.key_name,
                theremin=theremin_state,
            )
            self._draw_theremin_readout(
                canvas_bgr,
                key_name=voiced.key_name,
                theremin=theremin_state,
                left_hand_only=left_hand_only,
            )
        else:
            self._draw_chord_readout(canvas_bgr, voiced=voiced, state=state)

        # 5. Minimal clickable top-left & top-right corner chrome
        hitboxes: list[HitBox] = []
        self._draw_top_left_controls(
            canvas_bgr,
            hitboxes=hitboxes,
            key_name=voiced.key_name,
            play_mode=play_mode,
            theremin_snap=(theremin_state.scale_snap if theremin_state is not None else True),
            master_volume=master_volume,
            show_vol_toast=(now_s <= ui.volume_banner_until),
            left_hand_only=left_hand_only,
            diatonic_lock=diatonic_lock,
            accidental_shift_enabled=accidental_shift_enabled,
            vol_dynamic=vol_dynamic,
            flt_dynamic=flt_dynamic,
            midi_label=midi_label,
            midi_active=midi_active,
            local_audio_enabled=local_audio_enabled,
            show_songbook=ui.show_songbook,
            has_active_song=(practice is not None),
            recording_active=recording_active,
            recorded_count=recorded_count,
            looper_snap=looper_snap,
            groove_label=groove_label,
            groove_active=groove_active,
            free_play_bpm=free_play_bpm,
            sf2_label=sf2_label,
            show_sf2_menu=ui.show_sf2_menu,
            show_guide=ui.show_guide,
            now_s=now_s,
            mouse_xy=(ui.mouse_x, ui.mouse_y),
        )
        self._draw_top_right_presets(
            canvas_bgr,
            hitboxes=hitboxes,
            preset_index=preset_index,
            volume=state.volume,
            filter_cutoff=state.filter_cutoff,
            show_preset_name=(now_s <= ui.preset_banner_until),
            mouse_xy=(ui.mouse_x, ui.mouse_y),
        )

        # 5b. Guided Practice Strip at top-center (always playable alongside edge-docked side guides!)
        if (
            practice is not None
            and not is_theremin
            and not ui.show_songbook
            and not ui.show_sf2_menu
        ):
            self._draw_practice_strip(
                canvas_bgr,
                practice=practice,
                hitboxes=hitboxes,
                mouse_xy=(ui.mouse_x, ui.mouse_y),
            )

        # 5c. Live vertical `Vol: Hand Y` meter in Chord Mode (coordinated cleanly with Right Guide)
        if not is_theremin and vol_dynamic:
            self._draw_vertical_volume_meter(
                canvas_bgr,
                volume=state.volume,
                right_guide_visible=ui.show_guide,
            )

        # 6. Edge-docked playable side guides (`LEFT HAND` & `RIGHT HAND` — zero center obstruction!)
        if ui.show_guide:
            self._draw_side_guides(
                canvas_bgr,
                key_name=voiced.key_name,
                play_mode=play_mode,
                state=state,
                practice=practice,
                diatonic_lock=diatonic_lock,
                accidental_shift_enabled=accidental_shift_enabled,
                left_drawer_open=(ui.show_songbook or ui.show_sf2_menu),
                hitboxes=hitboxes,
                mouse_xy=(ui.mouse_x, ui.mouse_y),
            )

        # 5d. Translucent Songbook Drawer (`s` key or `Songs` pill)
        if ui.show_songbook:
            self._draw_songbook_drawer(
                canvas_bgr,
                songs=songs,
                active_song_id=(practice.song.id if practice is not None else None),
                page=ui.songbook_page,
                hitboxes=hitboxes,
                mouse_xy=(ui.mouse_x, ui.mouse_y),
            )

        # 5e. Translucent SoundFont `.sf2` Hot-Swap Drawer (`u` key or `SF2` pill)
        if ui.show_sf2_menu:
            self._draw_sf2_drawer(
                canvas_bgr,
                soundfonts=soundfonts,
                active_sf2_path=active_sf2_path,
                hitboxes=hitboxes,
                mouse_xy=(ui.mouse_x, ui.mouse_y),
            )

        # 7. Optional `i` compact technical inspector (shows Render FPS vs Camera/Track FPS)
        if ui.show_inspector:
            self._draw_compact_inspector(
                canvas_bgr,
                capture_fps=capture_fps,
                render_fps=render_fps,
                infer_fps=infer_fps,
                master_volume=master_volume,
                midi_notes=voiced.midi_notes,
            )

        self.hitboxes = hitboxes
        return hitboxes

    def _draw_glowing_landmarks(
        self,
        canvas: np.ndarray,
        hands: dict[str, Sequence[Point2D]],
    ) -> None:
        h, w = canvas.shape[:2]
        rad = self._dot_premul_u16.shape[0] // 2
        active_sides = set(hands.keys())

        for stale in list(self._smoothed_hands.keys()):
            if stale not in active_sides:
                del self._smoothed_hands[stale]

        for side, lms in hands.items():
            if len(lms) == 0:
                continue
            target_xy = np.array(
                [[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32
            )
            prev = self._smoothed_hands.get(side)
            if prev is None or prev.shape != target_xy.shape:
                curr = target_xy
            else:
                curr = prev + 0.54 * (target_xy - prev)
            self._smoothed_hands[side] = curr

            for px_f, py_f in curr:
                cx = round(float(px_f))
                cy = round(float(py_f))
                x0 = max(0, cx - rad)
                y0 = max(0, cy - rad)
                x1 = min(w, cx + rad + 1)
                y1 = min(h, cy + rad + 1)
                if x0 >= x1 or y0 >= y1:
                    continue

                sx0 = x0 - (cx - rad)
                sy0 = y0 - (cy - rad)
                sx1 = sx0 + (x1 - x0)
                sy1 = sy0 + (y1 - y0)

                roi = canvas[y0:y1, x0:x1]
                inv_a = self._dot_inv_a_u16[sy0:sy1, sx0:sx1]
                premul = self._dot_premul_u16[sy0:sy1, sx0:sx1]
                roi[:] = np.minimum(
                    255, (roi.astype(np.uint16) * inv_a + premul) >> 8
                ).astype(np.uint8)

    def _draw_glowing_waveform(
        self,
        canvas: np.ndarray,
        wave: np.ndarray,
        *,
        active: bool,
    ) -> None:
        h, w = canvas.shape[:2]
        base_y_screen = h - 42

        interp_wave = np.interp(self._wave_x_dst, self._wave_x_src, wave)
        amp_px = 40.0 if active else 22.0
        xs = np.linspace(0, w - 1, num=WAVE_RENDER_POINTS, dtype=np.int32)
        ys_screen = np.clip(
            np.round(base_y_screen - interp_wave * self._wave_window * amp_px).astype(
                np.int32
            ),
            h - 125,
            h - 6,
        )

        # Tight dynamic vertical ROI around the live waveform excursion!
        roi_y0 = max(0, int(np.min(ys_screen)) - 16)
        roi_y1 = min(h, int(np.max(ys_screen)) + 17)
        if roi_y1 - roi_y0 < 12:
            return

        roi = canvas[roi_y0:roi_y1, :]
        rh = roi.shape[0]
        ys_local = ys_screen - roi_y0
        pts_full = np.column_stack((xs, ys_local)).reshape((-1, 1, 2))

        # Render bloom at half horizontal/vertical resolution -> 4x faster GaussianBlur!
        hw = max(64, w // 2)
        hh = max(8, rh // 2)
        glow_small = np.zeros((hh, hw, 3), dtype=np.uint8)
        pts_half = np.column_stack((xs >> 1, ys_local >> 1)).reshape((-1, 1, 2))
        cv2.polylines(glow_small, [pts_half], False, (205, 55, 175), 6, cv2.LINE_AA)
        cv2.polylines(glow_small, [pts_half], False, (245, 95, 220), 3, cv2.LINE_AA)
        glow_small = cv2.GaussianBlur(glow_small, (7, 7), 0)
        glow_up = cv2.resize(glow_small, (w, rh), interpolation=cv2.INTER_LINEAR)

        energy = float(np.max(np.abs(interp_wave)))
        glow_gain = 0.88 if (active or energy > 0.015) else 0.34
        cv2.addWeighted(roi, 1.0, glow_up, glow_gain, 0.0, dst=roi)

        core_bgr = (255, 215, 252) if (active or energy > 0.015) else (185, 120, 178)
        cv2.polylines(roi, [pts_full], False, core_bgr, 2, cv2.LINE_AA)

    def _draw_chord_readout(
        self,
        canvas: np.ndarray,
        *,
        voiced: VoicedChord,
        state: StabilizedGestureState,
    ) -> None:
        h, w = canvas.shape[:2]
        if voiced.degree is None:
            hint = self._get_text_sprite(
                "Show left hand to play",
                "subtitle",
                (235, 238, 245, 138),
                shadow=True,
            )
            hx = (w - hint.shape[1]) // 2
            hy = h - 102
            _blit_bgra_sprite(canvas, hint, hx, hy)
            return

        roman_rgba = (
            (255, 224, 132, 255)
            if state.quality == "Major"
            else (226, 200, 146, 192)
        )
        roman_sprite = self._get_text_sprite(
            voiced.degree, "roman", roman_rgba, shadow=True
        )
        rx = (w - roman_sprite.shape[1]) // 2
        ry = h - 178
        _blit_bgra_sprite(canvas, roman_sprite, rx, ry)

        if voiced.accidental_shift != 0:
            acc_char = "\u266f" if voiced.accidental_shift > 0 else "\u266d"
            acc_sp = self._get_text_sprite(
                acc_char, "symbol_lg", (255, 228, 138, 255), shadow=True
            )
            _blit_bgra_sprite(
                canvas, acc_sp, rx + roman_sprite.shape[1] - 6, ry + 6
            )

        sub_text = f"{voiced.subtitle}   \u2022   {voiced.chord_symbol}"
        sub_rgba = (
            (248, 244, 234, 235)
            if state.quality == "Major"
            else (225, 222, 218, 198)
        )
        sub_sprite = self._get_text_sprite(sub_text, "subtitle", sub_rgba, shadow=True)
        sx = (w - sub_sprite.shape[1]) // 2
        sy = ry + roman_sprite.shape[0] - 8
        _blit_bgra_sprite(canvas, sub_sprite, sx, sy)

    def _draw_theremin_readout(
        self,
        canvas: np.ndarray,
        *,
        key_name: str,
        theremin: ThereminState,
        left_hand_only: bool,
    ) -> None:
        h, w = canvas.shape[:2]
        if not theremin.active:
            prompt = (
                "Raise hand to play Theremin"
                if left_hand_only
                else "Right hand: Pitch  \u2022  Left open hand: Expression (fist to silence)"
            )
            hint = self._get_text_sprite(
                prompt,
                "subtitle",
                (235, 238, 245, 148),
                shadow=True,
            )
            hx = (w - hint.shape[1]) // 2
            hy = h - 102
            _blit_bgra_sprite(canvas, hint, hx, hy)
            return

        note_rgba = (
            (255, 224, 132, 255)
            if theremin.scale_snap
            else (252, 168, 245, 255)
        )
        note_sp = self._get_text_sprite(
            theremin.display_note, "roman", note_rgba, shadow=True
        )
        rx = (w - note_sp.shape[1]) // 2
        ry = h - 178
        _blit_bgra_sprite(canvas, note_sp, rx, ry)

        snap_txt = "Scale-Snap" if theremin.scale_snap else "Glide"
        expr_pct = round(clamp_unit(theremin.expression) * 100.0)
        sub_text = f"Key {key_name}   \u2022   {snap_txt}   \u2022   Expr {expr_pct}%"
        sub_sp = self._get_text_sprite(
            sub_text, "subtitle", (245, 240, 236, 230), shadow=True
        )
        sx = (w - sub_sp.shape[1]) // 2
        sy = ry + note_sp.shape[0] - 8
        _blit_bgra_sprite(canvas, sub_sp, sx, sy)

    def _draw_theremin_pitch_rail(
        self,
        canvas: np.ndarray,
        *,
        key_name: str,
        theremin: ThereminState,
    ) -> None:
        h, w = canvas.shape[:2]
        rail_w = 74
        rail_x0 = w - 18 - rail_w
        rail_y0 = 132
        rail_y1 = h - 128
        rail_h = rail_y1 - rail_y0
        if rail_h < 180 or rail_x0 < 200:
            return
        self.last_layout_boxes["theremin_rail"] = (
            rail_x0,
            rail_y0,
            rail_x0 + rail_w,
            rail_y1,
        )

        bg = self._get_pill_bgra(
            rail_w,
            rail_h,
            fill_bgr=(18, 20, 28),
            alpha_u8=168,
            border_rgba=(245, 198, 112, 115),
            radius=12,
        )
        _blit_bgra_sprite(canvas, bg, rail_x0, rail_y0)

        pad_y = 16
        inner_y0 = rail_y0 + pad_y
        inner_y1 = rail_y1 - pad_y
        span = max(1, inner_y1 - inner_y0)
        track_x = rail_x0 + rail_w - 16

        cv2.line(
            canvas,
            (track_x, inner_y0),
            (track_x, inner_y1),
            (95, 102, 125),
            1,
            cv2.LINE_AA,
        )

        key_idx = parse_key_index(key_name)
        scale_notes = build_theremin_scale_rail(key_idx)
        for idx, (m_note, n_label, norm_p) in enumerate(scale_notes):
            ty = round(inner_y1 - norm_p * span)
            is_tonic = idx in (0, 7, 14)
            is_snapped = theremin.active and m_note == theremin.snapped_midi

            tick_len = 10 if (is_tonic or is_snapped) else 5
            tick_col = (
                (140, 230, 255)
                if is_snapped
                else ((125, 205, 245) if is_tonic else (130, 136, 155))
            )
            cv2.line(
                canvas,
                (track_x - tick_len, ty),
                (track_x + 3, ty),
                tick_col,
                2 if is_snapped else 1,
                cv2.LINE_AA,
            )

            txt_rgba = (
                (255, 232, 150, 255)
                if is_snapped
                else ((245, 220, 155, 225) if is_tonic else (195, 202, 218, 175))
            )
            lbl_sp = self._get_text_sprite(n_label, "pill", txt_rgba, shadow=False)
            lx = rail_x0 + 8
            ly = ty - lbl_sp.shape[0] // 2
            _blit_bgra_sprite(canvas, lbl_sp, lx, ly)

        # Glowing indicator dot tracking continuous hand pitch
        dot_y = round(inner_y1 - clamp_unit(theremin.pitch_norm) * span)
        halo_col = (240, 95, 225) if theremin.active else (140, 130, 155)
        core_col = (255, 242, 255) if theremin.active else (205, 205, 215)
        cv2.circle(canvas, (track_x, dot_y), 9, halo_col, -1, cv2.LINE_AA)
        cv2.circle(canvas, (track_x, dot_y), 5, core_col, -1, cv2.LINE_AA)

    def _draw_pill_button(
        self,
        canvas: np.ndarray,
        *,
        x: int,
        y: int,
        label: str,
        action_id: str,
        hitboxes: list[HitBox],
        mouse_xy: tuple[int, int],
        active_gold: bool = False,
        pad_x: int = 11,
        height: int = 32,
    ) -> int:
        txt_rgba = (
            (255, 226, 140, 255) if active_gold else (236, 240, 246, 235)
        )
        sp = self._get_text_sprite(label, "pill", txt_rgba, shadow=False)
        bw = sp.shape[1] + pad_x * 2
        x1 = x + bw
        y1 = y + height

        hovered = x <= mouse_xy[0] <= x1 and y <= mouse_xy[1] <= y1
        fill_bgr = (38, 40, 52) if hovered else ((26, 32, 42) if active_gold else (20, 22, 30))
        border_rgba = (
            (245, 198, 112, 210)
            if active_gold
            else ((148, 156, 175, 185) if hovered else (88, 94, 110, 145))
        )
        pill_bgra = self._get_pill_bgra(
            bw,
            height,
            fill_bgr=fill_bgr,
            alpha_u8=186 if hovered else 152,
            border_rgba=border_rgba,
            radius=10,
        )
        _blit_bgra_sprite(canvas, pill_bgra, x, y)

        tx = x + (bw - sp.shape[1]) // 2
        ty = y + (height - sp.shape[0]) // 2
        _blit_bgra_sprite(canvas, sp, tx, ty)
        hitboxes.append(HitBox(action_id, x, y, x1, y1))
        return x1

    def _draw_top_left_controls(
        self,
        canvas: np.ndarray,
        *,
        hitboxes: list[HitBox],
        key_name: str,
        play_mode: str,
        theremin_snap: bool,
        master_volume: float,
        show_vol_toast: bool,
        left_hand_only: bool,
        diatonic_lock: bool,
        accidental_shift_enabled: bool,
        vol_dynamic: bool,
        flt_dynamic: bool,
        midi_label: str,
        midi_active: bool,
        local_audio_enabled: bool,
        show_songbook: bool,
        has_active_song: bool,
        recording_active: bool,
        recorded_count: int,
        looper_snap: LooperSnapshot | None,
        groove_label: str,
        groove_active: bool,
        free_play_bpm: int,
        sf2_label: str,
        show_sf2_menu: bool,
        show_guide: bool,
        now_s: float,
        mouse_xy: tuple[int, int],
    ) -> None:
        x = 18
        y = 14
        row1_h = 30
        row2_y = 50
        row2_h = 28
        gap = 5
        is_theremin = play_mode == "Theremin"

        # Row 1 — Core Instrument Controls
        # Key stepper: [<] [Key C] [>]
        x = (
            self._draw_pill_button(
                canvas,
                x=x,
                y=y,
                label="\u2039",
                action_id="key_prev",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                pad_x=7,
                height=row1_h,
            )
            + 2
        )
        x = (
            self._draw_pill_button(
                canvas,
                x=x,
                y=y,
                label=f"Key {key_name}",
                action_id="key_next",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                active_gold=True,
                pad_x=9,
                height=row1_h,
            )
            + 2
        )
        x = (
            self._draw_pill_button(
                canvas,
                x=x,
                y=y,
                label="\u203a",
                action_id="key_next",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                pad_x=7,
                height=row1_h,
            )
            + gap
        )

        # Chords vs Theremin Lead Mode (`t` key)
        x = (
            self._draw_pill_button(
                canvas,
                x=x,
                y=y,
                label="Mode: Theremin" if is_theremin else "Mode: Chords",
                action_id="toggle_play_mode",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                active_gold=is_theremin,
                pad_x=9,
                height=row1_h,
            )
            + gap
        )

        # 2-Hand vs 1-Hand
        x = (
            self._draw_pill_button(
                canvas,
                x=x,
                y=y,
                label="1-Hand" if left_hand_only else "2-Hand",
                action_id="toggle_mode",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                active_gold=left_hand_only,
                pad_x=9,
                height=row1_h,
            )
            + gap
        )

        # Scale-Snap vs Glide (in Theremin) OR In-Key + Shift: ±1 (in Chords)
        if is_theremin:
            x = (
                self._draw_pill_button(
                    canvas,
                    x=x,
                    y=y,
                    label="Scale-Snap" if theremin_snap else "Glide",
                    action_id="toggle_theremin_snap",
                    hitboxes=hitboxes,
                    mouse_xy=mouse_xy,
                    active_gold=theremin_snap,
                    pad_x=9,
                    height=row1_h,
                )
                + gap
            )
        else:
            x = (
                self._draw_pill_button(
                    canvas,
                    x=x,
                    y=y,
                    label="In-Key" if diatonic_lock else "Tilt Maj/Min",
                    action_id="toggle_diatonic",
                    hitboxes=hitboxes,
                    mouse_xy=mouse_xy,
                    active_gold=diatonic_lock,
                    pad_x=9,
                    height=row1_h,
                )
                + gap
            )
            x = (
                self._draw_pill_button(
                    canvas,
                    x=x,
                    y=y,
                    label="Shift: \u00b11" if accidental_shift_enabled else "Shift: Off",
                    action_id="toggle_shift",
                    hitboxes=hitboxes,
                    mouse_xy=mouse_xy,
                    active_gold=accidental_shift_enabled,
                    pad_x=8,
                    height=row1_h,
                )
                + gap
            )

        # Live Volume group: [-] [Vol 75% / Hand Y] [+]
        vol_pct = round(clamp_unit(master_volume) * 100.0)
        if vol_dynamic and not show_vol_toast:
            vol_label = "Vol: Hand Y"
        elif vol_dynamic and show_vol_toast:
            vol_label = f"Hand Y ({vol_pct}%)"
        else:
            vol_label = f"Vol {vol_pct}%"

        x = (
            self._draw_pill_button(
                canvas,
                x=x,
                y=y,
                label="\u2212",
                action_id="vol_down",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                pad_x=7,
                height=row1_h,
            )
            + 2
        )
        x = (
            self._draw_pill_button(
                canvas,
                x=x,
                y=y,
                label=vol_label,
                action_id="toggle_vol",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                active_gold=(vol_dynamic or show_vol_toast),
                pad_x=8,
                height=row1_h,
            )
            + 2
        )
        x = (
            self._draw_pill_button(
                canvas,
                x=x,
                y=y,
                label="+",
                action_id="vol_up",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                pad_x=7,
                height=row1_h,
            )
            + gap
        )

        # Filter Tilt vs Fixed
        x = (
            self._draw_pill_button(
                canvas,
                x=x,
                y=y,
                label="Tone: Tilt" if flt_dynamic else "Tone: Fixed",
                action_id="toggle_flt",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                active_gold=flt_dynamic,
                pad_x=8,
                height=row1_h,
            )
            + gap
        )

        # `?` Edge-Docked Side Guides toggle button
        row1_x1 = self._draw_pill_button(
            canvas,
            x=x,
            y=y,
            label="? Guide",
            action_id="toggle_guide",
            hitboxes=hitboxes,
            mouse_xy=mouse_xy,
            active_gold=show_guide,
            pad_x=8,
            height=row1_h,
        )
        self.last_layout_boxes["row1"] = (18, y, row1_x1, y + row1_h)

        # Row 2 — Songbook, Live Chord Looper, Recorder, Groove & Output Routing
        rx = 18
        rx = (
            self._draw_pill_button(
                canvas,
                x=rx,
                y=row2_y,
                label="Songs",
                action_id="toggle_songs",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                active_gold=(show_songbook or has_active_song),
                pad_x=9,
                height=row2_h,
            )
            + gap
        )

        # Live Chord Looper pill (`l` key; always visible when active even in Theremin solo mode!)
        l_phase = looper_snap.phase if looper_snap is not None else "idle"
        if not is_theremin or l_phase != "idle":
            if l_phase == "idle":
                loop_lbl = "Loop"
                loop_gold = False
            elif l_phase == "armed":
                loop_lbl = "   Loop: 1st"
                loop_gold = True
            elif l_phase == "recording":
                dur_t = looper_snap.duration_s if looper_snap is not None else 0.0
                loop_lbl = f"   Loop {dur_t:.1f}s"
                loop_gold = True
            elif l_phase == "playing":
                sym = (
                    looper_snap.active_symbol
                    if (looper_snap is not None and looper_snap.active_symbol)
                    else "Play"
                )
                loop_lbl = f"Loop: {sym}"
                loop_gold = True
            else:
                loop_lbl = "Loop: Pause"
                loop_gold = False

            loop_x0 = rx
            loop_x1 = self._draw_pill_button(
                canvas,
                x=rx,
                y=row2_y,
                label=loop_lbl,
                action_id="toggle_loop",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                active_gold=loop_gold,
                pad_x=9,
                height=row2_h,
            )
            # Pulsing crimson recording dot OR slim gold playhead progress bar across Loop pill!
            if l_phase in ("armed", "recording"):
                pulse = 0.55 + 0.45 * math.sin(now_s * 7.0)
                dot_r = round(140 + 115 * pulse)
                cv2.circle(
                    canvas,
                    (loop_x0 + 11, row2_y + row2_h // 2),
                    4,
                    (58, 52, dot_r),
                    -1,
                    cv2.LINE_AA,
                )
            elif l_phase in ("playing", "paused") and looper_snap is not None:
                bar_span = max(8, (loop_x1 - loop_x0) - 10)
                fill_px = max(3, round(bar_span * clamp_unit(looper_snap.progress)))
                bar_col = (128, 218, 255) if l_phase == "playing" else (140, 145, 162)
                cv2.line(
                    canvas,
                    (loop_x0 + 5, row2_y + row2_h - 3),
                    (loop_x0 + 5 + fill_px, row2_y + row2_h - 3),
                    bar_col,
                    2,
                    cv2.LINE_AA,
                )
            rx = loop_x1 + 2

            if l_phase in ("playing", "paused"):
                rx = (
                    self._draw_pill_button(
                        canvas,
                        x=rx,
                        y=row2_y,
                        label="\u00d7",
                        action_id="clear_loop",
                        hitboxes=hitboxes,
                        mouse_xy=mouse_xy,
                        pad_x=7,
                        height=row2_h,
                    )
                    + gap
                )
            else:
                rx = loop_x1 + gap

        if not is_theremin:
            rec_label = (
                f"\u25a0 Stop ({recorded_count})"
                if recording_active
                else "\u25cf Rec"
            )
            rx = (
                self._draw_pill_button(
                    canvas,
                    x=rx,
                    y=row2_y,
                    label=rec_label,
                    action_id="toggle_rec",
                    hitboxes=hitboxes,
                    mouse_xy=mouse_xy,
                    active_gold=recording_active,
                    pad_x=8,
                    height=row2_h,
                )
                + gap
            )
            rx = (
                self._draw_pill_button(
                    canvas,
                    x=rx,
                    y=row2_y,
                    label=groove_label,
                    action_id="cycle_groove",
                    hitboxes=hitboxes,
                    mouse_xy=mouse_xy,
                    active_gold=groove_active,
                    pad_x=8,
                    height=row2_h,
                )
                + gap
            )
            if groove_active and not has_active_song:
                rx = (
                    self._draw_pill_button(
                        canvas,
                        x=rx,
                        y=row2_y,
                        label="\u2039",
                        action_id="bpm_down",
                        hitboxes=hitboxes,
                        mouse_xy=mouse_xy,
                        pad_x=6,
                        height=row2_h,
                    )
                    + 2
                )
                rx = (
                    self._draw_pill_button(
                        canvas,
                        x=rx,
                        y=row2_y,
                        label=f"{free_play_bpm} BPM",
                        action_id="bpm_up",
                        hitboxes=hitboxes,
                        mouse_xy=mouse_xy,
                        active_gold=True,
                        pad_x=7,
                        height=row2_h,
                    )
                    + 2
                )
                rx = (
                    self._draw_pill_button(
                        canvas,
                        x=rx,
                        y=row2_y,
                        label="\u203a",
                        action_id="bpm_up",
                        hitboxes=hitboxes,
                        mouse_xy=mouse_xy,
                        pad_x=6,
                        height=row2_h,
                    )
                    + gap
                )
        rx = (
            self._draw_pill_button(
                canvas,
                x=rx,
                y=row2_y,
                label=sf2_label,
                action_id="toggle_sf2_menu",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                active_gold=show_sf2_menu,
                pad_x=8,
                height=row2_h,
            )
            + gap
        )
        rx = (
            self._draw_pill_button(
                canvas,
                x=rx,
                y=row2_y,
                label=midi_label,
                action_id="cycle_midi",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                active_gold=midi_active,
                pad_x=8,
                height=row2_h,
            )
            + gap
        )
        row2_x1 = self._draw_pill_button(
            canvas,
            x=rx,
            y=row2_y,
            label="Audio: On" if local_audio_enabled else "Audio: Off",
            action_id="toggle_local_audio",
            hitboxes=hitboxes,
            mouse_xy=mouse_xy,
            active_gold=local_audio_enabled,
            pad_x=8,
            height=row2_h,
        )
        self.last_layout_boxes["row2"] = (18, row2_y, row2_x1, row2_y + row2_h)

    def _draw_practice_strip(
        self,
        canvas: np.ndarray,
        *,
        practice: PracticeSnapshot,
        hitboxes: list[HitBox],
        mouse_xy: tuple[int, int],
    ) -> None:
        _, w = canvas.shape[:2]
        strip_w = min(w - 380, 648)
        if strip_w < 380:
            strip_w = min(w - 40, 560)
        strip_h = 98
        sx = (w - strip_w) // 2
        sy = 86
        self.last_layout_boxes["practice_strip"] = (sx, sy, sx + strip_w, sy + strip_h)

        panel = self._get_pill_bgra(
            strip_w,
            strip_h,
            fill_bgr=(16, 19, 28),
            alpha_u8=204,
            border_rgba=(95, 235, 160, 195)
            if practice.is_matching
            else (245, 204, 118, 155),
            radius=14,
        )
        _blit_bgra_sprite(canvas, panel, sx, sy)

        # Header line: Song Title + Section + Key + BPM
        short_title = practice.song.title
        if len(short_title) > 28:
            short_title = short_title[:27].rstrip() + "\u2026"
        head_txt = (
            f"{short_title}  \u00b7  {practice.current_step.section}  \u00b7  "
            f"Key {practice.song.key}  \u00b7  {practice.effective_bpm} BPM"
        )
        head_sp = self._get_text_sprite(
            head_txt, "pill", (236, 240, 248, 235), shadow=False
        )
        _blit_bgra_sprite(canvas, head_sp, sx + 14, sy + 7)

        # Right-aligned Practice Mode + Speed + Stop mini-pills
        btn_y = sy + 6
        stop_x = sx + strip_w - 34
        self._draw_pill_button(
            canvas,
            x=stop_x,
            y=btn_y,
            label="\u00d7",
            action_id="stop_song",
            hitboxes=hitboxes,
            mouse_xy=mouse_xy,
            pad_x=8,
            height=24,
        )
        cur_right = stop_x - 5
        if practice.mode == "Tempo":
            spd_pct = round(practice.tempo_multiplier * 100.0)
            spd_lbl = f"{spd_pct}%"
            spd_sp = self._get_text_sprite(
                spd_lbl, "pill", (255, 226, 140, 255), shadow=False
            )
            spd_w = spd_sp.shape[1] + 14
            self._draw_pill_button(
                canvas,
                x=cur_right - spd_w,
                y=btn_y,
                label=spd_lbl,
                action_id="cycle_tempo_speed",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                active_gold=True,
                pad_x=7,
                height=24,
            )
            cur_right -= spd_w + 4

        mode_lbl = practice.mode
        mode_sp = self._get_text_sprite(
            mode_lbl, "pill", (255, 226, 140, 255), shadow=False
        )
        mode_w = mode_sp.shape[1] + 16
        self._draw_pill_button(
            canvas,
            x=cur_right - mode_w,
            y=btn_y,
            label=mode_lbl,
            action_id="toggle_practice_mode",
            hitboxes=hitboxes,
            mouse_xy=mouse_xy,
            active_gold=True,
            pad_x=8,
            height=24,
        )

        # Middle row: Current target chord (Gold -> Emerald Green on match) + upcoming 3 chords
        row_y = sy + 35
        cx = sx + 14
        target_lbl = f"{practice.current_step.symbol}  ({practice.current_step.roman})"
        t_rgba = (
            (180, 255, 210, 255)
            if practice.is_matching
            else (255, 228, 138, 255)
        )
        t_sp = self._get_text_sprite(target_lbl, "guide_head", t_rgba, shadow=False)
        t_bw = max(92, t_sp.shape[1] + 24)
        t_bh = 30
        t_bg = self._get_pill_bgra(
            t_bw,
            t_bh,
            fill_bgr=(34, 78, 48) if practice.is_matching else (28, 34, 48),
            alpha_u8=235,
            border_rgba=(95, 245, 160, 245)
            if practice.is_matching
            else (255, 214, 122, 235),
            radius=9,
        )
        _blit_bgra_sprite(canvas, t_bg, cx, row_y)
        _blit_bgra_sprite(
            canvas,
            t_sp,
            cx + (t_bw - t_sp.shape[1]) // 2,
            row_y + (t_bh - t_sp.shape[0]) // 2,
        )

        # Progress bar (250ms hold fill or BPM beat fill) under target badge
        prog_w = max(4, round((t_bw - 8) * clamp_unit(practice.progress)))
        prog_col = (120, 245, 165) if practice.is_matching else (120, 205, 255)
        cv2.line(
            canvas,
            (cx + 4, row_y + t_bh - 3),
            (cx + 4 + prog_w, row_y + t_bh - 3),
            prog_col,
            2,
            cv2.LINE_AA,
        )
        cx += t_bw + 10

        for up_step in practice.upcoming_steps:
            arr_sp = self._get_text_sprite(
                "\u2192", "pill", (165, 175, 195, 190), shadow=False
            )
            _blit_bgra_sprite(canvas, arr_sp, cx, row_y + 5)
            cx += arr_sp.shape[1] + 6

            u_lbl = f"{up_step.symbol} \u00b7 {up_step.roman}"
            u_sp = self._get_text_sprite(
                u_lbl, "pill", (215, 222, 235, 215), shadow=False
            )
            u_bw = u_sp.shape[1] + 18
            if cx + u_bw > sx + strip_w - 12:
                break
            u_bg = self._get_pill_bgra(
                u_bw,
                26,
                fill_bgr=(24, 27, 38),
                alpha_u8=175,
                border_rgba=(95, 102, 122, 145),
                radius=8,
            )
            _blit_bgra_sprite(canvas, u_bg, cx, row_y + 2)
            _blit_bgra_sprite(
                canvas,
                u_sp,
                cx + 9,
                row_y + 2 + (26 - u_sp.shape[0]) // 2,
            )
            cx += u_bw + 8

        # Bottom line: Plain-English Hand Cue
        cue_rgba = (
            (155, 252, 195, 255)
            if practice.is_matching
            else (255, 226, 148, 245)
        )
        cue_sp = self._get_text_sprite(
            practice.hand_cue, "pill", cue_rgba, shadow=False
        )
        _blit_bgra_sprite(canvas, cue_sp, sx + 14, sy + 69)

    def _draw_songbook_drawer(
        self,
        canvas: np.ndarray,
        *,
        songs: Sequence[SongSpec],
        active_song_id: str | None,
        page: int,
        hitboxes: list[HitBox],
        mouse_xy: tuple[int, int],
    ) -> None:
        h, w = canvas.shape[:2]
        dw = min(w - 48, 590)
        dh = min(h - 140, 466)
        dx = 18
        dy = 86

        bg = self._get_pill_bgra(
            dw,
            dh,
            fill_bgr=(14, 16, 24),
            alpha_u8=236,
            border_rgba=(245, 205, 120, 175),
            radius=16,
        )
        _blit_bgra_sprite(canvas, bg, dx, dy)

        title_sp = self._get_text_sprite(
            "Conduct Songbook", "guide_head", (255, 226, 142, 255), shadow=False
        )
        _blit_bgra_sprite(canvas, title_sp, dx + 16, dy + 12)

        # Header action buttons: [+ Import] [Stop] [Close]
        bx = dx + dw - 14
        for act_id, lbl, gold in (
            ("toggle_songs", "Close", False),
            ("stop_song", "Stop", False),
            ("import_chordpro", "+ Import", True),
        ):
            sp = self._get_text_sprite(
                lbl,
                "pill",
                (255, 226, 140, 255) if gold else (236, 240, 246, 235),
                shadow=False,
            )
            bw = sp.shape[1] + 18
            bx -= bw
            self._draw_pill_button(
                canvas,
                x=bx,
                y=dy + 10,
                label=lbl,
                action_id=act_id,
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                active_gold=gold,
                pad_x=9,
                height=26,
            )
            bx -= 6

        per_page = 10
        total_pages = max(1, (len(songs) + per_page - 1) // per_page)
        clamped_page = max(0, min(total_pages - 1, page))
        start_i = clamped_page * per_page
        visible_songs = songs[start_i : start_i + per_page]

        row_y0 = dy + 46
        row_h = 36
        for local_i, song in enumerate(visible_songs):
            song_idx = start_i + local_i
            ry = row_y0 + local_i * 38
            rx0 = dx + 12
            rw = dw - 24
            rx1 = rx0 + rw
            ry1 = ry + row_h

            is_active = song.id == active_song_id
            hovered = rx0 <= mouse_xy[0] <= rx1 and ry <= mouse_xy[1] <= ry1
            row_bg = self._get_pill_bgra(
                rw,
                row_h,
                fill_bgr=(36, 42, 58)
                if hovered
                else ((26, 36, 46) if is_active else (22, 24, 34)),
                alpha_u8=220 if (hovered or is_active) else 170,
                border_rgba=(255, 216, 126, 210)
                if is_active
                else ((140, 150, 175, 160) if hovered else (68, 74, 92, 120)),
                radius=9,
            )
            _blit_bgra_sprite(canvas, row_bg, rx0, ry)

            badge = song.difficulty
            left_lbl = f"{song.title}  \u2014  {song.artist}"
            if len(left_lbl) > 46:
                left_lbl = left_lbl[:45].rstrip() + "\u2026"
            meta_lbl = f"{badge}  \u00b7  Key {song.key}  \u00b7  {song.bpm} BPM"

            l_sp = self._get_text_sprite(
                left_lbl,
                "pill",
                (255, 232, 148, 255) if is_active else (242, 245, 252, 245),
                shadow=False,
            )
            m_sp = self._get_text_sprite(
                meta_lbl,
                "pill",
                (172, 232, 198, 235)
                if song.difficulty == "Tutorial"
                else (185, 194, 212, 215),
                shadow=False,
            )
            _blit_bgra_sprite(canvas, l_sp, rx0 + 12, ry + (row_h - l_sp.shape[0]) // 2)
            _blit_bgra_sprite(
                canvas,
                m_sp,
                rx1 - 12 - m_sp.shape[1],
                ry + (row_h - m_sp.shape[0]) // 2,
            )
            hitboxes.append(HitBox(f"select_song_{song_idx}", rx0, ry, rx1, ry1))

        if total_pages > 1:
            fy = dy + dh - 32
            self._draw_pill_button(
                canvas,
                x=dx + 14,
                y=fy,
                label="\u2039 Prev",
                action_id="songs_prev_page",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                pad_x=9,
                height=24,
            )
            self._draw_pill_button(
                canvas,
                x=dx + 88,
                y=fy,
                label="Next \u203a",
                action_id="songs_next_page",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                pad_x=9,
                height=24,
            )

    def _draw_sf2_drawer(
        self,
        canvas: np.ndarray,
        *,
        soundfonts: Sequence[Path],
        active_sf2_path: Path | None,
        hitboxes: list[HitBox],
        mouse_xy: tuple[int, int],
    ) -> None:
        dw = 456
        visible = soundfonts[:8]
        dh = max(140, 56 + len(visible) * 38 + 14)
        dx = 18
        dy = 86

        bg = self._get_pill_bgra(
            dw,
            dh,
            fill_bgr=(14, 16, 24),
            alpha_u8=236,
            border_rgba=(245, 205, 120, 175),
            radius=16,
        )
        _blit_bgra_sprite(canvas, bg, dx, dy)

        t_sp = self._get_text_sprite(
            "SoundFont (.sf2) Banks", "guide_head", (255, 226, 142, 255), shadow=False
        )
        _blit_bgra_sprite(canvas, t_sp, dx + 16, dy + 12)

        bx = dx + dw - 14
        for act_id, lbl, gold in (
            ("toggle_sf2_menu", "Close", False),
            ("browse_sf2", "+ Load .sf2\u2026", True),
        ):
            sp = self._get_text_sprite(
                lbl,
                "pill",
                (255, 226, 140, 255) if gold else (236, 240, 246, 235),
                shadow=False,
            )
            bw = sp.shape[1] + 18
            bx -= bw
            self._draw_pill_button(
                canvas,
                x=bx,
                y=dy + 10,
                label=lbl,
                action_id=act_id,
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                active_gold=gold,
                pad_x=9,
                height=26,
            )
            bx -= 6

        for idx, sf_path in enumerate(visible):
            ry = dy + 46 + idx * 38
            rx0 = dx + 12
            rw = dw - 24
            rx1 = rx0 + rw
            ry1 = ry + 34
            is_active = active_sf2_path is not None and sf_path == active_sf2_path
            hovered = rx0 <= mouse_xy[0] <= rx1 and ry <= mouse_xy[1] <= ry1
            row_bg = self._get_pill_bgra(
                rw,
                34,
                fill_bgr=(36, 42, 58)
                if hovered
                else ((26, 36, 46) if is_active else (22, 24, 34)),
                alpha_u8=220 if (hovered or is_active) else 170,
                border_rgba=(255, 216, 126, 210)
                if is_active
                else ((140, 150, 175, 160) if hovered else (68, 74, 92, 120)),
                radius=9,
            )
            _blit_bgra_sprite(canvas, row_bg, rx0, ry)

            name_lbl = sf_path.name
            if len(name_lbl) > 36:
                name_lbl = name_lbl[:35].rstrip() + "\u2026"
            size_mb = sf_path.stat().st_size / (1024.0 * 1024.0) if sf_path.is_file() else 0.0
            meta_lbl = f"{size_mb:.1f} MB"

            l_sp = self._get_text_sprite(
                name_lbl,
                "pill",
                (255, 232, 148, 255) if is_active else (242, 245, 252, 245),
                shadow=False,
            )
            m_sp = self._get_text_sprite(
                meta_lbl, "pill", (185, 194, 212, 215), shadow=False
            )
            _blit_bgra_sprite(canvas, l_sp, rx0 + 12, ry + (34 - l_sp.shape[0]) // 2)
            _blit_bgra_sprite(
                canvas, m_sp, rx1 - 12 - m_sp.shape[1], ry + (34 - m_sp.shape[0]) // 2
            )
            hitboxes.append(HitBox(f"select_sf2_{idx}", rx0, ry, rx1, ry1))

    def _draw_top_right_presets(
        self,
        canvas: np.ndarray,
        *,
        hitboxes: list[HitBox],
        preset_index: int,
        volume: float,
        filter_cutoff: float,
        show_preset_name: bool,
        mouse_xy: tuple[int, int],
    ) -> None:
        _, w = canvas.shape[:2]
        right_edge = w - 22
        top_y = 18
        bar_h = 6
        row_step = 11
        hovered_preset: int | None = None

        for idx in range(len(PRESET_NAMES)):
            is_active = idx == preset_index
            bar_w = 52 if is_active else 38
            bx0 = right_edge - bar_w
            by0 = top_y + idx * row_step
            bx1 = right_edge
            by1 = by0 + bar_h

            hb = HitBox(f"preset_{idx}", right_edge - 64, by0 - 2, bx1 + 4, by1 + 2)
            hitboxes.append(hb)
            is_hover = hb.contains(mouse_xy[0], mouse_xy[1])
            if is_hover:
                hovered_preset = idx

            if is_active:
                halo = self._get_pill_bgra(
                    bar_w + 4,
                    bar_h + 4,
                    fill_bgr=(95, 195, 255),
                    alpha_u8=72,
                    border_rgba=None,
                    radius=4,
                )
                _blit_bgra_sprite(canvas, halo, bx0 - 2, by0 - 2)
                bar_sp = self._get_pill_bgra(
                    bar_w,
                    bar_h,
                    fill_bgr=(132, 222, 255),
                    alpha_u8=245,
                    border_rgba=None,
                    radius=3,
                )
                _blit_bgra_sprite(canvas, bar_sp, bx0, by0)
            else:
                bar_sp = self._get_pill_bgra(
                    bar_w,
                    bar_h,
                    fill_bgr=(230, 232, 240),
                    alpha_u8=175 if is_hover else 92,
                    border_rgba=None,
                    radius=3,
                )
                _blit_bgra_sprite(canvas, bar_sp, bx0, by0)

        label_idx = (
            hovered_preset
            if hovered_preset is not None
            else (preset_index if show_preset_name else None)
        )
        if label_idx is not None:
            p_label = f"{label_idx + 1} \u00b7 {PRESET_NAMES[label_idx]}"
            sp = self._get_text_sprite(
                p_label, "pill", (255, 228, 150, 245), shadow=True
            )
            lx = right_edge - 66 - sp.shape[1]
            ly = top_y + label_idx * row_step - 6
            _blit_bgra_sprite(canvas, sp, lx, ly)

        # Mini Tone & Volume expression bars beneath the 7 preset bars
        meter_y = top_y + len(PRESET_NAMES) * row_step + 7
        meter_w = 52
        mx0 = right_edge - meter_w
        bg_track = self._get_pill_bgra(
            meter_w, 4, fill_bgr=(40, 42, 52), alpha_u8=140, border_rgba=None, radius=2
        )
        for m_idx, (val, fill_bgr) in enumerate(
            (
                (clamp_unit(filter_cutoff), (235, 115, 220)),
                (clamp_unit(volume), (165, 225, 255)),
            )
        ):
            my0 = meter_y + m_idx * 8
            _blit_bgra_sprite(canvas, bg_track, mx0, my0)
            # Quantize width to 2 px increments so pill sprite cache stays tiny
            fill_w = max(4, min(meter_w, round((meter_w * val) / 2.0) * 2))
            fg_bar = self._get_pill_bgra(
                fill_w, 4, fill_bgr=fill_bgr, alpha_u8=225, border_rgba=None, radius=2
            )
            _blit_bgra_sprite(canvas, fg_bar, right_edge - fill_w, my0)
        self.last_layout_boxes["presets"] = (right_edge - 64, top_y, right_edge + 4, meter_y + 14)

    def _draw_vertical_volume_meter(
        self,
        canvas: np.ndarray,
        *,
        volume: float,
        right_guide_visible: bool,
    ) -> None:
        """Minimal translucent vertical volume swell meter along the right edge when `Vol: Hand Y` is active."""
        h, w = canvas.shape[:2]
        meter_w = 26
        x0 = (w - 16 - 128 - 10 - meter_w) if right_guide_visible else (w - 16 - meter_w)
        y0 = 124
        meter_h = min(344, max(180, h - 260))
        y1 = y0 + meter_h
        if x0 < 200 or y1 > h - 132:
            return
        self.last_layout_boxes["vol_meter"] = (x0, y0, x0 + meter_w, y1)

        bg = self._get_pill_bgra(
            meter_w,
            meter_h,
            fill_bgr=(16, 18, 26),
            alpha_u8=172,
            border_rgba=(140, 210, 245, 130),
            radius=10,
        )
        _blit_bgra_sprite(canvas, bg, x0, y0)

        head_sp = self._get_text_sprite("VOL", "tiny", (180, 224, 248, 225), shadow=False)
        _blit_bgra_sprite(canvas, head_sp, x0 + (meter_w - head_sp.shape[1]) // 2, y0 + 5)

        pct_txt = f"{round(clamp_unit(volume) * 100.0)}"
        pct_sp = self._get_text_sprite(pct_txt, "tiny", (255, 228, 146, 240), shadow=False)
        _blit_bgra_sprite(
            canvas,
            pct_sp,
            x0 + (meter_w - pct_sp.shape[1]) // 2,
            y1 - pct_sp.shape[0] - 5,
        )

        track_x0 = x0 + 9
        track_w = 8
        track_y0 = y0 + 22
        track_y1 = y1 - 24
        track_h = max(20, track_y1 - track_y0)
        track_bg = self._get_pill_bgra(
            track_w, track_h, fill_bgr=(36, 40, 54), alpha_u8=195, border_rgba=None, radius=4
        )
        _blit_bgra_sprite(canvas, track_bg, track_x0, track_y0)

        fill_h = max(4, min(track_h, round((track_h * clamp_unit(volume)) / 2.0) * 2))
        fill_bgr = (128, 218, 255) if volume < 0.72 else (130, 224, 255)
        fill_bar = self._get_pill_bgra(
            track_w, fill_h, fill_bgr=fill_bgr, alpha_u8=240, border_rgba=None, radius=4
        )
        _blit_bgra_sprite(canvas, fill_bar, track_x0, track_y1 - fill_h)

        # Glowing indicator dot at current volume level
        knob_y = track_y1 - fill_h
        cv2.circle(canvas, (track_x0 + track_w // 2, knob_y), 5, (255, 232, 152), -1, cv2.LINE_AA)

    def _draw_side_guides(
        self,
        canvas: np.ndarray,
        *,
        key_name: str,
        play_mode: str,
        state: StabilizedGestureState,
        practice: PracticeSnapshot | None,
        diatonic_lock: bool,
        accidental_shift_enabled: bool,
        left_drawer_open: bool,
        hitboxes: list[HitBox],
        mouse_xy: tuple[int, int],
    ) -> None:
        """Render sleek, non-blocking edge-docked `LEFT HAND` & `RIGHT HAND` golden icon cards."""
        h, w = canvas.shape[:2]
        if w < 640 or h < 480:
            return

        is_theremin = play_mode == "Theremin"
        card_w = 128

        if is_theremin:
            # Theremin Mode Auto-Adaptation: compact left card + right card strictly left of pitch rail
            if not left_drawer_open:
                lx, ly, lh = 16, 124, 154
                l_bg = self._get_pill_bgra(
                    card_w,
                    lh,
                    fill_bgr=(14, 16, 24),
                    alpha_u8=184,
                    border_rgba=(245, 206, 122, 130),
                    radius=14,
                )
                _blit_bgra_sprite(canvas, l_bg, lx, ly)
                self.last_layout_boxes["left_guide"] = (lx, ly, lx + card_w, ly + lh)

                lh_sp = self._get_text_sprite("LEFT HAND", "tiny", (255, 224, 138, 240), shadow=False)
                _blit_bgra_sprite(canvas, lh_sp, lx + (card_w - lh_sp.shape[1]) // 2, ly + 8)
                for r_idx, (lbl, icon_k) in enumerate((("Loud", "open"), ("Mute", "fist"))):
                    ry = ly + 30 + r_idx * 44
                    lbl_sp = self._get_text_sprite(lbl, "pill", (236, 240, 248, 235), shadow=False)
                    _blit_bgra_sprite(canvas, lbl_sp, lx + 12, ry + 8)
                    _blit_bgra_sprite(canvas, self._hand_icons[(icon_k, False, "gold")], lx + card_w - 40, ry + 3)
                sub_sp = self._get_text_sprite("Height = Swell", "tiny", (188, 198, 218, 215), shadow=False)
                _blit_bgra_sprite(canvas, sub_sp, lx + (card_w - sub_sp.shape[1]) // 2, ly + lh - 22)

            rx, ry, rh = w - 18 - 74 - 12 - card_w, 132, 148
            if rx > 200:
                r_bg = self._get_pill_bgra(
                    card_w,
                    rh,
                    fill_bgr=(14, 16, 24),
                    alpha_u8=184,
                    border_rgba=(236, 145, 230, 135),
                    radius=14,
                )
                _blit_bgra_sprite(canvas, r_bg, rx, ry)
                self.last_layout_boxes["right_guide"] = (rx, ry, rx + card_w, ry + rh)

                rh_sp = self._get_text_sprite("RIGHT HAND", "tiny", (245, 165, 238, 240), shadow=False)
                _blit_bgra_sprite(canvas, rh_sp, rx + (card_w - rh_sp.shape[1]) // 2, ry + 8)
                for idx, line in enumerate(("Height: Pitch", "Tilt: Vibrato", "k: Snap/Glide", "t: Back to Chords")):
                    sp = self._get_text_sprite(line, "tiny", (226, 232, 244, 225), shadow=False)
                    _blit_bgra_sprite(canvas, sp, rx + 12, ry + 34 + idx * 25)
            return

        # --- CHORD MODE: LEFT HAND CARD (Far Left Edge, dynamic key-aware note names VII -> I) ---
        if not left_drawer_open:
            lx = 16
            ly = 114
            row_h = 44
            footer_h = 84 if accidental_shift_enabled else 68
            lh = min(h - 134 - ly, 28 + 7 * row_h + footer_h)
            l_bg = self._get_pill_bgra(
                card_w,
                lh,
                fill_bgr=(14, 16, 24),
                alpha_u8=184,
                border_rgba=(245, 206, 122, 125),
                radius=14,
            )
            _blit_bgra_sprite(canvas, l_bg, lx, ly)
            self.last_layout_boxes["left_guide"] = (lx, ly, lx + card_w, ly + lh)

            head_sp = self._get_text_sprite(
                "LEFT HAND", "tiny", (255, 224, 138, 240), shadow=False
            )
            _blit_bgra_sprite(canvas, head_sp, lx + (card_w - head_sp.shape[1]) // 2, ly + 8)

            key_idx = parse_key_index(key_name)
            key_labels = diatonic_scale_chord_labels(key_idx, diatonic_lock=diatonic_lock)
            target_deg: ScaleDegree | None = (
                practice.current_step.roman if practice is not None else None
            )
            target_matched = practice is not None and practice.is_matching

            ordered_degrees: tuple[ScaleDegree, ...] = (
                "VII",
                "VI",
                "V",
                "IV",
                "III",
                "II",
                "I",
            )
            for idx, deg in enumerate(ordered_degrees):
                ry = ly + 26 + idx * row_h
                is_active = state.degree == deg
                is_target = target_deg == deg

                if is_target and target_matched:
                    hl = self._get_pill_bgra(
                        card_w - 14,
                        row_h - 4,
                        fill_bgr=(34, 88, 52),
                        alpha_u8=224,
                        border_rgba=(100, 248, 168, 245),
                        radius=9,
                    )
                    _blit_bgra_sprite(canvas, hl, lx + 7, ry + 2)
                    icon_tone = "emerald"
                    txt_col = (190, 255, 218, 255)
                elif is_active:
                    hl = self._get_pill_bgra(
                        card_w - 14,
                        row_h - 4,
                        fill_bgr=(36, 42, 56),
                        alpha_u8=210,
                        border_rgba=(255, 216, 124, 235),
                        radius=9,
                    )
                    _blit_bgra_sprite(canvas, hl, lx + 7, ry + 2)
                    icon_tone = "bright"
                    txt_col = (255, 234, 152, 255)
                elif is_target:
                    hl = self._get_pill_bgra(
                        card_w - 14,
                        row_h - 4,
                        fill_bgr=(20, 44, 32),
                        alpha_u8=186,
                        border_rgba=(95, 235, 160, 200),
                        radius=9,
                    )
                    _blit_bgra_sprite(canvas, hl, lx + 7, ry + 2)
                    icon_tone = "emerald"
                    txt_col = (176, 246, 205, 250)
                else:
                    icon_tone = "gold"
                    txt_col = (238, 242, 250, 235)

                chord_sp = self._get_text_sprite(
                    key_labels[deg], "pill", txt_col, shadow=False
                )
                rom_sp = self._get_text_sprite(
                    deg, "tiny", (166, 174, 194, 195), shadow=False
                )
                _blit_bgra_sprite(canvas, chord_sp, lx + 14, ry + 7)
                _blit_bgra_sprite(canvas, rom_sp, lx + 14, ry + 25)
                _blit_bgra_sprite(
                    canvas,
                    self._hand_icons[(deg, False, icon_tone)],
                    lx + card_w - 40,
                    ry + (row_h - 30) // 2,
                )

            # Footer: In-Key badge OR ↖ Minor  ↗ Major + optional ↑♯ ↓♭ + compact Tutorial button
            fy = ly + 26 + 7 * row_h + 4
            if diatonic_lock:
                mode_sp = self._get_text_sprite(
                    "In-Key Lock", "tiny", (180, 236, 200, 225), shadow=False
                )
            else:
                mode_sp = self._get_text_sprite(
                    "\u2196 Min  \u2197 Maj", "symbol_sm", (222, 228, 242, 230), shadow=False
                )
            _blit_bgra_sprite(canvas, mode_sp, lx + (card_w - mode_sp.shape[1]) // 2, fy)
            fy += 17
            if accidental_shift_enabled:
                sh_sp = self._get_text_sprite(
                    "\u2191\u266f   \u2193\u266d", "symbol_sm", (255, 226, 142, 235), shadow=False
                )
                _blit_bgra_sprite(canvas, sh_sp, lx + (card_w - sh_sp.shape[1]) // 2, fy)
                fy += 17

            btn_w = card_w - 18
            tut_x = lx + 9
            tut_y = min(ly + lh - 30, fy + 3)
            self._draw_pill_button(
                canvas,
                x=tut_x,
                y=tut_y,
                label="Tutorial \u2192",
                action_id="start_tutorial",
                hitboxes=hitboxes,
                mouse_xy=mouse_xy,
                active_gold=True,
                pad_x=max(6, (btn_w - 72) // 2),
                height=24,
            )

        # --- CHORD MODE: RIGHT HAND CARD (Far Right Edge, strictly below preset bars!) ---
        rx = w - 16 - card_w
        ry = 124
        r_row_h = 46
        rh = 26 + 4 * r_row_h + 10 + 20 + 62  # 302 px -> y1 = 426, well above waveform!
        r_bg = self._get_pill_bgra(
            card_w,
            rh,
            fill_bgr=(14, 16, 24),
            alpha_u8=184,
            border_rgba=(236, 145, 230, 128),
            radius=14,
        )
        _blit_bgra_sprite(canvas, r_bg, rx, ry)
        self.last_layout_boxes["right_guide"] = (rx, ry, rx + card_w, ry + rh)

        r_head = self._get_text_sprite(
            "RIGHT HAND", "tiny", (245, 168, 238, 240), shadow=False
        )
        _blit_bgra_sprite(canvas, r_head, rx + (card_w - r_head.shape[1]) // 2, ry + 8)

        right_specs: tuple[tuple[VoicingKind, str, str], ...] = (
            ("Root", "Root", "I"),
            ("1st Inv", "1st", "II"),
            ("7th", "Maj 7", "III"),
            ("Dom7/Dim7", "Dom 7", "IV"),
        )
        for idx, (v_kind, v_lbl, icon_k) in enumerate(right_specs):
            row_y = ry + 26 + idx * r_row_h
            is_act = state.right_present and state.voicing == v_kind
            if is_act:
                hl = self._get_pill_bgra(
                    card_w - 14,
                    r_row_h - 4,
                    fill_bgr=(36, 40, 56),
                    alpha_u8=212,
                    border_rgba=(255, 216, 124, 235),
                    radius=9,
                )
                _blit_bgra_sprite(canvas, hl, rx + 7, row_y + 2)
                tone = "bright"
                t_col = (255, 234, 152, 255)
            else:
                tone = "gold"
                t_col = (234, 238, 248, 230)

            lbl_sp = self._get_text_sprite(v_lbl, "pill", t_col, shadow=False)
            _blit_bgra_sprite(
                canvas, lbl_sp, rx + 14, row_y + (r_row_h - lbl_sp.shape[0]) // 2
            )
            _blit_bgra_sprite(
                canvas,
                self._hand_icons[(icon_k, True, tone)],
                rx + card_w - 40,
                row_y + (r_row_h - 30) // 2,
            )

        # Divider + OCTAVE sub-section (`Low` thumb out vs `High` thumb tucked side-by-side)
        div_y = ry + 26 + 4 * r_row_h + 4
        cv2.line(canvas, (rx + 14, div_y), (rx + card_w - 14, div_y), (80, 86, 108), 1)
        oct_head = self._get_text_sprite("OCTAVE", "tiny", (190, 198, 218, 220), shadow=False)
        _blit_bgra_sprite(
            canvas, oct_head, rx + (card_w - oct_head.shape[1]) // 2, div_y + 7
        )

        tile_w = (card_w - 22) // 2
        tile_h = 52
        tile_y = div_y + 24
        for t_idx, (o_lbl, o_icon, is_low) in enumerate(
            (("Low", "low", True), ("High", "high", False))
        ):
            tx = rx + 8 + t_idx * (tile_w + 6)
            o_act = state.right_present and ((state.octave_shift < 0) == is_low)
            t_bg = self._get_pill_bgra(
                tile_w,
                tile_h,
                fill_bgr=(36, 40, 56) if o_act else (20, 22, 32),
                alpha_u8=210 if o_act else 150,
                border_rgba=(255, 216, 124, 230) if o_act else (74, 80, 98, 130),
                radius=8,
            )
            _blit_bgra_sprite(canvas, t_bg, tx, tile_y)
            _blit_bgra_sprite(
                canvas,
                self._hand_icons[(o_icon, True, "bright" if o_act else "gold")],
                tx + (tile_w - 30) // 2,
                tile_y + 4,
            )
            ol_sp = self._get_text_sprite(
                o_lbl,
                "tiny",
                (255, 232, 150, 255) if o_act else (210, 216, 230, 220),
                shadow=False,
            )
            _blit_bgra_sprite(
                canvas, ol_sp, tx + (tile_w - ol_sp.shape[1]) // 2, tile_y + tile_h - 17
            )

    def _draw_compact_inspector(
        self,
        canvas: np.ndarray,
        *,
        capture_fps: float,
        render_fps: float,
        infer_fps: float,
        master_volume: float,
        midi_notes: tuple[int, ...],
    ) -> None:
        notes_txt = ",".join(str(n) for n in midi_notes) if midi_notes else "-"
        vol_pct = round(clamp_unit(master_volume) * 100.0)
        info = (
            f"Render {render_fps:4.0f} fps  \u00b7  Camera {capture_fps:4.0f} fps  \u00b7  "
            f"Track {infer_fps:4.0f} fps  \u00b7  Vol {vol_pct}%  \u00b7  MIDI [{notes_txt}]"
        )
        sp = self._get_text_sprite(info, "pill", (185, 225, 200, 225), shadow=True)
        _blit_bgra_sprite(canvas, sp, 22, 86)
