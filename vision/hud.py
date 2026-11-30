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

from vision.gestures import Point2D, StabilizedGestureState, clamp_unit
from vision.harmony import PRESET_NAMES, VoicedChord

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
        self._guide_card_cache: tuple[int, int, np.ndarray] | None = None
        self.hitboxes: list[HitBox] = []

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
        vol_dynamic: bool = False,
        flt_dynamic: bool = True,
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

        # 1. C++ SIMD in-place vignette on narrow top & bottom strips (zero float32 allocations)
        top_roi = canvas_bgr[: self._top_vig_h]
        cv2.multiply(top_roi, self._top_vignette_u8, dst=top_roi, scale=1.0 / 255.0)
        bot_roi = canvas_bgr[self._bot_vig_y0 :]
        cv2.multiply(bot_roi, self._bot_vignette_u8, dst=bot_roi, scale=1.0 / 255.0)

        # 2. Soft glowing white 21-point hand landmarks (tight 25x25 integer ROI blits)
        self._draw_glowing_landmarks(canvas_bgr, hand_landmarks_by_side)

        # 3. Tight-ROI bottom glowing magenta/purple oscilloscope ribbon
        self._draw_glowing_waveform(
            canvas_bgr, wave_samples, active=state.degree is not None
        )

        # 4. Centered serif Roman numeral + crisp subtitle above waveform
        self._draw_chord_readout(canvas_bgr, voiced=voiced, state=state)

        # 5. Minimal clickable top-left & top-right corner chrome
        hitboxes: list[HitBox] = []
        self._draw_top_left_controls(
            canvas_bgr,
            hitboxes=hitboxes,
            key_name=voiced.key_name,
            master_volume=master_volume,
            show_vol_toast=(now_s <= ui.volume_banner_until),
            left_hand_only=left_hand_only,
            diatonic_lock=diatonic_lock,
            vol_dynamic=vol_dynamic,
            flt_dynamic=flt_dynamic,
            show_guide=ui.show_guide,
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

        # 6. Optional `?` Visual Gesture Cheat Sheet overlay
        if ui.show_guide:
            self._draw_guide_overlay(canvas_bgr, hitboxes=hitboxes)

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
        master_volume: float,
        show_vol_toast: bool,
        left_hand_only: bool,
        diatonic_lock: bool,
        vol_dynamic: bool,
        flt_dynamic: bool,
        show_guide: bool,
        mouse_xy: tuple[int, int],
    ) -> None:
        x = 18
        y = 18
        gap = 6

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
                pad_x=8,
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
                pad_x=10,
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
                pad_x=8,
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
            )
            + gap
        )

        # Diatonic In-Key Lock vs Free Wrist-Tilt Major/Minor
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
                pad_x=8,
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
                pad_x=9,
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
                pad_x=8,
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
            )
            + gap
        )

        # `?` Visual Gesture Guide button
        self._draw_pill_button(
            canvas,
            x=x,
            y=y,
            label="? Guide",
            action_id="toggle_guide",
            hitboxes=hitboxes,
            mouse_xy=mouse_xy,
            active_gold=show_guide,
        )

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

    def _get_guide_card_bgra(self, card_w: int, card_h: int) -> np.ndarray:
        if (
            self._guide_card_cache is not None
            and self._guide_card_cache[0] == card_w
            and self._guide_card_cache[1] == card_h
        ):
            return self._guide_card_cache[2]

        img = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        draw.rounded_rectangle(
            (0, 0, card_w - 1, card_h - 1),
            radius=20,
            fill=(16, 18, 26, 224),
            outline=(255, 222, 138, 120),
            width=1,
        )

        draw.text(
            (32, 24),
            "How to Play Gesture Synth",
            font=self._font_guide_title,
            fill=(255, 226, 142, 255),
        )
        draw.text(
            (32, 58),
            "Hold your palms toward the camera. Play immediately with your Left hand, or shape chords with both hands.",
            font=self._font_guide_body,
            fill=(210, 216, 228, 235),
        )

        draw.line((32, 92, card_w - 32, 92), fill=(255, 255, 255, 38), width=1)

        col1_x = 32
        col2_x = card_w // 2 + 24
        draw.text(
            (col1_x, 108),
            "LEFT HAND  \u2014  Scale Degree (I \u2013 VII)",
            font=self._font_guide_head,
            fill=(255, 224, 138, 255),
        )
        left_rows = (
            ("1 \u2013 5 Fingers", "Chords  I,  II,  III,  IV,  V"),
            ("Index + Pinky", "Chord  VI  (rock horns)"),
            ("Index + Pinky + Thumb", "Chord  VII"),
            ("Closed Fist", "Mute / Silence"),
            ("Wrist Tilt  [d]", "In-Key (default) or Free Major/Minor"),
        )
        for i, (k_txt, v_txt) in enumerate(left_rows):
            ry = 140 + i * 30
            draw.text((col1_x, ry), k_txt, font=self._font_guide_head, fill=(242, 245, 252, 245))
            draw.text((col1_x + 198, ry), v_txt, font=self._font_guide_body, fill=(186, 195, 212, 235))

        draw.text(
            (col2_x, 108),
            "RIGHT HAND  \u2014  Voicing & Expression",
            font=self._font_guide_head,
            fill=(242, 150, 235, 255),
        )
        right_rows = (
            ("1 Finger", "Root Triad"),
            ("2 Fingers", "1st Inversion  (3rd in bass)"),
            ("3 Fingers", "7th Chord  (Maj7 / Min7)"),
            ("4 Fingers", "Dom7  (Major)  /  Dim7  (Minor)"),
            ("Thumb Extended", "Drop Octave  (-8ve)"),
            ("Tilt Wrist  [f]", "Sweep Warm / Bright Tone Filter"),
        )
        for i, (k_txt, v_txt) in enumerate(right_rows):
            ry = 140 + i * 30
            draw.text((col2_x, ry), k_txt, font=self._font_guide_head, fill=(242, 245, 252, 245))
            draw.text((col2_x + 162, ry), v_txt, font=self._font_guide_body, fill=(186, 195, 212, 235))

        foot_y = card_h - 42
        draw.line((32, foot_y - 12, card_w - 32, foot_y - 12), fill=(255, 255, 255, 32), width=1)
        draw.text(
            (32, foot_y),
            "Keys:  [ / ] Key   \u2022   1\u20137 Presets   \u2022   \u2212 / + Volume   \u2022   m 1-Hand   \u2022   Click or press Space / ? to close",
            font=self._font_guide_body,
            fill=(255, 224, 145, 235),
        )

        rgba_arr = np.array(img, dtype=np.uint8)
        bgra_arr = rgba_arr[..., [2, 1, 0, 3]].copy()
        self._guide_card_cache = (card_w, card_h, bgra_arr)
        return bgra_arr

    def _draw_guide_overlay(
        self, canvas: np.ndarray, *, hitboxes: list[HitBox]
    ) -> None:
        h, w = canvas.shape[:2]
        card_w = min(w - 64, 930)
        card_h = min(h - 120, 386)
        if card_w < 400 or card_h < 240:
            return
        cx = (w - card_w) // 2
        cy = max(62, (h - card_h) // 2 - 20)

        card_bgra = self._get_guide_card_bgra(card_w, card_h)
        _blit_bgra_sprite(canvas, card_bgra, cx, cy)
        hitboxes.append(HitBox("dismiss_guide", cx, cy, cx + card_w, cy + card_h))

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
        _blit_bgra_sprite(canvas, sp, 22, 58)
