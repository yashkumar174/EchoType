"""Compact animated voice pill (Tkinter, stdlib only).

While the push-to-talk key is held, a small, sleek black pill appears at the
bottom of the screen with a crisp waveform: thin round-capped bars that
swell with the live mic amplitude and fade brightest-in-the-center. It is
borderless, always-on-top, and click-through so it never steals focus.

Threading: everything here runs on the Tk main thread. The overlay never
receives calls from other threads — instead it polls two thread-safe
callables (``is_recording`` / ``get_amplitude``) from an ``after()`` loop,
which is the only reliably safe cross-thread pattern in pure Tkinter.
"""

from __future__ import annotations

import logging
import math
import tkinter as tk
from typing import Callable

from echotype.config import OverlayConfig

logger = logging.getLogger(__name__)

# Magic color keyed out via -transparentcolor. Anything painted with it
# becomes fully transparent, leaving only the pill and bars visible. Kept
# near-black (but distinct from the pill) so the anti-aliased edge fringe
# around the black pill stays invisibly dark rather than a colored halo.
_TRANSPARENT_KEY = "#010203"

_POLL_MS = 16                 # ~60 fps animation / state polling
_LEVEL_DECAY = 0.90           # global level slow-decay (attack is instant)
_LEVEL_GAIN = 11.0            # maps typical speech RMS (~0.02-0.15) to 0..1
_BAR_ATTACK = 0.55            # per-bar rise smoothing (snappy)
_BAR_RELEASE = 0.22           # per-bar fall smoothing (silky)
_BAR_COUNT = 15               # thin bars across the pill
_MIN_FRAC = 0.14              # bars never fully collapse — a live dot at rest
_PAD_X = 15                   # horizontal padding inside the pill
_PAD_Y = 9                    # vertical padding inside the pill
_EDGE_DIM = 0.55             # how much the outermost bars fade toward the bg
_BOTTOM_MARGIN = 90           # px above the bottom screen edge (clears taskbar)
_BORDER = "#2A2A2A"          # hairline so a black pill reads on dark windows

# Windows extended-style flags for click-through (applied via ctypes).
_GWL_EXSTYLE = -20
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_NOACTIVATE = 0x08000000


def _blend(hex_a: str, hex_b: str, t: float) -> str:
    """Blend two ``#rrggbb`` colors; ``t=0`` gives *hex_a*, ``t=1`` gives *hex_b*."""
    try:
        a = [int(hex_a.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
        b = [int(hex_b.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
        return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))
    except ValueError:
        return hex_a  # unparsable color from config — just don't blend


class WaveformOverlay:
    """Owns a borderless Toplevel and animates the voice pill while recording.

    The overlay is a ``tk.Toplevel`` child of the app's root window, so the
    main window can be shown/hidden independently while the pill keeps
    working. ``overrideredirect``, ``-transparentcolor`` and ``-topmost``
    all behave the same on a Toplevel as on a root.

    Args:
        root: The app's Tk root (created on the main thread by ``main.py``);
            used only as the Toplevel's parent.
        cfg: Overlay section of the app config. The overlay reads
            ``cfg.enabled`` live, so toggling it in Settings applies at once.
        is_recording: Thread-safe callable; True while the hotkey is held.
        get_amplitude: Thread-safe callable; latest mic chunk RMS (0..~0.5).
    """

    def __init__(self, root: tk.Misc, cfg: OverlayConfig,
                 is_recording: Callable[[], bool],
                 get_amplitude: Callable[[], float]) -> None:
        self._win = tk.Toplevel(root)
        self._cfg = cfg
        self._is_recording = is_recording
        self._get_amplitude = get_amplitude
        self._visible = False
        self._clickthrough_applied = False
        self._level = 0.0
        self._tick = 0

        n = _BAR_COUNT
        mid = (n - 1) / 2.0
        # Center-weighted envelope: middle bars ride tallest.
        self._envelope = [0.42 + 0.58 * (1.0 - (abs(i - mid) / mid) ** 1.6)
                          for i in range(n)]
        # Per-bar phase so idle motion looks organic, not synchronized.
        self._phases = [i * 0.7 for i in range(n)]
        self._heights = [_MIN_FRAC for _ in range(n)]

        self._configure_window()
        self._canvas = tk.Canvas(
            self._win, width=cfg.width, height=cfg.height,
            bg=_TRANSPARENT_KEY, highlightthickness=0, bd=0,
        )
        self._canvas.pack()
        self._draw_pill()
        self._bar_ids = self._create_bars()
        self._win.withdraw()

    # ------------------------------------------------------------- window

    def _configure_window(self) -> None:
        """Make the Toplevel borderless, topmost, positioned, and color-keyed."""
        win = self._win
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg=_TRANSPARENT_KEY)
        try:
            win.attributes("-transparentcolor", _TRANSPARENT_KEY)
        except tk.TclError:
            logger.warning("Overlay: -transparentcolor unsupported; pill will be square")
        self.apply_position()

    def apply_position(self) -> None:
        """(Re-)place the pill from ``cfg.position`` — call after a live change."""
        win, cfg = self._win, self._cfg
        x = (win.winfo_screenwidth() - cfg.width) // 2
        if cfg.position == "center":
            y = (win.winfo_screenheight() - cfg.height) // 2
        else:  # "bottom" — Wispr-Flow style, just above the taskbar
            y = win.winfo_screenheight() - cfg.height - _BOTTOM_MARGIN
        win.geometry(f"{cfg.width}x{cfg.height}+{x}+{y}")

    def _apply_clickthrough(self) -> None:
        """Add WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE so the
        overlay never steals focus or intercepts clicks. Best-effort."""
        if self._clickthrough_applied:
            return
        try:
            import ctypes

            user32 = ctypes.windll.user32
            self._win.update_idletasks()
            hwnd = user32.GetParent(self._win.winfo_id()) or self._win.winfo_id()
            get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
            set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
            style = get_long(hwnd, _GWL_EXSTYLE)
            set_long(hwnd, _GWL_EXSTYLE,
                     style | _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_NOACTIVATE)
            self._clickthrough_applied = True
        except Exception:  # noqa: BLE001
            logger.warning("Overlay: could not enable click-through; continuing",
                           exc_info=True)
            self._clickthrough_applied = True  # don't retry every frame

    # ------------------------------------------------------------- drawing

    def _draw_pill(self) -> None:
        """Draw the rounded pill background (radius = half the height)."""
        w, h = self._cfg.width, self._cfg.height
        r = (h - 2) // 2
        x1, y1, x2, y2 = 1, 1, w - 1, h - 1
        points = [
            x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
            x2, y2 - r, x2, y2, x2 - r, y2,
            x1 + r, y2, x1, y2, x1, y2 - r,
            x1, y1 + r, x1, y1,
        ]
        self._canvas.create_polygon(
            points, smooth=True, fill=self._cfg.bg_color,
            outline=_BORDER, width=1,
        )

    def _create_bars(self) -> list[int]:
        """Create one round-capped line per bar; heights set in _redraw.

        Outer bars are drawn in a dimmer shade (blended toward the pill bg)
        so the waveform glows brightest in the center — the premium look.
        """
        n = _BAR_COUNT
        mid = (n - 1) / 2.0
        inner_w = self._cfg.width - 2 * _PAD_X
        step = inner_w / n
        width_px = max(2, int(step * 0.34))
        cy = self._cfg.height / 2
        ids: list[int] = []
        for i in range(n):
            dim = _EDGE_DIM * (abs(i - mid) / mid) ** 1.4
            color = _blend(self._cfg.bar_color, self._cfg.bg_color, dim)
            x = _PAD_X + step * (i + 0.5)
            ids.append(self._canvas.create_line(
                x, cy - 1, x, cy + 1,
                fill=color, width=width_px, capstyle=tk.ROUND,
            ))
        return ids

    def _redraw(self) -> None:
        """Update each bar height with per-bar spring smoothing + idle motion."""
        cfg = self._cfg
        self._tick += 1
        t = self._tick
        max_half = (cfg.height - 2 * _PAD_Y) / 2
        inner_w = cfg.width - 2 * _PAD_X
        step = inner_w / _BAR_COUNT
        cy = cfg.height / 2

        for i, item in enumerate(self._bar_ids):
            idle = _MIN_FRAC * (1.0 + 0.5 * math.sin(t * 0.13 + self._phases[i]))
            jitter = 0.7 + 0.3 * math.sin(t * 0.32 + self._phases[i] * 1.7)
            target = idle + (1.0 - _MIN_FRAC) * self._level * self._envelope[i] * jitter
            target = min(1.0, target)
            # Fast rise, slower fall — gives the bars a liquid, springy feel.
            k = _BAR_ATTACK if target > self._heights[i] else _BAR_RELEASE
            self._heights[i] += (target - self._heights[i]) * k
            half = max_half * self._heights[i]
            x = _PAD_X + step * (i + 0.5)
            self._canvas.coords(item, x, cy - half, x, cy + half)

    # ---------------------------------------------------------------- loop

    def start(self) -> None:
        """Kick off the polling/animation loop on the Tk thread.

        The loop always runs (it is cheap when hidden) so that toggling
        ``cfg.enabled`` in Settings takes effect without a restart.
        """
        self._win.after(_POLL_MS, self._poll)

    def _poll(self) -> None:
        """Every ~16 ms: sync visibility with recording state; animate bars."""
        try:
            recording = self._cfg.enabled and self._is_recording()
            if recording and not self._visible:
                self._level = 0.0
                self._heights = [_MIN_FRAC for _ in self._heights]
                self._win.deiconify()
                self._win.lift()
                self._win.attributes("-topmost", True)
                self._apply_clickthrough()
                self._visible = True
            elif not recording and self._visible:
                self._win.withdraw()
                self._visible = False

            if self._visible:
                target = min(1.0, self._get_amplitude() * _LEVEL_GAIN)
                # Fast attack, slow decay — feels responsive without flicker.
                self._level = max(target, self._level * _LEVEL_DECAY)
                self._redraw()
        except tk.TclError:
            return  # window is being torn down; stop polling
        except Exception:  # noqa: BLE001 — animation must never kill the app
            logger.exception("Overlay: error in animation loop")
        self._win.after(_POLL_MS, self._poll)
