"""Compact animated voice pill (Tkinter, stdlib only).

A small, sleek black pill at the bottom of the screen with three moments,
Wispr-Flow style:

* **pop-in** — when the push-to-talk key goes down, the pill grows in
  (~150 ms ease-out) instead of blinking into existence;
* **listening** — thin round-capped bars swell with the live mic amplitude,
  brightest in the center;
* **processing** — after the key is released, while any transcription is
  still in flight, the bars run a gentle traveling wave so there is no dead
  gap between "pill vanished" and "text appeared"; then the pill shrinks
  away.

It is borderless, always-on-top, and click-through so it never steals focus.

Threading: everything here runs on the Tk main thread. The overlay never
receives calls from other threads — instead it polls two thread-safe
callables (``get_state`` / ``get_amplitude``) from an ``after()`` loop,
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
_BAR_ATTACK = 0.42            # per-bar rise smoothing (quick but not twitchy)
_BAR_RELEASE = 0.18           # per-bar fall smoothing (silky)
_BAR_COUNT = 9                # thin bars across the small pill
_MIN_FRAC = 0.18              # bars never fully collapse — a live dot at rest
_PAD_X = 12                   # horizontal padding inside the pill
_PAD_Y = 6                    # vertical padding inside the pill
_EDGE_DIM = 0.55              # how much the outermost bars fade toward the bg
_BOTTOM_MARGIN = 58           # pill bottom sits this far above the screen edge
                              # (~10 px above a standard 48 px Windows taskbar)
_BORDER = "#303030"           # hairline so a black pill reads on dark windows

# Recording animation: a coherent wave gliding across the bars (amplitude
# driven by the voice level) — reads far smoother at small sizes than
# independent per-bar jitter.
_WAVE_SPEED = 0.26            # radians per frame the wave travels
_WAVE_SPREAD = 0.72           # phase offset between neighboring bars
_WAVE_FLOOR = 0.50            # crest floor so the wave never fully flattens

# Pop animation: exponential ease toward the target scale each frame.
_SCALE_IN_K = 0.34            # ~150 ms to grow in at 60 fps
_SCALE_OUT_K = 0.30           # slightly softer shrink-out
_SCALE_START = 0.35           # pop-in starts from this fraction of full size
_SCALE_HIDE_BELOW = 0.05      # withdraw the window once shrunk past this

# Processing shimmer: a smooth wave chasing across the bars.
_CHASE_SPEED = 0.22           # radians per frame
_CHASE_SPREAD = 0.55          # phase offset between neighboring bars
_CHASE_BASE = 0.14            # resting bar height during processing
_CHASE_AMP = 0.34             # crest height of the traveling wave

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
    """Owns a borderless Toplevel and animates the voice pill.

    The overlay is a ``tk.Toplevel`` child of the app's root window, so the
    main window can be shown/hidden independently while the pill keeps
    working. ``overrideredirect``, ``-transparentcolor`` and ``-topmost``
    all behave the same on a Toplevel as on a root.

    Args:
        root: The app's Tk root (created on the main thread by ``main.py``);
            used only as the Toplevel's parent.
        cfg: Overlay section of the app config. The overlay reads
            ``cfg.enabled`` live, so toggling it in Settings applies at once.
        get_state: Thread-safe callable returning ``"recording"`` while the
            hotkey is held, ``"processing"`` while any transcription is
            still in flight, and ``"idle"`` otherwise.
        get_amplitude: Thread-safe callable; latest mic chunk RMS (0..~0.5).
    """

    def __init__(self, root: tk.Misc, cfg: OverlayConfig,
                 get_state: Callable[[], str],
                 get_amplitude: Callable[[], float]) -> None:
        self._win = tk.Toplevel(root)
        self._cfg = cfg
        self._get_state = get_state
        self._get_amplitude = get_amplitude
        self._visible = False
        self._clickthrough_applied = False
        self._level = 0.0
        self._scale = 0.0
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
        self._pill_id = self._canvas.create_polygon(
            self._pill_points(1.0), smooth=True, fill=cfg.bg_color,
            outline=_BORDER, width=1,
        )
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

    def _screen_size(self) -> tuple[int, int]:
        """Real screen size in the same units ``geometry()`` uses.

        Tk's ``winfo_screenwidth/height`` can report the DPI-*scaled* size
        (e.g. 1536x864 on a 1920x1080 display at 125%) while window
        positions are applied in physical pixels — which shoved the pill
        toward mid-screen. ``GetSystemMetrics`` always answers in the
        process's own coordinate space, so it stays consistent either way.
        """
        try:
            import ctypes

            user32 = ctypes.windll.user32
            w, h = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
            if w > 0 and h > 0:
                return int(w), int(h)
        except Exception:  # noqa: BLE001 — non-Windows or API failure
            pass
        return self._win.winfo_screenwidth(), self._win.winfo_screenheight()

    def apply_position(self) -> None:
        """(Re-)place the pill from ``cfg.position`` — call after a live change."""
        win, cfg = self._win, self._cfg
        sw, sh = self._screen_size()
        x = (sw - cfg.width) // 2
        if cfg.position == "center":
            y = (sh - cfg.height) // 2
        else:  # "bottom" — Wispr-Flow style, just above the taskbar
            y = sh - cfg.height - _BOTTOM_MARGIN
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

    def _pill_points(self, scale: float) -> list[float]:
        """Rounded-pill polygon points, scaled around the canvas center."""
        w, h = self._cfg.width, self._cfg.height
        cx, cy = w / 2, h / 2
        hw = (w - 2) / 2 * scale
        hh = (h - 2) / 2 * scale
        r = hh  # pill: corner radius is half the (scaled) height
        x1, y1, x2, y2 = cx - hw, cy - hh, cx + hw, cy + hh
        return [
            x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
            x2, y2 - r, x2, y2, x2 - r, y2,
            x1 + r, y2, x1, y2, x1, y2 - r,
            x1, y1 + r, x1, y1,
        ]

    def _create_bars(self) -> list[int]:
        """Create one round-capped line per bar; geometry is set in _redraw.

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

    def _redraw(self, state: str) -> None:
        """Advance one animation frame for the given state.

        Everything is drawn scaled by ``self._scale`` around the pill center,
        which is what makes the pop-in/shrink-out read as one solid object.
        """
        cfg = self._cfg
        self._tick += 1
        t = self._tick
        s = self._scale
        max_half = (cfg.height - 2 * _PAD_Y) / 2
        inner_w = cfg.width - 2 * _PAD_X
        step = inner_w / _BAR_COUNT
        cx = cfg.width / 2
        cy = cfg.height / 2

        self._canvas.coords(self._pill_id, *self._pill_points(s))

        for i, item in enumerate(self._bar_ids):
            if state == "processing":
                # Traveling wave chasing left-to-right: "I'm working on it".
                crest = max(0.0, math.sin(t * _CHASE_SPEED - i * _CHASE_SPREAD))
                target = _CHASE_BASE + _CHASE_AMP * crest ** 3
            else:
                idle = _MIN_FRAC * (1.0 + 0.35 * math.sin(t * 0.11 + self._phases[i]))
                # One coherent wave gliding through the bars, swelled by the
                # voice level — liquid and smooth rather than jittery.
                crest = _WAVE_FLOOR + (1.0 - _WAVE_FLOOR) * (
                    0.5 + 0.5 * math.sin(t * _WAVE_SPEED - i * _WAVE_SPREAD))
                target = idle + (1.0 - _MIN_FRAC) * self._level * self._envelope[i] * crest
            target = min(1.0, target)
            # Fast rise, slower fall — gives the bars a liquid, springy feel.
            k = _BAR_ATTACK if target > self._heights[i] else _BAR_RELEASE
            self._heights[i] += (target - self._heights[i]) * k
            half = max_half * self._heights[i] * s
            x = cx + (_PAD_X + step * (i + 0.5) - cx) * s
            self._canvas.coords(item, x, cy - half, x, cy + half)

    # ---------------------------------------------------------------- loop

    def start(self) -> None:
        """Kick off the polling/animation loop on the Tk thread.

        The loop always runs (it is cheap when hidden) so that toggling
        ``cfg.enabled`` in Settings takes effect without a restart.
        """
        self._win.after(_POLL_MS, self._poll)

    def _poll(self) -> None:
        """Every ~16 ms: drive the show/animate/shrink state machine."""
        try:
            state = self._get_state() if self._cfg.enabled else "idle"
            present = state in ("recording", "processing")

            if present and not self._visible:
                self._level = 0.0
                self._scale = _SCALE_START
                self._heights = [_MIN_FRAC for _ in self._heights]
                self._win.deiconify()
                self._win.lift()
                self._win.attributes("-topmost", True)
                self._apply_clickthrough()
                self._visible = True

            if self._visible:
                # Ease the scale toward full size (pop-in) or zero (shrink-out).
                target_scale = 1.0 if present else 0.0
                k = _SCALE_IN_K if present else _SCALE_OUT_K
                self._scale += (target_scale - self._scale) * k

                if not present and self._scale <= _SCALE_HIDE_BELOW:
                    self._win.withdraw()
                    self._visible = False
                else:
                    if state == "recording":
                        target = min(1.0, self._get_amplitude() * _LEVEL_GAIN)
                        # Fast attack, slow decay — responsive without flicker.
                        self._level = max(target, self._level * _LEVEL_DECAY)
                    else:
                        self._level *= 0.8  # let the voice level drain away
                    self._redraw(state)
        except tk.TclError:
            return  # window is being torn down; stop polling
        except Exception:  # noqa: BLE001 — animation must never kill the app
            logger.exception("Overlay: error in animation loop")
        self._win.after(_POLL_MS, self._poll)
