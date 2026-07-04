"""System tray icon (pystray) with a Pillow-drawn mic glyph.

Thread model — the important part:
    * ``icon.run_detached()`` runs the tray message loop on its own thread.
    * Menu callbacks therefore fire OFF the Tk thread and must never touch
      widgets. They only ``put()`` action strings ("show_home",
      "show_settings", "quit") onto a thread-safe queue that the app window
      drains from an ``after()`` loop on the Tk thread — the same polling
      pattern the overlay uses.
    * ``icon.icon = <PIL image>`` is documented as safe from any thread, so
      the Tk poll loop swaps in the red-dot variant while recording.
"""

from __future__ import annotations

import logging
import queue

from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)

# Action strings understood by the app window's queue poller.
ACTION_SHOW_HOME = "show_home"
ACTION_SHOW_SETTINGS = "show_settings"
ACTION_QUIT = "quit"

_SIZE = 64  # tray icons get scaled down; 64px keeps the glyph crisp
_BG = (16, 16, 20, 255)        # dark circle, matches the app theme
_FG = (240, 240, 240, 255)     # white mic glyph
_REC = (226, 61, 61, 255)      # recording dot


def make_icon_image(recording: bool = False) -> Image.Image:
    """Draw the EchoType mic glyph: dark circle + white mic (+ red dot)."""
    img = Image.new("RGBA", (_SIZE, _SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((2, 2, _SIZE - 2, _SIZE - 2), fill=_BG)
    # Mic capsule, cradle, stem, base — all centered on x=32.
    d.rounded_rectangle((26, 13, 38, 35), radius=6, fill=_FG)
    d.arc((20, 22, 44, 44), start=0, end=180, fill=_FG, width=4)
    d.line((32, 44, 32, 50), fill=_FG, width=4)
    d.line((24, 51, 40, 51), fill=_FG, width=4)
    if recording:
        d.ellipse((42, 6, 60, 24), fill=_REC)
    return img


class TrayIcon:
    """Owns the pystray icon and forwards menu clicks to an action queue.

    Args:
        actions: Thread-safe queue the Tk thread polls; menu callbacks only
            ever ``put()`` onto it.
    """

    def __init__(self, actions: "queue.Queue[str]") -> None:
        self._actions = actions
        self._recording = False
        self._img_idle = make_icon_image(recording=False)
        self._img_recording = make_icon_image(recording=True)
        self._icon = None  # type: object | None

    def _push(self, action: str):
        """Return a menu callback that just enqueues *action* (thread-safe)."""
        def _callback(*_args: object) -> None:
            try:
                self._actions.put(action)
            except Exception:  # noqa: BLE001 — tray clicks must never raise
                logger.warning("Tray: could not queue action %r", action,
                               exc_info=True)
        return _callback

    def start(self) -> None:
        """Create the icon and run its loop detached (own daemon thread).

        Best-effort: if pystray cannot start (no shell, broken backend), the
        app still works — it just loses the tray entry.
        """
        try:
            import pystray  # deferred: pulls in Win32 bits

            menu = pystray.Menu(
                pystray.MenuItem("Open EchoType", self._push(ACTION_SHOW_HOME),
                                 default=True),
                pystray.MenuItem("Settings", self._push(ACTION_SHOW_SETTINGS)),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("Quit", self._push(ACTION_QUIT)),
            )
            self._icon = pystray.Icon(
                "echotype", icon=self._img_idle, title="EchoType", menu=menu
            )
            self._icon.run_detached()
        except Exception:  # noqa: BLE001
            self._icon = None
            logger.warning("Tray: could not start system tray icon", exc_info=True)

    def set_recording(self, recording: bool) -> None:
        """Swap idle/recording glyph. Called from the Tk poll loop; assigning
        ``icon.icon`` is safe from any thread per pystray docs."""
        if self._icon is None or recording == self._recording:
            return
        self._recording = recording
        try:
            self._icon.icon = self._img_recording if recording else self._img_idle
        except Exception:  # noqa: BLE001 — cosmetic; never crash dictation
            logger.warning("Tray: could not update icon", exc_info=True)

    def stop(self) -> None:
        """Remove the tray icon (best-effort, idempotent)."""
        if self._icon is None:
            return
        try:
            self._icon.stop()
        except Exception:  # noqa: BLE001
            logger.warning("Tray: error while stopping icon", exc_info=True)
        self._icon = None
