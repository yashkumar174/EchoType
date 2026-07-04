"""Text injection: paste text into the focused app via clipboard + Ctrl+V,
then restore the previous clipboard contents.

Restore handling is coalesced for streaming mode: if a new paste arrives
while a restore is still pending, the pending restore is cancelled and the
*original* clipboard snapshot is kept — so a burst of phrase pastes saves
the user's clipboard once (before the first phrase) and restores it once
(shortly after the last), and a restore can never fire between another
phrase's copy and its Ctrl+V.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

import pyperclip
from pynput.keyboard import Controller, Key

logger = logging.getLogger(__name__)

# How long to wait before restoring the old clipboard. Long enough for the
# focused app to have processed the Ctrl+V, short enough to feel seamless.
CLIPBOARD_RESTORE_DELAY_S = 0.4
# Small pause between copy and paste so slow clipboard managers keep up.
PASTE_DELAY_S = 0.05


class TextInjector:
    """Pastes text into whatever window has focus, preserving the clipboard."""

    def __init__(self) -> None:
        self._kb = Controller()
        self._lock = threading.Lock()
        self._restore_timer: Optional[threading.Timer] = None
        self._saved_clipboard = ""

    def inject(self, text: str) -> None:
        """Copy *text* (plus a trailing space), send Ctrl+V, restore clipboard.

        Never raises — every step is best-effort with logged warnings. Safe
        to call in quick succession (streaming): consecutive calls share one
        clipboard snapshot/restore.
        """
        if not text:
            return

        with self._lock:
            if self._restore_timer is not None:
                # A restore is pending from a previous paste: cancel it and
                # keep the original snapshot — the clipboard currently holds
                # our own last phrase, not anything the user wants back.
                self._restore_timer.cancel()
                self._restore_timer = None
            else:
                try:
                    self._saved_clipboard = pyperclip.paste()
                except Exception:  # noqa: BLE001
                    self._saved_clipboard = ""
                    logger.warning("Injector: could not read current clipboard",
                                   exc_info=True)

        try:
            pyperclip.copy(text + " ")
        except Exception:  # noqa: BLE001
            logger.warning("Injector: could not write to clipboard; paste skipped",
                           exc_info=True)
            self._schedule_restore()  # still put the user's clipboard back
            return

        # Tiny delay so the clipboard write settles before we send Ctrl+V.
        threading.Event().wait(PASTE_DELAY_S)

        try:
            with self._kb.pressed(Key.ctrl):
                self._kb.press("v")
                self._kb.release("v")
        except Exception:  # noqa: BLE001
            logger.warning("Injector: failed to send Ctrl+V", exc_info=True)

        self._schedule_restore()

    def _schedule_restore(self) -> None:
        """(Re)arm the delayed clipboard restore for the saved snapshot."""
        with self._lock:
            timer = threading.Timer(CLIPBOARD_RESTORE_DELAY_S, self._restore)
            timer.daemon = True
            self._restore_timer = timer
            timer.start()

    def _restore(self) -> None:
        with self._lock:
            self._restore_timer = None
            saved = self._saved_clipboard
        try:
            pyperclip.copy(saved)
        except Exception:  # noqa: BLE001
            logger.warning("Injector: could not restore clipboard", exc_info=True)
