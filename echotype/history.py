"""Dictation history: a small thread-safe JSON store of recent transcripts.

Entries look like ``{"ts": "2026-07-04T12:34:56", "text": "...", "words": 7}``
and live in ``history.json`` next to ``main.py``. Only the most recent
:data:`MAX_ENTRIES` are kept. A corrupt or missing file starts an empty
history — the store never raises, so it can be called from the
transcription worker mid-dictation.

Thread model: ``append()`` is called from transcription worker threads while
the Home frame reads ``recent()`` / ``words_today()`` on the Tk thread. All
state is guarded by one lock; the ``version`` counter lets the UI poll for
changes cheaply instead of re-reading the list every tick.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import date, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MAX_ENTRIES = 200


class HistoryStore:
    """Append-only store of recent dictations, persisted to a JSON file.

    Args:
        path: Location of the JSON file (created on first append).
        max_entries: Oldest entries beyond this count are dropped.
    """

    def __init__(self, path: "str | Path", max_entries: int = MAX_ENTRIES) -> None:
        self._path = Path(path)
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: list[dict[str, Any]] = []
        self._version = 0  # bumped on every append; polled by the UI
        self._load()

    @property
    def version(self) -> int:
        """Monotonic change counter (atomic int read — safe cross-thread)."""
        return self._version

    # ------------------------------------------------------------- persistence

    def _load(self) -> None:
        """Read the JSON file, tolerating absence and corruption (never raises)."""
        try:
            if not self._path.is_file():
                return
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                logger.warning("History: %s is not a list; starting empty", self._path)
                return
            self._entries = [
                e for e in data
                if isinstance(e, dict) and isinstance(e.get("text"), str) and e["text"]
            ][-self._max_entries:]
        except Exception:  # noqa: BLE001 — a bad file must never block startup
            logger.warning("History: could not read %s; starting empty",
                           self._path, exc_info=True)
            self._entries = []

    def _save_locked(self) -> None:
        """Write entries to disk. Caller must hold the lock. Best-effort."""
        try:
            self._path.write_text(
                json.dumps(self._entries, ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
        except OSError:
            logger.warning("History: could not write %s", self._path, exc_info=True)

    # -------------------------------------------------------------------- api

    def append(self, text: str) -> None:
        """Record a finished dictation. Empty/whitespace text is ignored."""
        text = str(text).strip()
        if not text:
            return
        entry = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "text": text,
            "words": len(text.split()),
        }
        with self._lock:
            self._entries.append(entry)
            if len(self._entries) > self._max_entries:
                self._entries = self._entries[-self._max_entries:]
            self._version += 1
            self._save_locked()

    def recent(self, n: int = 50) -> list[dict[str, Any]]:
        """Return up to *n* entries, most recent first (copies — safe to hold)."""
        with self._lock:
            return [dict(e) for e in reversed(self._entries[-max(0, n):])]

    def words_today(self) -> int:
        """Total words dictated today (local time)."""
        today = date.today().isoformat()
        with self._lock:
            return sum(
                int(e.get("words", 0)) for e in self._entries
                if str(e.get("ts", "")).startswith(today)
            )

    def words_total(self) -> int:
        """Total words across all retained history entries."""
        with self._lock:
            return sum(int(e.get("words", 0)) for e in self._entries)
