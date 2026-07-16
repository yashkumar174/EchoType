"""Phrase-on-pause streaming dictation.

While the hotkey is held, audio chunks are fed in live. This session detects
short pauses (energy-based) as phrase boundaries: when the user stops speaking
briefly, the phrase just spoken is transcribed and its text emitted
immediately — so text appears progressively as you talk, instead of all at
once on release. Releasing the key flushes the final, unspoken-yet tail.

Threading: a single persistent worker thread owns all buffering and
transcription. The audio thread only enqueues chunks (cheap); the hotkey
thread only enqueues start/stop sentinels. The ``on_text`` callback runs on
the worker thread — its callee (inject + history) must be Tk-free and
thread-safe, which the injector and history store already are.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Callable, Optional

import numpy as np

from echotype.transcriber import Transcriber

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000

# Voiced/silence split is ADAPTIVE: a chunk is silence when its RMS is under
# ``max(ABS_SILENCE_RMS, noise_floor * NOISE_FACTOR)``. The noise floor tracks
# the quietest recent level (fast down, slow up), so a fan or AC humming above
# any fixed threshold can't defeat pause detection.
ABS_SILENCE_RMS = 0.006       # never call it voiced below this, ever
NOISE_FACTOR = 2.5            # speech must rise this far above the room tone
NOISE_INIT = 0.012            # starting floor estimate (typical quiet room)
NOISE_RECOVERY_PER_S = 0.12   # upward creep per second of audio; kept gentle
                              # so continuous speech can't inflate the floor
                              # (inter-word dips keep re-anchoring it anyway)
NOISE_MAX = 0.035             # cap so loud rooms can't swallow speech entirely
# Trailing silence this long ends the current phrase and transcribes it.
PAUSE_SECONDS = 0.35
# Keep only this much of the trailing pause when transcribing (audio beyond
# it is pure silence — cutting it shaves encode time without hurting quality).
TAIL_KEEP_SECONDS = 0.15
# A phrase needs at least this much *voiced* audio to be worth transcribing
# (filters coughs, clicks, and stray noise).
MIN_VOICED_SECONDS = 0.25
# Force a flush for run-on speech with no pause, so text still streams out.
MAX_PHRASE_SECONDS = 14.0
# How much prior text to carry as context (biases casing/continuation).
CONTEXT_CHARS = 200


class StreamingSession:
    """Turns a live chunk stream into progressive, phrase-by-phrase text.

    Args:
        transcriber: Loaded (or loading) transcriber; phrases are sent here.
        on_text: Called on the worker thread with each finished phrase's text.
            Typically injects the text and records it in history.
    """

    def __init__(self, transcriber: Transcriber,
                 on_text: Callable[[str], None]) -> None:
        self._transcriber = transcriber
        self._on_text = on_text
        self._events: "queue.Queue[tuple[str, Optional[np.ndarray]]]" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._running = False
        # Busy tracking for the overlay's "processing" state: end() bumps
        # the pending-stop count (decremented once the tail is flushed), and
        # _finalize flags while a transcription is actually running.
        self._busy_lock = threading.Lock()
        self._stops_pending = 0
        self._transcribing = False

        # Worker-thread state (only touched by the worker).
        self._buffer: list[np.ndarray] = []
        self._total_s = 0.0
        self._voiced_s = 0.0
        self._silence_s = 0.0
        self._had_voice = False
        self._prev_text = ""
        # Rolling room-tone estimate; kept across sessions (same room).
        self._noise_rms = NOISE_INIT

    # ------------------------------------------------------- public (any thread)

    def start_worker(self) -> None:
        """Spin up the persistent worker thread (call once at startup)."""
        if self._worker is not None:
            return
        self._running = True
        self._worker = threading.Thread(
            target=self._run, name="echotype-streaming", daemon=True
        )
        self._worker.start()

    def stop_worker(self) -> None:
        """Signal the worker to exit (best-effort; daemon thread anyway)."""
        self._running = False
        self._events.put(("shutdown", None))

    def begin(self) -> None:
        """Hotkey pressed: reset for a new dictation and start listening."""
        self._events.put(("start", None))

    def push(self, chunk: np.ndarray) -> None:
        """Feed one live audio chunk (called from the audio thread)."""
        self._events.put(("chunk", chunk))

    def end(self) -> None:
        """Hotkey released: flush the final phrase."""
        with self._busy_lock:
            self._stops_pending += 1
        self._events.put(("stop", None))

    def busy(self) -> bool:
        """True while post-release work is still in flight (tail phrase not
        yet flushed, or a transcription currently running). Drives the
        overlay's "processing" shimmer."""
        with self._busy_lock:
            return self._stops_pending > 0 or self._transcribing

    # -------------------------------------------------------- worker internals

    def _run(self) -> None:
        while self._running:
            kind, chunk = self._events.get()
            try:
                if kind == "start":
                    self._reset(new_session=True)
                elif kind == "chunk" and chunk is not None:
                    self._process(chunk)
                elif kind == "stop":
                    try:
                        self._finalize()  # flush the tail
                    finally:
                        with self._busy_lock:
                            self._stops_pending = max(0, self._stops_pending - 1)
                elif kind == "shutdown":
                    break
            except Exception:  # noqa: BLE001 — streaming must never crash the app
                logger.exception("Streaming: worker error")

    def _reset(self, new_session: bool = False) -> None:
        """Clear the current phrase buffer; optionally drop prior-text context."""
        self._buffer = []
        self._total_s = 0.0
        self._voiced_s = 0.0
        self._silence_s = 0.0
        self._had_voice = False
        if new_session:
            self._prev_text = ""

    def _process(self, chunk: np.ndarray) -> None:
        """Accumulate a chunk and finalize on a detected pause or length cap."""
        dur = chunk.shape[0] / SAMPLE_RATE
        rms = float(np.sqrt(np.mean(np.square(chunk))))
        self._buffer.append(chunk)
        self._total_s += dur

        # Track the room tone: drop to any quieter level instantly, creep
        # back up slowly (time-based) so the floor re-adapts if the room
        # gets louder without being dragged up by speech itself.
        recovered = self._noise_rms * (1.0 + NOISE_RECOVERY_PER_S * dur)
        self._noise_rms = min(recovered, max(rms, 1e-4), NOISE_MAX)
        threshold = max(ABS_SILENCE_RMS, self._noise_rms * NOISE_FACTOR)

        if rms >= threshold:
            self._voiced_s += dur
            self._silence_s = 0.0
            self._had_voice = True
        else:
            self._silence_s += dur

        paused = (self._had_voice
                  and self._silence_s >= PAUSE_SECONDS
                  and self._voiced_s >= MIN_VOICED_SECONDS)
        too_long = self._had_voice and self._total_s >= MAX_PHRASE_SECONDS
        if paused or too_long:
            logger.info("Streaming: phrase flush (%s) — %.2fs buffered, "
                        "%.2fs voiced, noise=%.4f",
                        "pause" if paused else "length cap",
                        self._total_s, self._voiced_s, self._noise_rms)
            self._finalize()

    def _finalize(self) -> None:
        """Transcribe the buffered phrase and emit its text, then reset."""
        if not self._had_voice or self._voiced_s < MIN_VOICED_SECONDS:
            self._reset()
            return
        try:
            audio = np.concatenate(self._buffer, axis=0).flatten().astype(np.float32)
        except ValueError:
            logger.warning("Streaming: could not assemble phrase; dropped")
            self._reset()
            return

        # Drop the silent pause tail (keep a short pad) — pure win on latency.
        trim_s = max(0.0, self._silence_s - TAIL_KEEP_SECONDS)
        if trim_s > 0:
            audio = audio[: max(1, audio.size - int(trim_s * SAMPLE_RATE))]

        self._transcribing = True
        try:
            text = self._transcriber.transcribe(
                audio, sample_rate=SAMPLE_RATE, context=self._prev_text, fast=True
            )
        finally:
            self._transcribing = False
        if text:
            self._prev_text = (self._prev_text + " " + text).strip()[-CONTEXT_CHARS:]
            try:
                self._on_text(text)
            except Exception:  # noqa: BLE001 — a bad emit must not kill streaming
                logger.exception("Streaming: on_text handler failed")
        self._reset()
