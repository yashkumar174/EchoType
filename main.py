"""EchoType entry point: wires config, recorder, transcriber, injector,
overlay, history, tray, and the app window.

Thread layout (see individual modules for details):
    * main thread        — CTk root: app window + overlay Toplevel (mainloop)
    * pynput listener    — global hotkey press/release
    * sounddevice thread — audio callback (frame buffering + live RMS)
    * pystray thread     — tray menu; talks to the UI via an action queue
    * worker daemons     — model loading + one short-lived thread per take

All cross-thread communication is queues/flags polled from ``after()``
loops on the Tk thread — no other thread ever touches a widget.

Run with:  python main.py
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
from pathlib import Path

import customtkinter as ctk
import numpy as np

from echotype.app import AppWindow
from echotype.config import Config, load_config
from echotype.history import HistoryStore
from echotype.injector import TextInjector
from echotype.overlay import WaveformOverlay
from echotype.recorder import SAMPLE_RATE, Recorder
from echotype.streaming import StreamingSession
from echotype.transcriber import Transcriber
from echotype.tray import TrayIcon

logger = logging.getLogger("echotype")

CONFIG_PATH = Path(__file__).parent / "config.yaml"
HISTORY_PATH = Path(__file__).parent / "history.json"


def _save_debug_wav(audio: np.ndarray) -> None:
    """Write the take to ``last_take.wav`` next to main.py (best-effort).

    Lets the user play back exactly what the mic captured when transcripts
    come out wrong — garbled audio and hallucinated-on-silence sound very
    different.
    """
    import wave

    path = Path(__file__).parent / "last_take.wav"
    try:
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm.tobytes())
        logger.info("Debug: saved take to %s", path)
    except Exception:  # noqa: BLE001 — debugging aid must never break dictation
        logger.warning("Debug: could not save last_take.wav", exc_info=True)


class _InflightCounter:
    """Thread-safe count of classic-mode takes currently being transcribed.

    The overlay polls this to keep its "processing" shimmer up until the
    text has actually been pasted.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._n = 0

    def __enter__(self) -> "_InflightCounter":
        with self._lock:
            self._n += 1
        return self

    def __exit__(self, *_exc: object) -> None:
        with self._lock:
            self._n -= 1

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._n > 0


def _transcribe_and_paste(audio: np.ndarray, transcriber: Transcriber,
                          injector: TextInjector, history: HistoryStore,
                          inflight: _InflightCounter,
                          debug_audio: bool = False) -> None:
    """Worker-thread body: audio -> text -> paste -> record in history."""
    try:
        with inflight:
            if debug_audio:
                _save_debug_wav(audio)
            text = transcriber.transcribe(audio, sample_rate=SAMPLE_RATE)
            if text:
                print(f"  > {text}")
                injector.inject(text)
                history.append(text)
            else:
                print("  > (nothing transcribed)")
    except Exception:  # noqa: BLE001 — a bad take must never crash the app
        logger.exception("Transcription worker failed")


def main() -> int:
    """Start EchoType. Returns a process exit code."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    config: Config = load_config(CONFIG_PATH)

    print(f"EchoType — local push-to-talk dictation (model: {config.model_size}, "
          f"device: {config.device}/{config.compute_type})")

    # GUI root first: the window must appear instantly; the model loads on a
    # background thread while the status card shows "Loading model…".
    ctk.set_appearance_mode("dark")
    root = ctk.CTk()

    history = HistoryStore(HISTORY_PATH)
    transcriber = Transcriber(
        model_size=config.model_size,
        device=config.device,
        compute_type=config.compute_type,
        language=config.language,
        vocab_hint=config.vocab_hint,
    )
    injector = TextInjector()
    inflight = _InflightCounter()

    def on_audio(audio: np.ndarray) -> None:
        """Hotkey-release callback: offload transcription to a daemon thread."""
        worker = threading.Thread(
            target=_transcribe_and_paste,
            args=(audio, transcriber, injector, history, inflight,
                  config.debug_audio),
            daemon=True, name="echotype-transcribe",
        )
        worker.start()

    def on_stream_text(text: str) -> None:
        """Streaming callback: a finished phrase -> paste -> history (worker thread)."""
        print(f"  > {text}")
        injector.inject(text)
        history.append(text)

    streaming = StreamingSession(transcriber, on_text=on_stream_text)

    def make_recorder(hotkey: str) -> Recorder:
        return Recorder(
            hotkey=hotkey, on_audio=on_audio, input_device=config.input_device,
            on_start=streaming.begin, on_stop=streaming.end,
            on_chunk=streaming.push, streaming=config.features.streaming,
        )

    try:
        recorder = make_recorder(config.hotkey)
    except ValueError as exc:  # bad hotkey string in config
        # The window must still open so the user can fix it in Settings.
        print(f"WARNING: {exc} Falling back to F9.", file=sys.stderr)
        config.hotkey = "f9"
        recorder = make_recorder(config.hotkey)

    try:
        recorder.open_stream()
    except RuntimeError as exc:
        # No mic is not fatal anymore: Settings can pick another device live.
        print(f"WARNING: {exc}", file=sys.stderr)

    def overlay_state() -> str:
        """Unified pill state: recording wins; then any in-flight work."""
        if recorder.is_recording:
            return "recording"
        if inflight.busy or streaming.busy():
            return "processing"
        return "idle"

    # Overlay is a Toplevel child of the root: it keeps working while the
    # main window is hidden to the tray.
    overlay = WaveformOverlay(
        root, config.overlay,
        get_state=overlay_state,
        get_amplitude=lambda: recorder.amplitude,
    )
    overlay.start()

    # Tray menu clicks land on pystray's thread; they only enqueue action
    # strings that AppWindow drains from its Tk-thread poll loop.
    actions: "queue.Queue[str]" = queue.Queue()
    tray = TrayIcon(actions)

    quitting = False

    def request_quit() -> None:
        """Leave the mainloop exactly once (runs on the Tk thread)."""
        nonlocal quitting
        if not quitting:
            quitting = True
            root.quit()

    app = AppWindow(
        root, config=config, config_path=CONFIG_PATH, recorder=recorder,
        transcriber=transcriber, overlay=overlay, history=history,
        actions=actions, tray=tray, on_quit=request_quit,
    )

    tray.start()
    streaming.start_worker()   # persistent streaming worker (idle until used)
    recorder.start_listener()  # pynput listener thread; do NOT join it

    # Kick off the model load once the window has had a moment to map, so
    # the UI is visible immediately even on a cold model cache.
    root.after(100, lambda: app.load_model_async(transcriber.load))

    print(f"Ready — hold {config.hotkey.upper()} to dictate once the model "
          "loads. Close the window to hide to tray; quit from the tray menu.")
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        recorder.stop()
        streaming.stop_worker()
        tray.stop()
        try:
            root.destroy()
        except Exception:  # noqa: BLE001 — Tcl teardown races are harmless here
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
