"""Microphone capture and global push-to-talk hotkey handling.

The :class:`Recorder` keeps a persistent low-latency input stream open and
gates frame collection with a ``recording`` flag, so recording starts the
instant the hotkey is pressed. It also exposes a live smoothed-RMS
``amplitude`` value that the overlay reads on the Tk thread.

Thread model:
    * sounddevice invokes :meth:`_audio_callback` on its own audio thread.
    * pynput's ``keyboard.Listener`` runs on its own thread and fires
      press/release callbacks there.
    * ``amplitude`` and ``is_recording`` are single attribute reads/writes
      (atomic under the GIL), safe to poll from the Tk thread.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, Optional, Union

import numpy as np
import sounddevice as sd
from pynput import keyboard

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000

HotkeyType = Union[keyboard.Key, keyboard.KeyCode]


def parse_hotkey(name: str) -> HotkeyType:
    """Map a config hotkey string (e.g. ``"f9"``, ``"pause"``, ``"j"``) to a pynput key.

    Supports every named key pynput knows (``f1``–``f20``, ``pause``,
    ``scroll_lock``, ``insert``, ...) plus single printable characters.

    Raises:
        ValueError: if *name* cannot be mapped to a key.
    """
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("Hotkey is empty. Set e.g. hotkey: \"f9\" in config.yaml.")
    named = getattr(keyboard.Key, normalized, None)
    if isinstance(named, keyboard.Key):
        return named
    if len(normalized) == 1:
        return keyboard.KeyCode.from_char(normalized)
    valid = ", ".join(sorted(k.name for k in keyboard.Key))
    raise ValueError(
        f"Unknown hotkey {name!r}. Use a single character or one of: {valid}"
    )


def _keys_match(pressed: object, hotkey: HotkeyType) -> bool:
    """Compare a key event against the configured hotkey (case-insensitive for chars)."""
    if isinstance(hotkey, keyboard.Key):
        return pressed == hotkey
    if isinstance(pressed, keyboard.KeyCode) and pressed.char and hotkey.char:
        return pressed.char.lower() == hotkey.char.lower()
    return pressed == hotkey


def list_input_devices() -> list[str]:
    """Return the names of all input-capable devices, de-duplicated by name.

    PortAudio typically reports the same physical mic several times (MME,
    WASAPI, DirectSound...); the first occurrence of each name wins. Returns
    an empty list (with a logged warning) if enumeration fails.
    """
    names: list[str] = []
    seen: set[str] = set()
    try:
        for dev in sd.query_devices():
            name = str(dev["name"])
            if dev["max_input_channels"] > 0 and name not in seen:
                seen.add(name)
                names.append(name)
    except Exception:  # noqa: BLE001 — enumeration must never crash the UI
        logger.warning("Recorder: could not enumerate audio devices", exc_info=True)
    return names


def _resolve_input_device(spec: Union[int, str, None]) -> Optional[int]:
    """Resolve a config ``input_device`` value to a PortAudio device index.

    ``None``/empty means the system default. An int is used as-is; a string
    is matched case-insensitively against input device names.
    """
    if spec is None or spec == "":
        return None
    if isinstance(spec, int):
        return spec
    needle = str(spec).lower()
    try:
        for idx, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0 and needle in dev["name"].lower():
                return idx
    except Exception:  # noqa: BLE001
        logger.warning("Recorder: could not enumerate audio devices", exc_info=True)
        return None
    logger.warning("Recorder: no input device matching %r; using system default", spec)
    return None


class Recorder:
    """Push-to-talk recorder: hold the hotkey to capture 16 kHz mono audio.

    Args:
        hotkey: Config hotkey string (parsed via :func:`parse_hotkey`).
        on_audio: Called with the full float32 mono recording when the
            hotkey is released. Invoked on the pynput listener thread —
            the callee is responsible for offloading heavy work.
        input_device: Optional device index or name substring from config;
            ``None`` uses the system default input.
    """

    def __init__(self, hotkey: str, on_audio: Callable[[np.ndarray], None],
                 input_device: Union[int, str, None] = None,
                 on_start: Optional[Callable[[], None]] = None,
                 on_stop: Optional[Callable[[], None]] = None,
                 on_chunk: Optional[Callable[[np.ndarray], None]] = None,
                 streaming: bool = False) -> None:
        self._hotkey: HotkeyType = parse_hotkey(hotkey)
        self._on_audio = on_audio
        self._input_device = _resolve_input_device(input_device)
        # Streaming hooks: when ``streaming`` is on, live chunks go to
        # ``on_chunk`` (with ``on_start``/``on_stop`` bracketing the hold)
        # instead of being buffered and handed to ``on_audio`` at release.
        self._on_start = on_start
        self._on_stop = on_stop
        self._on_chunk = on_chunk
        self.streaming = streaming
        self._frames: list[np.ndarray] = []
        self._frames_lock = threading.Lock()
        self._stream: Optional[sd.InputStream] = None
        self._listener: Optional[keyboard.Listener] = None
        self.is_recording: bool = False
        self.amplitude: float = 0.0  # latest chunk RMS, read by the overlay

    # ------------------------------------------------------------------ audio

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info: object,
                        status: sd.CallbackFlags) -> None:
        """sounddevice callback: buffer frames while recording; always publish RMS.

        The RMS is computed even when idle so the Settings mic-level meter can
        show the mic hearing the user before they ever press the hotkey.
        """
        if status:
            logger.warning("Audio stream status: %s", status)
        # Single float write is atomic under the GIL — safe for the Tk poller.
        self.amplitude = float(np.sqrt(np.mean(np.square(indata))))
        if self.is_recording:
            if self.streaming and self._on_chunk is not None:
                self._on_chunk(indata.copy())  # streaming: push, don't buffer
            else:
                with self._frames_lock:
                    self._frames.append(indata.copy())

    def open_stream(self) -> None:
        """Open the persistent microphone stream.

        Raises:
            RuntimeError: with a friendly message if no input device works.
        """
        try:
            self._stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=0,  # let PortAudio pick a low-latency size
                device=self._input_device,
                callback=self._audio_callback,
            )
            self._stream.start()
            try:
                name = sd.query_devices(self._stream.device)["name"]
                logger.info("Recorder: capturing from %r", name)
            except Exception:  # noqa: BLE001 — logging only
                pass
        except Exception as exc:  # noqa: BLE001 — PortAudio raises various types
            self._stream = None
            raise RuntimeError(
                "Could not open the microphone. Check that a mic is connected and "
                "that Windows Settings > Privacy & security > Microphone allows "
                f"desktop apps to access it. (Underlying error: {exc})"
            ) from exc

    def set_input_device(self, spec: Union[int, str, None]) -> bool:
        """Switch to a different input device live (close + reopen the stream).

        Safe to call from the Tk thread. If a recording is in progress it is
        cancelled first (the take is dropped) — swapping streams mid-take
        would splice audio from two devices. Never raises; returns True if
        the new stream opened, False if it failed (logged).
        """
        self._cancel_recording()
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        except Exception:  # noqa: BLE001
            logger.warning("Recorder: failed to close old audio stream", exc_info=True)
        self._stream = None
        self.amplitude = 0.0
        self._input_device = _resolve_input_device(spec)
        try:
            self.open_stream()
            return True
        except RuntimeError:
            logger.warning("Recorder: could not open input device %r", spec,
                           exc_info=True)
            return False

    @property
    def current_device_name(self) -> str:
        """Human-readable name of the device currently being captured."""
        try:
            if self._stream is not None:
                return str(sd.query_devices(self._stream.device)["name"])
        except Exception:  # noqa: BLE001 — display-only
            logger.warning("Recorder: could not query current device name",
                           exc_info=True)
        return "No microphone"

    # ----------------------------------------------------------------- hotkey

    def set_hotkey(self, name: str) -> None:
        """Swap the push-to-talk key live.

        The pynput listener does not need restarting: press/release callbacks
        compare against ``self._hotkey`` on every event, so an atomic swap is
        enough. Any in-progress recording is cancelled first — its release
        event (for the old key) would no longer match.

        Raises:
            ValueError: if *name* cannot be mapped to a key (state unchanged).
        """
        new_key = parse_hotkey(name)
        self._cancel_recording()
        self._hotkey = new_key
        logger.info("Recorder: hotkey set to %r", name)

    def set_streaming(self, flag: bool) -> None:
        """Switch between streaming (phrase-on-pause) and record-then-transcribe.

        Any in-progress hold is cancelled so the two modes never share a take.
        Safe to call from the Tk thread (atomic flag write).
        """
        self._cancel_recording()
        self.streaming = bool(flag)
        logger.info("Recorder: streaming mode %s", "on" if flag else "off")

    def _cancel_recording(self) -> None:
        """Abort an in-progress recording, discarding buffered frames."""
        if self.is_recording:
            self.is_recording = False
            with self._frames_lock:
                self._frames.clear()
            logger.info("Recorder: in-progress recording cancelled")

    def _on_press(self, key: object) -> None:
        if _keys_match(key, self._hotkey) and not self.is_recording:
            with self._frames_lock:
                self._frames.clear()
            self.is_recording = True
            if self.streaming and self._on_start is not None:
                try:
                    self._on_start()
                except Exception:  # noqa: BLE001 — never let it kill the listener
                    logger.exception("Recorder: on_start handler failed")

    def _on_release(self, key: object) -> None:
        if not (_keys_match(key, self._hotkey) and self.is_recording):
            return
        self.is_recording = False

        if self.streaming and self._on_stop is not None:
            # Streaming: chunks were pushed live; just flush the tail.
            try:
                self._on_stop()
            except Exception:  # noqa: BLE001 — never let a bad take kill the listener
                logger.exception("Recorder: on_stop handler failed")
            return

        with self._frames_lock:
            frames = self._frames
            self._frames = []
        if not frames:
            return
        try:
            audio = np.concatenate(frames, axis=0).flatten().astype(np.float32)
        except ValueError:
            logger.warning("Recorder: could not assemble audio buffer; dropped take")
            return
        try:
            self._on_audio(audio)
        except Exception:  # noqa: BLE001 — never let a bad take kill the listener
            logger.exception("Recorder: on_audio handler failed")

    def start_listener(self) -> None:
        """Start the global keyboard listener on its own (daemon) thread."""
        self._listener = keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release
        )
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        """Stop the listener and close the audio stream (best-effort)."""
        try:
            if self._listener is not None:
                self._listener.stop()
        except Exception:  # noqa: BLE001
            logger.warning("Recorder: failed to stop keyboard listener", exc_info=True)
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        except Exception:  # noqa: BLE001
            logger.warning("Recorder: failed to close audio stream", exc_info=True)
