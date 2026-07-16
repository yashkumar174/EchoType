"""faster-whisper wrapper: load once, transcribe float32 mono audio to text."""

from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def _add_cuda_dll_dirs() -> None:
    """Make pip-installed NVIDIA DLLs (cuBLAS/cuDNN) loadable on Windows.

    The ``nvidia-cublas-cu12`` / ``nvidia-cudnn-cu12`` wheels drop their DLLs
    under ``site-packages/nvidia/*/bin``, which is not on the DLL search path
    by default — CTranslate2 would fail to init CUDA without this.
    """
    if sys.platform != "win32":
        return
    import sysconfig

    base = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    if not base.is_dir():
        return
    for sub in base.iterdir():
        bin_dir = sub / "bin"
        if bin_dir.is_dir():
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                logger.warning("Could not add DLL dir %s", bin_dir, exc_info=True)

# Recordings shorter than this are almost certainly an accidental tap.
MIN_AUDIO_SECONDS = 0.25

# Below this overall RMS the take is treated as silence. Whisper is known to
# hallucinate plausible-sounding words (often from the initial_prompt) when
# fed near-silent audio, so we gate it out instead of transcribing.
MIN_RMS = 0.0015

# Quiet-mic compensation: if the peak is under this, boost toward full scale.
NORMALIZE_BELOW_PEAK = 0.30
MAX_GAIN = 25.0


class Transcriber:
    """Thin wrapper around :class:`faster_whisper.WhisperModel`.

    The model is loaded eagerly in :meth:`load` (slow: a few seconds, plus a
    one-time ~460 MB download for ``small.en`` on first run) so dictation
    itself is fast.
    """

    def __init__(self, model_size: str, device: str, compute_type: str,
                 language: Optional[str] = "en", vocab_hint: str = "") -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._language = language
        self._vocab_hint = vocab_hint.strip()
        self._model = None  # type: Optional[object]
        # Serializes load()/reconfigure(); reentrant because load() recurses
        # into itself on CUDA fallback.
        self._reload_lock = threading.RLock()
        # Set once the first model is ready. Takes recorded while the model
        # is still loading block on this instead of being dropped.
        self._loaded_event = threading.Event()

    # -------------------------------------------------------- live settings

    @property
    def is_loaded(self) -> bool:
        """True once any model is loaded and dictation can work."""
        return self._model is not None

    @property
    def model_size(self) -> str:
        """Currently configured model name."""
        return self._model_size

    @property
    def device(self) -> str:
        """Effective device ('cpu' after a CUDA fallback)."""
        return self._device

    @property
    def compute_type(self) -> str:
        """Effective compute type ('int8' after a CUDA fallback)."""
        return self._compute_type

    def set_language(self, language: Optional[str]) -> None:
        """Change the transcription language live (``None`` = auto-detect).

        Cheap: the language is passed per-call to ``transcribe()``, no model
        reload needed. Attribute assignment is atomic under the GIL, so this
        is safe to call from the Tk thread while a worker transcribes.
        """
        self._language = language

    def set_vocab_hint(self, vocab_hint: str) -> None:
        """Change the vocabulary hint (initial_prompt) live. Cheap, like
        :meth:`set_language`."""
        self._vocab_hint = str(vocab_hint).strip()

    def reconfigure(self, model_size: str, device: str, compute_type: str) -> bool:
        """Load a different model and swap it in atomically.

        Intended to run on a background daemon thread: dictation keeps using
        the old model until the new one is fully loaded, then a single
        attribute assignment swaps it. Falls back to cpu/int8 if CUDA init
        fails, mirroring :meth:`load`. Never raises — returns True on
        success, False on failure (old model stays active, warning logged).
        """
        from faster_whisper import WhisperModel  # deferred: heavy import

        with self._reload_lock:
            if device == "cuda":
                _add_cuda_dll_dirs()
            try:
                model = self._instantiate(WhisperModel, model_size, device,
                                          compute_type)
            except Exception as exc:  # noqa: BLE001 — many env-specific causes
                if device == "cuda":
                    logger.warning(
                        "GPU load failed (%s); falling back to cpu/int8 — "
                        "transcription will be slower but functional", exc)
                    try:
                        model = self._instantiate(WhisperModel, model_size,
                                                  "cpu", "int8")
                        device, compute_type = "cpu", "int8"
                    except Exception:  # noqa: BLE001
                        logger.warning("Transcriber: cpu fallback for %r also "
                                       "failed; keeping previous model",
                                       model_size, exc_info=True)
                        return False
                else:
                    logger.warning("Transcriber: could not load %r; keeping "
                                   "previous model", model_size, exc_info=True)
                    return False
            self._warmup(model)
            self._model_size = model_size
            self._device = device
            self._compute_type = compute_type
            self._model = model  # atomic swap; in-flight takes keep old ref
            self._loaded_event.set()
            logger.info("Model %r loaded on %s/%s (live swap)",
                        model_size, device, compute_type)
            return True

    def load(self) -> None:
        """Load (and on first run, download) the Whisper model.

        Raises:
            RuntimeError: with a friendly message if the model cannot load.
        """
        from faster_whisper import WhisperModel  # deferred: heavy import

        with self._reload_lock:
            if self._device == "cuda":
                _add_cuda_dll_dirs()
            try:
                self._model = self._instantiate(WhisperModel, self._model_size,
                                                self._device, self._compute_type)
            except Exception as exc:  # noqa: BLE001
                if self._device == "cuda":
                    # GPU init can fail for many environmental reasons (driver,
                    # missing DLLs, VRAM). Dictation should still work — drop to CPU.
                    logger.warning(
                        "GPU load failed (%s); falling back to cpu/int8 — "
                        "transcription will be slower but functional", exc)
                    self._device, self._compute_type = "cpu", "int8"
                    self.load()
                    return
                raise RuntimeError(
                    f"Failed to load Whisper model {self._model_size!r} "
                    f"(device={self._device}, compute_type={self._compute_type}). "
                    "First run needs internet to download the model. "
                    f"(Underlying error: {exc})"
                ) from exc
            logger.info("Model %r loaded on %s/%s",
                        self._model_size, self._device, self._compute_type)
            self._warmup(self._model)
            self._loaded_event.set()

    @staticmethod
    def _instantiate(WhisperModel: type, model_size: str, device: str,
                     compute_type: str) -> object:
        """Create the model, preferring the local Hugging Face cache.

        ``local_files_only=True`` makes startup instant and fully offline once
        the model has been downloaded — and shields us from upstream repo
        renames/redirects triggering a pointless re-download. Only if the
        model is not cached do we fall back to a normal (network) load.
        """
        try:
            return WhisperModel(model_size, device=device,
                                compute_type=compute_type, local_files_only=True)
        except Exception:  # noqa: BLE001 — not cached yet; go to the network
            logger.info("Model %r not in local cache; downloading...", model_size)
            return WhisperModel(model_size, device=device, compute_type=compute_type)

    def _warmup(self, model: object) -> None:
        """Run one throwaway transcription so CUDA kernels are tuned up front.

        Without this the *first* real dictation pays several extra seconds
        of one-time GPU autotuning. Runs on the (background) loading thread;
        failures are harmless and only logged.
        """
        try:
            rng = np.random.default_rng(0)
            noise = (rng.standard_normal(8_000) * 0.05).astype(np.float32)
            segments, _info = model.transcribe(  # type: ignore[attr-defined]
                noise, language=self._language, beam_size=1,
                without_timestamps=True, condition_on_previous_text=False,
            )
            for _ in segments:  # generator: consume to actually run the decode
                pass
            logger.info("Transcriber: warm-up complete")
        except Exception:  # noqa: BLE001 — warm-up is best-effort
            logger.warning("Transcriber: warm-up failed", exc_info=True)

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16_000,
                   context: str = "", fast: bool = False) -> str:
        """Transcribe *audio* (float32 mono at *sample_rate*) and return the text.

        *context* is optional recent text (used by streaming mode): it is
        appended to the vocab hint as the ``initial_prompt`` so consecutive
        phrases keep consistent casing and flow across pauses.

        *fast* trades a sliver of accuracy for latency (streaming mode):
        greedy decoding instead of beam search, no timestamp tokens, and no
        VAD pass (the streaming engine has already trimmed silence itself).

        Returns an empty string on silence, too-short takes, or any error —
        never raises, so a bad take can't crash the app.
        """
        if self._model is None:
            # Model still loading (e.g. the user dictated right after launch):
            # hold the take and transcribe it the moment the model is ready
            # instead of silently dropping their words.
            logger.info("Transcriber: model still loading — holding take...")
            if not self._loaded_event.wait(timeout=120.0) or self._model is None:
                logger.warning("Transcriber: model never became ready; take dropped")
                return ""
        if audio.size < int(MIN_AUDIO_SECONDS * sample_rate):
            logger.info("Transcriber: recording too short (%.2fs); skipped",
                        audio.size / sample_rate)
            return ""

        duration = audio.size / sample_rate
        rms = float(np.sqrt(np.mean(np.square(audio))))
        peak = float(np.max(np.abs(audio)))
        logger.info("Transcriber: %.2fs of audio, rms=%.4f, peak=%.3f",
                    duration, rms, peak)

        # Gate out silence: transcribing it makes Whisper invent random words.
        if rms < MIN_RMS:
            logger.warning(
                "Transcriber: audio is near-silent (rms=%.4f < %.4f) — skipping. "
                "Is the right microphone selected / unmuted?", rms, MIN_RMS)
            return ""

        # Boost quiet mics toward full scale — Whisper accuracy drops off
        # sharply on low-level input.
        if 0.0 < peak < NORMALIZE_BELOW_PEAK:
            gain = min(0.9 / peak, MAX_GAIN)
            audio = audio * gain
            logger.info("Transcriber: quiet input boosted %.1fx", gain)

        prompt = " ".join(p for p in (self._vocab_hint, context.strip()) if p)
        try:
            segments, _info = self._model.transcribe(
                audio,
                language=self._language,
                vad_filter=not fast,
                initial_prompt=prompt or None,
                # Don't feed earlier output back in as context — on unclear
                # audio that snowballs one bad guess into a run of them.
                condition_on_previous_text=False,
                # Streaming: greedy decode + no timestamp tokens ≈ 2-3x faster.
                beam_size=1 if fast else 5,
                without_timestamps=fast,
            )
            return " ".join(seg.text.strip() for seg in segments).strip()
        except Exception:  # noqa: BLE001
            logger.exception("Transcriber: transcription failed")
            return ""
