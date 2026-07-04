"""Load and validate ``config.yaml`` with sane defaults.

Every setting has a default so EchoType runs even with a missing or
partial config file. Unknown/invalid values fall back to defaults with a
logged warning rather than crashing.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

logger = logging.getLogger(__name__)

KNOWN_MODEL_SIZES = (
    "base.en", "small.en", "medium.en", "distil-large-v3", "large-v3-turbo",
)
VALID_DEVICES = ("cpu", "cuda")
VALID_COMPUTE_TYPES = ("int8", "float16", "int8_float16")


VALID_OVERLAY_POSITIONS = ("bottom", "center")


@dataclass
class OverlayConfig:
    """Settings for the on-screen waveform overlay."""

    enabled: bool = True
    width: int = 176
    height: int = 44
    position: str = "bottom"
    bar_color: str = "#FFFFFF"
    bg_color: str = "#0A0A0A"


@dataclass
class FeaturesConfig:
    """Feature flags. Only Phase 1 features are implemented; the rest are
    reserved keys for later phases and are currently inert."""

    ai_cleanup: bool = False
    voice_commands: bool = True
    streaming: bool = False
    context_aware: bool = False


@dataclass
class OllamaConfig:
    """Reserved for Phase 2 (AI cleanup). Not used yet."""

    model: str = "qwen2.5:3b"
    endpoint: str = "http://localhost:11434/api/generate"


@dataclass
class Config:
    """Top-level EchoType configuration."""

    hotkey: str = "f9"
    language: Optional[str] = "en"  # Whisper language code; None = auto-detect
    model_size: str = "small.en"
    device: str = "cpu"
    compute_type: str = "int8"
    vocab_hint: str = ""
    input_device: "int | str | None" = None  # index, name substring, or default
    debug_audio: bool = False  # save each take to last_take.wav + log stats
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)


def _coerce(value: Any, default: Any, name: str) -> Any:
    """Coerce *value* to the type of *default*; fall back to *default* on failure."""
    if value is None:
        return default
    target = type(default)
    if isinstance(value, target) and not (target is int and isinstance(value, bool)):
        return value
    try:
        if target is bool:
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        return target(value)
    except (TypeError, ValueError):
        logger.warning("Config: invalid value %r for %s; using default %r", value, name, default)
        return default


def _known_or_custom_model(value: str) -> str:
    """Accept any non-empty model name; faster-whisper also takes HF repo ids
    (e.g. fine-tuned accent models), so unknown names are allowed with a note."""
    value = str(value).strip()
    if not value:
        return "small.en"
    if value not in KNOWN_MODEL_SIZES:
        logger.info("Config: model_size=%r is not a built-in size; "
                    "passing it to faster-whisper as-is", value)
    return value


def _validated_choice(value: str, choices: tuple[str, ...], default: str, name: str) -> str:
    """Return *value* if it is one of *choices*, else *default* with a warning."""
    if value in choices:
        return value
    logger.warning(
        "Config: %s=%r is not one of %s; using default %r", name, value, choices, default
    )
    return default


def load_config(path: str | Path = "config.yaml") -> Config:
    """Load configuration from *path*, filling in defaults for anything missing.

    Never raises on a bad or missing file — logs a warning and returns
    defaults instead, so the app always starts.
    """
    raw: Mapping[str, Any] = {}
    path = Path(path)
    try:
        if path.is_file():
            with path.open("r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh)
            if isinstance(loaded, Mapping):
                raw = loaded
            elif loaded is not None:
                logger.warning("Config: %s did not contain a mapping; using defaults", path)
        else:
            logger.warning("Config: %s not found; using built-in defaults", path)
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Config: failed to read %s (%s); using built-in defaults", path, exc)

    defaults = Config()

    overlay_raw = raw.get("overlay") if isinstance(raw.get("overlay"), Mapping) else {}
    features_raw = raw.get("features") if isinstance(raw.get("features"), Mapping) else {}
    ollama_raw = raw.get("ollama") if isinstance(raw.get("ollama"), Mapping) else {}

    overlay = OverlayConfig(
        enabled=_coerce(overlay_raw.get("enabled"), True, "overlay.enabled"),
        width=max(100, _coerce(overlay_raw.get("width"), 176, "overlay.width")),
        height=max(30, _coerce(overlay_raw.get("height"), 44, "overlay.height")),
        position=_validated_choice(
            str(_coerce(overlay_raw.get("position"), "bottom", "overlay.position")).lower(),
            VALID_OVERLAY_POSITIONS, "bottom", "overlay.position",
        ),
        bar_color=_coerce(overlay_raw.get("bar_color"), "#FFFFFF", "overlay.bar_color"),
        bg_color=_coerce(overlay_raw.get("bg_color"), "#0A0A0A", "overlay.bg_color"),
    )
    features = FeaturesConfig(
        ai_cleanup=_coerce(features_raw.get("ai_cleanup"), False, "features.ai_cleanup"),
        voice_commands=_coerce(features_raw.get("voice_commands"), True, "features.voice_commands"),
        streaming=_coerce(features_raw.get("streaming"), False, "features.streaming"),
        context_aware=_coerce(features_raw.get("context_aware"), False, "features.context_aware"),
    )
    ollama = OllamaConfig(
        model=_coerce(ollama_raw.get("model"), defaults.ollama.model, "ollama.model"),
        endpoint=_coerce(ollama_raw.get("endpoint"), defaults.ollama.endpoint, "ollama.endpoint"),
    )

    # language is special: an explicit ``null`` means "auto-detect", so it
    # must not be coerced back to the default like other keys.
    lang_raw = raw.get("language", "en")
    language: Optional[str] = (
        None if lang_raw is None else (str(lang_raw).strip().lower() or "en")
    )

    return Config(
        hotkey=str(_coerce(raw.get("hotkey"), "f9", "hotkey")).strip().lower(),
        language=language,
        model_size=_known_or_custom_model(
            _coerce(raw.get("model_size"), "small.en", "model_size")
        ),
        device=_validated_choice(
            _coerce(raw.get("device"), "cpu", "device"), VALID_DEVICES, "cpu", "device"
        ),
        compute_type=_validated_choice(
            _coerce(raw.get("compute_type"), "int8", "compute_type"),
            VALID_COMPUTE_TYPES, "int8", "compute_type",
        ),
        vocab_hint=_coerce(raw.get("vocab_hint"), "", "vocab_hint"),
        input_device=(
            raw.get("input_device")
            if isinstance(raw.get("input_device"), (int, str)) or raw.get("input_device") is None
            else None
        ),
        debug_audio=_coerce(raw.get("debug_audio"), False, "debug_audio"),
        overlay=overlay,
        features=features,
        ollama=ollama,
    )


def save_config(config: Config, path: "str | Path" = "config.yaml") -> bool:
    """Write *config* back to *path* as YAML, preserving the flat structure.

    Comments in an existing file are not preserved (plain ``yaml.safe_dump``),
    but key order matches the documented layout. Never raises — returns False
    with a logged warning on failure so live settings changes can't crash
    the app.
    """
    data: dict[str, Any] = {
        "hotkey": config.hotkey,
        "language": config.language,
        "model_size": config.model_size,
        "device": config.device,
        "compute_type": config.compute_type,
        "vocab_hint": config.vocab_hint,
        "input_device": config.input_device,
        "debug_audio": config.debug_audio,
        "overlay": asdict(config.overlay),
        "features": asdict(config.features),
        "ollama": asdict(config.ollama),
    }
    try:
        with Path(path).open("w", encoding="utf-8") as fh:
            yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True,
                           default_flow_style=False)
        return True
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Config: failed to save %s (%s); settings change is "
                       "live but not persisted", path, exc)
        return False
