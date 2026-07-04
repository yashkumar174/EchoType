"""EchoType app window: dark Home + Settings shell (CustomTkinter).

One ~900x560 window with a fixed sidebar (Home / Settings) and a swappable
content area. Closing the window hides it to the system tray; the app quits
only from the tray menu.

Thread model — everything in this module runs on the Tk main thread:
    * Live state (recording flag, mic amplitude, history version, model-load
      state, tray menu clicks) is *polled* from one ``after()`` loop; nothing
      outside the Tk thread ever touches a widget.
    * Settings changes are applied inline (they are cheap) except model
      reloads, which run on background daemon threads and swap atomically.
"""

from __future__ import annotations

import logging
import queue
import threading
import tkinter as tk
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Optional

import customtkinter as ctk
import pyperclip

from echotype import __version__
from echotype.config import Config, save_config
from echotype.history import HistoryStore
from echotype.overlay import WaveformOverlay
from echotype.recorder import Recorder, list_input_devices, parse_hotkey
from echotype.transcriber import Transcriber
from echotype.tray import (
    ACTION_QUIT, ACTION_SHOW_HOME, ACTION_SHOW_SETTINGS, TrayIcon,
    make_icon_image,
)

logger = logging.getLogger(__name__)

_POLL_MS = 50                # UI poll cadence (tray queue, status, mic meter)
_HISTORY_ROWS = 50           # dictations shown in the Recent list
_ROW_TEXT_LIMIT = 170        # chars per history row (~2 wrapped lines)
_COPY_FLASH_MS = 1200        # how long the "Copied" feedback shows
_MIC_METER_GAIN = 12.0       # maps typical speech RMS to a 0..1 bar

# Dark palette (Wispr-Flow-ish: near-black, one soft accent).
_BG = "#0B0B0E"
_SIDEBAR_BG = "#101014"
_CARD_BG = "#17171C"
_CARD_HOVER = "#1E1E24"
_TEXT = "#EDEDF0"
_TEXT_DIM = "#8A8A93"
_ACCENT = "#7C9CFF"
_OK = "#69D58C"

# Quality presets: display name -> (model_size, device, compute_type).
# Both presets try the GPU first (the transcriber falls back to cpu/int8
# automatically if CUDA init fails). Measured on a GTX 1650, per phrase:
# small.en/float16 ≈ 1.1s vs large-v3-turbo/int8_float16 ≈ 1.6s.
QUALITY_PRESETS: dict[str, tuple[str, str, str]] = {
    "Fast": ("small.en", "cuda", "float16"),
    "Accurate": ("large-v3-turbo", "cuda", "int8_float16"),
}

# Language menu: display name -> Whisper language code (None = auto).
LANGUAGE_OPTIONS: list[tuple[str, Optional[str]]] = [
    ("English", "en"),
    ("Hinglish", "en"),
    ("Hindi", "hi"),
    ("Auto-detect", None),
]

_SYSTEM_DEFAULT_MIC = "System default"


def _truncate(text: str, limit: int = _ROW_TEXT_LIMIT) -> str:
    """Clip *text* to roughly two wrapped lines, adding an ellipsis."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit - 1].rstrip() + "…"


def _format_ts(ts: str) -> str:
    """Render an ISO timestamp as '14:32' today, else 'Jul 3, 14:32'."""
    try:
        dt = datetime.fromisoformat(ts)
    except (ValueError, TypeError):
        return ""
    if dt.date() == date.today():
        return dt.strftime("%H:%M")
    return f"{dt.strftime('%b')} {dt.day}, {dt.strftime('%H:%M')}"


class AppWindow:
    """Builds and runs the EchoType window on an existing CTk root.

    Args:
        root: The ``customtkinter.CTk`` root (main thread).
        config: Live app config — settings controls mutate it in place and
            persist via :func:`save_config`.
        config_path: Where to save the config.
        recorder: For status polling, mic meter, and live hotkey/device swaps.
        transcriber: For live language/vocab changes and model reloads.
        overlay: For live position/enable changes.
        history: Dictation history store (polled via its version counter).
        actions: Queue of tray action strings, drained on the Tk thread.
        tray: Tray icon; its recording glyph is updated from the poll loop.
        on_quit: Called (on the Tk thread) when the user picks Quit.
    """

    def __init__(self, root: ctk.CTk, config: Config, config_path: Path,
                 recorder: Recorder, transcriber: Transcriber,
                 overlay: WaveformOverlay, history: HistoryStore,
                 actions: "queue.Queue[str]", tray: TrayIcon,
                 on_quit: Callable[[], None]) -> None:
        self._root = root
        self._config = config
        self._config_path = config_path
        self._recorder = recorder
        self._transcriber = transcriber
        self._overlay = overlay
        self._history = history
        self._actions = actions
        self._tray = tray
        self._on_quit = on_quit

        # Written by background loader threads (atomic str assignment),
        # read by the Tk poll loop.
        self.model_state: str = "loading"  # loading | ready | error
        self._load_lock = threading.Lock()
        self._loads_in_flight = 0

        self._capturing_hotkey = False
        self._history_version = -1
        self._mic_name = recorder.current_device_name
        self._last_status = ("", "")

        self._configure_root()
        self._build_sidebar()
        self._build_content()
        self.show_frame("home")
        root.after(_POLL_MS, self._poll)

    # ---------------------------------------------------------------- window

    def _configure_root(self) -> None:
        """Size, title, icon, and close-to-tray behavior for the root."""
        root = self._root
        root.title("EchoType")
        root.geometry("900x560")
        root.minsize(760, 480)
        root.configure(fg_color=_BG)
        root.protocol("WM_DELETE_WINDOW", self.hide_to_tray)
        try:
            from PIL import ImageTk

            self._icon_photo = ImageTk.PhotoImage(make_icon_image())
            root.iconphoto(True, self._icon_photo)
        except Exception:  # noqa: BLE001 — cosmetic only
            logger.warning("App: could not set window icon", exc_info=True)

    def hide_to_tray(self) -> None:
        """Hide the window (tray menu brings it back). Never quits."""
        try:
            self._root.withdraw()
        except tk.TclError:
            pass

    def show_window(self) -> None:
        """Restore and focus the window (called from the Tk poll loop)."""
        try:
            self._root.deiconify()
            self._root.lift()
            self._root.focus_force()
        except tk.TclError:
            pass

    # --------------------------------------------------------------- sidebar

    def _build_sidebar(self) -> None:
        root = self._root
        root.grid_columnconfigure(1, weight=1)
        root.grid_rowconfigure(0, weight=1)

        bar = ctk.CTkFrame(root, width=180, corner_radius=0, fg_color=_SIDEBAR_BG)
        bar.grid(row=0, column=0, sticky="nsw")
        bar.grid_propagate(False)
        bar.grid_rowconfigure(4, weight=1)

        ctk.CTkLabel(
            bar, text="EchoType", text_color=_TEXT,
            font=ctk.CTkFont(size=20, weight="bold"),
        ).grid(row=0, column=0, padx=20, pady=(24, 18), sticky="w")

        self._nav_buttons: dict[str, ctk.CTkButton] = {}
        for i, (name, label) in enumerate((("home", "Home"), ("settings", "Settings"))):
            btn = ctk.CTkButton(
                bar, text=label, anchor="w", height=36, corner_radius=8,
                fg_color="transparent", hover_color=_CARD_HOVER,
                text_color=_TEXT, font=ctk.CTkFont(size=14),
                command=lambda n=name: self.show_frame(n),
            )
            btn.grid(row=1 + i, column=0, padx=12, pady=2, sticky="ew")
            self._nav_buttons[name] = btn
        bar.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            bar, text=f"v{__version__}", text_color=_TEXT_DIM,
            font=ctk.CTkFont(size=11),
        ).grid(row=5, column=0, padx=20, pady=14, sticky="sw")

    # --------------------------------------------------------------- content

    def _build_content(self) -> None:
        container = ctk.CTkFrame(self._root, corner_radius=0, fg_color=_BG)
        container.grid(row=0, column=1, sticky="nsew")
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)

        # CTkScrollableFrame forwards lift() (but not tkraise) to its real
        # outer frame, so lift() is the one raise method safe for both types.
        self._frames: "dict[str, ctk.CTkFrame | ctk.CTkScrollableFrame]" = {}
        self._frames["home"] = self._build_home(container)
        self._frames["settings"] = self._build_settings(container)
        for frame in self._frames.values():
            frame.grid(row=0, column=0, sticky="nsew")

    def show_frame(self, name: str) -> None:
        """Raise the Home or Settings frame and highlight its nav button."""
        frame = self._frames.get(name)
        if frame is None:
            return
        frame.lift()
        for nav_name, btn in self._nav_buttons.items():
            btn.configure(fg_color=_CARD_BG if nav_name == name else "transparent")

    # ------------------------------------------------------------------ home

    def _build_home(self, parent: ctk.CTkFrame) -> ctk.CTkFrame:
        frame = ctk.CTkFrame(parent, corner_radius=0, fg_color=_BG)
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(3, weight=1)

        # Status card ------------------------------------------------------
        card = ctk.CTkFrame(frame, corner_radius=14, fg_color=_CARD_BG)
        card.grid(row=0, column=0, sticky="ew", padx=24, pady=(24, 8))
        self._status_label = ctk.CTkLabel(
            card, text="Loading model…", text_color=_TEXT, anchor="w",
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        self._status_label.pack(fill="x", padx=20, pady=(18, 2))
        self._status_sub = ctk.CTkLabel(
            card, text="", text_color=_TEXT_DIM, anchor="w",
            font=ctk.CTkFont(size=13),
        )
        self._status_sub.pack(fill="x", padx=20, pady=(0, 16))

        # Stats row ---------------------------------------------------------
        stats = ctk.CTkFrame(frame, fg_color="transparent")
        stats.grid(row=1, column=0, sticky="ew", padx=24, pady=8)
        stats.grid_columnconfigure((0, 1), weight=1, uniform="stats")
        self._stat_today = self._stat_card(stats, 0, "Words today")
        self._stat_total = self._stat_card(stats, 1, "Total words")

        # Recent dictations --------------------------------------------------
        ctk.CTkLabel(
            frame, text="Recent dictations", text_color=_TEXT, anchor="w",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).grid(row=2, column=0, sticky="ew", padx=28, pady=(14, 4))
        self._history_frame = ctk.CTkScrollableFrame(
            frame, corner_radius=14, fg_color=_CARD_BG,
        )
        self._history_frame.grid(row=3, column=0, sticky="nsew",
                                 padx=24, pady=(0, 24))
        self._history_rows: list[ctk.CTkFrame] = []
        self._history_empty_label: Optional[ctk.CTkLabel] = None
        return frame

    def _stat_card(self, parent: ctk.CTkFrame, col: int, caption: str) -> ctk.CTkLabel:
        """Build one stat card; return the big-number label for live updates."""
        card = ctk.CTkFrame(parent, corner_radius=14, fg_color=_CARD_BG)
        card.grid(row=0, column=col, sticky="ew",
                  padx=(0, 8) if col == 0 else (8, 0))
        value = ctk.CTkLabel(card, text="0", text_color=_TEXT, anchor="w",
                             font=ctk.CTkFont(size=24, weight="bold"))
        value.pack(fill="x", padx=18, pady=(14, 0))
        ctk.CTkLabel(card, text=caption, text_color=_TEXT_DIM, anchor="w",
                     font=ctk.CTkFont(size=12)).pack(fill="x", padx=18, pady=(0, 12))
        return value

    def _rebuild_history_rows(self) -> None:
        """Recreate the Recent list from the store (called when version bumps)."""
        for row in self._history_rows:
            try:
                row.destroy()
            except tk.TclError:
                pass
        self._history_rows.clear()
        if self._history_empty_label is not None:
            try:
                self._history_empty_label.destroy()
            except tk.TclError:
                pass
            self._history_empty_label = None

        entries = self._history.recent(_HISTORY_ROWS)
        if not entries:
            self._history_empty_label = ctk.CTkLabel(
                self._history_frame, text_color=_TEXT_DIM, anchor="w",
                font=ctk.CTkFont(size=13),
                text=f"Nothing yet — hold {self._config.hotkey.upper()} "
                     "and speak to dictate.",
            )
            self._history_empty_label.pack(fill="x", padx=14, pady=12)
            return

        for entry in entries:
            self._history_rows.append(self._history_row(entry))

    def _history_row(self, entry: dict) -> ctk.CTkFrame:
        """One clickable history row: timestamp + truncated text."""
        row = ctk.CTkFrame(self._history_frame, corner_radius=10,
                           fg_color="transparent")
        row.pack(fill="x", padx=6, pady=2)
        ts_text = _format_ts(str(entry.get("ts", "")))
        time_label = ctk.CTkLabel(row, text=ts_text, text_color=_TEXT_DIM,
                                  anchor="w", font=ctk.CTkFont(size=11))
        time_label.pack(fill="x", padx=10, pady=(6, 0))
        text_label = ctk.CTkLabel(
            row, text=_truncate(str(entry.get("text", ""))), text_color=_TEXT,
            anchor="w", justify="left", wraplength=600,
            font=ctk.CTkFont(size=13),
        )
        text_label.pack(fill="x", padx=10, pady=(0, 6))

        full_text = str(entry.get("text", ""))

        def on_click(_event: object = None) -> None:
            try:
                pyperclip.copy(full_text)
            except Exception:  # noqa: BLE001 — clipboard can be flaky
                logger.warning("App: could not copy history entry", exc_info=True)
                return
            try:
                time_label.configure(text="Copied ✓", text_color=_OK)
                row.after(_COPY_FLASH_MS, lambda: self._restore_row_label(
                    time_label, ts_text))
            except tk.TclError:
                pass

        def on_enter(_event: object = None) -> None:
            try:
                row.configure(fg_color=_CARD_HOVER)
            except tk.TclError:
                pass

        def on_leave(_event: object = None) -> None:
            try:
                row.configure(fg_color="transparent")
            except tk.TclError:
                pass

        for widget in (row, time_label, text_label):
            widget.bind("<Button-1>", on_click)
            widget.bind("<Enter>", on_enter)
            widget.bind("<Leave>", on_leave)
        return row

    @staticmethod
    def _restore_row_label(label: ctk.CTkLabel, text: str) -> None:
        """Undo the 'Copied' flash — the row may have been rebuilt meanwhile."""
        try:
            label.configure(text=text, text_color=_TEXT_DIM)
        except tk.TclError:
            pass

    # -------------------------------------------------------------- settings

    def _build_settings(self, parent: ctk.CTkFrame) -> ctk.CTkScrollableFrame:
        frame = ctk.CTkScrollableFrame(parent, corner_radius=0, fg_color=_BG)

        ctk.CTkLabel(
            frame, text="Settings", text_color=_TEXT, anchor="w",
            font=ctk.CTkFont(size=20, weight="bold"),
        ).pack(fill="x", padx=24, pady=(24, 10))

        # Shortcut -----------------------------------------------------------
        section = self._settings_section(frame, "Push-to-talk shortcut",
                                         "Hold this key to dictate.")
        row = ctk.CTkFrame(section, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(0, 14))
        self._hotkey_value = ctk.CTkLabel(
            row, text=self._config.hotkey.upper(), text_color=_ACCENT,
            font=ctk.CTkFont(size=15, weight="bold"), width=70, anchor="w",
        )
        self._hotkey_value.pack(side="left")
        self._hotkey_btn = ctk.CTkButton(
            row, text="Press a key…", width=160, height=30, corner_radius=8,
            fg_color=_CARD_HOVER, hover_color="#26262E", text_color=_TEXT,
            command=self._start_hotkey_capture,
        )
        self._hotkey_btn.pack(side="left", padx=10)

        # Microphone ----------------------------------------------------------
        section = self._settings_section(frame, "Microphone",
                                         "Which input device to record from.")
        devices = [_SYSTEM_DEFAULT_MIC] + list_input_devices()
        self._mic_menu = ctk.CTkOptionMenu(
            section, values=devices, width=420, height=30,
            fg_color=_CARD_HOVER, button_color=_CARD_HOVER,
            button_hover_color="#26262E", text_color=_TEXT,
            command=self._on_mic_change,
        )
        self._mic_menu.set(self._initial_mic_choice(devices))
        self._mic_menu.pack(anchor="w", padx=16, pady=(0, 8))
        self._mic_meter = ctk.CTkProgressBar(
            section, width=420, height=6, corner_radius=3,
            fg_color=_CARD_HOVER, progress_color=_OK,
        )
        self._mic_meter.set(0.0)
        self._mic_meter.pack(anchor="w", padx=16, pady=(0, 6))
        ctk.CTkLabel(
            section, text="Speak — the bar should move when the mic hears you.",
            text_color=_TEXT_DIM, anchor="w", font=ctk.CTkFont(size=11),
        ).pack(fill="x", padx=16, pady=(0, 14))

        # Language ------------------------------------------------------------
        section = self._settings_section(frame, "Language",
                                         "What language you dictate in.")
        self._language_menu = ctk.CTkOptionMenu(
            section, values=[label for label, _ in LANGUAGE_OPTIONS],
            width=220, height=30, fg_color=_CARD_HOVER,
            button_color=_CARD_HOVER, button_hover_color="#26262E",
            text_color=_TEXT, command=self._on_language_change,
        )
        self._language_menu.set(self._initial_language_choice())
        self._language_menu.pack(anchor="w", padx=16, pady=(0, 6))
        ctk.CTkLabel(
            section, text="Hinglish is transcribed with the English setting on "
                          "the multilingual model — output appears in Roman script.",
            text_color=_TEXT_DIM, anchor="w", justify="left", wraplength=560,
            font=ctk.CTkFont(size=11),
        ).pack(fill="x", padx=16, pady=(0, 14))

        # Quality -------------------------------------------------------------
        section = self._settings_section(
            frame, "Quality",
            "Fast runs a small English model on CPU; Accurate runs "
            "large-v3-turbo on the GPU.",
        )
        self._quality_seg = ctk.CTkSegmentedButton(
            section, values=list(QUALITY_PRESETS), height=32,
            fg_color=_CARD_HOVER, unselected_color=_CARD_HOVER,
            selected_color=_ACCENT, selected_hover_color=_ACCENT,
            unselected_hover_color="#26262E",
            command=self._on_quality_change,
        )
        self._quality_seg.set(self._initial_quality_choice())
        self._quality_seg.pack(anchor="w", padx=16, pady=(0, 14))

        # Vocabulary ------------------------------------------------------------
        section = self._settings_section(
            frame, "Vocabulary",
            "Names and jargon Whisper should recognize (comma-separated).",
        )
        self._vocab_box = ctk.CTkTextbox(
            section, width=560, height=80, corner_radius=8,
            fg_color=_CARD_HOVER, text_color=_TEXT, wrap="word",
        )
        self._vocab_box.insert("1.0", self._config.vocab_hint)
        self._vocab_box.pack(anchor="w", padx=16, pady=(0, 6))
        self._vocab_save_btn = ctk.CTkButton(
            section, text="Save", width=90, height=28, corner_radius=8,
            fg_color=_CARD_HOVER, hover_color="#26262E", text_color=_TEXT,
            command=self._on_vocab_save,
        )
        self._vocab_save_btn.pack(anchor="w", padx=16, pady=(0, 14))

        # Dictation mode --------------------------------------------------------
        section = self._settings_section(
            frame, "Live mode",
            "Stream text as you speak: each time you pause, that phrase is "
            "typed out — instead of waiting until you release the key.")
        self._streaming_switch = ctk.CTkSwitch(
            section, text="Stream while I speak", text_color=_TEXT,
            progress_color=_ACCENT, command=self._on_streaming_toggle,
        )
        if self._config.features.streaming:
            self._streaming_switch.select()
        self._streaming_switch.pack(anchor="w", padx=16, pady=(0, 18))

        # Overlay ---------------------------------------------------------------
        section = self._settings_section(frame, "Overlay",
                                         "The voice pill shown while dictating.")
        row = ctk.CTkFrame(section, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(0, 18))
        self._overlay_switch = ctk.CTkSwitch(
            row, text="Show overlay", text_color=_TEXT, progress_color=_ACCENT,
            command=self._on_overlay_toggle,
        )
        if self._config.overlay.enabled:
            self._overlay_switch.select()
        self._overlay_switch.pack(side="left")
        self._overlay_pos_menu = ctk.CTkOptionMenu(
            row, values=["bottom", "center"], width=140, height=30,
            fg_color=_CARD_HOVER, button_color=_CARD_HOVER,
            button_hover_color="#26262E", text_color=_TEXT,
            command=self._on_overlay_position_change,
        )
        self._overlay_pos_menu.set(self._config.overlay.position)
        self._overlay_pos_menu.pack(side="left", padx=16)
        return frame

    def _settings_section(self, parent: ctk.CTkScrollableFrame, title: str,
                          caption: str) -> ctk.CTkFrame:
        """One card-style settings section with a title and dim caption."""
        section = ctk.CTkFrame(parent, corner_radius=14, fg_color=_CARD_BG)
        section.pack(fill="x", padx=24, pady=6)
        ctk.CTkLabel(section, text=title, text_color=_TEXT, anchor="w",
                     font=ctk.CTkFont(size=14, weight="bold")
                     ).pack(fill="x", padx=16, pady=(12, 0))
        ctk.CTkLabel(section, text=caption, text_color=_TEXT_DIM, anchor="w",
                     justify="left", wraplength=560, font=ctk.CTkFont(size=11)
                     ).pack(fill="x", padx=16, pady=(0, 8))
        return section

    # ------------------------------------------------- settings: initial state

    def _initial_mic_choice(self, devices: list[str]) -> str:
        """Map config.input_device to a dropdown entry (default if no match)."""
        spec = self._config.input_device
        if spec is None or spec == "":
            return _SYSTEM_DEFAULT_MIC
        needle = str(spec).lower()
        for name in devices[1:]:
            if needle in name.lower():
                return name
        return _SYSTEM_DEFAULT_MIC

    def _initial_language_choice(self) -> str:
        """Map config.language to a menu label (first match wins)."""
        for label, code in LANGUAGE_OPTIONS:
            if code == self._config.language:
                return label
        return LANGUAGE_OPTIONS[0][0]

    def _initial_quality_choice(self) -> str:
        """Map config.model_size to a preset name (custom models show Accurate)."""
        for label, (model_size, _device, _compute) in QUALITY_PRESETS.items():
            if model_size == self._config.model_size:
                return label
        return "Accurate"

    # ------------------------------------------------- settings: change handlers

    def _save(self) -> None:
        """Persist the live config (never raises)."""
        save_config(self._config, self._config_path)

    def _start_hotkey_capture(self) -> None:
        """Arm hotkey capture: next supported keypress becomes the shortcut."""
        if self._capturing_hotkey:
            return
        self._capturing_hotkey = True
        self._hotkey_btn.configure(text="Press a key… (Esc cancels)")
        self._hotkey_btn.focus_set()
        self._root.bind("<KeyPress>", self._on_capture_key)

    def _end_hotkey_capture(self) -> None:
        self._capturing_hotkey = False
        try:
            self._root.unbind("<KeyPress>")
        except tk.TclError:
            pass
        self._hotkey_btn.configure(text="Press a key…")

    def _on_capture_key(self, event: "tk.Event[tk.Misc]") -> str:
        """Map the Tk keysym to a config hotkey string and apply it live.

        Unsupported keys (modifiers etc.) keep the capture armed; Escape
        cancels.
        """
        if not self._capturing_hotkey:
            return "break"
        keysym = str(event.keysym)
        if keysym.lower() == "escape":
            self._end_hotkey_capture()
            return "break"
        candidate = keysym.lower()  # Tk 'F9' -> 'f9'; single chars lowercase too
        try:
            parse_hotkey(candidate)
        except ValueError:
            return "break"  # modifier or unmapped key — keep waiting
        self._end_hotkey_capture()
        try:
            self._recorder.set_hotkey(candidate)
        except ValueError:
            logger.warning("App: recorder rejected hotkey %r", candidate)
            return "break"
        self._config.hotkey = candidate
        self._save()
        self._hotkey_value.configure(text=candidate.upper())
        logger.info("App: hotkey changed to %r", candidate)
        return "break"

    def _on_mic_change(self, choice: str) -> None:
        """Persist the device choice and reopen the input stream live."""
        spec: Optional[str] = None if choice == _SYSTEM_DEFAULT_MIC else choice
        self._config.input_device = spec
        self._save()
        if not self._recorder.set_input_device(spec):
            logger.warning("App: microphone %r did not open", choice)
        self._mic_name = self._recorder.current_device_name

    def _on_language_change(self, choice: str) -> None:
        """Persist the language and apply it to the transcriber (cheap)."""
        code = dict(LANGUAGE_OPTIONS).get(choice, "en")
        self._config.language = code
        self._save()
        self._transcriber.set_language(code)
        logger.info("App: language set to %r (%s)", code, choice)

    def _on_quality_change(self, choice: str) -> None:
        """Persist the preset and reload the model on a background thread."""
        preset = QUALITY_PRESETS.get(choice)
        if preset is None:
            return
        model_size, device, compute_type = preset
        self._config.model_size = model_size
        self._config.device = device
        self._config.compute_type = compute_type
        self._save()
        self.load_model_async(
            lambda: self._transcriber.reconfigure(model_size, device, compute_type)
        )

    def _on_vocab_save(self) -> None:
        """Persist the vocabulary hint and apply it live."""
        try:
            text = self._vocab_box.get("1.0", "end-1c").strip()
        except tk.TclError:
            return
        self._config.vocab_hint = text
        self._save()
        self._transcriber.set_vocab_hint(text)
        self._vocab_save_btn.configure(text="Saved ✓")
        self._root.after(
            _COPY_FLASH_MS,
            lambda: self._safe_configure(self._vocab_save_btn, text="Save"),
        )

    def _on_streaming_toggle(self) -> None:
        """Toggle live phrase-on-pause streaming; applied on the recorder live."""
        on = bool(self._streaming_switch.get())
        self._config.features.streaming = on
        self._save()
        self._recorder.set_streaming(on)

    def _on_overlay_toggle(self) -> None:
        """Enable/disable the pill — the overlay reads cfg.enabled live."""
        self._config.overlay.enabled = bool(self._overlay_switch.get())
        self._save()

    def _on_overlay_position_change(self, choice: str) -> None:
        """Persist and re-place the pill immediately."""
        self._config.overlay.position = choice
        self._save()
        self._overlay.apply_position()

    @staticmethod
    def _safe_configure(widget: ctk.CTkBaseClass, **kwargs: object) -> None:
        """configure() that tolerates a destroyed widget."""
        try:
            widget.configure(**kwargs)
        except tk.TclError:
            pass

    # ---------------------------------------------------------- model loading

    def load_model_async(self, loader: Callable[[], object]) -> None:
        """Run *loader* on a daemon thread with 'Loading model…' status.

        Multiple in-flight loads are counted so the status only flips back
        to ready/error when the last one finishes (the transcriber itself
        serializes actual loading with a lock).
        """
        with self._load_lock:
            self._loads_in_flight += 1
        self.model_state = "loading"

        def run() -> None:
            ok = False
            try:
                result = loader()
                # Transcriber.load() returns None on success (raises on
                # failure); reconfigure() returns a bool.
                ok = True if result is None else bool(result)
            except Exception:  # noqa: BLE001 — loader errors must not kill the thread
                logger.exception("App: model load failed")
            with self._load_lock:
                self._loads_in_flight -= 1
                last = self._loads_in_flight == 0
            if last:
                if ok or self._transcriber.is_loaded:
                    self.model_state = "ready"
                else:
                    self.model_state = "error"

        threading.Thread(target=run, daemon=True,
                         name="echotype-model-load").start()

    # ------------------------------------------------------------- poll loop

    def _poll(self) -> None:
        """Tk-thread heartbeat: tray actions, status card, stats, mic meter."""
        try:
            self._drain_actions()
            self._update_status()
            self._update_history()
            self._update_mic_meter()
            self._tray.set_recording(self._recorder.is_recording)
        except tk.TclError:
            return  # window being torn down — stop polling
        except Exception:  # noqa: BLE001 — the heartbeat must never die
            logger.exception("App: error in UI poll loop")
        try:
            self._root.after(_POLL_MS, self._poll)
        except tk.TclError:
            pass

    def _drain_actions(self) -> None:
        """Apply queued tray-menu actions on the Tk thread."""
        while True:
            try:
                action = self._actions.get_nowait()
            except queue.Empty:
                return
            if action == ACTION_SHOW_HOME:
                self.show_window()
                self.show_frame("home")
            elif action == ACTION_SHOW_SETTINGS:
                self.show_window()
                self.show_frame("settings")
            elif action == ACTION_QUIT:
                self._on_quit()
                return
            else:
                logger.warning("App: unknown tray action %r", action)

    def _update_status(self) -> None:
        """Refresh the Home status card (only touches widgets on change)."""
        if self.model_state == "loading":
            status = "Loading model…"
            sub = "Dictation starts working the moment this finishes."
        elif self.model_state == "error":
            status = "Model failed to load"
            sub = "Check the terminal log, then adjust Quality in Settings."
        elif self._recorder.is_recording:
            status = "Listening…"
            sub = f"Release {self._config.hotkey.upper()} to transcribe."
        else:
            status = f"Ready — hold {self._config.hotkey.upper()} to talk"
            sub = f"{self._quality_label()}  ·  {self._mic_name}"
        if (status, sub) != self._last_status:
            self._status_label.configure(text=status)
            self._status_sub.configure(text=sub)
            self._last_status = (status, sub)

    def _quality_label(self) -> str:
        """Human label for the model actually loaded (post-fallback)."""
        model = self._transcriber.model_size
        for label, (model_size, _d, _c) in QUALITY_PRESETS.items():
            if model_size == model:
                return f"{label} ({model} on {self._transcriber.device})"
        return f"{model} on {self._transcriber.device}"

    def _update_history(self) -> None:
        """Refresh stats + recent list when the store's version bumps."""
        version = self._history.version
        if version == self._history_version:
            return
        self._history_version = version
        self._stat_today.configure(text=f"{self._history.words_today():,}")
        self._stat_total.configure(text=f"{self._history.words_total():,}")
        self._rebuild_history_rows()

    def _update_mic_meter(self) -> None:
        """Drive the settings mic level bar from the live RMS."""
        level = min(1.0, self._recorder.amplitude * _MIC_METER_GAIN)
        self._mic_meter.set(level)
