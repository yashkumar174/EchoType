# EchoType

**Fully local, private push-to-talk dictation for Windows** — a [Wispr Flow](https://wisprflow.ai/)-style voice keyboard that runs 100% on your own machine. Hold a hotkey, speak, and your words are transcribed on-device by OpenAI's Whisper (via `faster-whisper`) and pasted straight into whatever app has focus — editor, browser, chat, terminal. No cloud, no API keys, no audio ever leaving your computer.

While you hold the key, a small animated voice pill at the bottom of the screen pulses with your voice. The app lives in your system tray with a dark, minimal window:

- **Home** — your recent dictations (click to re-copy) and word stats.
- **Settings** — everything applies live, no restart:
  - **Shortcut** — press-a-key capture (default `F9`)
  - **Microphone** — device picker with a live level meter
  - **Language** — English / Hinglish / Hindi / auto-detect
  - **Quality** — Fast (`small.en`) ↔ Accurate (`large-v3-turbo`), hot-swapped on a background thread
  - **Live mode** — stream text phrase-by-phrase *while* you speak: each time you pause (~0.35 s), the phrase you just said is pasted, and it keeps listening. Off by default (classic transcribe-on-release).
  - **Vocabulary** — names and jargon the model should get right

## Why it's nice

- **Private by construction** — the only network access is the one-time model download from Hugging Face.
- **Accent-friendly** — uses `large-v3-turbo` (multilingual, strong on non-US accents, including Indian English) with a quiet-mic auto-boost and a silence gate that prevents Whisper's classic "hallucinated words on silence" failure.
- **GPU-accelerated, CPU-fallback** — CUDA is tried first and falls back to CPU automatically; the CUDA runtime libraries install via pip (no CUDA Toolkit needed).
- **No admin rights.** Works in any app that accepts Ctrl+V. Your clipboard is snapshotted and restored around each paste.

## Tech stack

| Concern | Library |
| --- | --- |
| Speech-to-text | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2) — `large-v3-turbo` on GPU (`int8_float16`), `small.en` fast preset |
| Mic capture | [sounddevice](https://python-sounddevice.readthedocs.io/) (PortAudio), 16 kHz mono callback stream |
| Global hotkey + paste keystroke | [pynput](https://github.com/moses-palmer/pynput) |
| Clipboard | [pyperclip](https://github.com/asweigart/pyperclip) |
| App window | [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) (dark theme) |
| System tray | [pystray](https://github.com/moses-palmer/pystray) + Pillow |
| Voice-pill overlay | Tkinter (stdlib) — borderless, click-through, color-keyed transparency |
| GPU runtime | `nvidia-cublas-cu12` + `nvidia-cudnn-cu12` pip wheels |
| Config / audio buffers | PyYAML / NumPy |

**Architecture in one line:** the Tk main thread owns all UI (window + overlay, polling shared state via `after()` loops); the pynput listener, sounddevice callback, streaming phrase-segmenter, and per-take transcription workers each run on their own threads and communicate only through queues and atomic flags.

## Setup

Requires **Windows 10/11** and **Python 3.10+**.

```powershell
git clone https://github.com/yashkumar174/EchoType.git
cd EchoType
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\python main.py
```

The window opens immediately; the model loads in the background (status shows *Loading model…*, then *Ready*). Then:

1. Click into any text field (Notepad, browser, Slack, ...).
2. **Hold F9** and speak — the voice pill appears bottom-center.
3. **Release** — your words are pasted at the cursor (or enable **Live mode** in Settings to have phrases pasted while you speak).

Closing the window hides EchoType to the system tray; quit from the tray menu.

### First run: model download

The first launch downloads the configured Whisper model from Hugging Face (~1.6 GB for `large-v3-turbo`, ~460 MB for `small.en`), cached under `%USERPROFILE%\.cache\huggingface` — one-time; fully offline afterwards.

### CPU vs GPU

Defaults try `cuda` and **fall back to CPU automatically** if there's no NVIDIA GPU. On CPU, prefer the **Fast** quality preset (`small.en`) — `large-v3-turbo` on CPU is too slow to feel interactive. Measured on a GTX 1650: ~1.6 s per phrase with turbo, ~1.1 s with `small.en`.

## Configuration (`config.yaml`)

Managed by the Settings UI, or edit by hand (see [config.example.yaml](config.example.yaml)). Highlights:

| Key | Default | Notes |
| --- | --- | --- |
| `hotkey` | `f9` | `f1`–`f20`, named keys (`pause`, ...), or a single character |
| `model_size` | `large-v3-turbo` | any faster-whisper size or a Hugging Face CTranslate2 repo id |
| `device` / `compute_type` | `cuda` / `int8_float16` | auto-fallback to `cpu` / `int8` |
| `language` | `en` | `hi` for Hindi, `null` for auto-detect |
| `features.streaming` | `false` | Live mode (phrase-on-pause streaming) |
| `input_device` | `null` | mic index or name substring; `null` = system default |
| `vocab_hint` | — | comma-separated jargon/names to bias spelling |
| `overlay.*` | — | pill size, position (`bottom`/`center`), colors |
| `debug_audio` | `false` | saves each take to `last_take.wav` + logs volume stats |

## Troubleshooting

- **"Could not open the microphone"** — check Windows Settings → Privacy & security → Microphone → "Let desktop apps access your microphone" is **On**.
- **Random/wrong words** — usually a too-quiet mic. Set your input volume near 100 in Windows Sound settings and watch the level meter in EchoType's Settings. Enable `debug_audio` and play back `last_take.wav` to hear what the model heard.
- **Nothing pastes** — elevated (admin) windows and secure fields block synthetic Ctrl+V from a non-elevated process. Test in Notepad first.
- **Live mode never pastes mid-hold** — it commits a phrase after ~0.35 s of silence; very loud constant background noise can mask pauses (the noise floor adapts within a few seconds).
- **Transcription is empty** — very short taps (<0.25 s) and silent takes are skipped by design.
- **F9 is taken** — change the shortcut in Settings.

## Project layout

```
main.py                  entry point / thread wiring
echotype/app.py          CustomTkinter window (Home + Settings)
echotype/config.py       config.yaml load/validate/save
echotype/recorder.py     mic capture, global hotkey, live amplitude
echotype/transcriber.py  faster-whisper wrapper (GPU + fallback, warm-up)
echotype/streaming.py    Live mode: phrase-on-pause segmentation
echotype/injector.py     clipboard paste + coalesced restore
echotype/overlay.py      animated voice-pill overlay
echotype/tray.py         system tray icon + menu
echotype/history.py      dictation history + word stats (local JSON)
```

## License

[MIT](LICENSE)
