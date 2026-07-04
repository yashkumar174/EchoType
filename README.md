# EchoType

Local, private, push-to-talk dictation for Windows. Hold **F9**, speak, release — your words are transcribed on your own machine with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and pasted into whatever app has focus. While you hold the key, a small black voice pill at the bottom of the screen pulses with your voice.

The app runs as a window + system tray icon: **Home** shows your recent dictations and word stats; **Settings** lets you change the shortcut, microphone (with a live level meter), language (English/Hinglish/Hindi/auto), quality (Fast = small.en on CPU, Accurate = large-v3-turbo on GPU), **Live mode**, and vocabulary — all applied live, saved to `config.yaml`.

**Live mode** (`features.streaming`) streams text phrase-by-phrase while you hold the key: each time you pause, the phrase you just spoke is transcribed and pasted, then it keeps listening for the next — instead of waiting until you release. With it off (the default), the whole take is transcribed once on release. Closing the window hides it to the tray; quit from the tray menu.

- 100% local: no audio ever leaves your machine (internet is only needed once, to download the model).
- No admin rights required.
- Works in any app that accepts Ctrl+V (editors, browsers, chat apps, terminals with paste enabled).

## Setup

Requires Python 3.10+ on Windows.

```powershell
cd D:\projects\ListenToMe
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\python main.py
```

Wait for `Ready — hold F9 to dictate`, then:

1. Click into any text field (Notepad, browser, Slack, ...).
2. **Hold F9** — the waveform pill appears at the bottom-center of the screen.
3. Speak, then **release F9** — the overlay disappears, and a moment later your words are pasted at the cursor. Your previous clipboard contents are restored automatically ~0.4 s after the paste.

Quit with **Ctrl+C** in the terminal running EchoType.

### First run: model download

The first launch downloads the `small.en` Whisper model (~460 MB) from Hugging Face. This is a one-time download (cached under `%USERPROFILE%\.cache\huggingface`); after that, EchoType is fully offline. "Loading model..." takes a few seconds on every start.

## Configuration (`config.yaml`)

| Key | Default | Notes |
| --- | --- | --- |
| `hotkey` | `f9` | Function keys `f1`–`f12`, named keys (`pause`, `scroll_lock`, ...), or a single character. |
| `model_size` | `small.en` | `base.en` (fastest), `small.en` (good balance), `medium.en` (better, slower), `large-v3-turbo` (best, needs a beefy machine/GPU). |
| `device` / `compute_type` | `cpu` / `int8` | See GPU note below. |
| `language` | `en` | Transcription language. |
| `vocab_hint` | tech terms | Comma-separated words fed to Whisper as an initial prompt to bias spelling of jargon and names. |
| `overlay.*` | see file | Size, position (`bottom` or `center`), and colors of the waveform pill; `enabled: false` turns it off. |
| `features.*`, `ollama.*` | — | Reserved for future phases (AI cleanup, voice commands, streaming). Currently inert. |

### CPU vs GPU

The default (`device: cpu`, `compute_type: int8`) runs well on a modern laptop CPU — a few seconds of speech transcribes in roughly a second or two with `small.en`. If you have an NVIDIA GPU with CUDA (cuBLAS + cuDNN installed), set:

```yaml
device: "cuda"
compute_type: "float16"
```

for a large speedup, especially with bigger models.

## Troubleshooting

- **"Could not open the microphone"** — Check a mic is connected and enabled, and that Windows Settings → Privacy & security → Microphone → "Let desktop apps access your microphone" is **On**.
- **Model download fails / is slow** — First run needs internet and ~460 MB of disk. Behind a proxy, set `HTTPS_PROXY`. Re-run; downloads resume.
- **Nothing pastes** — Some apps (elevated/admin windows, secure fields) block synthetic Ctrl+V from a non-elevated process. Test in Notepad first. Terminals may need Ctrl+V paste enabled.
- **Transcription is empty** — Very short taps (<0.25 s) and silence are skipped by design (VAD filtering). Speak while holding the key.
- **Overlay isn't click-through** — On rare setups the Windows style tweak fails; a warning is logged and the overlay still works, it just sits above other windows.
- **F9 already used by another app** — Change `hotkey` in `config.yaml` (e.g. `"pause"` or `"f8"`).

## Project layout

```
main.py                  entry point / thread wiring
echotype/config.py       config.yaml loading + validation
echotype/recorder.py     mic capture, hotkey handling, live amplitude
echotype/transcriber.py  faster-whisper wrapper
echotype/injector.py     clipboard paste + restore
echotype/overlay.py      Tkinter waveform overlay
```
