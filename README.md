# SignSpeak AI

An AI-powered **bidirectional** sign-language communication system:

1. **Sign → Text** — a webcam reads a hand sign and shows the recognised word.
2. **Sign → Audio** — the recognised word is spoken aloud automatically.
3. **Speech/Text → Sign** — spoken or typed words are shown back as a sequence of sign cards, so the reply is understandable in sign language too, not just text.

This repo includes both a polished **web app** (recommended) and the original **command-line scripts**, all fixed and working end-to-end.

---

## Quick start (web app)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

python app.py
```

Open **http://127.0.0.1:5000** in Chrome (recommended, for the mic feature). Allow camera access to try the "Sign → Text & Audio" tab, or type/speak in the "Voice / Text → Sign" tab.

The app works immediately with:
- **Rule-based gesture recognition** (Hello, Stop, Yes, No, OK) — no training required.
- **Auto-generated placeholder sign cards** for every letter/digit/common word, so the reply side works without needing a real sign-language photo dataset.

Train the full alphabet model when you're ready — see below.

---

## Project structure

```
SignSpeakAI/
├── app.py                       # Flask web app (recommended entry point)
├── templates/index.html         # Frontend markup
├── static/css/style.css         # Frontend styling
├── static/js/main.js            # Frontend logic (camera capture, tabs, sign player)
│
├── sign_utils.py                # Shared helpers: hand landmarks, thread-safe TTS, paths
├── collect_data.py              # CLI: capture training samples for one label from your webcam
├── convert_dataset.py           # CLI: convert an existing photo dataset into landmark samples
├── train_model.py               # CLI: train the RandomForest classifier -> model.pkl
├── predict_sign.py              # CLI: real-time sign -> text + audio (ML model only)
├── final_system.py              # CLI: real-time sign -> text + audio (rules + ML fallback)
├── text_to_sign.py              # CLI: text -> sign card sequence
├── input_to_sign.py             # CLI: voice or text -> sign card sequence
├── generate_placeholder_signs.py# Generates placeholder sign card images
├── main.py                      # CLI menu tying all the scripts together
│
├── hand_landmarker.task         # MediaPipe hand-landmark model (bundled)
├── requirements.txt
├── assets/sign_images/          # Sign card images (auto-generated on first run)
├── dataset_landmarks/           # Training samples, organised by label
└── dataset_images/              # Optional: raw photos for convert_dataset.py
```

---

## Training your own signs

```bash
# 1. Collect ~200 samples per label, live from your webcam
python collect_data.py --label A
python collect_data.py --label B
python collect_data.py --label HELLO

# 2. (Optional) if you have a folder of existing photos instead:
#    dataset_images/A/*.jpg, dataset_images/B/*.jpg, ...
python convert_dataset.py

# 3. Train the model
python train_model.py
```

`train_model.py` reports test accuracy and a per-label classification report, so you'll know whether you need more data for any given sign before relying on it.

---

## What was wrong with the original version, and what changed

This started as a repo with a good idea and a genuinely broken implementation. The fixes, in order of severity:

1. **The two data-collection pipelines never connected.** `collect_data.py` used the old `mp.solutions.hands` API and wrote to `dataset/<label>/`, but `train_model.py` only ever read from `dataset_landmarks/` (populated by `convert_dataset.py`, which used a *different*, newer MediaPipe API). Every sample collected via webcam was silently discarded. → `collect_data.py` was rewritten to use the same Tasks API and write directly to `dataset_landmarks/`.

2. **The "Speech/Text → Sign" feature couldn't run at all.** `text_to_sign.py` / `input_to_sign.py` pointed at a hardcoded `D:\SignSpeakAI\sign_images` path that isn't in the repo and doesn't exist on any machine as shipped. → Replaced with a relative `assets/sign_images/` folder, plus `generate_placeholder_signs.py` to auto-generate cards, plus an on-the-fly fallback so a missing card never dead-ends the app.

3. **The text-to-speech code crashed after a few predictions.** `predict_sign.py` / `final_system.py` spawned a brand-new thread and a brand-new `pyttsx3.init()` on every changed prediction. pyttsx3 isn't safe to drive from multiple threads at once, and this reliably raised `RuntimeError: run loop already started`. → Replaced with a single background `TTSWorker` thread (in `sign_utils.py`) that owns one engine and consumes a queue.

4. **No `requirements.txt`**, just a Windows-only `PyAudio` wheel that silently fails to install on macOS/Linux. → Added a proper `requirements.txt` with per-OS PyAudio install notes.

5. **No error handling anywhere.** A disconnected camera, a missing `model.pkl`, or one corrupt training sample would crash the whole script with a confusing stack trace. → Added camera-open checks, clear "train a model first" messages, and per-sample validation that skips (and reports) bad files instead of crashing.

6. **No way to evaluate the model.** `train_model.py` trained on 100% of the data and never told you how good it was. → Added a train/test split with accuracy and a classification report.

7. **No frontend at all** — the original was CLI-only with OpenCV windows, which is awkward to demo. → Added a full web app (`app.py` + `templates/` + `static/`) with a live camera panel, transcript log, and a sign-card player, so both directions of the system can be demoed in one browser tab.

---

## Notes for your presentation

- The rule-based gestures (Hello / Stop / Yes / No / OK) work with **zero training**, so the demo has something to show immediately.
- The placeholder sign cards are clearly generated cards, not real sign-language photos — swap in real images under `assets/sign_images/<LABEL>.jpg` (e.g. `assets/sign_images/A.jpg`) and everything else keeps working unchanged.
- The web app's architecture maps directly onto the Input / Processing / Output layers described in the project brief: browser camera & mic → MediaPipe + classifier/mapping engine → text, speech-synthesis, and sign-card display.
