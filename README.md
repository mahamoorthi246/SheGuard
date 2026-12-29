# SheGuard

## SheGuard AI — Audio Intelligence Module

Modular, testable Python audio intelligence pipeline for the **SheGuard AI** women's safety project.

## Pipeline Architecture

```text
WAV File
  └─> audio_preprocessor.py   (mono, 16 kHz resample, normalize, windowing, silence checks)
        ├─> yamnet_detector.py    (Google pretrained YAMNet via TF Hub, official 521-class map)
        ├─> acoustic_analyzer.py  (Librosa spectral/MFCC/temporal + Hilbert/Schroeder reverb)
        └─> playback_analyzer.py  (interpretable rule-based LIVE_LIKELY / PLAYBACK_LIKELY / UNCERTAIN)
              └─> temporal_verifier.py (rolling window aggregation, consecutive confirmation, hysteresis)
                    └─> decision_engine.py (NORMAL / POSSIBLE_DISTRESS / UNCERTAIN + explanation)
```

All tunable thresholds and parameters live in `audio/config.py`.

## Important Limitations & Safety Principles

- **Heuristic playback cues**: Acoustic features alone **cannot reliably prove** whether a sound is live or played back from a speaker. Scores from `playback_analyzer.py` are **uncalibrated heuristic evidence indicators**, not calibrated probabilities.
- **Safety-first decisioning**: A high distress score is **never** rejected solely because playback clues are strong. Confirmed high distress with strong playback clues still outputs `POSSIBLE_DISTRESS` with `safety_override_applied=True`.
- **Synthetic unit tests**: Unit tests use synthetic signals to verify software behavior and edge cases; they do **not** establish real-world detection accuracy.

## Setup

Use the existing Python 3.9.5 virtual environment (`venv`):

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Pretrained YAMNet Cache

YAMNet (`https://tfhub.dev/google/yamnet/1`) is cached persistently under `models/yamnet_cache/` (unless `TFHUB_CACHE_DIR` is overridden). The first run requires internet access (~15–20 MB download); subsequent runs load offline. See [models/README.md](models/README.md).

Do **not** download the full Google AudioSet dataset.

## Usage

```powershell
# Human-readable summary
.\venv\Scripts\python.exe main.py path\to\sample.wav

# Full structured JSON output
.\venv\Scripts\python.exe main.py path\to\sample.wav --json
```

## Running Tests

```powershell
.\venv\Scripts\python.exe -m pytest -v
```
