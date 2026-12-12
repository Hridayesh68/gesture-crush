# GestureCrush — Real-Time Computer Vision Match-3 Game

**Tech Stack:** OpenCV, MediaPipe Hands, Pygame, NumPy, Scikit-Learn

## Overview
- **Touchless Match-3 Engine:** Engineered an 8x8 Match-3 puzzle game in Pygame controlled via mid-air hand gestures using background-threaded OpenCV + MediaPipe Hands tracking for low-latency 30+ FPS webcam capture.
- **Coordinate-Based Gesture State Machine:** Built a NumPy finite state machine (`IDLE → HOVERING → PINCHED → COOLDOWN`) tracking thumb-to-index Euclidean distance with dual-threshold hysteresis, EMA cursor smoothing, and vector displacement/velocity/axis-dominance checks to distinguish intentional directional swipes from hand jitter.
- **ML Power-Up Classifier:** Trained and deployed a lightweight Scikit-Learn MLP classifier on wrist-centered, scale-normalized 21-point 3D hand landmarks (73-D feature vector) to detect custom static signs for in-game power-ups with confidence gating, hold-frame stability, and cooldowns.

## Architecture

```text
gesture-crush/
├── main.py                              # Convenience launcher
├── pyproject.toml                       # Package metadata & CLI entry points
├── requirements.txt                     # Python dependencies
├── models/
│   └── powerup_classifier.joblib        # Pretrained Scikit-Learn MLP classifier
├── scripts/
│   └── collect_gestures.py              # Optional webcam recorder for custom signs
├── src/gesture_crush/
│   ├── config.py                        # Window, board, CV, and ML tuning constants
│   ├── app.py                           # Main Pygame loop & game state controller
│   ├── game/
│   │   ├── board.py                     # 8x8 Match-3 engine, specials, cascades, power-ups
│   │   └── animations.py                # Smooth swap/fall/clear tweens, particles, shockwaves
│   ├── vision/
│   │   ├── hand_tracker.py              # Threaded OpenCV + MediaPipe tracker (Tasks & Solutions API)
│   │   └── gesture_state_machine.py     # NumPy pinch-hysteresis & swipe vector FSM
│   ├── ml/
│   │   ├── features.py                  # 21-point 3D landmark normalization + geometric invariants
│   │   ├── dataset.py                   # 3D-augmented synthetic landmark generator & CSV loader
│   │   ├── classifier.py                # Scikit-Learn MLP pipeline & temporal hold detector
│   │   └── train.py                     # CLI trainer (`gesture-crush-train`)
│   └── ui/
│       └── renderer.py                  # Neon-glass board, HUD, telemetry & live webcam PiP
└── tests/                               # Unit & headless integration tests (pytest)
```

## Controls

### Mid-Air Hand Gestures (Webcam Mode)
| Gesture | Action |
| :--- | :--- |
| **Point (Index Finger)** | Aim cursor across the 8x8 gem board |
| **Pinch (Thumb + Index) + Flick** | Swap the targeted gem Up / Down / Left / Right |
| **Hold Fist** ✊ | **Fist Bomb** — Blasts a 3x3 area around the hovered tile |
| **Hold Peace Sign** ✌️ | **Peace Shuffle** — Remixes the board without spending a move |
| **Hold Rock Sign** 🤘 | **Rock Clear** — Wipes all gems of the hovered (or most common) color |

### Mouse & Keyboard Fallback (works with or without a webcam)
- **Mouse:** Click-drag or click two adjacent gems to swap
- **`1` / `2` / `3`:** Trigger Fist Bomb / Peace Shuffle / Rock Clear power-ups
- **`H`:** Highlight a valid move hint
- **`R`:** Restart game
- **`Space`:** Start from menu | **`Esc`:** Quit

## Quick Start

```bash
# 1. Create a Python 3.10–3.12 virtual environment and install dependencies
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# 2. Launch GestureCrush (auto-falls back to Mouse/Keyboard if no webcam is found)
python main.py
# Or explicitly disable the webcam:
python main.py --no-camera
```

## Training & Customizing the ML Classifier

A pretrained classifier is bundled in `models/powerup_classifier.joblib`. To retrain it or record your own webcam samples:

```bash
# Optional: record custom 21-point 3D hand landmark samples via webcam
python scripts/collect_gestures.py

# Train / retrain the Scikit-Learn MLP classifier (merges data/custom_gestures.csv if present)
PYTHONPATH=src python -m gesture_crush.ml.train
```

## Running Tests

```bash
pytest -v
```
