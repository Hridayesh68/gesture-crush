# GestureCrush - Real-Time Computer Vision Match-3 Game

**Tech Stack:** OpenCV, MediaPipe Hands, Pygame, NumPy, Scikit-Learn / PyTorch

## Overview
- Engineered a touchless Match-3 puzzle game engine controlled via mid-air hand gestures using OpenCV and MediaPipe for low-latency, 30+ FPS webcam tracking.
- Developed a coordinate-based state machine using NumPy to track thumb-to-index distance and vector displacement, distinguishing intentional directional swipes from hand jitter.
- Trained and deployed a lightweight machine learning classifier on normalized 21-point 3D hand landmarks to detect custom static signs for in-game power-ups.
