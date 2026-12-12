"""Scikit-Learn power-up classifier and temporal hold detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import DEFAULT_MODEL_PATH, POWERUP_CLASSES
from .features import extract_features


@dataclass
class PowerUpPrediction:
    """Single-frame classifier prediction + temporal trigger status."""

    label: str
    confidence: float
    hold_progress: float  # 0.0 -> 1.0 while holding a non-neutral power-up sign
    triggered: str | None = None  # Non-None on the exact frame a power-up fires


class PowerUpClassifier:
    """Lightweight MLP pipeline classifying 21-point 3D hand landmarks into static signs."""

    def __init__(self, pipeline: Pipeline | None = None) -> None:
        self.pipeline: Pipeline = pipeline or Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        activation="relu",
                        max_iter=300,
                        early_stopping=True,
                        random_state=42,
                    ),
                ),
            ]
        )
        self.classes_: tuple[str, ...] = POWERUP_CLASSES

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PowerUpClassifier":
        self.pipeline.fit(X, y)
        self.classes_ = tuple(str(c) for c in self.pipeline.classes_)
        return self

    def predict_landmarks(self, landmarks: np.ndarray) -> tuple[str, float]:
        """Predict `(label, confidence)` from a `(21, 3)` landmark array."""
        feats = extract_features(landmarks).reshape(1, -1)
        probs = self.pipeline.predict_proba(feats)[0]
        best_idx = int(np.argmax(probs))
        return str(self.pipeline.classes_[best_idx]), float(probs[best_idx])

    def save(self, path: Path = DEFAULT_MODEL_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "classes": self.classes_}, path)
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_MODEL_PATH) -> "PowerUpClassifier":
        bundle = joblib.load(path)
        inst = cls(pipeline=bundle["pipeline"])
        inst.classes_ = tuple(bundle.get("classes", POWERUP_CLASSES))
        return inst


class PowerUpDetector:
    """Applies confidence gating, hold-frame stability, and cooldowns to classifier output."""

    def __init__(
        self,
        classifier: PowerUpClassifier | None,
        confidence_threshold: float = 0.80,
        hold_frames: int = 10,
        cooldown_seconds: float = 8.0,
    ) -> None:
        self.classifier = classifier
        self.confidence_threshold = confidence_threshold
        self.hold_frames = max(1, hold_frames)
        self.cooldown_seconds = cooldown_seconds

        self._candidate: str | None = None
        self._streak: int = 0
        self._cooldown_until: dict[str, float] = {
            c: 0.0 for c in POWERUP_CLASSES if c != "neutral"
        }

    def remaining_cooldown(self, label: str, now: float | None = None) -> float:
        t = time.monotonic() if now is None else now
        return max(0.0, self._cooldown_until.get(label, 0.0) - t)

    def cooldown_fraction(self, label: str, now: float | None = None) -> float:
        """Returns 1.0 when ready, or 0.0..1.0 as cooldown refills."""
        rem = self.remaining_cooldown(label, now)
        if rem <= 0.0 or self.cooldown_seconds <= 0.0:
            return 1.0
        return max(0.0, 1.0 - rem / self.cooldown_seconds)

    def trigger_manual(self, label: str, now: float | None = None) -> bool:
        """Allow keyboard shortcuts (1/2/3) to trigger power-ups respecting cooldown."""
        if label not in self._cooldown_until:
            return False
        t = time.monotonic() if now is None else now
        if self.remaining_cooldown(label, t) > 0.0:
            return False
        self._cooldown_until[label] = t + self.cooldown_seconds
        return True

    def reset(self) -> None:
        self._candidate = None
        self._streak = 0
        for k in self._cooldown_until:
            self._cooldown_until[k] = 0.0

    def update(
        self,
        landmarks: np.ndarray | None,
        now: float | None = None,
    ) -> PowerUpPrediction:
        if self.classifier is None or landmarks is None:
            self._candidate = None
            self._streak = 0
            return PowerUpPrediction(label="neutral", confidence=0.0, hold_progress=0.0)

        t = time.monotonic() if now is None else now
        label, conf = self.classifier.predict_landmarks(landmarks)

        if label == "neutral" or conf < self.confidence_threshold:
            self._candidate = None
            self._streak = 0
            return PowerUpPrediction(label=label, confidence=conf, hold_progress=0.0)

        if self.remaining_cooldown(label, t) > 0.0:
            self._candidate = None
            self._streak = 0
            return PowerUpPrediction(label=label, confidence=conf, hold_progress=0.0)

        if label == self._candidate:
            self._streak += 1
        else:
            self._candidate = label
            self._streak = 1

        progress = min(1.0, self._streak / self.hold_frames)
        if self._streak >= self.hold_frames:
            self._cooldown_until[label] = t + self.cooldown_seconds
            self._candidate = None
            self._streak = 0
            return PowerUpPrediction(
                label=label,
                confidence=conf,
                hold_progress=1.0,
                triggered=label,
            )

        return PowerUpPrediction(label=label, confidence=conf, hold_progress=progress)
