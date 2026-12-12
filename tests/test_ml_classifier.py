"""Unit tests for the 21-point 3D landmark feature extractor and ML power-up classifier."""

from __future__ import annotations

import numpy as np

from gesture_crush.config import DEFAULT_MODEL_PATH, POWERUP_CLASSES
from gesture_crush.ml import (
    FEATURE_DIM,
    PowerUpClassifier,
    PowerUpDetector,
    extract_features,
    normalize_landmarks,
)
from gesture_crush.ml.dataset import sample_pose_for_class


def test_feature_translation_and_scale_invariance() -> None:
    rng = np.random.default_rng(7)
    pose = sample_pose_for_class("peace_shuffle", rng)

    shifted_scaled = pose * 2.75 + np.array([1.2, -0.8, 0.4], dtype=np.float32)
    f1 = extract_features(pose)
    f2 = extract_features(shifted_scaled)

    assert f1.shape == (FEATURE_DIM,)
    assert np.allclose(normalize_landmarks(pose), normalize_landmarks(shifted_scaled), atol=1e-4)
    assert np.allclose(f1, f2, atol=1e-4)


def test_saved_classifier_accuracy_and_detector_hold() -> None:
    assert DEFAULT_MODEL_PATH.exists(), "Pretrained powerup_classifier.joblib must exist"
    clf = PowerUpClassifier.load(DEFAULT_MODEL_PATH)

    rng = np.random.default_rng(999)
    correct = 0
    total = 0
    for cls in POWERUP_CLASSES:
        for _ in range(30):
            pose = sample_pose_for_class(cls, rng)
            pred, conf = clf.predict_landmarks(pose)
            if pred == cls and conf >= 0.70:
                correct += 1
            total += 1
    assert correct / total >= 0.95

    detector = PowerUpDetector(
        classifier=clf,
        confidence_threshold=0.75,
        hold_frames=4,
        cooldown_seconds=5.0,
    )
    three_pose = sample_pose_for_class("three_bomb", rng)

    # First 3 frames charge up; 4th frame triggers
    for i in range(3):
        out = detector.update(three_pose, now=float(i) * 0.03)
        assert out.triggered is None
        assert out.hold_progress > 0.0

    fired = detector.update(three_pose, now=0.12)
    assert fired.triggered == "three_bomb"

    # Immediately holding again during cooldown must NOT fire
    blocked = detector.update(three_pose, now=1.0)
    assert blocked.triggered is None
    assert detector.remaining_cooldown("three_bomb", now=1.0) > 0.0
