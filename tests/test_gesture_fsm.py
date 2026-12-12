"""Unit tests for the NumPy coordinate-based gesture state machine."""

from __future__ import annotations

import numpy as np

from gesture_crush.vision import (
    INDEX_TIP_IDX,
    THUMB_TIP_IDX,
    GestureState,
    GestureStateMachine,
    SwipeDirection,
)


def _make_landmarks(thumb_xy: tuple[float, float], index_xy: tuple[float, float]) -> np.ndarray:
    lms = np.zeros((21, 3), dtype=np.float32)
    lms[THUMB_TIP_IDX, :2] = thumb_xy
    lms[INDEX_TIP_IDX, :2] = index_xy
    return lms


def test_pinch_and_directional_swipe_right() -> None:
    fsm = GestureStateMachine(
        pinch_engage_threshold=0.055,
        pinch_release_threshold=0.085,
        swipe_distance_threshold=0.08,
        swipe_min_velocity=0.15,
        cursor_ema_alpha=1.0,  # disable lag for deterministic step test
        cooldown_seconds=0.3,
    )

    # Hovering (fingers apart)
    ev = fsm.update(_make_landmarks((0.30, 0.50), (0.45, 0.50)), timestamp=0.0)
    assert ev.state == GestureState.HOVERING
    assert ev.swipe is None

    # Engage pinch at (0.40, 0.50)
    ev = fsm.update(_make_landmarks((0.39, 0.50), (0.41, 0.50)), timestamp=0.05)
    assert ev.state == GestureState.PINCHED
    assert ev.is_pinched is True

    # Intentional fast swipe RIGHT (+0.14 in 0.15s)
    ev = fsm.update(_make_landmarks((0.53, 0.50), (0.55, 0.50)), timestamp=0.20)
    assert ev.swipe == SwipeDirection.RIGHT
    assert ev.state == GestureState.COOLDOWN

    # Release after cooldown -> back to HOVERING
    ev = fsm.update(_make_landmarks((0.40, 0.50), (0.55, 0.50)), timestamp=0.60)
    assert ev.state == GestureState.HOVERING


def test_jitter_and_slow_drift_do_not_trigger_swipe() -> None:
    fsm = GestureStateMachine(
        pinch_engage_threshold=0.055,
        pinch_release_threshold=0.085,
        swipe_distance_threshold=0.085,
        swipe_min_velocity=0.25,
        cursor_ema_alpha=0.5,
    )

    # Engage pinch
    fsm.update(_make_landmarks((0.50, 0.50), (0.52, 0.50)), timestamp=0.0)

    # Small random jitter around anchor
    for i in range(1, 20):
        jitter = 0.015 * (-1 if i % 2 else 1)
        ev = fsm.update(
            _make_landmarks((0.50 + jitter, 0.50), (0.52 + jitter, 0.50)),
            timestamp=i * 0.03,
        )
        assert ev.swipe is None

    # Very slow drift over 2.0 seconds (below min_velocity)
    ev = fsm.update(_make_landmarks((0.62, 0.50), (0.64, 0.50)), timestamp=2.5)
    assert ev.swipe is None
