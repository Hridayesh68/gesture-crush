"""Unit tests for the Fist-Lock selection & directional swipe NumPy state machine."""

from __future__ import annotations

import numpy as np

from gesture_crush.vision import (
    FINGER_PAIRS,
    WRIST_IDX,
    GestureState,
    GestureStateMachine,
    SwipeDirection,
)


def _make_hand(center_xy: tuple[float, float], closed_fist: bool) -> np.ndarray:
    """Synthesize a 21x3 hand centered around `center_xy`, either open or closed into a fist."""
    cx, cy = center_xy
    lms = np.zeros((21, 3), dtype=np.float32)
    lms[WRIST_IDX, :2] = (cx, cy + 0.08)
    offsets_x = (-0.04, -0.015, 0.015, 0.04)

    for (mcp_idx, tip_idx), ox in zip(FINGER_PAIRS, offsets_x):
        mcp_x, mcp_y = cx + ox, cy - 0.02
        lms[mcp_idx, :2] = (mcp_x, mcp_y)
        if closed_fist:
            # Fingertips curled back toward palm/wrist (extension ratio ~ 0.9)
            lms[tip_idx, :2] = (cx + ox * 0.6, cy + 0.01)
        else:
            # Fingertips extended upward (extension ratio ~ 1.9)
            lms[tip_idx, :2] = (cx + ox, cy - 0.11)
    return lms


def test_open_hand_shifts_without_locking_and_fist_locks_then_swipes() -> None:
    fsm = GestureStateMachine(
        fist_engage_ratio=1.28,
        fist_release_ratio=1.48,
        swipe_distance_threshold=0.065,
        swipe_min_velocity=0.12,
        cursor_ema_alpha=1.0,
        cooldown_seconds=0.25,
    )

    # Open hand moves across board -> HOVERING, never locked, cursor shifts freely
    ev1 = fsm.update(_make_hand((0.30, 0.50), closed_fist=False), timestamp=0.0)
    ev2 = fsm.update(_make_hand((0.45, 0.50), closed_fist=False), timestamp=0.05)
    assert ev1.state == GestureState.HOVERING and not ev1.is_locked
    assert ev2.state == GestureState.HOVERING and not ev2.is_locked
    assert ev2.cursor_norm is not None and ev1.cursor_norm is not None
    assert ev2.cursor_norm[0] > ev1.cursor_norm[0]

    # Close hand into a fist at (0.45, 0.50) -> LOCKED on that position
    ev_lock = fsm.update(_make_hand((0.45, 0.50), closed_fist=True), timestamp=0.10)
    assert ev_lock.state == GestureState.LOCKED
    assert ev_lock.is_locked is True
    assert ev_lock.anchor_norm is not None

    # Hold fist steady for 0.5s, then swipe RIGHT while holding fist
    fsm.update(_make_hand((0.45, 0.50), closed_fist=True), timestamp=0.60)
    ev_swipe = fsm.update(_make_hand((0.55, 0.50), closed_fist=True), timestamp=0.70)
    assert ev_swipe.swipe == SwipeDirection.RIGHT
    assert ev_swipe.state == GestureState.COOLDOWN

    # Opening hand after cooldown unlocks and returns to HOVERING
    ev_open = fsm.update(_make_hand((0.55, 0.50), closed_fist=False), timestamp=1.05)
    assert ev_open.state == GestureState.HOVERING
    assert ev_open.is_locked is False


def test_fist_swipe_up_down_and_open_cancels_lock() -> None:
    fsm = GestureStateMachine(
        cursor_ema_alpha=1.0,
        cooldown_seconds=0.20,
    )

    # Lock fist -> open hand before swiping -> cancels cleanly without swipe
    ev = fsm.update(_make_hand((0.50, 0.50), closed_fist=True), timestamp=0.0)
    assert ev.state == GestureState.LOCKED
    ev_cancel = fsm.update(_make_hand((0.50, 0.50), closed_fist=False), timestamp=0.05)
    assert ev_cancel.state == GestureState.HOVERING
    assert ev_cancel.swipe is None

    # Lock fist -> swipe UP
    fsm.update(_make_hand((0.50, 0.50), closed_fist=True), timestamp=0.10)
    ev_up = fsm.update(_make_hand((0.50, 0.41), closed_fist=True), timestamp=0.20)
    assert ev_up.swipe == SwipeDirection.UP

    # Open hand -> lock again -> swipe DOWN
    fsm.update(_make_hand((0.50, 0.50), closed_fist=False), timestamp=0.50)
    fsm.update(_make_hand((0.50, 0.50), closed_fist=True), timestamp=0.55)
    ev_down = fsm.update(_make_hand((0.50, 0.59), closed_fist=True), timestamp=0.65)
    assert ev_down.swipe == SwipeDirection.DOWN


def test_jitter_and_slow_drift_while_fist_locked_do_not_trigger_swipe() -> None:
    fsm = GestureStateMachine(
        swipe_distance_threshold=0.08,
        swipe_min_velocity=0.20,
        cursor_ema_alpha=0.5,
    )

    fsm.update(_make_hand((0.50, 0.50), closed_fist=True), timestamp=0.0)

    # Small hand jitter around locked position
    for i in range(1, 20):
        jitter = 0.015 * (-1 if i % 2 else 1)
        ev = fsm.update(_make_hand((0.50 + jitter, 0.50), closed_fist=True), timestamp=i * 0.03)
        assert ev.swipe is None

    # Very slow drift (speed ~ 0.03/s < 0.20)
    for step in range(1, 16):
        ev = fsm.update(
            _make_hand((0.50 + step * 0.008, 0.50), closed_fist=True),
            timestamp=1.0 + step * 0.25,
        )
        assert ev.swipe is None
