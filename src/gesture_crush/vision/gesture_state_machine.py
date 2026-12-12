"""Coordinate-based NumPy state machine for pinch-and-swipe gesture detection."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import time

import numpy as np

# MediaPipe 21-point hand landmark indices
THUMB_TIP_IDX = 4
INDEX_TIP_IDX = 8


class GestureState(str, Enum):
    """Finite state machine states for mid-air hand interaction."""

    IDLE = "IDLE"
    HOVERING = "HOVERING"
    PINCHED = "PINCHED"
    COOLDOWN = "COOLDOWN"


class SwipeDirection(str, Enum):
    """Cardinal swipe directions mapped to Match-3 tile swaps."""

    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"

    def to_delta(self) -> tuple[int, int]:
        """Return (d_row, d_col) board offset."""
        return {
            SwipeDirection.UP: (-1, 0),
            SwipeDirection.DOWN: (1, 0),
            SwipeDirection.LEFT: (0, -1),
            SwipeDirection.RIGHT: (0, 1),
        }[self]


@dataclass
class GestureEvent:
    """Per-frame output of the GestureStateMachine."""

    state: GestureState
    cursor_norm: tuple[float, float] | None
    pinch_distance: float
    is_pinched: bool
    anchor_norm: tuple[float, float] | None
    displacement: tuple[float, float]
    swipe: SwipeDirection | None = None
    swipe_origin_norm: tuple[float, float] | None = None


class GestureStateMachine:
    """Tracks thumb-to-index distance and vector displacement using NumPy.

    Uses dual-threshold hysteresis for pinch detection, exponential moving average
    (EMA) filtering for cursor stabilization, and magnitude + velocity + axis-dominance
    checks to distinguish intentional directional swipes from hand jitter.
    """

    def __init__(
        self,
        pinch_engage_threshold: float = 0.055,
        pinch_release_threshold: float = 0.085,
        swipe_distance_threshold: float = 0.085,
        swipe_min_velocity: float = 0.18,
        cursor_ema_alpha: float = 0.42,
        cooldown_seconds: float = 0.35,
        axis_dominance_ratio: float = 1.30,
    ) -> None:
        self.pinch_engage_threshold = pinch_engage_threshold
        self.pinch_release_threshold = pinch_release_threshold
        self.swipe_distance_threshold = swipe_distance_threshold
        self.swipe_min_velocity = swipe_min_velocity
        self.cursor_ema_alpha = cursor_ema_alpha
        self.cooldown_seconds = cooldown_seconds
        self.axis_dominance_ratio = axis_dominance_ratio

        self.state: GestureState = GestureState.IDLE
        self._smoothed_cursor: np.ndarray | None = None
        self._anchor: np.ndarray | None = None
        self._anchor_time: float = 0.0
        self._cooldown_until: float = 0.0

    def reset(self) -> None:
        self.state = GestureState.IDLE
        self._smoothed_cursor = None
        self._anchor = None
        self._anchor_time = 0.0
        self._cooldown_until = 0.0

    def update(
        self,
        landmarks: np.ndarray | None,
        timestamp: float | None = None,
    ) -> GestureEvent:
        """Process a `(21, 3)` normalized landmark array and return the gesture event."""
        now = time.monotonic() if timestamp is None else timestamp

        if landmarks is None or landmarks.shape[0] < 21:
            self.reset()
            return GestureEvent(
                state=GestureState.IDLE,
                cursor_norm=None,
                pinch_distance=1.0,
                is_pinched=False,
                anchor_norm=None,
                displacement=(0.0, 0.0),
            )

        thumb_xy = np.asarray(landmarks[THUMB_TIP_IDX, :2], dtype=np.float64)
        index_xy = np.asarray(landmarks[INDEX_TIP_IDX, :2], dtype=np.float64)

        # Euclidean thumb-to-index distance in normalized camera space
        pinch_dist = float(np.linalg.norm(thumb_xy - index_xy))

        # Use index fingertip when hovering, midpoint when pinched for stability
        raw_cursor = 0.5 * (thumb_xy + index_xy) if self.state == GestureState.PINCHED else index_xy
        if self._smoothed_cursor is None:
            self._smoothed_cursor = raw_cursor.copy()
        else:
            a = self.cursor_ema_alpha
            self._smoothed_cursor = a * raw_cursor + (1.0 - a) * self._smoothed_cursor

        cursor_tuple = (float(self._smoothed_cursor[0]), float(self._smoothed_cursor[1]))
        swipe: SwipeDirection | None = None
        swipe_origin: tuple[float, float] | None = None
        displacement = (0.0, 0.0)

        if self.state == GestureState.COOLDOWN:
            if now >= self._cooldown_until and pinch_dist >= self.pinch_release_threshold:
                self.state = GestureState.HOVERING
                self._anchor = None
            return GestureEvent(
                state=self.state,
                cursor_norm=cursor_tuple,
                pinch_distance=pinch_dist,
                is_pinched=pinch_dist < self.pinch_release_threshold,
                anchor_norm=None,
                displacement=(0.0, 0.0),
            )

        if self.state in (GestureState.IDLE, GestureState.HOVERING):
            if pinch_dist <= self.pinch_engage_threshold:
                self.state = GestureState.PINCHED
                self._anchor = self._smoothed_cursor.copy()
                self._anchor_time = now
            else:
                self.state = GestureState.HOVERING

        elif self.state == GestureState.PINCHED:
            assert self._anchor is not None
            vec = self._smoothed_cursor - self._anchor
            dx, dy = float(vec[0]), float(vec[1])
            displacement = (dx, dy)
            dist = float(np.linalg.norm(vec))
            elapsed = max(1e-3, now - self._anchor_time)
            velocity = dist / elapsed

            if dist >= self.swipe_distance_threshold and velocity >= self.swipe_min_velocity:
                abs_dx, abs_dy = abs(dx), abs(dy)
                minor = max(1e-6, min(abs_dx, abs_dy))
                major = max(abs_dx, abs_dy)
                if major / minor >= self.axis_dominance_ratio:
                    if abs_dx > abs_dy:
                        swipe = SwipeDirection.RIGHT if dx > 0 else SwipeDirection.LEFT
                    else:
                        swipe = SwipeDirection.DOWN if dy > 0 else SwipeDirection.UP
                    swipe_origin = (float(self._anchor[0]), float(self._anchor[1]))
                    self.state = GestureState.COOLDOWN
                    self._cooldown_until = now + self.cooldown_seconds
                    self._anchor = None
            elif pinch_dist >= self.pinch_release_threshold:
                # Released pinch without completing a swipe
                self.state = GestureState.HOVERING
                self._anchor = None

        anchor_tuple = (
            (float(self._anchor[0]), float(self._anchor[1]))
            if self._anchor is not None
            else None
        )
        return GestureEvent(
            state=self.state,
            cursor_norm=cursor_tuple,
            pinch_distance=pinch_dist,
            is_pinched=self.state == GestureState.PINCHED,
            anchor_norm=anchor_tuple,
            displacement=displacement,
            swipe=swipe,
            swipe_origin_norm=swipe_origin,
        )
