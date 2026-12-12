"""Coordinate-based NumPy state machine for pinch-and-swipe gesture detection."""

from __future__ import annotations

from collections import deque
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
    """Cardinal swipe directions mapped to Match-3 bubble swaps."""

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
    preview_direction: SwipeDirection | None = None


class GestureStateMachine:
    """Tracks thumb-to-index distance and vector displacement using NumPy.

    Uses dual-threshold hysteresis for pinch detection, exponential moving average
    (EMA) filtering for cursor stabilization, and displacement + sliding-window
    velocity + axis-dominance checks so holding a pinch and then flicking UP/DOWN/
    LEFT/RIGHT feels crisp while rejecting slow drift and hand jitter.
    """

    def __init__(
        self,
        pinch_engage_threshold: float = 0.068,
        pinch_release_threshold: float = 0.105,
        swipe_distance_threshold: float = 0.065,
        swipe_min_velocity: float = 0.12,
        cursor_ema_alpha: float = 0.46,
        cooldown_seconds: float = 0.30,
        axis_dominance_ratio: float = 1.25,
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
        self._pinch_trail: deque[tuple[float, np.ndarray]] = deque(maxlen=10)

    def reset(self) -> None:
        self.state = GestureState.IDLE
        self._smoothed_cursor = None
        self._anchor = None
        self._anchor_time = 0.0
        self._cooldown_until = 0.0
        self._pinch_trail.clear()

    def _classify_direction(self, dx: float, dy: float) -> SwipeDirection | None:
        abs_dx, abs_dy = abs(dx), abs(dy)
        minor = max(1e-6, min(abs_dx, abs_dy))
        major = max(abs_dx, abs_dy)
        if major / minor < self.axis_dominance_ratio:
            return None
        if abs_dx > abs_dy:
            return SwipeDirection.RIGHT if dx > 0 else SwipeDirection.LEFT
        return SwipeDirection.DOWN if dy > 0 else SwipeDirection.UP

    def _recent_velocity(self, now: float, current: np.ndarray) -> float:
        """Compute peak movement speed over recent samples (~0.28s) so pausing mid-pinch still works."""
        best = 0.0
        for t, pos in reversed(self._pinch_trail):
            dt = now - t
            if dt <= 1e-4:
                continue
            if dt > 0.28 and best > 0.0:
                break
            vel = float(np.linalg.norm(current - pos)) / dt
            if vel > best:
                best = vel
        return best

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

        pinch_dist = float(np.linalg.norm(thumb_xy - index_xy))

        raw_cursor = 0.5 * (thumb_xy + index_xy) if self.state == GestureState.PINCHED else index_xy
        if self._smoothed_cursor is None:
            self._smoothed_cursor = raw_cursor.copy()
        else:
            a = self.cursor_ema_alpha
            self._smoothed_cursor = a * raw_cursor + (1.0 - a) * self._smoothed_cursor

        cursor_tuple = (float(self._smoothed_cursor[0]), float(self._smoothed_cursor[1]))
        swipe: SwipeDirection | None = None
        swipe_origin: tuple[float, float] | None = None
        preview_dir: SwipeDirection | None = None
        displacement = (0.0, 0.0)

        if self.state == GestureState.COOLDOWN:
            if now >= self._cooldown_until and pinch_dist >= self.pinch_release_threshold:
                self.state = GestureState.HOVERING
                self._anchor = None
                self._pinch_trail.clear()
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
                midpoint = 0.5 * (thumb_xy + index_xy)
                self._smoothed_cursor = midpoint.copy()
                cursor_tuple = (float(midpoint[0]), float(midpoint[1]))
                self._anchor = midpoint.copy()
                self._anchor_time = now
                self._pinch_trail.clear()
                self._pinch_trail.append((now, midpoint.copy()))
            else:
                self.state = GestureState.HOVERING

        elif self.state == GestureState.PINCHED:
            assert self._anchor is not None
            vec = self._smoothed_cursor - self._anchor
            dx, dy = float(vec[0]), float(vec[1])
            displacement = (dx, dy)
            dist = float(np.linalg.norm(vec))
            elapsed = max(1e-3, now - self._anchor_time)
            avg_velocity = dist / elapsed
            recent_vel = self._recent_velocity(now, self._smoothed_cursor)
            self._pinch_trail.append((now, self._smoothed_cursor.copy()))

            if dist >= self.swipe_distance_threshold * 0.35:
                preview_dir = self._classify_direction(dx, dy)

            if (
                dist >= self.swipe_distance_threshold
                and max(avg_velocity, recent_vel) >= self.swipe_min_velocity
            ):
                direction = self._classify_direction(dx, dy)
                if direction is not None:
                    swipe = direction
                    swipe_origin = (float(self._anchor[0]), float(self._anchor[1]))
                    self.state = GestureState.COOLDOWN
                    self._cooldown_until = now + self.cooldown_seconds
                    self._anchor = None
                    self._pinch_trail.clear()
            elif pinch_dist >= self.pinch_release_threshold:
                self.state = GestureState.HOVERING
                self._anchor = None
                self._pinch_trail.clear()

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
            preview_direction=preview_dir,
        )
