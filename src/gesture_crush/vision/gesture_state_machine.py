"""Coordinate-based NumPy state machine for Fist-Lock selection & directional swiping."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import time

import numpy as np

# MediaPipe 21-point hand landmark indices
WRIST_IDX = 0
THUMB_TIP_IDX = 4
INDEX_TIP_IDX = 8
PALM_INDICES = (0, 5, 9, 13, 17)
FINGER_PAIRS: tuple[tuple[int, int], ...] = (
    (5, 8),    # Index (MCP -> TIP)
    (9, 12),   # Middle (MCP -> TIP)
    (13, 16),  # Ring (MCP -> TIP)
    (17, 20),  # Pinky (MCP -> TIP)
)


class GestureState(str, Enum):
    """Finite state machine states for open-hand hovering and fist-lock swiping."""

    IDLE = "IDLE"
    HOVERING = "HOVERING"  # Open hand: shifts freely across bubbles without locking
    LOCKED = "LOCKED"      # Closed fist: locked onto selected bubble, ready to swipe
    COOLDOWN = "COOLDOWN"  # Post-swipe refractory state until fist opens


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
    finger_extension: float  # Mean tip/MCP distance ratio from wrist (<~1.28 = fist, >~1.55 = open)
    is_locked: bool
    anchor_norm: tuple[float, float] | None
    displacement: tuple[float, float]
    swipe: SwipeDirection | None = None
    swipe_origin_norm: tuple[float, float] | None = None
    preview_direction: SwipeDirection | None = None

    @property
    def is_pinched(self) -> bool:
        """Backwards-compatible alias for `is_locked`."""
        return self.is_locked


def compute_palm_center(landmarks: np.ndarray) -> np.ndarray:
    """Compute the 2D palm center from wrist + 4 knuckle MCPs (stable when closing a fist)."""
    pts = np.asarray(landmarks[list(PALM_INDICES), :2], dtype=np.float64)
    return np.mean(pts, axis=0)


def compute_finger_extension(landmarks: np.ndarray) -> tuple[float, int]:
    """Return `(mean_extension_ratio, curled_finger_count)` across the 4 non-thumb fingers.

    Using the ratio `||tip - wrist|| / ||mcp - wrist||` makes fist detection completely
    scale-invariant and rotation-invariant across camera distances.
    """
    wrist = np.asarray(landmarks[WRIST_IDX, :3], dtype=np.float64)
    ratios: list[float] = []
    curled = 0
    for mcp_idx, tip_idx in FINGER_PAIRS:
        mcp = np.asarray(landmarks[mcp_idx, :3], dtype=np.float64)
        tip = np.asarray(landmarks[tip_idx, :3], dtype=np.float64)
        mcp_dist = float(np.linalg.norm(mcp - wrist))
        tip_dist = float(np.linalg.norm(tip - wrist))
        ratio = tip_dist / max(1e-5, mcp_dist)
        ratios.append(ratio)
        if ratio <= 1.35:
            curled += 1
    return float(np.mean(ratios)), curled


class GestureStateMachine:
    """Tracks open-hand palm motion, fist-close bubble locking, and fist-swipe vectors.

    - Open hand (`HOVERING`): never locks; cursor shifts continuously across bubbles.
    - Close hand into a Fist (`LOCKED`): locks onto the current bubble position using
      dual-threshold hysteresis on finger extension ratios.
    - Move closed fist Up/Down/Left/Right: emits a directional swipe from the locked
      bubble position once vector displacement, sliding-window velocity, and axis
      dominance confirm an intentional swipe (filtering hand jitter & slow drift).
    - Open hand again: unlocks immediately and resumes shifting across bubbles.
    """

    def __init__(
        self,
        fist_engage_ratio: float = 1.28,
        fist_release_ratio: float = 1.48,
        min_curled_fingers: int = 3,
        swipe_distance_threshold: float = 0.055,
        swipe_min_velocity: float = 0.04,
        cursor_ema_alpha: float = 0.50,
        cooldown_seconds: float = 0.25,
        axis_dominance_ratio: float = 1.08,
    ) -> None:
        self.fist_engage_ratio = fist_engage_ratio
        self.fist_release_ratio = fist_release_ratio
        self.min_curled_fingers = min_curled_fingers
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
        self._lock_trail: deque[tuple[float, np.ndarray]] = deque(maxlen=10)

    def reset(self) -> None:
        self.state = GestureState.IDLE
        self._smoothed_cursor = None
        self._anchor = None
        self._anchor_time = 0.0
        self._cooldown_until = 0.0
        self._lock_trail.clear()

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
        """Compute peak movement speed over recent samples (~0.28s) so pausing while locked works."""
        best = 0.0
        for t, pos in reversed(self._lock_trail):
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
                finger_extension=2.0,
                is_locked=False,
                anchor_norm=None,
                displacement=(0.0, 0.0),
            )

        mean_ext, curled_count = compute_finger_extension(landmarks)
        raw_palm = compute_palm_center(landmarks)

        if self._smoothed_cursor is None:
            self._smoothed_cursor = raw_palm.copy()
        else:
            a = self.cursor_ema_alpha
            self._smoothed_cursor = a * raw_palm + (1.0 - a) * self._smoothed_cursor

        cursor_tuple = (float(self._smoothed_cursor[0]), float(self._smoothed_cursor[1]))
        swipe: SwipeDirection | None = None
        swipe_origin: tuple[float, float] | None = None
        preview_dir: SwipeDirection | None = None
        displacement = (0.0, 0.0)

        is_fist_engaged = (
            mean_ext <= self.fist_engage_ratio and curled_count >= self.min_curled_fingers
        )
        is_hand_opened = mean_ext >= self.fist_release_ratio

        if self.state == GestureState.COOLDOWN:
            if now >= self._cooldown_until and is_hand_opened:
                self.state = GestureState.HOVERING
                self._anchor = None
                self._lock_trail.clear()
            return GestureEvent(
                state=self.state,
                cursor_norm=cursor_tuple,
                finger_extension=mean_ext,
                is_locked=False,
                anchor_norm=None,
                displacement=(0.0, 0.0),
            )

        if self.state in (GestureState.IDLE, GestureState.HOVERING):
            if is_fist_engaged:
                self.state = GestureState.LOCKED
                self._anchor = self._smoothed_cursor.copy()
                self._anchor_time = now
                self._lock_trail.clear()
                self._lock_trail.append((now, self._smoothed_cursor.copy()))
            else:
                self.state = GestureState.HOVERING

        elif self.state == GestureState.LOCKED:
            assert self._anchor is not None
            if is_hand_opened:
                # Opened hand -> unlock immediately and resume shifting across bubbles
                self.state = GestureState.HOVERING
                self._anchor = None
                self._lock_trail.clear()
            else:
                vec = self._smoothed_cursor - self._anchor
                dx, dy = float(vec[0]), float(vec[1])
                displacement = (dx, dy)
                dist = float(np.linalg.norm(vec))
                elapsed = max(1e-3, now - self._anchor_time)
                avg_velocity = dist / elapsed
                recent_vel = self._recent_velocity(now, self._smoothed_cursor)
                self._lock_trail.append((now, self._smoothed_cursor.copy()))

                if dist >= max(0.020, self.swipe_distance_threshold * 0.35):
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
                        self._lock_trail.clear()

        anchor_tuple = (
            (float(self._anchor[0]), float(self._anchor[1]))
            if self._anchor is not None
            else None
        )
        return GestureEvent(
            state=self.state,
            cursor_norm=cursor_tuple,
            finger_extension=mean_ext,
            is_locked=self.state == GestureState.LOCKED,
            anchor_norm=anchor_tuple,
            displacement=displacement,
            swipe=swipe,
            swipe_origin_norm=swipe_origin,
            preview_direction=preview_dir,
        )
