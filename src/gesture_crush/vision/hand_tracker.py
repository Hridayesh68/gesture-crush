"""Threaded OpenCV + MediaPipe hand tracker for low-latency 30+ FPS webcam tracking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
import urllib.request

import cv2
import numpy as np

from ..config import MODELS_DIR

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_TASK_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"

# Standard 21-point MediaPipe hand skeleton connections
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
)


@dataclass
class HandFrame:
    """Latest processed webcam frame and 21-point 3D hand landmarks."""

    rgb_frame: np.ndarray | None
    landmarks: np.ndarray | None  # shape (21, 3), normalized x, y in [0, 1], relative z
    handedness: str | None = None
    camera_fps: float = 0.0
    timestamp: float = 0.0


def draw_hand_overlay(
    rgb_frame: np.ndarray,
    landmarks: np.ndarray | None,
    is_locked: bool = False,
    anchor_norm: tuple[float, float] | None = None,
    cursor_norm: tuple[float, float] | None = None,
) -> np.ndarray:
    """Draw the 21-point hand skeleton, palm cursor, fist-lock ring, and swipe vector."""
    out = rgb_frame.copy()
    h, w = out.shape[:2]

    if landmarks is not None and landmarks.shape[0] >= 21:
        pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks[:21]]
        bone_color = (255, 210, 66) if is_locked else (80, 235, 170)

        for a, b in HAND_CONNECTIONS:
            cv2.line(out, pts[a], pts[b], bone_color, 2, cv2.LINE_AA)

        for idx, pt in enumerate(pts):
            radius = 5 if idx in (8, 12, 16, 20) else 3
            color = (255, 195, 70) if is_locked else (240, 245, 255)
            cv2.circle(out, pt, radius, color, -1, cv2.LINE_AA)

    # Palm cursor ring (cyan when open/shifting, gold double-ring when fist-locked)
    if cursor_norm is not None:
        cx, cy = int(cursor_norm[0] * w), int(cursor_norm[1] * h)
        if is_locked:
            cv2.circle(out, (cx, cy), 11, (255, 210, 66), 3, cv2.LINE_AA)
            cv2.circle(out, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(out, (cx, cy), 8, (64, 214, 255), 2, cv2.LINE_AA)

    # Swipe vector from locked fist anchor to current fist position
    if anchor_norm is not None and cursor_norm is not None:
        ax, ay = int(anchor_norm[0] * w), int(anchor_norm[1] * h)
        cx, cy = int(cursor_norm[0] * w), int(cursor_norm[1] * h)
        cv2.circle(out, (ax, ay), 9, (255, 210, 66), 2, cv2.LINE_AA)
        cv2.arrowedLine(out, (ax, ay), (cx, cy), (255, 120, 80), 3, cv2.LINE_AA, tipLength=0.25)

    return out


def _ensure_task_model(model_path: Path = DEFAULT_TASK_MODEL_PATH) -> Path | None:
    """Ensure the MediaPipe HandLandmarker .task bundle exists locally."""
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path
    try:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(model_path))
        return model_path
    except Exception:
        return None


class HandTracker:
    """Background-threaded webcam capture and MediaPipe Hands landmark extractor.

    Supports both the modern MediaPipe Tasks `HandLandmarker` API (mediapipe >= 0.10.20 / 1.x)
    and the legacy `mp.solutions.hands` API transparently.
    """

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
        min_detection_confidence: float = 0.65,
        min_tracking_confidence: float = 0.55,
        task_model_path: Path = DEFAULT_TASK_MODEL_PATH,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.task_model_path = task_model_path

        self._cap: cv2.VideoCapture | None = None
        self._backend: str | None = None  # "solutions" or "tasks"
        self._detector = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest = HandFrame(rgb_frame=None, landmarks=None)
        self.available: bool = False
        self.status_message: str = "Camera not started"

    def start(self) -> bool:
        """Open the webcam, initialize MediaPipe, and start the capture thread."""
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.available = False
            self.status_message = "No webcam detected (Mouse/Keyboard mode)"
            cap.release()
            return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap

        if not self._init_mediapipe():
            self.available = False
            self._cap.release()
            self._cap = None
            return False

        self.available = True
        self.status_message = f"Live ({self._backend})"
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="HandTracker", daemon=True)
        self._thread.start()
        return True

    def _init_mediapipe(self) -> bool:
        try:
            import mediapipe as mp
        except Exception as exc:
            self.status_message = f"MediaPipe import failed: {exc}"
            return False

        # Prefer legacy solutions API if present (requires no external .task download)
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._detector = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                model_complexity=0,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._backend = "solutions"
            return True

        # Modern MediaPipe Tasks API (mediapipe 1.x+)
        if hasattr(mp, "tasks"):
            model_file = _ensure_task_model(self.task_model_path)
            if model_file is None:
                self.status_message = "Missing hand_landmarker.task model"
                return False
            from mediapipe.tasks.python import BaseOptions, vision

            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_file)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=self.min_detection_confidence,
                min_hand_presence_confidence=self.min_tracking_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._detector = vision.HandLandmarker.create_from_options(options)
            self._backend = "tasks"
            return True

        self.status_message = "Unsupported MediaPipe build"
        return False

    def _extract_landmarks(
        self, rgb_frame: np.ndarray, timestamp_ms: int
    ) -> tuple[np.ndarray | None, str | None]:
        if self._backend == "solutions":
            results = self._detector.process(rgb_frame)
            if not results.multi_hand_landmarks:
                return None, None
            hand_lms = results.multi_hand_landmarks[0]
            arr = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_lms.landmark], dtype=np.float32
            )
            handedness = None
            if results.multi_handedness:
                handedness = results.multi_handedness[0].classification[0].label
            return arr, handedness

        if self._backend == "tasks":
            import mediapipe as mp

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._detector.detect_for_video(mp_image, timestamp_ms)
            if not result.hand_landmarks:
                return None, None
            hand_lms = result.hand_landmarks[0]
            arr = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32)
            handedness = None
            if result.handedness and result.handedness[0]:
                handedness = result.handedness[0][0].category_name
            return arr, handedness

        return None, None

    def _loop(self) -> None:
        fps_ema = 0.0
        prev_t = time.monotonic()
        last_ts_ms = 0

        while not self._stop_event.is_set() and self._cap is not None:
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                time.sleep(0.005)
                continue

            # Mirror horizontally for natural mid-air interaction
            bgr = cv2.flip(bgr, 1)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            now = time.monotonic()
            dt = max(1e-4, now - prev_t)
            prev_t = now
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0.0 else (0.15 * inst_fps + 0.85 * fps_ema)

            ts_ms = max(last_ts_ms + 1, int(now * 1000))
            last_ts_ms = ts_ms

            landmarks, handedness = self._extract_landmarks(rgb, ts_ms)

            with self._lock:
                self._latest = HandFrame(
                    rgb_frame=rgb,
                    landmarks=landmarks,
                    handedness=handedness,
                    camera_fps=fps_ema,
                    timestamp=now,
                )

    def get_latest(self) -> HandFrame:
        """Return the most recent processed webcam frame & landmarks without blocking."""
        with self._lock:
            return self._latest

    def stop(self) -> None:
        """Cleanly shut down the capture thread, camera, and MediaPipe detector."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._detector is not None:
            close_fn = getattr(self._detector, "close", None)
            if callable(close_fn):
                close_fn()
            self._detector = None
        self.available = False
