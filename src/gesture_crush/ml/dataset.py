"""Synthetic 21-point 3D hand landmark generator and custom CSV loader."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ..config import POWERUP_CLASSES
from .features import extract_features


def _build_hand_pose(
    thumb_ext: float,
    index_ext: float,
    middle_ext: float,
    ring_ext: float,
    pinky_ext: float,
    spread: float = 0.0,
    pinch: bool = False,
) -> np.ndarray:
    """Synthesize a 21x3 anatomical 3D hand landmark skeleton in MediaPipe coordinate conventions.

    Convention: x right (+), y down (+) so fingers pointing up have negative y, z toward camera (-).
    """
    pts = np.zeros((21, 3), dtype=np.float32)
    # Wrist at (0, 0, 0)

    # Thumb chain (1..4)
    pts[1] = [-0.14, -0.10, -0.02]
    pts[2] = [-0.26, -0.22, -0.03]
    if pinch:
        pts[3] = [-0.18, -0.40, -0.05]
        pts[4] = [-0.11, -0.52, -0.06]
    elif thumb_ext > 0.5:
        pts[3] = [-0.36 - 0.04 * thumb_ext, -0.34, -0.03]
        pts[4] = [-0.46 - 0.06 * thumb_ext, -0.45, -0.04]
    else:
        # Tucked across palm (fist / peace / rock)
        pts[3] = [-0.12, -0.28, -0.08]
        pts[4] = [0.02, -0.27, -0.10]

    # Four finger chains: (mcp_idx, base_x, base_y, length, ext, angle_offset)
    fingers = [
        (5, -0.18, -0.42, 0.48, index_ext, -0.14 - spread),
        (9, -0.05, -0.45, 0.53, middle_ext, 0.02 + spread * 0.6),
        (13, 0.08, -0.43, 0.49, ring_ext, 0.08),
        (17, 0.20, -0.38, 0.40, pinky_ext, 0.20 + spread * 0.5),
    ]

    for mcp_idx, bx, by, length, ext, angle in fingers:
        pts[mcp_idx] = [bx, by, 0.0]
        if pinch and mcp_idx == 5:
            pts[6] = [-0.16, -0.58, -0.03]
            pts[7] = [-0.13, -0.60, -0.05]
            pts[8] = [-0.11, -0.53, -0.06]
            continue

        dx = np.sin(angle)
        dy = -np.cos(angle)
        if ext >= 0.5:
            # Extended finger
            s = 0.72 + 0.28 * ext
            pts[mcp_idx + 1] = [bx + dx * length * 0.42 * s, by + dy * length * 0.42 * s, -0.01]
            pts[mcp_idx + 2] = [bx + dx * length * 0.74 * s, by + dy * length * 0.74 * s, -0.02]
            pts[mcp_idx + 3] = [bx + dx * length * 1.00 * s, by + dy * length * 1.00 * s, -0.03]
        else:
            # Curled finger folding inward toward palm
            curl = 1.0 - ext
            pts[mcp_idx + 1] = [bx + dx * 0.06, by - 0.12 * (1.0 - 0.4 * curl), -0.06]
            pts[mcp_idx + 2] = [bx * 0.85, by + 0.04 * curl, -0.11]
            pts[mcp_idx + 3] = [bx * 0.72, by + 0.15 * curl, -0.09]

    return pts


def _augment_pose(pts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply 3D rotation, mirroring (left/right hand), scaling, translation, and jitter."""
    out = pts.copy()

    # Random left/right hand mirror
    if rng.random() < 0.5:
        out[:, 0] *= -1.0

    # 3D Euler rotations (moderate roll, pitch, yaw)
    rx = rng.uniform(-0.30, 0.30)
    ry = rng.uniform(-0.35, 0.35)
    rz = rng.uniform(-0.40, 0.40)

    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    out = out @ (rot_z @ rot_y @ rot_x).T

    # Scale + translation in camera frame
    scale = rng.uniform(0.18, 0.42)
    out *= scale
    out[:, 0] += rng.uniform(0.25, 0.75)
    out[:, 1] += rng.uniform(0.30, 0.85)
    out[:, 2] += rng.uniform(-0.05, 0.05)

    # Landmark noise
    out += rng.normal(0.0, 0.006 * scale, size=out.shape).astype(np.float32)
    return out


def sample_pose_for_class(label: str, rng: np.random.Generator) -> np.ndarray:
    """Sample one augmented 21x3 pose for the given power-up class."""
    if label == "neutral":
        variant = rng.integers(0, 4)
        if variant == 0:
            # Open palm (hovering)
            base = _build_hand_pose(0.9, 1.0, 1.0, 1.0, 1.0, spread=rng.uniform(0.02, 0.14))
        elif variant == 1:
            # Closed fist (Fist-Lock bubble grab & swipe — never a power-up)
            base = _build_hand_pose(
                rng.uniform(0.0, 0.25),
                rng.uniform(0.0, 0.20),
                rng.uniform(0.0, 0.20),
                rng.uniform(0.0, 0.20),
                rng.uniform(0.0, 0.20),
            )
        elif variant == 2:
            # Single index pointing
            base = _build_hand_pose(0.3, 1.0, 0.1, 0.1, 0.1)
        else:
            # Relaxed pinch / half-open transition
            base = _build_hand_pose(0.6, 0.6, 0.8, 0.8, 0.8, pinch=True)
    elif label == "three_bomb":
        # Three fingers up (index + middle + ring), thumb & pinky curled
        base = _build_hand_pose(
            rng.uniform(0.0, 0.28),
            rng.uniform(0.85, 1.0),
            rng.uniform(0.85, 1.0),
            rng.uniform(0.85, 1.0),
            rng.uniform(0.0, 0.20),
            spread=rng.uniform(0.06, 0.18),
        )
    elif label == "peace_shuffle":
        base = _build_hand_pose(
            rng.uniform(0.0, 0.30),
            rng.uniform(0.85, 1.0),
            rng.uniform(0.85, 1.0),
            rng.uniform(0.0, 0.20),
            rng.uniform(0.0, 0.20),
            spread=rng.uniform(0.10, 0.24),
        )
    elif label == "rock_clear":
        base = _build_hand_pose(
            rng.uniform(0.0, 0.75),
            rng.uniform(0.85, 1.0),
            rng.uniform(0.0, 0.20),
            rng.uniform(0.0, 0.20),
            rng.uniform(0.85, 1.0),
            spread=rng.uniform(0.05, 0.16),
        )
    else:
        raise ValueError(f"Unknown gesture class: {label}")

    return _augment_pose(base, rng)


def generate_synthetic_dataset(
    samples_per_class: int = 800,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate `(X, y)` feature matrix and label array across all power-up classes."""
    rng = np.random.default_rng(seed)
    features: list[np.ndarray] = []
    labels: list[str] = []

    for cls in POWERUP_CLASSES:
        for _ in range(samples_per_class):
            pose = sample_pose_for_class(cls, rng)
            features.append(extract_features(pose))
            labels.append(cls)

    return np.vstack(features), np.array(labels)


def load_custom_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Load user-collected 21x3 landmarks from CSV (`label, x0, y0, z0, ..., z20`)."""
    if not csv_path.exists():
        return None

    features: list[np.ndarray] = []
    labels: list[str] = []
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row or row[0] == "label" or len(row) != 64:
                continue
            label = row[0].strip()
            if label not in POWERUP_CLASSES:
                continue
            coords = np.array([float(v) for v in row[1:]], dtype=np.float32).reshape(21, 3)
            features.append(extract_features(coords))
            labels.append(label)

    if not features:
        return None
    return np.vstack(features), np.array(labels)
