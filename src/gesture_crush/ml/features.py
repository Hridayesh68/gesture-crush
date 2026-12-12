"""Translation- and scale-invariant feature extraction for 21-point 3D hand landmarks."""

from __future__ import annotations

import numpy as np

# Landmark indices for fingertips and their base MCP joints
FINGERTIP_INDICES = (4, 8, 12, 16, 20)
MCP_INDICES = (2, 5, 9, 13, 17)
FEATURE_DIM = 21 * 3 + len(FINGERTIP_INDICES) * 2  # 63 normalized coords + 10 geometric invariants


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Center 21-point 3D hand landmarks at the wrist (idx 0) and normalize by max distance."""
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (21, 3):
        raise ValueError(f"Expected landmarks of shape (21, 3), got {pts.shape}")

    wrist = pts[0]
    centered = pts - wrist
    dists = np.linalg.norm(centered, axis=1)
    scale = float(np.max(dists))
    if scale < 1e-6:
        scale = 1.0
    return centered / scale


def extract_features(landmarks: np.ndarray) -> np.ndarray:
    """Compute a 73-D invariant feature vector from raw 21-point 3D hand landmarks."""
    norm = normalize_landmarks(landmarks)
    flat = norm.reshape(-1)

    tip_dists = np.array(
        [float(np.linalg.norm(norm[idx])) for idx in FINGERTIP_INDICES],
        dtype=np.float32,
    )
    extension_ratios = np.array(
        [
            float(np.linalg.norm(norm[tip])) / (float(np.linalg.norm(norm[mcp])) + 1e-4)
            for tip, mcp in zip(FINGERTIP_INDICES, MCP_INDICES)
        ],
        dtype=np.float32,
    )
    return np.concatenate([flat, tip_dists, extension_ratios]).astype(np.float32)
