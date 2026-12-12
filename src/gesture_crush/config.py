"""Central configuration constants for GestureCrush."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "powerup_classifier.joblib"
DATA_DIR = PROJECT_ROOT / "data"


@dataclass(frozen=True)
class GameConfig:
    """Window, board, gameplay, and CV tuning constants."""

    # Window
    window_width: int = 1200
    window_height: int = 760
    target_fps: int = 60
    window_title: str = "GestureCrush — CV Match-3"

    # Board geometry
    grid_rows: int = 8
    grid_cols: int = 8
    num_gem_types: int = 6
    cell_size: int = 76
    board_origin_x: int = 60
    board_origin_y: int = 100

    # Gameplay
    initial_moves: int = 30
    level_base_target: int = 1500
    level_target_increment: int = 1200
    base_match_points: int = 60

    # Animations (seconds)
    swap_duration: float = 0.18
    fall_duration: float = 0.22
    clear_duration: float = 0.20

    # Webcam & Vision
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30

    # Gesture State Machine (normalized coordinates in [0, 1])
    pinch_engage_threshold: float = 0.055
    pinch_release_threshold: float = 0.085
    swipe_distance_threshold: float = 0.085
    swipe_min_velocity: float = 0.18
    cursor_ema_alpha: float = 0.42
    swipe_cooldown_seconds: float = 0.35

    # ML Power-Up Classifier
    powerup_confidence_threshold: float = 0.80
    powerup_hold_frames: int = 10
    powerup_cooldown_seconds: float = 8.0


# Vibrant neon-jewel palette for gems (RGB)
GEM_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 71, 102),   # 0: Ruby Red
    (64, 196, 255),   # 1: Sapphire Cyan
    (74, 232, 132),   # 2: Emerald Green
    (255, 206, 68),   # 3: Topaz Gold
    (184, 110, 255),  # 4: Amethyst Purple
    (255, 138, 61),   # 5: Amber Orange
)

GEM_NAMES: tuple[str, ...] = (
    "Ruby",
    "Sapphire",
    "Emerald",
    "Topaz",
    "Amethyst",
    "Amber",
)

# Power-up static sign labels
POWERUP_CLASSES: tuple[str, ...] = (
    "neutral",
    "fist_bomb",      # 3x3 Area Bomb around hovered/center tile
    "peace_shuffle",  # Free board shuffle without losing a move
    "rock_clear",     # Color Clear: removes all gems of most common color
)

POWERUP_DISPLAY: dict[str, tuple[str, str, tuple[int, int, int]]] = {
    "fist_bomb": ("Fist Bomb", "3x3 Blast", (255, 92, 92)),
    "peace_shuffle": ("Peace Shuffle", "Remix Board", (74, 232, 132)),
    "rock_clear": ("Rock Clear", "Color Wipe", (184, 110, 255)),
}
