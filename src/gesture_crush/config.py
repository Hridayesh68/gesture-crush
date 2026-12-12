"""Central configuration constants and 10-level progression for GestureCrush."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "powerup_classifier.joblib"
DATA_DIR = PROJECT_ROOT / "data"

MAX_LEVEL = 10
MIN_GRID_SIZE = 5
MAX_GRID_SIZE = 10
DEFAULT_GRID_SIZE = 6


@dataclass(frozen=True)
class LevelSpec:
    """Difficulty tuning for a single level in the 10-level campaign."""

    level: int
    name: str
    num_colors: int
    moves: int
    target_bubbles: int
    initial_frosted: int = 0
    frosted_spawn_chance: float = 0.0
    powerup_cooldown: float = 7.0


LEVELS: tuple[LevelSpec, ...] = (
    LevelSpec(1, "Warm-Up Pop", num_colors=4, moves=35, target_bubbles=24, initial_frosted=0, frosted_spawn_chance=0.00, powerup_cooldown=6.0),
    LevelSpec(2, "Double Splash", num_colors=4, moves=32, target_bubbles=34, initial_frosted=0, frosted_spawn_chance=0.00, powerup_cooldown=6.5),
    LevelSpec(3, "First Frost", num_colors=5, moves=30, target_bubbles=44, initial_frosted=4, frosted_spawn_chance=0.03, powerup_cooldown=7.0),
    LevelSpec(4, "Prism Drift", num_colors=5, moves=28, target_bubbles=56, initial_frosted=6, frosted_spawn_chance=0.05, powerup_cooldown=7.5),
    LevelSpec(5, "Bubble Storm", num_colors=5, moves=27, target_bubbles=68, initial_frosted=8, frosted_spawn_chance=0.07, powerup_cooldown=8.0),
    LevelSpec(6, "Six-Color Surge", num_colors=6, moves=26, target_bubbles=78, initial_frosted=10, frosted_spawn_chance=0.09, powerup_cooldown=8.5),
    LevelSpec(7, "Glacier Grid", num_colors=6, moves=25, target_bubbles=90, initial_frosted=12, frosted_spawn_chance=0.11, powerup_cooldown=9.0),
    LevelSpec(8, "Chain Pressure", num_colors=6, moves=24, target_bubbles=102, initial_frosted=14, frosted_spawn_chance=0.13, powerup_cooldown=9.5),
    LevelSpec(9, "Hyper Frost", num_colors=6, moves=23, target_bubbles=116, initial_frosted=16, frosted_spawn_chance=0.15, powerup_cooldown=10.0),
    LevelSpec(10, "Master Finale", num_colors=6, moves=22, target_bubbles=130, initial_frosted=20, frosted_spawn_chance=0.18, powerup_cooldown=10.5),
)


def get_level_spec(level: int) -> LevelSpec:
    """Return the `LevelSpec` for levels 1..10 (clamped safely)."""
    idx = max(0, min(len(LEVELS) - 1, level - 1))
    return LEVELS[idx]


@dataclass(frozen=True)
class GameConfig:
    """Window, board, gameplay, and CV tuning constants."""

    # Window
    window_width: int = 1200
    window_height: int = 760
    target_fps: int = 60
    window_title: str = "GestureCrush — CV Bubble Match-3"

    # Board geometry (fixed board pixel box, cell_size adapts dynamically to grid size)
    grid_rows: int = DEFAULT_GRID_SIZE
    grid_cols: int = DEFAULT_GRID_SIZE
    num_gem_types: int = 6
    board_pixel_size: int = 608
    cell_size: int = 608 // DEFAULT_GRID_SIZE
    board_origin_x: int = 60
    board_origin_y: int = 100

    # Gameplay
    initial_moves: int = 35
    base_match_points: int = 60
    level_clear_delay: float = 2.4

    # Animations (seconds)
    swap_duration: float = 0.18
    fall_duration: float = 0.26
    clear_duration: float = 0.28

    # Webcam & Vision
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30

    # Gesture State Machine (Fist-Lock & Swipe in normalized coordinates [0, 1])
    fist_engage_ratio: float = 1.28
    fist_release_ratio: float = 1.48
    swipe_distance_threshold: float = 0.055
    swipe_min_velocity: float = 0.04
    cursor_ema_alpha: float = 0.50
    swipe_cooldown_seconds: float = 0.25

    # ML Power-Up Classifier
    powerup_confidence_threshold: float = 0.80
    powerup_hold_frames: int = 10
    powerup_cooldown_seconds: float = 6.0


# Vibrant neon-bubble palette (RGB)
GEM_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 76, 114),   # 0: Coral Pink
    (56, 204, 255),   # 1: Aqua Cyan
    (74, 236, 136),   # 2: Mint Green
    (255, 210, 66),   # 3: Sun Gold
    (186, 112, 255),  # 4: Violet Berry
    (255, 138, 61),   # 5: Tangerine
)

GEM_NAMES: tuple[str, ...] = (
    "Coral",
    "Aqua",
    "Mint",
    "Gold",
    "Violet",
    "Tangerine",
)

# Power-up static sign labels (Fist & Open Palm are neutral — reserved for Fist-Lock & Hover)
POWERUP_CLASSES: tuple[str, ...] = (
    "neutral",
    "three_bomb",     # 3 Fingers Up: 3x3 Area Bomb around hovered/center bubble
    "peace_shuffle",  # Peace Sign (2 fingers): Free board shuffle without losing a move
    "rock_clear",     # Rock Sign (index+pinky): Color Clear of hovered/most common color
)

POWERUP_DISPLAY: dict[str, tuple[str, str, tuple[int, int, int]]] = {
    "three_bomb": ("3-Finger Bomb", "3x3 Blast", (255, 92, 92)),
    "peace_shuffle": ("Peace Shuffle", "Remix Board", (74, 232, 132)),
    "rock_clear": ("Rock Clear", "Color Wipe", (184, 110, 255)),
}
