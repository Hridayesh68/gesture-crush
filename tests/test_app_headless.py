"""Headless integration tests for the 10-level Pygame + Match-3 + ML app loop."""

from __future__ import annotations

import os

from gesture_crush.app import GestureCrushApp
from gesture_crush.config import LEVELS, MAX_LEVEL


def test_ten_level_progression_difficulty_curve() -> None:
    assert len(LEVELS) == MAX_LEVEL == 10
    assert LEVELS[0].num_colors == 4
    assert LEVELS[0].initial_frosted == 0
    assert LEVELS[-1].num_colors == 6
    assert LEVELS[-1].initial_frosted > 0
    for prev, nxt in zip(LEVELS, LEVELS[1:]):
        assert nxt.target_bubbles > prev.target_bubbles
        assert nxt.moves <= prev.moves


def test_headless_app_loop_and_level_clear_flow(monkeypatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    os.environ["SDL_VIDEODRIVER"] = "dummy"

    app = GestureCrushApp(use_camera=False, seed=42, start_in_playing=True)
    app.run(max_frames=12)

    assert app.level == 1
    assert app.grid_size == 6
    assert app.board.rows == 6 and app.board.cols == 6
    assert app.board.num_types == 4
    assert app.board.has_valid_moves()
    assert app.renderer is not None

    # Dynamic in-app grid resizing: increase to 8x8 and decrease to 5x5
    assert app.set_grid_size(8) is True
    assert app.board.rows == 8 and app.board.cols == 8
    assert app.renderer.grid_rows == 8 and app.renderer.grid_cols == 8
    assert app.set_grid_size(5) is True
    assert app.board.rows == 5 and app.board.cols == 5
    # Clamping bounds (cannot go below 5 or above 10)
    assert app.set_grid_size(3) is False
    assert app.set_grid_size(12) is True
    assert app.grid_size == 10
    assert app.set_grid_size(6) is True

    # Verify power-ups burst bubbles & advance bubble quota
    assert app.activate_powerup("peace_shuffle") is True
    assert app.activate_powerup("three_bomb") is True
    assert app.bubbles_burst > 0
    assert app.score > 0

    # Clearing Level 1 quota enters LEVEL_CLEAR and advances to Level 2
    app.bubbles_burst = app.level_spec.target_bubbles
    app._check_level_outcome()
    assert app.mode == "LEVEL_CLEAR"
    app.advance_next_level()
    assert app.level == 2
    assert app.mode == "PLAYING"
    assert app.bubbles_burst == 0

    # Clearing Level 10 quota enters VICTORY
    app._setup_level(10, reset_score=False)
    app.bubbles_burst = app.level_spec.target_bubbles
    app._check_level_outcome()
    assert app.mode == "VICTORY"
