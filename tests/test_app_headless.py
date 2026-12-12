"""Headless integration smoke test for the full Pygame + Match-3 + ML app loop."""

from __future__ import annotations

import os

from gesture_crush.app import GestureCrushApp


def test_headless_app_loop_and_gameplay(monkeypatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    os.environ["SDL_VIDEODRIVER"] = "dummy"

    app = GestureCrushApp(use_camera=False, seed=42, start_in_playing=True)
    app.run(max_frames=12)

    assert app.board.has_valid_moves()
    assert app.renderer is not None
    # Verify power-up execution works cleanly without camera
    assert app.activate_powerup("peace_shuffle") is True
    assert app.activate_powerup("fist_bomb") is True
    assert app.score > 0
