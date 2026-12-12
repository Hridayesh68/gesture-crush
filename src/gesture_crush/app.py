"""Main GestureCrush application tying together the 10-level bubble campaign, CV, ML, and Pygame."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import pygame

from .config import (
    DEFAULT_GRID_SIZE,
    DEFAULT_MODEL_PATH,
    GEM_COLORS,
    MAX_GRID_SIZE,
    MAX_LEVEL,
    MIN_GRID_SIZE,
    POWERUP_DISPLAY,
    GameConfig,
    LevelSpec,
    get_level_spec,
)
from .game import AnimationManager, ClearAnim, FallAnim, Match3Board, SwapAnim
from .ml import PowerUpClassifier, PowerUpDetector
from .ml.train import train_and_save
from .ui import GameRenderer, RenderState
from .vision import GestureStateMachine, HandFrame, HandTracker


class GestureCrushApp:
    """Real-time CV Bubble Match-3 game controller with 10-level progressive campaign."""

    def __init__(
        self,
        cfg: GameConfig | None = None,
        use_camera: bool = True,
        model_path: Path = DEFAULT_MODEL_PATH,
        seed: int | None = None,
        start_in_playing: bool = False,
    ) -> None:
        self.cfg = cfg or GameConfig()
        self.use_camera = use_camera
        self.model_path = model_path
        self._seed = seed
        self.grid_size: int = max(MIN_GRID_SIZE, min(MAX_GRID_SIZE, self.cfg.grid_rows))

        self.level: int = 1
        self.level_spec: LevelSpec = get_level_spec(1)
        self.board = Match3Board(
            rows=self.grid_size,
            cols=self.grid_size,
            num_types=self.level_spec.num_colors,
            base_points=self.cfg.base_match_points,
            seed=seed,
        )
        self.anims = AnimationManager()
        self.fsm = GestureStateMachine(
            fist_engage_ratio=self.cfg.fist_engage_ratio,
            fist_release_ratio=self.cfg.fist_release_ratio,
            swipe_distance_threshold=self.cfg.swipe_distance_threshold,
            swipe_min_velocity=self.cfg.swipe_min_velocity,
            cursor_ema_alpha=self.cfg.cursor_ema_alpha,
            cooldown_seconds=self.cfg.swipe_cooldown_seconds,
        )
        self.tracker = HandTracker(
            camera_index=self.cfg.camera_index,
            width=self.cfg.camera_width,
            height=self.cfg.camera_height,
            target_fps=self.cfg.camera_fps,
        )

        classifier = self._load_or_train_classifier(model_path)
        self.powerup_detector = PowerUpDetector(
            classifier=classifier,
            confidence_threshold=self.cfg.powerup_confidence_threshold,
            hold_frames=self.cfg.powerup_hold_frames,
            cooldown_seconds=self.level_spec.powerup_cooldown,
        )

        # Campaign state
        self.mode: str = "PLAYING" if start_in_playing else "MENU"
        self.phase: str = "IDLE"  # IDLE, SWAPPING, CLEARING, FALLING
        self.score: int = 0
        self.high_score: int = 0
        self.bubbles_burst: int = 0
        self.moves_left: int = self.level_spec.moves
        self.combo: int = 0
        self.level_bonus: int = 0
        self._level_clear_timer: float = 0.0

        # Interaction state
        self.hovered_cell: tuple[int, int] | None = None
        self.grabbed_cell: tuple[int, int] | None = None
        self.selected_cell: tuple[int, int] | None = None
        self.drag_origin: tuple[int, int] | None = None
        self.hint_cells: tuple[tuple[int, int], tuple[int, int]] | None = None
        self._pending_swap_anchors: set[tuple[int, int]] = set()
        self._pending_color_bomb_cells: set[tuple[int, int]] = set()
        self._last_hand_ts: float = -1.0
        self._last_gesture_event = None
        self._last_powerup_pred = None

        self.renderer: GameRenderer | None = None
        self._setup_level(1, reset_score=True)

    def _load_or_train_classifier(self, model_path: Path) -> PowerUpClassifier | None:
        if not model_path.exists():
            try:
                train_and_save(output_path=model_path, samples_per_class=600)
            except Exception:
                return None
        try:
            return PowerUpClassifier.load(model_path)
        except Exception:
            return None

    def set_grid_size(self, new_size: int) -> bool:
        """Resize the NxN bubble grid (5x5..10x10) live and rebuild the board cleanly."""
        clamped = max(MIN_GRID_SIZE, min(MAX_GRID_SIZE, new_size))
        if clamped == self.grid_size:
            return False
        self.grid_size = clamped
        self.board = Match3Board(
            rows=self.grid_size,
            cols=self.grid_size,
            num_types=self.level_spec.num_colors,
            base_points=self.cfg.base_match_points,
            seed=self._seed,
        )
        if self.renderer is not None:
            self.renderer.set_grid_size(self.grid_size)
        self._setup_level(self.level, reset_score=False)
        if self.renderer is not None:
            cx, cy = self.renderer.board_rect.center
            self.anims.spawn_text(f"GRID: {self.grid_size}x{self.grid_size}", cx, cy - 20, (64, 214, 255))
        return True

    def _setup_level(self, level: int, reset_score: bool = False) -> None:
        """Configure board, bubble colors, frost armor, moves, and target quota for a level."""
        self.level = max(1, min(MAX_LEVEL, level))
        self.level_spec = get_level_spec(self.level)
        # Scale frosted count proportionally so small grids (e.g. 5x5, 6x6) stay balanced
        max_frosted = int(self.grid_size * self.grid_size * 0.30)
        scaled_frosted = min(self.level_spec.initial_frosted, max_frosted)
        self.board.configure_level(
            num_types=self.level_spec.num_colors,
            initial_frosted=scaled_frosted,
            frosted_spawn_chance=self.level_spec.frosted_spawn_chance,
        )
        if self.renderer is not None:
            self.renderer.set_grid_size(self.grid_size)
        self.anims.clear_all()
        self.powerup_detector.cooldown_seconds = self.level_spec.powerup_cooldown
        self.powerup_detector.reset()

        if reset_score:
            self.score = 0
        self.bubbles_burst = 0
        self.moves_left = self.level_spec.moves
        self.combo = 0
        self.level_bonus = 0
        self._level_clear_timer = 0.0
        self.phase = "IDLE"
        self.grabbed_cell = None
        self.selected_cell = None
        self.drag_origin = None
        self.hint_cells = None
        self._pending_swap_anchors.clear()
        self._pending_color_bomb_cells.clear()

    def reset_game(self) -> None:
        self._setup_level(1, reset_score=True)
        self.mode = "PLAYING"

    def advance_next_level(self) -> None:
        if self.level < MAX_LEVEL:
            self._setup_level(self.level + 1, reset_score=False)
            self.mode = "PLAYING"
        else:
            self.mode = "VICTORY"

    def attempt_swap(self, pos_a: tuple[int, int], pos_b: tuple[int, int]) -> bool:
        """Initiate an animated bubble swap between two adjacent cells."""
        if self.mode != "PLAYING" or self.phase != "IDLE":
            return False
        if not self.board.can_swap(pos_a, pos_b):
            return False

        r1, c1 = pos_a
        r2, c2 = pos_b
        gem_a = self.board.grid[r1][c1]
        gem_b = self.board.grid[r2][c2]
        assert gem_a is not None and gem_b is not None

        outcome = self.board.try_swap(pos_a, pos_b)
        self.hint_cells = None
        self.selected_cell = None
        self.grabbed_cell = None

        if outcome.valid:
            self.moves_left = max(0, self.moves_left - 1)
            self.combo = 0
            self._pending_swap_anchors = {pos_a, pos_b}
            self._pending_color_bomb_cells = set(outcome.color_bomb_cells)
            self.anims.swap = SwapAnim(
                pos_a=pos_a,
                pos_b=pos_b,
                gem_a=gem_a,
                gem_b=gem_b,
                duration=self.cfg.swap_duration,
                revert=False,
            )
            self.phase = "SWAPPING"
            return True

        self.anims.swap = SwapAnim(
            pos_a=pos_a,
            pos_b=pos_b,
            gem_a=gem_a,
            gem_b=gem_b,
            duration=self.cfg.swap_duration * 1.25,
            revert=True,
        )
        if self.renderer is not None:
            cx, cy = self.renderer.cell_center(pos_a[0], pos_a[1])
            self.anims.spawn_text("NO MATCH", cx, cy - 16, (255, 130, 145))
        self.phase = "SWAPPING"
        self._pending_swap_anchors.clear()
        self._pending_color_bomb_cells.clear()
        return False

    def activate_powerup(self, label: str) -> bool:
        """Execute a triggered ML power-up (`fist_bomb`, `peace_shuffle`, `rock_clear`)."""
        if self.mode != "PLAYING" or self.phase != "IDLE":
            return False

        assert self.renderer is not None
        name, _, col = POWERUP_DISPLAY[label]

        if label == "peace_shuffle":
            self.board.trigger_peace_shuffle()
            cx, cy = self.renderer.board_rect.center
            self.anims.spawn_shockwave(cx, cy, 280.0, col)
            self.anims.spawn_text(f"{name.upper()}!", cx, cy - 20, col)
            self.hint_cells = None
            return True

        if label == "three_bomb":
            target = self.hovered_cell or (self.board.rows // 2, self.board.cols // 2)
            res = self.board.trigger_fist_bomb(target[0], target[1])
            cx, cy = self.renderer.cell_center(target[0], target[1])
            self.anims.spawn_shockwave(cx, cy, self.renderer.cell_size * 2.3, col)
            self.anims.spawn_text(f"{name.upper()} +{res.score_gained}", cx, cy - 24, col)
            self._begin_clear_animation(res)
            return True

        if label == "rock_clear":
            pref_kind = None
            if self.hovered_cell is not None:
                g = self.board.grid[self.hovered_cell[0]][self.hovered_cell[1]]
                if g is not None:
                    pref_kind = g.kind
            res = self.board.trigger_rock_clear(preferred_kind=pref_kind)
            cx, cy = self.renderer.board_rect.center
            self.anims.spawn_shockwave(cx, cy, 320.0, col)
            self.anims.spawn_text(f"{name.upper()} +{res.score_gained}", cx, cy - 24, col)
            self._begin_clear_animation(res)
            return True

        return False

    def _begin_clear_animation(self, resolution) -> None:
        self.score += resolution.score_gained
        self.high_score = max(self.high_score, self.score)
        self.bubbles_burst += len(resolution.cleared_cells)

        assert self.renderer is not None
        base_r = self.renderer.cell_size * 0.36

        # Full bubble burst animation: swell, pop ring, flying droplets, disappear!
        for (r, c), gem in resolution.cleared_cells.items():
            self.anims.clears.append(
                ClearAnim(row=r, col=c, gem=gem, duration=self.cfg.clear_duration)
            )
            cx, cy = self.renderer.cell_center(r, c)
            self.anims.spawn_bubble_pop(
                cx,
                cy,
                GEM_COLORS[gem.kind % len(GEM_COLORS)],
                base_radius=base_r,
                count=14,
            )

        # Frosted ice crack animation for 2-hit bubbles that lost their frost shell
        for (r, c), _gem in resolution.cracked_cells.items():
            cx, cy = self.renderer.cell_center(r, c)
            self.anims.spawn_bubble_pop(
                cx,
                cy,
                (195, 240, 255),
                base_radius=base_r * 0.85,
                count=8,
            )

        affected = list(resolution.cleared_cells.keys()) + list(resolution.cracked_cells.keys())
        if affected:
            avg_r = sum(r for r, _ in affected) / len(affected)
            avg_c = sum(c for _, c in affected) / len(affected)
            cx, cy = self.renderer.cell_center(avg_r, avg_c)
            label = (
                f"POP +{resolution.score_gained} ({resolution.combo}x)"
                if resolution.combo > 1
                else f"+{resolution.score_gained}"
            )
            self.anims.spawn_text(label, cx, cy - 10, (255, 244, 150))

        self.phase = "CLEARING"

    def _check_level_outcome(self) -> None:
        """Check whether the player cleared the level quota or ran out of moves."""
        if self.bubbles_burst >= self.level_spec.target_bubbles:
            self.level_bonus = self.moves_left * 50
            self.score += self.level_bonus
            self.high_score = max(self.high_score, self.score)
            if self.renderer is not None:
                cx, cy = self.renderer.board_rect.center
                self.anims.spawn_shockwave(cx, cy, 340.0, (74, 236, 136))
                self.anims.spawn_bubble_pop(cx, cy, (255, 210, 66), base_radius=40.0, count=24)

            if self.level >= MAX_LEVEL:
                self.mode = "VICTORY"
            else:
                self.mode = "LEVEL_CLEAR"
                self._level_clear_timer = self.cfg.level_clear_delay
            return

        if self.moves_left <= 0:
            self.mode = "GAME_OVER"

    def _advance_board_phase(self) -> None:
        """Step the board animation FSM once blocking animations complete."""
        if self.anims.is_blocking:
            return

        if self.phase == "SWAPPING":
            if self._pending_color_bomb_cells:
                self.combo = 1
                res = self.board.clear_explicit_cells(
                    self._pending_color_bomb_cells, combo=1, pierce_armor=True
                )
                self._pending_color_bomb_cells.clear()
                self._pending_swap_anchors.clear()
                self._begin_clear_animation(res)
                return

            if self._pending_swap_anchors:
                self.combo = 1
                res = self.board.resolve_matches(
                    combo=self.combo, preferred_anchors=self._pending_swap_anchors
                )
                self._pending_swap_anchors.clear()
                if res is not None:
                    self._begin_clear_animation(res)
                    return

            self.phase = "IDLE"

        elif self.phase == "CLEARING":
            fall_moves = self.board.apply_gravity_and_refill()
            if fall_moves:
                for mv in fall_moves:
                    self.anims.falls.append(
                        FallAnim(
                            col=mv.col,
                            from_row=float(mv.from_row),
                            to_row=mv.to_row,
                            gem=mv.gem,
                            duration=self.cfg.fall_duration,
                        )
                    )
                self.phase = "FALLING"
            else:
                self.phase = "IDLE"
                self._check_level_outcome()

        elif self.phase == "FALLING":
            self.combo += 1
            res = self.board.resolve_matches(combo=self.combo)
            if res is not None:
                self._begin_clear_animation(res)
            else:
                self.phase = "IDLE"
                if not self.board.has_valid_moves():
                    self.board.trigger_peace_shuffle()
                    if self.renderer is not None:
                        cx, cy = self.renderer.board_rect.center
                        self.anims.spawn_text("AUTO-SHUFFLE!", cx, cy, (74, 232, 132))
                self._check_level_outcome()

    def run(self, max_frames: int | None = None) -> None:
        """Start the Pygame window, webcam thread, and main real-time loop."""
        pygame.init()
        screen = pygame.display.set_mode((self.cfg.window_width, self.cfg.window_height))
        pygame.display.set_caption(self.cfg.window_title)
        clock = pygame.time.Clock()
        self.renderer = GameRenderer(self.cfg)
        self.renderer.set_grid_size(self.grid_size)

        if self.use_camera:
            self.tracker.start()
        else:
            self.tracker.status_message = "Camera disabled (--no-camera)"

        running = True
        frame_count = 0
        try:
            while running:
                dt = min(0.05, clock.tick(self.cfg.target_fps) / 1000.0)
                now = time.monotonic()

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        running = self._handle_key(event.key, now)
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        self._handle_mouse_down(event.pos)
                    elif event.type == pygame.MOUSEMOTION:
                        self._handle_mouse_motion(event.pos)
                    elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                        self._handle_mouse_up(event.pos)

                # Continuous auto-progression between cleared levels
                if self.mode == "LEVEL_CLEAR":
                    self._level_clear_timer -= dt
                    if self._level_clear_timer <= 0.0:
                        self.advance_next_level()

                hand_frame = (
                    self.tracker.get_latest()
                    if self.tracker.available
                    else HandFrame(rgb_frame=None, landmarks=None)
                )
                # Only step the FSM & ML detector when a fresh webcam frame arrives
                if (
                    self._last_gesture_event is None
                    or hand_frame.timestamp != self._last_hand_ts
                    or not self.tracker.available
                ):
                    self._last_hand_ts = hand_frame.timestamp
                    ts = hand_frame.timestamp if hand_frame.timestamp > 0.0 else now
                    gesture_event = self.fsm.update(hand_frame.landmarks, timestamp=ts)
                    powerup_landmarks = None if gesture_event.is_locked else hand_frame.landmarks
                    powerup_pred = self.powerup_detector.update(powerup_landmarks, now=now)
                    self._last_gesture_event = gesture_event
                    self._last_powerup_pred = powerup_pred
                else:
                    # Intermediate render frame: keep current state without re-firing one-shot events
                    gesture_event = self._last_gesture_event
                    gesture_event.swipe = None
                    gesture_event.swipe_origin_norm = None
                    powerup_pred = self._last_powerup_pred
                    powerup_pred.triggered = None

                if self.mode == "PLAYING" and self.tracker.available:
                    if gesture_event.is_locked and gesture_event.anchor_norm is not None:
                        # Fist closed: stay locked on the anchored bubble position
                        self.grabbed_cell = self.renderer.norm_to_cell(gesture_event.anchor_norm)
                        self.hovered_cell = self.grabbed_cell
                    else:
                        # Hand open (not holding fist): never lock, keep shifting across bubbles
                        self.grabbed_cell = None
                        if gesture_event.cursor_norm is not None:
                            self.hovered_cell = self.renderer.norm_to_cell(gesture_event.cursor_norm)

                    if gesture_event.swipe is not None and gesture_event.swipe_origin_norm is not None:
                        origin = self.renderer.norm_to_cell(gesture_event.swipe_origin_norm)
                        if origin is not None:
                            dr, dc = gesture_event.swipe.to_delta()
                            target = (origin[0] + dr, origin[1] + dc)
                            self.attempt_swap(origin, target)
                    if powerup_pred.triggered is not None:
                        self.activate_powerup(powerup_pred.triggered)

                self.anims.update(dt)
                if self.mode == "PLAYING":
                    self._advance_board_phase()

                render_state = RenderState(
                    mode=self.mode,
                    grid_size=self.grid_size,
                    score=self.score,
                    high_score=self.high_score,
                    level_spec=self.level_spec,
                    bubbles_burst=self.bubbles_burst,
                    moves_left=self.moves_left,
                    combo=self.combo,
                    level_bonus=self.level_bonus,
                    game_fps=clock.get_fps(),
                    hovered_cell=self.hovered_cell,
                    grabbed_cell=self.grabbed_cell,
                    selected_cell=self.selected_cell,
                    hint_cells=self.hint_cells,
                    camera_available=self.tracker.available,
                    camera_status=self.tracker.status_message,
                    hand_frame=hand_frame,
                    gesture_event=gesture_event,
                    powerup_pred=powerup_pred,
                )
                self.renderer.render(screen, self.board, self.anims, self.powerup_detector, render_state)
                pygame.display.flip()

                frame_count += 1
                if max_frames is not None and frame_count >= max_frames:
                    running = False
        finally:
            self.tracker.stop()
            pygame.quit()

    def _handle_key(self, key: int, now: float) -> bool:
        if key == pygame.K_ESCAPE:
            return False
        if key == pygame.K_SPACE:
            if self.mode == "MENU":
                self.mode = "PLAYING"
            elif self.mode == "LEVEL_CLEAR":
                self.advance_next_level()
            elif self.mode in ("GAME_OVER", "VICTORY"):
                self.reset_game()
        elif key == pygame.K_r:
            self.reset_game()
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_LEFTBRACKET):
            self.set_grid_size(self.grid_size - 1)
        elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_RIGHTBRACKET):
            self.set_grid_size(self.grid_size + 1)
        elif key == pygame.K_h and self.mode == "PLAYING":
            self.hint_cells = self.board.find_hint()
        elif key == pygame.K_1 and self.powerup_detector.trigger_manual("three_bomb", now):
            self.activate_powerup("three_bomb")
        elif key == pygame.K_2 and self.powerup_detector.trigger_manual("peace_shuffle", now):
            self.activate_powerup("peace_shuffle")
        elif key == pygame.K_3 and self.powerup_detector.trigger_manual("rock_clear", now):
            self.activate_powerup("rock_clear")
        elif self.mode == "PLAYING":
            # Optional arrow-key swipe on the currently selected/hovered bubble
            arrow_deltas = {
                pygame.K_UP: (-1, 0),
                pygame.K_DOWN: (1, 0),
                pygame.K_LEFT: (0, -1),
                pygame.K_RIGHT: (0, 1),
            }
            if key in arrow_deltas:
                origin = self.selected_cell or self.hovered_cell
                if origin is not None:
                    dr, dc = arrow_deltas[key]
                    self.attempt_swap(origin, (origin[0] + dr, origin[1] + dc))
        return True

    def _handle_mouse_down(self, pos: tuple[int, int]) -> None:
        assert self.renderer is not None
        # Allow resizing the grid via [-] / [+] buttons on Menu or during play
        delta = self.renderer.hit_grid_button(pos)
        if delta != 0:
            self.set_grid_size(self.grid_size + delta)
            return

        if self.mode == "MENU":
            self.mode = "PLAYING"
            return
        if self.mode == "LEVEL_CLEAR":
            self.advance_next_level()
            return
        if self.mode in ("GAME_OVER", "VICTORY"):
            self.reset_game()
            return

        cell = self.renderer.screen_to_cell(*pos)
        if cell is None:
            self.selected_cell = None
            return
        self.drag_origin = cell
        if self.selected_cell is None:
            self.selected_cell = cell
        elif self.selected_cell == cell:
            self.selected_cell = None
        elif self.board.can_swap(self.selected_cell, cell):
            self.attempt_swap(self.selected_cell, cell)
        else:
            self.selected_cell = cell

    def _handle_mouse_motion(self, pos: tuple[int, int]) -> None:
        assert self.renderer is not None
        cell = self.renderer.screen_to_cell(*pos)
        if not self.tracker.available:
            self.hovered_cell = cell
        if self.drag_origin is not None and cell is not None and cell != self.drag_origin:
            if self.board.can_swap(self.drag_origin, cell):
                self.attempt_swap(self.drag_origin, cell)
                self.drag_origin = None

    def _handle_mouse_up(self, _pos: tuple[int, int]) -> None:
        self.drag_origin = None


def main() -> None:
    parser = argparse.ArgumentParser(description="GestureCrush — Real-Time CV Bubble Match-3 Game")
    parser.add_argument("--no-camera", action="store_true", help="Disable webcam and use mouse/keyboard")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Trained classifier path")
    parser.add_argument(
        "--grid-size",
        type=int,
        default=DEFAULT_GRID_SIZE,
        help=f"Grid dimensions NxN ({MIN_GRID_SIZE}..{MAX_GRID_SIZE}, default: {DEFAULT_GRID_SIZE})",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for board generation")
    args = parser.parse_args()

    size = max(MIN_GRID_SIZE, min(MAX_GRID_SIZE, args.grid_size))
    cfg = GameConfig(camera_index=args.camera, grid_rows=size, grid_cols=size)
    app = GestureCrushApp(cfg=cfg, use_camera=not args.no_camera, model_path=args.model, seed=args.seed)
    app.run()


if __name__ == "__main__":
    main()
