"""Neon-glass Pygame renderer for glossy bubbles, pop effects, HUD, and live webcam PiP."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
import pygame

from ..config import (
    GEM_COLORS,
    MAX_GRID_SIZE,
    MAX_LEVEL,
    MIN_GRID_SIZE,
    POWERUP_DISPLAY,
    GameConfig,
    LevelSpec,
)
from ..game import AnimationManager, Gem, Match3Board, SpecialType
from ..ml import PowerUpDetector, PowerUpPrediction
from ..vision import GestureEvent, GestureState, HandFrame, SwipeDirection, draw_hand_overlay

# Theme palette
BG_COLOR = (12, 16, 28)
PANEL_BG = (21, 28, 46)
PANEL_BORDER = (46, 61, 96)
CELL_DARK = (22, 30, 50)
CELL_LIGHT = (27, 37, 60)
TEXT_PRIMARY = (240, 245, 255)
TEXT_MUTED = (148, 164, 198)
ACCENT_CYAN = (64, 214, 255)
ACCENT_GOLD = (255, 210, 66)
ACCENT_GREEN = (74, 236, 136)
ACCENT_RED = (255, 86, 114)
FROST_COLOR = (195, 240, 255)


@dataclass
class RenderState:
    """Snapshot of game, level, vision, and ML state passed to the renderer each frame."""

    mode: str  # "MENU", "PLAYING", "LEVEL_CLEAR", "VICTORY", "GAME_OVER"
    grid_size: int
    score: int
    high_score: int
    level_spec: LevelSpec
    bubbles_burst: int
    moves_left: int
    combo: int
    level_bonus: int
    game_fps: float
    hovered_cell: tuple[int, int] | None
    grabbed_cell: tuple[int, int] | None
    selected_cell: tuple[int, int] | None
    hint_cells: tuple[tuple[int, int], tuple[int, int]] | None
    camera_available: bool
    camera_status: str
    hand_frame: HandFrame
    gesture_event: GestureEvent
    powerup_pred: PowerUpPrediction


class GameRenderer:
    """Renders the 8x8 bubble board, burst effects, webcam PiP, and 10-level HUD."""

    def __init__(self, cfg: GameConfig) -> None:
        self.cfg = cfg
        pygame.font.init()
        self.font_title = pygame.font.SysFont("dejavusans", 38, bold=True)
        self.font_h1 = pygame.font.SysFont("dejavusans", 24, bold=True)
        self.font_h2 = pygame.font.SysFont("dejavusans", 17, bold=True)
        self.font_body = pygame.font.SysFont("dejavusans", 15)
        self.font_small = pygame.font.SysFont("dejavusans", 13)

        self.grid_rows = cfg.grid_rows
        self.grid_cols = cfg.grid_cols
        self.cell_size = cfg.board_pixel_size // max(1, self.grid_cols)
        self.board_origin_x = cfg.board_origin_x
        self.board_origin_y = cfg.board_origin_y
        self.board_rect = pygame.Rect(
            cfg.board_origin_x,
            cfg.board_origin_y,
            cfg.board_pixel_size,
            cfg.board_pixel_size,
        )
        self.right_x = self.board_rect.right + 32
        self.right_w = cfg.window_width - self.right_x - 32
        self.pip_rect = pygame.Rect(self.right_x, cfg.board_origin_y, self.right_w, 240)

        # Clickable Grid Size [- / +] control rects in top header
        ctrl_x = self.board_rect.right - 208
        self.grid_ctrl_rect = pygame.Rect(ctrl_x, 28, 208, 34)
        self.grid_dec_rect = pygame.Rect(ctrl_x + 76, 32, 28, 26)
        self.grid_inc_rect = pygame.Rect(ctrl_x + 172, 32, 28, 26)
        self.set_grid_size(cfg.grid_rows)

    def set_grid_size(self, size: int) -> None:
        """Dynamically recompute cell size and centered board origin for an NxN grid."""
        self.grid_rows = size
        self.grid_cols = size
        self.cell_size = self.cfg.board_pixel_size // max(1, size)
        actual_px = self.cell_size * size
        pad = (self.cfg.board_pixel_size - actual_px) // 2
        self.board_origin_x = self.cfg.board_origin_x + pad
        self.board_origin_y = self.cfg.board_origin_y + pad

    def hit_grid_button(self, pos: tuple[int, int]) -> int:
        """Return -1 if [-] clicked, +1 if [+] clicked, or 0 otherwise."""
        if self.grid_dec_rect.collidepoint(pos):
            return -1
        if self.grid_inc_rect.collidepoint(pos):
            return 1
        return 0

    def cell_center(self, row: float, col: float) -> tuple[float, float]:
        cs = self.cell_size
        return (
            self.board_origin_x + (col + 0.5) * cs,
            self.board_origin_y + (row + 0.5) * cs,
        )

    def screen_to_cell(self, x: int, y: int) -> tuple[int, int] | None:
        col = (x - self.board_origin_x) // self.cell_size
        row = (y - self.board_origin_y) // self.cell_size
        if 0 <= row < self.grid_rows and 0 <= col < self.grid_cols:
            return (int(row), int(col))
        return None

    def norm_to_cell(self, norm_xy: tuple[float, float] | None) -> tuple[int, int] | None:
        """Map normalized webcam hand coordinates `[0, 1] x [0, 1]` to an NxN board cell."""
        if norm_xy is None:
            return None
        nx = max(0.0, min(0.9999, (norm_xy[0] - 0.12) / 0.76))
        ny = max(0.0, min(0.9999, (norm_xy[1] - 0.12) / 0.76))
        col = int(nx * self.grid_cols)
        row = int(ny * self.grid_rows)
        return (row, col)

    def render(
        self,
        surface: pygame.Surface,
        board: Match3Board,
        anims: AnimationManager,
        detector: PowerUpDetector,
        state: RenderState,
    ) -> None:
        surface.fill(BG_COLOR)
        now = time.monotonic()

        self._draw_header(surface, state)
        self._draw_board(surface, board, anims, state, now)
        self._draw_pip(surface, state)
        self._draw_hud(surface, state, detector, now)
        self._draw_effects(surface, anims)

        if state.mode == "MENU":
            self._draw_overlay(
                surface,
                title="GESTURE CRUSH",
                subtitle=f"10-Level Touchless Bubble Match-3  •  Grid: {state.grid_size}x{state.grid_size}",
                lines=[
                    "1. Open Hand: move around — cursor shifts freely across bubbles without locking.",
                    "2. Close Fingers Into a FIST: locks onto that bubble position!",
                    "3. Hold FIST & Swipe UP / DOWN / LEFT / RIGHT: bursts matching adjacent bubbles!",
                    "4. Grid Size: click [-] / [+] above or press - / + keys (5x5 to 10x10).",
                ],
                cta="Press SPACE or Click to Start Level 1",
                accent=ACCENT_CYAN,
            )
            # Re-draw Grid Size selector on top of menu dim so it stays clickable & crisp
            self._draw_grid_selector(surface, state.grid_size)
        elif state.mode == "LEVEL_CLEAR":
            lvl = state.level_spec
            self._draw_overlay(
                surface,
                title=f"LEVEL {lvl.level} CLEARED!",
                subtitle=f"{lvl.name} Complete  •  Move Bonus: +{state.level_bonus:,}",
                lines=[
                    f"Bubbles Burst: {state.bubbles_burst} / {lvl.target_bubbles}   |   Score: {state.score:,}",
                    f"Advancing to Level {lvl.level + 1} / {MAX_LEVEL}...",
                ],
                cta="Press SPACE or Click for Next Level",
                accent=ACCENT_GREEN,
            )
        elif state.mode == "VICTORY":
            self._draw_overlay(
                surface,
                title="ALL 10 LEVELS CLEARED!",
                subtitle=f"Champion Score: {state.score:,}   |   Best: {state.high_score:,}",
                lines=[
                    "You mastered every level from Warm-Up Pop to Master Finale!",
                    "Ready for another run to push your high score even higher?",
                ],
                cta="Press R or Click to Play Again",
                accent=ACCENT_GOLD,
            )
        elif state.mode == "GAME_OVER":
            lvl = state.level_spec
            self._draw_overlay(
                surface,
                title="OUT OF MOVES",
                subtitle=f"Level {lvl.level} ({lvl.name})  •  Score: {state.score:,}",
                lines=[
                    f"Bubbles Burst: {state.bubbles_burst} / {lvl.target_bubbles}   |   Best: {state.high_score:,}",
                    "Tip: Use 3-Finger Bomb (1), Peace Shuffle (2), or Rock Clear (3) on tough frosted grids!",
                ],
                cta="Press R or Click to Retry Campaign",
                accent=ACCENT_RED,
            )

    def _draw_header(self, surface: pygame.Surface, state: RenderState) -> None:
        title = self.font_h1.render("GESTURE CRUSH", True, TEXT_PRIMARY)
        surface.blit(title, (self.cfg.board_origin_x, 24))

        lvl = state.level_spec
        sub = self.font_small.render(
            f"Level {lvl.level}/{MAX_LEVEL}: {lvl.name}  •  {lvl.num_colors} Colors"
            + ("  •  Frosted 2-Hit Bubbles Active" if lvl.initial_frosted > 0 else "  •  Easy Warm-Up"),
            True,
            TEXT_MUTED,
        )
        surface.blit(sub, (self.cfg.board_origin_x, 56))
        self._draw_grid_selector(surface, state.grid_size)

        cam_fps = state.hand_frame.camera_fps if state.camera_available else 0.0
        badge_text = (
            f"GAME {state.game_fps:4.1f} FPS  |  CAM {cam_fps:4.1f} FPS"
            if state.camera_available
            else f"GAME {state.game_fps:4.1f} FPS  |  MOUSE / KEYBOARD"
        )
        badge_surf = self.font_small.render(badge_text, True, ACCENT_CYAN)
        bx = self.cfg.window_width - badge_surf.get_width() - 32
        pygame.draw.rect(
            surface,
            PANEL_BG,
            (bx - 12, 30, badge_surf.get_width() + 24, 30),
            border_radius=8,
        )
        pygame.draw.rect(
            surface,
            PANEL_BORDER,
            (bx - 12, 30, badge_surf.get_width() + 24, 30),
            width=1,
            border_radius=8,
        )
        surface.blit(badge_surf, (bx, 37))

    def _draw_grid_selector(self, surface: pygame.Surface, grid_size: int) -> None:
        """Draw the interactive `GRID [-] NxN [+]` selector widget."""
        pygame.draw.rect(surface, PANEL_BG, self.grid_ctrl_rect, border_radius=9)
        pygame.draw.rect(surface, PANEL_BORDER, self.grid_ctrl_rect, width=1, border_radius=9)

        lbl = self.font_small.render("GRID", True, TEXT_MUTED)
        surface.blit(lbl, (self.grid_ctrl_rect.x + 14, self.grid_ctrl_rect.y + 9))

        can_dec = grid_size > MIN_GRID_SIZE
        can_inc = grid_size < MAX_GRID_SIZE

        pygame.draw.rect(
            surface,
            CELL_LIGHT if can_dec else CELL_DARK,
            self.grid_dec_rect,
            border_radius=6,
        )
        pygame.draw.rect(
            surface,
            ACCENT_CYAN if can_dec else PANEL_BORDER,
            self.grid_dec_rect,
            width=1,
            border_radius=6,
        )
        minus = self.font_h2.render("-", True, TEXT_PRIMARY if can_dec else TEXT_MUTED)
        surface.blit(
            minus,
            (
                self.grid_dec_rect.centerx - minus.get_width() // 2,
                self.grid_dec_rect.centery - minus.get_height() // 2 - 1,
            ),
        )

        val = self.font_h2.render(f"{grid_size}x{grid_size}", True, ACCENT_GOLD)
        mid_x = (self.grid_dec_rect.right + self.grid_inc_rect.left) // 2
        surface.blit(val, (mid_x - val.get_width() // 2, self.grid_ctrl_rect.y + 6))

        pygame.draw.rect(
            surface,
            CELL_LIGHT if can_inc else CELL_DARK,
            self.grid_inc_rect,
            border_radius=6,
        )
        pygame.draw.rect(
            surface,
            ACCENT_CYAN if can_inc else PANEL_BORDER,
            self.grid_inc_rect,
            width=1,
            border_radius=6,
        )
        plus = self.font_h2.render("+", True, TEXT_PRIMARY if can_inc else TEXT_MUTED)
        surface.blit(
            plus,
            (
                self.grid_inc_rect.centerx - plus.get_width() // 2,
                self.grid_inc_rect.centery - plus.get_height() // 2 - 1,
            ),
        )

    def _draw_board(
        self,
        surface: pygame.Surface,
        board: Match3Board,
        anims: AnimationManager,
        state: RenderState,
        now: float,
    ) -> None:
        outer = self.board_rect.inflate(16, 16)
        pygame.draw.rect(surface, PANEL_BG, outer, border_radius=16)
        pygame.draw.rect(surface, PANEL_BORDER, outer, width=2, border_radius=16)

        cs = self.cell_size
        for r in range(board.rows):
            for c in range(board.cols):
                rect = pygame.Rect(
                    self.board_origin_x + c * cs,
                    self.board_origin_y + r * cs,
                    cs,
                    cs,
                )
                color = CELL_LIGHT if (r + c) % 2 == 0 else CELL_DARK
                pygame.draw.rect(surface, color, rect, border_radius=10)

        if state.hint_cells is not None:
            pulse = int(145 + 105 * math.sin(now * 6.5))
            for r, c in state.hint_cells:
                rect = pygame.Rect(
                    self.board_origin_x + c * cs + 2,
                    self.board_origin_y + r * cs + 2,
                    cs - 4,
                    cs - 4,
                )
                pygame.draw.rect(surface, (pulse, 245, 165), rect, width=3, border_radius=12)

        if state.hovered_cell is not None:
            r, c = state.hovered_cell
            rect = pygame.Rect(
                self.board_origin_x + c * cs + 2,
                self.board_origin_y + r * cs + 2,
                cs - 4,
                cs - 4,
            )
            border_col = ACCENT_GOLD if state.gesture_event.is_locked else ACCENT_CYAN
            pygame.draw.rect(surface, border_col, rect, width=3, border_radius=12)

        active_cell = state.grabbed_cell or state.selected_cell
        if active_cell is not None:
            r, c = active_cell
            rect = pygame.Rect(
                self.board_origin_x + c * cs + 3,
                self.board_origin_y + r * cs + 3,
                cs - 6,
                cs - 6,
            )
            pygame.draw.rect(surface, ACCENT_GOLD, rect, width=4, border_radius=12)
            if state.grabbed_cell is not None:
                tag = self.font_small.render("LOCK", True, (15, 20, 32))
                tag_bg = pygame.Rect(rect.centerx - 22, rect.y - 10, 44, 16)
                pygame.draw.rect(surface, ACCENT_GOLD, tag_bg, border_radius=5)
                surface.blit(tag, (tag_bg.x + 5, tag_bg.y))

        animated_cells: set[tuple[int, int]] = set()
        if anims.swap is not None:
            animated_cells.add(anims.swap.pos_a)
            animated_cells.add(anims.swap.pos_b)
        for fa in anims.falls:
            animated_cells.add((fa.to_row, fa.col))

        prev_clip = surface.get_clip()
        surface.set_clip(self.board_rect)

        for r in range(board.rows):
            for c in range(board.cols):
                if (r, c) in animated_cells:
                    continue
                gem = board.grid[r][c]
                if gem is not None:
                    cx, cy = self.cell_center(r, c)
                    # Subtle buoyant float for each bubble
                    bob = math.sin(now * 2.4 + gem.gem_id * 0.7) * 1.6
                    is_grabbed = active_cell == (r, c)
                    self._draw_bubble(
                        surface,
                        gem,
                        cx,
                        cy + bob,
                        scale=1.08 if is_grabbed else 1.0,
                        now=now,
                    )

        for ca in anims.clears:
            cx, cy = self.cell_center(ca.row, ca.col)
            self._draw_bubble(
                surface,
                ca.gem,
                cx,
                cy,
                scale=ca.scale,
                now=now,
                flash=ca.burst_flash,
            )

        for fa in anims.falls:
            cx, cy = self.cell_center(fa.current_row, fa.col)
            self._draw_bubble(surface, fa.gem, cx, cy, scale=1.0, now=now)

        if anims.swap is not None:
            p = anims.swap.progress
            r1, c1 = anims.swap.pos_a
            r2, c2 = anims.swap.pos_b
            ax, ay = self.cell_center(r1 + (r2 - r1) * p, c1 + (c2 - c1) * p)
            bx, by = self.cell_center(r2 + (r1 - r2) * p, c2 + (c1 - c2) * p)
            self._draw_bubble(surface, anims.swap.gem_a, ax, ay, scale=1.08, now=now)
            self._draw_bubble(surface, anims.swap.gem_b, bx, by, scale=1.08, now=now)

        surface.set_clip(prev_clip)

        # Draw live directional swipe guide arrow when a bubble is pinched & pulled
        if state.grabbed_cell is not None and state.gesture_event.preview_direction is not None:
            self._draw_swipe_guide(
                surface,
                state.grabbed_cell,
                state.gesture_event.preview_direction,
            )

    def _draw_swipe_guide(
        self,
        surface: pygame.Surface,
        origin: tuple[int, int],
        direction: SwipeDirection,
    ) -> None:
        dr, dc = direction.to_delta()
        target = (origin[0] + dr, origin[1] + dc)
        if not (0 <= target[0] < self.grid_rows and 0 <= target[1] < self.grid_cols):
            return
        ox, oy = self.cell_center(origin[0], origin[1])
        tx, ty = self.cell_center(target[0], target[1])

        pygame.draw.line(surface, ACCENT_GOLD, (int(ox), int(oy)), (int(tx), int(ty)), 5)
        ang = math.atan2(ty - oy, tx - ox)
        head_len = 16
        p1 = (tx - head_len * math.cos(ang - 0.55), ty - head_len * math.sin(ang - 0.55))
        p2 = (tx - head_len * math.cos(ang + 0.55), ty - head_len * math.sin(ang + 0.55))
        pygame.draw.polygon(surface, ACCENT_GOLD, [(tx, ty), p1, p2])

    def _draw_bubble(
        self,
        surface: pygame.Surface,
        gem: Gem,
        cx: float,
        cy: float,
        scale: float,
        now: float,
        flash: float = 0.0,
    ) -> None:
        if scale <= 0.04:
            return
        r = max(4.0, (self.cell_size * 0.37) * scale)
        color = GEM_COLORS[gem.kind % len(GEM_COLORS)]

        if flash > 0.0:
            color = tuple(min(255, int(c + (255 - c) * flash)) for c in color)

        deep = tuple(max(0, int(c * 0.48)) for c in color)
        mid = tuple(max(0, int(c * 0.78)) for c in color)
        bright = tuple(min(255, int(c * 1.28 + 45)) for c in color)

        if gem.special == SpecialType.COLOR_BOMB:
            pulse = 1.0 + 0.08 * math.sin(now * 8.0)
            pr = int(r * pulse)
            pygame.draw.circle(surface, (240, 248, 255), (int(cx), int(cy)), pr + 2)
            pygame.draw.circle(surface, (28, 34, 54), (int(cx), int(cy)), pr)
            for idx, col in enumerate(GEM_COLORS):
                ang = now * 3.2 + idx * (math.tau / len(GEM_COLORS))
                px = int(cx + math.cos(ang) * pr * 0.52)
                py = int(cy + math.sin(ang) * pr * 0.52)
                pygame.draw.circle(surface, col, (px, py), max(4, int(pr * 0.32)))
            pygame.draw.circle(surface, (255, 255, 255), (int(cx), int(cy)), max(4, int(pr * 0.24)))
            return

        # Glossy 3D spherical bubble layers
        pygame.draw.circle(surface, deep, (int(cx), int(cy + 2)), int(r))
        pygame.draw.circle(surface, mid, (int(cx), int(cy)), int(r * 0.94))
        pygame.draw.circle(
            surface,
            color,
            (int(cx - r * 0.08), int(cy - r * 0.08)),
            int(r * 0.80),
        )
        # Rim iridescence
        pygame.draw.circle(surface, bright, (int(cx), int(cy)), int(r), width=2)

        # Specular glossy bubble highlights (top-left sheen + tiny secondary dot)
        pygame.draw.ellipse(
            surface,
            (255, 255, 255),
            (int(cx - r * 0.56), int(cy - r * 0.62), max(5, int(r * 0.44)), max(4, int(r * 0.28))),
        )
        pygame.draw.circle(
            surface,
            bright,
            (int(cx + r * 0.36), int(cy + r * 0.38)),
            max(2, int(r * 0.14)),
        )

        # Subtle inner symbol for instant colorblind-friendly recognition
        ir = r * 0.26
        kind = gem.kind % 6
        sym_col = tuple(min(255, int(c * 1.4 + 60)) for c in color)
        if kind == 0:  # Inner ring
            pygame.draw.circle(surface, sym_col, (int(cx), int(cy)), max(3, int(ir)), width=2)
        elif kind == 1:  # Diamond
            pts = [(cx, cy - ir), (cx + ir, cy), (cx, cy + ir), (cx - ir, cy)]
            pygame.draw.polygon(surface, sym_col, pts, width=2)
        elif kind == 2:  # Triangle
            pts = [(cx, cy - ir), (cx + ir, cy + ir * 0.8), (cx - ir, cy + ir * 0.8)]
            pygame.draw.polygon(surface, sym_col, pts, width=2)
        elif kind == 3:  # Plus star
            pygame.draw.line(surface, sym_col, (cx - ir, cy), (cx + ir, cy), 2)
            pygame.draw.line(surface, sym_col, (cx, cy - ir), (cx, cy + ir), 2)
        elif kind == 4:  # Square
            pygame.draw.rect(surface, sym_col, (cx - ir * 0.8, cy - ir * 0.8, ir * 1.6, ir * 1.6), width=2)
        else:  # Solid core dot
            pygame.draw.circle(surface, sym_col, (int(cx), int(cy)), max(3, int(ir * 0.65)))

        # Special row/col blast energy streaks
        if gem.special == SpecialType.ROW_BLAST:
            pygame.draw.line(surface, (255, 255, 255), (cx - r * 0.95, cy), (cx + r * 0.95, cy), 4)
            pygame.draw.circle(surface, ACCENT_GOLD, (int(cx - r * 0.82), int(cy)), 4)
            pygame.draw.circle(surface, ACCENT_GOLD, (int(cx + r * 0.82), int(cy)), 4)
        elif gem.special == SpecialType.COL_BLAST:
            pygame.draw.line(surface, (255, 255, 255), (cx, cy - r * 0.95), (cx, cy + r * 0.95), 4)
            pygame.draw.circle(surface, ACCENT_GOLD, (int(cx), int(cy - r * 0.82)), 4)
            pygame.draw.circle(surface, ACCENT_GOLD, (int(cx), int(cy + r * 0.82)), 4)

        # Frosted 2-hit ice shell overlay (Levels 3-10)
        if gem.armor > 0:
            pygame.draw.circle(surface, FROST_COLOR, (int(cx), int(cy)), int(r + 2), width=4)
            for i in range(6):
                ang = i * (math.tau / 6) + 0.25
                sx = cx + math.cos(ang) * (r * 0.72)
                sy = cy + math.sin(ang) * (r * 0.72)
                ex = cx + math.cos(ang) * (r * 1.06)
                ey = cy + math.sin(ang) * (r * 1.06)
                pygame.draw.line(surface, (235, 250, 255), (sx, sy), (ex, ey), 2)

    def _draw_pip(self, surface: pygame.Surface, state: RenderState) -> None:
        pygame.draw.rect(surface, PANEL_BG, self.pip_rect, border_radius=14)
        pygame.draw.rect(surface, PANEL_BORDER, self.pip_rect, width=2, border_radius=14)

        if state.camera_available and state.hand_frame.rgb_frame is not None:
            annotated = draw_hand_overlay(
                state.hand_frame.rgb_frame,
                state.hand_frame.landmarks,
                is_locked=state.gesture_event.is_locked,
                anchor_norm=state.gesture_event.anchor_norm,
                cursor_norm=state.gesture_event.cursor_norm,
            )
            frame_surf = pygame.surfarray.make_surface(np.transpose(annotated, (1, 0, 2)))
            inner = self.pip_rect.inflate(-10, -10)
            scaled = pygame.transform.smoothscale(frame_surf, (inner.width, inner.height))
            surface.blit(scaled, inner.topleft)

            st = state.gesture_event.state
            pill_col = {
                GestureState.IDLE: TEXT_MUTED,
                GestureState.HOVERING: ACCENT_CYAN,
                GestureState.LOCKED: ACCENT_GOLD,
                GestureState.COOLDOWN: ACCENT_GREEN,
            }[st]
            mode_label = {
                GestureState.IDLE: "NO HAND",
                GestureState.HOVERING: "OPEN (SHIFTING)",
                GestureState.LOCKED: "FIST LOCKED",
                GestureState.COOLDOWN: "SWIPED (OPEN HAND)",
            }[st]
            hint_dir = (
                f" → {state.gesture_event.preview_direction.value}"
                if state.gesture_event.preview_direction is not None
                else ""
            )
            pill = self.font_small.render(
                f"{mode_label}{hint_dir}  |  Ext: {state.gesture_event.finger_extension:.2f}",
                True,
                pill_col,
            )
            pill_bg = pygame.Rect(inner.x + 8, inner.bottom - 28, pill.get_width() + 16, 22)
            pygame.draw.rect(surface, (10, 14, 24), pill_bg, border_radius=6)
            surface.blit(pill, (pill_bg.x + 8, pill_bg.y + 3))
        else:
            lbl = self.font_h2.render("Webcam Not Connected", True, TEXT_PRIMARY)
            surface.blit(lbl, (self.pip_rect.x + 22, self.pip_rect.y + 66))
            sub = self.font_body.render(state.camera_status, True, TEXT_MUTED)
            surface.blit(sub, (self.pip_rect.x + 22, self.pip_rect.y + 98))
            tip1 = self.font_small.render("• Drag or click two adjacent bubbles to swap", True, ACCENT_CYAN)
            tip2 = self.font_small.render("• Or select a bubble + press Arrow Keys ↑↓←→", True, ACCENT_CYAN)
            surface.blit(tip1, (self.pip_rect.x + 22, self.pip_rect.y + 140))
            surface.blit(tip2, (self.pip_rect.x + 22, self.pip_rect.y + 166))

    def _draw_hud(
        self,
        surface: pygame.Surface,
        state: RenderState,
        detector: PowerUpDetector,
        now: float,
    ) -> None:
        lvl = state.level_spec

        # Level Progress & Score Panel
        score_rect = pygame.Rect(self.right_x, self.pip_rect.bottom + 16, self.right_w, 166)
        pygame.draw.rect(surface, PANEL_BG, score_rect, border_radius=14)
        pygame.draw.rect(surface, PANEL_BORDER, score_rect, width=2, border_radius=14)

        lvl_surf = self.font_h2.render(f"LEVEL {lvl.level} / {MAX_LEVEL}", True, ACCENT_CYAN)
        moves_col = ACCENT_RED if state.moves_left <= 5 else ACCENT_GOLD
        moves_surf = self.font_h2.render(f"MOVES: {state.moves_left}", True, moves_col)
        surface.blit(lvl_surf, (score_rect.x + 18, score_rect.y + 14))
        surface.blit(moves_surf, (score_rect.right - moves_surf.get_width() - 18, score_rect.y + 14))

        sc_val = self.font_title.render(f"{state.score:,}", True, TEXT_PRIMARY)
        surface.blit(sc_val, (score_rect.x + 18, score_rect.y + 42))

        if state.combo > 1:
            combo_surf = self.font_h2.render(f"{state.combo}x COMBO!", True, ACCENT_GREEN)
            surface.blit(combo_surf, (score_rect.right - combo_surf.get_width() - 18, score_rect.y + 54))

        # Bubble-burst quota bar (level clear condition)
        quota_lbl = self.font_small.render(
            f"BUBBLES BURST: {state.bubbles_burst} / {lvl.target_bubbles}",
            True,
            ACCENT_GREEN if state.bubbles_burst >= lvl.target_bubbles else TEXT_PRIMARY,
        )
        surface.blit(quota_lbl, (score_rect.x + 18, score_rect.y + 92))

        bar_rect = pygame.Rect(score_rect.x + 18, score_rect.y + 114, score_rect.width - 36, 18)
        pygame.draw.rect(surface, CELL_DARK, bar_rect, border_radius=9)
        ratio = min(1.0, state.bubbles_burst / max(1, lvl.target_bubbles))
        if ratio > 0:
            fill_col = ACCENT_GREEN if ratio >= 0.8 else ACCENT_CYAN
            fill = pygame.Rect(bar_rect.x, bar_rect.y, int(bar_rect.width * ratio), bar_rect.height)
            pygame.draw.rect(surface, fill_col, fill, border_radius=9)

        meta = self.font_small.render(
            f"{lvl.name}   |   Best: {state.high_score:,}   |   H: Hint",
            True,
            TEXT_MUTED,
        )
        surface.blit(meta, (score_rect.x + 18, score_rect.y + 139))

        # ML Power-Ups Panel
        pu_rect = pygame.Rect(self.right_x, score_rect.bottom + 16, self.right_w, 176)
        pygame.draw.rect(surface, PANEL_BG, pu_rect, border_radius=14)
        pygame.draw.rect(surface, PANEL_BORDER, pu_rect, width=2, border_radius=14)

        pu_title = self.font_h2.render("ML POWER-UPS (Hold Sign or Keys 1-3)", True, TEXT_PRIMARY)
        surface.blit(pu_title, (pu_rect.x + 16, pu_rect.y + 12))

        keys_order = [("three_bomb", "1"), ("peace_shuffle", "2"), ("rock_clear", "3")]
        row_y = pu_rect.y + 44
        for label, hotkey in keys_order:
            name, desc, col = POWERUP_DISPLAY[label]
            ready_frac = detector.cooldown_fraction(label, now)
            rem = detector.remaining_cooldown(label, now)
            is_holding = state.powerup_pred.label == label and state.powerup_pred.hold_progress > 0

            item_rect = pygame.Rect(pu_rect.x + 14, row_y, pu_rect.width - 28, 36)
            pygame.draw.rect(surface, CELL_DARK, item_rect, border_radius=8)

            fill_w = int(item_rect.width * ready_frac)
            if fill_w > 0:
                tint = tuple(max(24, int(c * 0.28)) for c in col)
                pygame.draw.rect(
                    surface,
                    tint,
                    (item_rect.x, item_rect.y, fill_w, item_rect.height),
                    border_radius=8,
                )

            if is_holding:
                charge_w = int(item_rect.width * state.powerup_pred.hold_progress)
                pygame.draw.rect(
                    surface,
                    col,
                    (item_rect.x, item_rect.bottom - 5, charge_w, 5),
                    border_radius=3,
                )

            pygame.draw.rect(
                surface,
                col if ready_frac >= 1.0 else PANEL_BORDER,
                item_rect,
                width=1,
                border_radius=8,
            )
            txt = self.font_body.render(f"[{hotkey}] {name} — {desc}", True, TEXT_PRIMARY)
            surface.blit(txt, (item_rect.x + 10, item_rect.y + 8))

            status_str = "READY" if rem <= 0.0 else f"{rem:.1f}s"
            st_surf = self.font_small.render(
                status_str, True, ACCENT_GREEN if rem <= 0.0 else TEXT_MUTED
            )
            surface.blit(st_surf, (item_rect.right - st_surf.get_width() - 10, item_rect.y + 10))
            row_y += 42

    def _draw_effects(self, surface: pygame.Surface, anims: AnimationManager) -> None:
        # Crisp bubble-pop expansion rings
        for ring in anims.pop_rings:
            rad = int(ring.radius)
            if rad > 2:
                col = tuple(int(c * ring.alpha) for c in ring.color)
                width = max(1, int(4 * ring.alpha))
                pygame.draw.circle(surface, col, (int(ring.x), int(ring.y)), rad, width=width)

        for sw in anims.shockwaves:
            rad = int(sw.radius)
            if rad > 2:
                col = tuple(int(c * sw.alpha) for c in sw.color)
                pygame.draw.circle(surface, col, (int(sw.x), int(sw.y)), rad, width=3)

        # Bubble splash droplets
        for p in anims.particles:
            rad = max(1, int(p.radius * p.alpha))
            col = tuple(int(c * p.alpha) for c in p.color)
            pygame.draw.circle(surface, col, (int(p.x), int(p.y)), rad)
            if p.is_droplet and rad >= 3:
                pygame.draw.circle(surface, (255, 255, 255), (int(p.x - 1), int(p.y - 1)), 1)

        for ft in anims.floating_texts:
            surf = self.font_h2.render(ft.text, True, ft.color)
            surf.set_alpha(int(255 * ft.alpha))
            surface.blit(surf, (int(ft.x - surf.get_width() / 2), int(ft.y)))

    def _draw_overlay(
        self,
        surface: pygame.Surface,
        title: str,
        subtitle: str,
        lines: list[str],
        cta: str,
        accent: tuple[int, int, int] = ACCENT_CYAN,
    ) -> None:
        dim = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        dim.fill((8, 12, 22, 198))
        surface.blit(dim, (0, 0))

        card = pygame.Rect(0, 0, 720, 340)
        card.center = (self.cfg.window_width // 2, self.cfg.window_height // 2)
        pygame.draw.rect(surface, PANEL_BG, card, border_radius=20)
        pygame.draw.rect(surface, accent, card, width=2, border_radius=20)

        t_surf = self.font_title.render(title, True, TEXT_PRIMARY)
        surface.blit(t_surf, (card.centerx - t_surf.get_width() // 2, card.y + 30))

        s_surf = self.font_h2.render(subtitle, True, accent)
        surface.blit(s_surf, (card.centerx - s_surf.get_width() // 2, card.y + 84))

        y = card.y + 132
        for line in lines:
            l_surf = self.font_body.render(line, True, TEXT_MUTED)
            surface.blit(l_surf, (card.centerx - l_surf.get_width() // 2, y))
            y += 28

        cta_surf = self.font_h2.render(cta, True, ACCENT_GREEN)
        surface.blit(cta_surf, (card.centerx - cta_surf.get_width() // 2, card.bottom - 52))
