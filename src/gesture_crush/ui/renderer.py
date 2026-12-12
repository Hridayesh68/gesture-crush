"""Neon-glass Pygame renderer for the Match-3 board, HUD, and live webcam PiP."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
import pygame

from ..config import GEM_COLORS, POWERUP_DISPLAY, GameConfig
from ..game import AnimationManager, Gem, Match3Board, SpecialType
from ..ml import PowerUpDetector, PowerUpPrediction
from ..vision import GestureEvent, GestureState, HandFrame, draw_hand_overlay

# Theme palette
BG_COLOR = (13, 17, 28)
PANEL_BG = (22, 29, 46)
PANEL_BORDER = (46, 59, 92)
BOARD_BG = (17, 23, 38)
CELL_DARK = (24, 32, 52)
CELL_LIGHT = (29, 39, 62)
TEXT_PRIMARY = (238, 243, 255)
TEXT_MUTED = (146, 160, 192)
ACCENT_CYAN = (64, 212, 255)
ACCENT_GOLD = (255, 206, 68)
ACCENT_GREEN = (74, 232, 132)
ACCENT_RED = (255, 86, 112)


@dataclass
class RenderState:
    """Snapshot of game, vision, and ML state passed to the renderer each frame."""

    mode: str  # "MENU", "PLAYING", "GAME_OVER"
    score: int
    high_score: int
    level: int
    level_target: int
    moves_left: int
    combo: int
    game_fps: float
    hovered_cell: tuple[int, int] | None
    selected_cell: tuple[int, int] | None
    hint_cells: tuple[tuple[int, int], tuple[int, int]] | None
    camera_available: bool
    camera_status: str
    hand_frame: HandFrame
    gesture_event: GestureEvent
    powerup_pred: PowerUpPrediction


class GameRenderer:
    """Renders the 8x8 Match-3 board, effects, webcam PiP, and telemetry HUD."""

    def __init__(self, cfg: GameConfig) -> None:
        self.cfg = cfg
        pygame.font.init()
        self.font_title = pygame.font.SysFont("dejavusans", 40, bold=True)
        self.font_h1 = pygame.font.SysFont("dejavusans", 24, bold=True)
        self.font_h2 = pygame.font.SysFont("dejavusans", 18, bold=True)
        self.font_body = pygame.font.SysFont("dejavusans", 15)
        self.font_small = pygame.font.SysFont("dejavusans", 13)

        self.board_rect = pygame.Rect(
            cfg.board_origin_x,
            cfg.board_origin_y,
            cfg.grid_cols * cfg.cell_size,
            cfg.grid_rows * cfg.cell_size,
        )
        self.right_x = self.board_rect.right + 32
        self.right_w = cfg.window_width - self.right_x - 32
        self.pip_rect = pygame.Rect(self.right_x, cfg.board_origin_y, self.right_w, 250)

    def cell_center(self, row: float, col: float) -> tuple[float, float]:
        cs = self.cfg.cell_size
        return (
            self.cfg.board_origin_x + (col + 0.5) * cs,
            self.cfg.board_origin_y + (row + 0.5) * cs,
        )

    def screen_to_cell(self, x: int, y: int) -> tuple[int, int] | None:
        if not self.board_rect.collidepoint(x, y):
            return None
        col = (x - self.cfg.board_origin_x) // self.cfg.cell_size
        row = (y - self.cfg.board_origin_y) // self.cfg.cell_size
        if 0 <= row < self.cfg.grid_rows and 0 <= col < self.cfg.grid_cols:
            return (int(row), int(col))
        return None

    def norm_to_cell(self, norm_xy: tuple[float, float] | None) -> tuple[int, int] | None:
        """Map normalized webcam hand coordinates `[0, 1] x [0, 1]` to an 8x8 board cell."""
        if norm_xy is None:
            return None
        # Active margin [0.12..0.88] makes reaching corners effortless without over-extending
        nx = max(0.0, min(0.9999, (norm_xy[0] - 0.12) / 0.76))
        ny = max(0.0, min(0.9999, (norm_xy[1] - 0.12) / 0.76))
        col = int(nx * self.cfg.grid_cols)
        row = int(ny * self.cfg.grid_rows)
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
                subtitle="Pinch & swipe in mid-air to swap gems — hold hand signs for power-ups",
                lines=[
                    "Hand Controls: Point to aim | Pinch + Flick to swap",
                    "ML Signs: Fist (3x3 Bomb)  |  Peace (Shuffle)  |  Rock (Color Wipe)",
                    "Fallback: Mouse drag/click  |  Keys 1-3 Power-Ups  |  H Hint",
                ],
                cta="Press SPACE or Click to Play",
            )
        elif state.mode == "GAME_OVER":
            self._draw_overlay(
                surface,
                title="GAME OVER",
                subtitle=f"Final Score: {state.score:,}   |   Best: {state.high_score:,}",
                lines=[
                    f"Reached Level {state.level}",
                    "Keep chaining combos and ML power-ups to beat your high score!",
                ],
                cta="Press R or Click to Play Again",
            )

    def _draw_header(self, surface: pygame.Surface, state: RenderState) -> None:
        title = self.font_h1.render("GESTURE CRUSH", True, TEXT_PRIMARY)
        surface.blit(title, (self.cfg.board_origin_x, 26))

        sub = self.font_small.render(
            "Real-Time CV Match-3  •  MediaPipe Hands + NumPy FSM + Scikit-Learn ML",
            True,
            TEXT_MUTED,
        )
        surface.blit(sub, (self.cfg.board_origin_x, 58))

        # Top-right FPS & Mode badge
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
            (bx - 12, 32, badge_surf.get_width() + 24, 30),
            border_radius=8,
        )
        pygame.draw.rect(
            surface,
            PANEL_BORDER,
            (bx - 12, 32, badge_surf.get_width() + 24, 30),
            width=1,
            border_radius=8,
        )
        surface.blit(badge_surf, (bx, 39))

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

        cs = self.cfg.cell_size
        # Draw checkerboard cells
        for r in range(board.rows):
            for c in range(board.cols):
                rect = pygame.Rect(
                    self.cfg.board_origin_x + c * cs,
                    self.cfg.board_origin_y + r * cs,
                    cs,
                    cs,
                )
                color = CELL_LIGHT if (r + c) % 2 == 0 else CELL_DARK
                pygame.draw.rect(surface, color, rect, border_radius=8)

        # Highlight hint cells
        if state.hint_cells is not None:
            pulse = int(140 + 100 * math.sin(now * 6.0))
            for r, c in state.hint_cells:
                rect = pygame.Rect(
                    self.cfg.board_origin_x + c * cs + 2,
                    self.cfg.board_origin_y + r * cs + 2,
                    cs - 4,
                    cs - 4,
                )
                pygame.draw.rect(surface, (pulse, 240, 160), rect, width=3, border_radius=10)

        # Highlight hovered & selected cells
        if state.hovered_cell is not None:
            r, c = state.hovered_cell
            rect = pygame.Rect(
                self.cfg.board_origin_x + c * cs + 2,
                self.cfg.board_origin_y + r * cs + 2,
                cs - 4,
                cs - 4,
            )
            border_col = ACCENT_GOLD if state.gesture_event.is_pinched else ACCENT_CYAN
            pygame.draw.rect(surface, border_col, rect, width=3, border_radius=10)

        if state.selected_cell is not None:
            r, c = state.selected_cell
            rect = pygame.Rect(
                self.cfg.board_origin_x + c * cs + 3,
                self.cfg.board_origin_y + r * cs + 3,
                cs - 6,
                cs - 6,
            )
            pygame.draw.rect(surface, ACCENT_GOLD, rect, width=4, border_radius=10)

        # Determine cells currently being animated so we don't double-draw them
        animated_cells: set[tuple[int, int]] = set()
        if anims.swap is not None:
            animated_cells.add(anims.swap.pos_a)
            animated_cells.add(anims.swap.pos_b)
        for fa in anims.falls:
            animated_cells.add((fa.to_row, fa.col))

        # Clip gems inside board bounds during top-row fall-in
        prev_clip = surface.get_clip()
        surface.set_clip(self.board_rect)

        # Static gems
        for r in range(board.rows):
            for c in range(board.cols):
                if (r, c) in animated_cells:
                    continue
                gem = board.grid[r][c]
                if gem is not None:
                    cx, cy = self.cell_center(r, c)
                    self._draw_gem(surface, gem, cx, cy, scale=1.0, now=now)

        # Clearing gems (popping out)
        for ca in anims.clears:
            cx, cy = self.cell_center(ca.row, ca.col)
            self._draw_gem(surface, ca.gem, cx, cy, scale=ca.scale, now=now)

        # Falling gems
        for fa in anims.falls:
            cx, cy = self.cell_center(fa.current_row, fa.col)
            self._draw_gem(surface, fa.gem, cx, cy, scale=1.0, now=now)

        # Swapping gems
        if anims.swap is not None:
            p = anims.swap.progress
            r1, c1 = anims.swap.pos_a
            r2, c2 = anims.swap.pos_b
            ax, ay = self.cell_center(r1 + (r2 - r1) * p, c1 + (c2 - c1) * p)
            bx, by = self.cell_center(r2 + (r1 - r2) * p, c2 + (c1 - c2) * p)
            self._draw_gem(surface, anims.swap.gem_a, ax, ay, scale=1.06, now=now)
            self._draw_gem(surface, anims.swap.gem_b, bx, by, scale=1.06, now=now)

        surface.set_clip(prev_clip)

    def _draw_gem(
        self,
        surface: pygame.Surface,
        gem: Gem,
        cx: float,
        cy: float,
        scale: float,
        now: float,
    ) -> None:
        if scale <= 0.04:
            return
        r = (self.cfg.cell_size * 0.36) * scale
        color = GEM_COLORS[gem.kind % len(GEM_COLORS)]
        highlight = tuple(min(255, int(ch * 1.35 + 45)) for ch in color)
        shadow = tuple(max(0, int(ch * 0.55)) for ch in color)

        if gem.special == SpecialType.COLOR_BOMB:
            # Pulsing prismatic core
            pulse = 1.0 + 0.08 * math.sin(now * 8.0)
            pr = int(r * pulse)
            pygame.draw.circle(surface, (255, 255, 255), (int(cx), int(cy)), pr + 3)
            for idx, col in enumerate(GEM_COLORS):
                ang = now * 3.0 + idx * (math.tau / len(GEM_COLORS))
                px = int(cx + math.cos(ang) * pr * 0.55)
                py = int(cy + math.sin(ang) * pr * 0.55)
                pygame.draw.circle(surface, col, (px, py), max(4, int(pr * 0.32)))
            pygame.draw.circle(surface, (25, 28, 42), (int(cx), int(cy)), max(5, int(pr * 0.42)))
            pygame.draw.circle(surface, (255, 255, 255), (int(cx), int(cy)), max(3, int(pr * 0.22)))
            return

        # Distinct jewel polygon per gem kind
        kind = gem.kind % 6
        if kind == 0:  # Hexagon
            pts = [
                (cx + r * math.cos(i * math.tau / 6 - math.pi / 6), cy + r * math.sin(i * math.tau / 6 - math.pi / 6))
                for i in range(6)
            ]
        elif kind == 1:  # Diamond
            pts = [(cx, cy - r * 1.08), (cx + r * 0.95, cy), (cx, cy + r * 1.08), (cx - r * 0.95, cy)]
        elif kind == 2:  # Octagon
            pts = [
                (cx + r * math.cos(i * math.tau / 8 + math.pi / 8), cy + r * math.sin(i * math.tau / 8 + math.pi / 8))
                for i in range(8)
            ]
        elif kind == 3:  # Rounded Square (rotated)
            pts = [
                (cx - r * 0.85, cy - r * 0.85),
                (cx + r * 0.85, cy - r * 0.85),
                (cx + r * 0.85, cy + r * 0.85),
                (cx - r * 0.85, cy + r * 0.85),
            ]
        elif kind == 4:  # Pentagon
            pts = [
                (cx + r * 1.04 * math.cos(i * math.tau / 5 - math.pi / 2), cy + r * 1.04 * math.sin(i * math.tau / 5 - math.pi / 2))
                for i in range(5)
            ]
        else:  # Circle crystal
            pygame.draw.circle(surface, shadow, (int(cx), int(cy + 2)), int(r))
            pygame.draw.circle(surface, color, (int(cx), int(cy)), int(r * 0.94))
            pygame.draw.circle(surface, highlight, (int(cx - r * 0.26), int(cy - r * 0.26)), max(3, int(r * 0.30)))
            pts = None

        if pts is not None:
            shadow_pts = [(x, y + 3) for x, y in pts]
            pygame.draw.polygon(surface, shadow, shadow_pts)
            pygame.draw.polygon(surface, color, pts)
            pygame.draw.polygon(surface, highlight, pts, width=2)
            inner_pts = [(cx + (x - cx) * 0.52, cy + (y - cy) * 0.52 - r * 0.08) for x, y in pts]
            pygame.draw.polygon(surface, highlight, inner_pts)

        # Special row/col blast stripes
        if gem.special == SpecialType.ROW_BLAST:
            pygame.draw.line(surface, (255, 255, 255), (cx - r * 0.95, cy), (cx + r * 0.95, cy), 4)
            pygame.draw.circle(surface, ACCENT_GOLD, (int(cx - r * 0.8), int(cy)), 4)
            pygame.draw.circle(surface, ACCENT_GOLD, (int(cx + r * 0.8), int(cy)), 4)
        elif gem.special == SpecialType.COL_BLAST:
            pygame.draw.line(surface, (255, 255, 255), (cx, cy - r * 0.95), (cx, cy + r * 0.95), 4)
            pygame.draw.circle(surface, ACCENT_GOLD, (int(cx), int(cy - r * 0.8)), 4)
            pygame.draw.circle(surface, ACCENT_GOLD, (int(cx), int(cy + r * 0.8)), 4)

    def _draw_pip(self, surface: pygame.Surface, state: RenderState) -> None:
        pygame.draw.rect(surface, PANEL_BG, self.pip_rect, border_radius=14)
        pygame.draw.rect(surface, PANEL_BORDER, self.pip_rect, width=2, border_radius=14)

        if state.camera_available and state.hand_frame.rgb_frame is not None:
            annotated = draw_hand_overlay(
                state.hand_frame.rgb_frame,
                state.hand_frame.landmarks,
                is_pinched=state.gesture_event.is_pinched,
                anchor_norm=state.gesture_event.anchor_norm,
                cursor_norm=state.gesture_event.cursor_norm,
            )
            # Convert HxWx3 RGB numpy array -> Pygame surface
            frame_surf = pygame.surfarray.make_surface(np.transpose(annotated, (1, 0, 2)))
            inner = self.pip_rect.inflate(-10, -10)
            scaled = pygame.transform.smoothscale(frame_surf, (inner.width, inner.height))
            surface.blit(scaled, inner.topleft)

            # Live FSM state pill
            st = state.gesture_event.state
            pill_col = {
                GestureState.IDLE: TEXT_MUTED,
                GestureState.HOVERING: ACCENT_CYAN,
                GestureState.PINCHED: ACCENT_GOLD,
                GestureState.COOLDOWN: ACCENT_GREEN,
            }[st]
            pill = self.font_small.render(
                f"FSM: {st.value}  |  Pinch: {state.gesture_event.pinch_distance:.3f}",
                True,
                pill_col,
            )
            pill_bg = pygame.Rect(inner.x + 8, inner.bottom - 28, pill.get_width() + 16, 22)
            pygame.draw.rect(surface, (10, 14, 24), pill_bg, border_radius=6)
            surface.blit(pill, (pill_bg.x + 8, pill_bg.y + 3))
        else:
            # Clean fallback card when no camera is attached
            lbl = self.font_h2.render("Webcam Not Connected", True, TEXT_PRIMARY)
            surface.blit(lbl, (self.pip_rect.x + 22, self.pip_rect.y + 72))
            sub = self.font_body.render(state.camera_status, True, TEXT_MUTED)
            surface.blit(sub, (self.pip_rect.x + 22, self.pip_rect.y + 106))
            tip1 = self.font_small.render("• Drag or click two adjacent gems to swap", True, ACCENT_CYAN)
            tip2 = self.font_small.render("• Press 1 / 2 / 3 to fire ML Power-Ups", True, ACCENT_CYAN)
            surface.blit(tip1, (self.pip_rect.x + 22, self.pip_rect.y + 148))
            surface.blit(tip2, (self.pip_rect.x + 22, self.pip_rect.y + 174))

    def _draw_hud(
        self,
        surface: pygame.Surface,
        state: RenderState,
        detector: PowerUpDetector,
        now: float,
    ) -> None:
        # Score & Progress Panel
        score_rect = pygame.Rect(self.right_x, self.pip_rect.bottom + 18, self.right_w, 152)
        pygame.draw.rect(surface, PANEL_BG, score_rect, border_radius=14)
        pygame.draw.rect(surface, PANEL_BORDER, score_rect, width=2, border_radius=14)

        lvl_surf = self.font_h2.render(f"LEVEL {state.level}", True, ACCENT_CYAN)
        moves_col = ACCENT_RED if state.moves_left <= 5 else ACCENT_GOLD
        moves_surf = self.font_h2.render(f"MOVES: {state.moves_left}", True, moves_col)
        surface.blit(lvl_surf, (score_rect.x + 18, score_rect.y + 14))
        surface.blit(moves_surf, (score_rect.right - moves_surf.get_width() - 18, score_rect.y + 14))

        sc_val = self.font_title.render(f"{state.score:,}", True, TEXT_PRIMARY)
        surface.blit(sc_val, (score_rect.x + 18, score_rect.y + 44))

        if state.combo > 1:
            combo_surf = self.font_h2.render(f"{state.combo}x COMBO!", True, ACCENT_GREEN)
            surface.blit(combo_surf, (score_rect.right - combo_surf.get_width() - 18, score_rect.y + 58))

        # Target progress bar
        bar_rect = pygame.Rect(score_rect.x + 18, score_rect.y + 102, score_rect.width - 36, 16)
        pygame.draw.rect(surface, CELL_DARK, bar_rect, border_radius=8)
        ratio = min(1.0, state.score / max(1, state.level_target))
        if ratio > 0:
            fill = pygame.Rect(bar_rect.x, bar_rect.y, int(bar_rect.width * ratio), bar_rect.height)
            pygame.draw.rect(surface, ACCENT_CYAN, fill, border_radius=8)

        tgt = self.font_small.render(
            f"Target: {state.level_target:,}   |   Best: {state.high_score:,}",
            True,
            TEXT_MUTED,
        )
        surface.blit(tgt, (score_rect.x + 18, score_rect.y + 124))

        # ML Power-Ups Panel
        pu_rect = pygame.Rect(self.right_x, score_rect.bottom + 18, self.right_w, 178)
        pygame.draw.rect(surface, PANEL_BG, pu_rect, border_radius=14)
        pygame.draw.rect(surface, PANEL_BORDER, pu_rect, width=2, border_radius=14)

        pu_title = self.font_h2.render("ML POWER-UPS (Hold Sign or Keys 1-3)", True, TEXT_PRIMARY)
        surface.blit(pu_title, (pu_rect.x + 16, pu_rect.y + 12))

        keys_order = [("fist_bomb", "1"), ("peace_shuffle", "2"), ("rock_clear", "3")]
        row_y = pu_rect.y + 46
        for label, hotkey in keys_order:
            name, desc, col = POWERUP_DISPLAY[label]
            ready_frac = detector.cooldown_fraction(label, now)
            rem = detector.remaining_cooldown(label, now)
            is_holding = state.powerup_pred.label == label and state.powerup_pred.hold_progress > 0

            item_rect = pygame.Rect(pu_rect.x + 14, row_y, pu_rect.width - 28, 36)
            pygame.draw.rect(surface, CELL_DARK, item_rect, border_radius=8)

            # Cooldown fill
            fill_w = int(item_rect.width * ready_frac)
            if fill_w > 0:
                tint = tuple(max(24, int(c * 0.28)) for c in col)
                pygame.draw.rect(
                    surface,
                    tint,
                    (item_rect.x, item_rect.y, fill_w, item_rect.height),
                    border_radius=8,
                )

            # Active hold-charge highlight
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
        for sw in anims.shockwaves:
            rad = int(sw.radius)
            if rad > 2:
                col = tuple(int(c * sw.alpha) for c in sw.color)
                pygame.draw.circle(surface, col, (int(sw.x), int(sw.y)), rad, width=3)

        for p in anims.particles:
            rad = max(1, int(p.radius * p.alpha))
            col = tuple(int(c * p.alpha) for c in p.color)
            pygame.draw.circle(surface, col, (int(p.x), int(p.y)), rad)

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
    ) -> None:
        dim = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        dim.fill((8, 12, 22, 195))
        surface.blit(dim, (0, 0))

        card = pygame.Rect(0, 0, 680, 320)
        card.center = (self.cfg.window_width // 2, self.cfg.window_height // 2)
        pygame.draw.rect(surface, PANEL_BG, card, border_radius=20)
        pygame.draw.rect(surface, ACCENT_CYAN, card, width=2, border_radius=20)

        t_surf = self.font_title.render(title, True, TEXT_PRIMARY)
        surface.blit(t_surf, (card.centerx - t_surf.get_width() // 2, card.y + 34))

        s_surf = self.font_body.render(subtitle, True, ACCENT_GOLD)
        surface.blit(s_surf, (card.centerx - s_surf.get_width() // 2, card.y + 92))

        y = card.y + 138
        for line in lines:
            l_surf = self.font_body.render(line, True, TEXT_MUTED)
            surface.blit(l_surf, (card.centerx - l_surf.get_width() // 2, y))
            y += 28

        cta_surf = self.font_h2.render(cta, True, ACCENT_GREEN)
        surface.blit(cta_surf, (card.centerx - cta_surf.get_width() // 2, card.bottom - 56))
