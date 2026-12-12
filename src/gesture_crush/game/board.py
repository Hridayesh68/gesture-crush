"""Match-3 bubble board engine with special bubbles, frosted armor, cascades, and power-ups."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
import random
from typing import Iterable


class SpecialType(str, Enum):
    """Special bubble modifiers earned from 4+ matches or L/T intersections."""

    NONE = "none"
    ROW_BLAST = "row_blast"
    COL_BLAST = "col_blast"
    COLOR_BOMB = "color_bomb"


@dataclass
class Gem:
    """Single bubble tile on the Match-3 board."""

    gem_id: int
    kind: int
    special: SpecialType = SpecialType.NONE
    armor: int = 0  # 0 = standard bubble, 1 = frosted 2-hit bubble


@dataclass
class MatchGroup:
    """Contiguous or intersecting set of matched cells."""

    cells: set[tuple[int, int]]
    kind: int
    spawn_special: SpecialType = SpecialType.NONE
    anchor: tuple[int, int] | None = None


@dataclass
class SwapOutcome:
    """Result of attempting to swap two adjacent board cells."""

    valid: bool
    pos_a: tuple[int, int]
    pos_b: tuple[int, int]
    color_bomb_cells: set[tuple[int, int]] = field(default_factory=set)
    color_bomb_score: int = 0


@dataclass
class MatchResolution:
    """Result of bursting a wave of matched bubbles or triggering a power-up."""

    cleared_cells: dict[tuple[int, int], Gem]
    spawned_specials: dict[tuple[int, int], Gem]
    score_gained: int
    combo: int
    cracked_cells: dict[tuple[int, int], Gem] = field(default_factory=dict)


@dataclass
class FallMove:
    """Describes a bubble falling from `from_row` (negative if newly spawned) to `to_row`."""

    col: int
    from_row: int
    to_row: int
    gem: Gem


class Match3Board:
    """Stateful 8x8 Match-3 bubble board with cascading resolution and progressive difficulty."""

    def __init__(
        self,
        rows: int = 8,
        cols: int = 8,
        num_types: int = 6,
        base_points: int = 60,
        seed: int | None = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.num_types = num_types
        self.base_points = base_points
        self.frosted_spawn_chance: float = 0.0
        self._rng = random.Random(seed)
        self._next_gem_id = 1
        self.grid: list[list[Gem | None]] = [
            [None for _ in range(self.cols)] for _ in range(self.rows)
        ]
        self.reset()

    def _new_gem(
        self,
        kind: int,
        special: SpecialType = SpecialType.NONE,
        armor: int = 0,
    ) -> Gem:
        gem = Gem(gem_id=self._next_gem_id, kind=kind, special=special, armor=armor)
        self._next_gem_id += 1
        return gem

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def configure_level(
        self,
        num_types: int,
        initial_frosted: int = 0,
        frosted_spawn_chance: float = 0.0,
    ) -> None:
        """Reconfigure board difficulty for a campaign level and spawn initial frosted bubbles."""
        self.num_types = max(3, min(6, num_types))
        self.frosted_spawn_chance = max(0.0, min(0.5, frosted_spawn_chance))
        self.reset()

        if initial_frosted > 0:
            coords = [(r, c) for r in range(self.rows) for c in range(self.cols)]
            self._rng.shuffle(coords)
            for r, c in coords[: min(initial_frosted, len(coords))]:
                gem = self.grid[r][c]
                if gem is not None:
                    gem.armor = 1

    def reset(self) -> None:
        """Populate a fresh board with no initial matches and at least one valid move."""
        for _ in range(60):
            for r in range(self.rows):
                for c in range(self.cols):
                    forbidden: set[int] = set()
                    if (
                        c >= 2
                        and self.grid[r][c - 1] is not None
                        and self.grid[r][c - 2] is not None
                        and self.grid[r][c - 1].kind == self.grid[r][c - 2].kind
                    ):
                        forbidden.add(self.grid[r][c - 1].kind)
                    if (
                        r >= 2
                        and self.grid[r - 1][c] is not None
                        and self.grid[r - 2][c] is not None
                        and self.grid[r - 1][c].kind == self.grid[r - 2][c].kind
                    ):
                        forbidden.add(self.grid[r - 1][c].kind)

                    choices = [k for k in range(self.num_types) if k not in forbidden]
                    self.grid[r][c] = self._new_gem(self._rng.choice(choices))

            if self.has_valid_moves():
                return

    def can_swap(self, pos_a: tuple[int, int], pos_b: tuple[int, int]) -> bool:
        r1, c1 = pos_a
        r2, c2 = pos_b
        if not (self.in_bounds(r1, c1) and self.in_bounds(r2, c2)):
            return False
        if self.grid[r1][c1] is None or self.grid[r2][c2] is None:
            return False
        return abs(r1 - r2) + abs(c1 - c2) == 1

    def try_swap(self, pos_a: tuple[int, int], pos_b: tuple[int, int]) -> SwapOutcome:
        """Attempt to swap two adjacent cells. Reverts automatically if invalid."""
        if not self.can_swap(pos_a, pos_b):
            return SwapOutcome(valid=False, pos_a=pos_a, pos_b=pos_b)

        r1, c1 = pos_a
        r2, c2 = pos_b
        gem_a = self.grid[r1][c1]
        gem_b = self.grid[r2][c2]
        assert gem_a is not None and gem_b is not None

        self.grid[r1][c1], self.grid[r2][c2] = gem_b, gem_a

        if gem_a.special == SpecialType.COLOR_BOMB or gem_b.special == SpecialType.COLOR_BOMB:
            blast_cells: set[tuple[int, int]] = {pos_a, pos_b}
            if gem_a.special == SpecialType.COLOR_BOMB and gem_b.special == SpecialType.COLOR_BOMB:
                for r in range(self.rows):
                    for c in range(self.cols):
                        if self.grid[r][c] is not None:
                            blast_cells.add((r, c))
            else:
                target_kind = gem_b.kind if gem_a.special == SpecialType.COLOR_BOMB else gem_a.kind
                for r in range(self.rows):
                    for c in range(self.cols):
                        g = self.grid[r][c]
                        if g is not None and g.kind == target_kind:
                            blast_cells.add((r, c))
            score = len(blast_cells) * (self.base_points // 2)
            return SwapOutcome(
                valid=True,
                pos_a=pos_a,
                pos_b=pos_b,
                color_bomb_cells=blast_cells,
                color_bomb_score=score,
            )

        if self.find_matches():
            return SwapOutcome(valid=True, pos_a=pos_a, pos_b=pos_b)

        self.grid[r1][c1], self.grid[r2][c2] = gem_a, gem_b
        return SwapOutcome(valid=False, pos_a=pos_a, pos_b=pos_b)

    def find_matches(self) -> list[MatchGroup]:
        """Find all horizontal and vertical runs >= 3 and merge intersecting groups."""
        horiz_runs: list[tuple[int, list[tuple[int, int]]]] = []
        vert_runs: list[tuple[int, list[tuple[int, int]]]] = []

        for r in range(self.rows):
            c = 0
            while c < self.cols:
                gem = self.grid[r][c]
                if gem is None:
                    c += 1
                    continue
                end = c + 1
                while (
                    end < self.cols
                    and self.grid[r][end] is not None
                    and self.grid[r][end].kind == gem.kind
                ):
                    end += 1
                if end - c >= 3:
                    horiz_runs.append((gem.kind, [(r, col) for col in range(c, end)]))
                c = end

        for c in range(self.cols):
            r = 0
            while r < self.rows:
                gem = self.grid[r][c]
                if gem is None:
                    r += 1
                    continue
                end = r + 1
                while (
                    end < self.rows
                    and self.grid[end][c] is not None
                    and self.grid[end][c].kind == gem.kind
                ):
                    end += 1
                if end - r >= 3:
                    vert_runs.append((gem.kind, [(row, c) for row in range(r, end)]))
                r = end

        raw_groups: list[tuple[int, set[tuple[int, int]], bool, bool, int]] = []
        for kind, cells in horiz_runs:
            raw_groups.append((kind, set(cells), True, False, len(cells)))
        for kind, cells in vert_runs:
            raw_groups.append((kind, set(cells), False, True, len(cells)))

        merged: list[tuple[int, set[tuple[int, int]], bool, bool, int]] = []
        for kind, cells, has_h, has_v, max_len in raw_groups:
            matched_idx = None
            for idx, (m_kind, m_cells, m_h, m_v, m_max) in enumerate(merged):
                if m_kind == kind and not m_cells.isdisjoint(cells):
                    merged[idx] = (
                        m_kind,
                        m_cells | cells,
                        m_h or has_h,
                        m_v or has_v,
                        max(m_max, max_len),
                    )
                    matched_idx = idx
                    break
            if matched_idx is None:
                merged.append((kind, cells, has_h, has_v, max_len))

        groups: list[MatchGroup] = []
        for kind, cells, has_h, has_v, max_len in merged:
            special = SpecialType.NONE
            if max_len >= 5 or (has_h and has_v and len(cells) >= 5):
                special = SpecialType.COLOR_BOMB
            elif max_len == 4:
                special = SpecialType.ROW_BLAST if has_h else SpecialType.COL_BLAST

            sorted_cells = sorted(cells)
            anchor = sorted_cells[len(sorted_cells) // 2] if special != SpecialType.NONE else None
            groups.append(
                MatchGroup(cells=cells, kind=kind, spawn_special=special, anchor=anchor)
            )
        return groups

    def _expand_special_triggers(self, initial_cells: Iterable[tuple[int, int]]) -> set[tuple[int, int]]:
        """Chain-expand any special bubbles caught in the cleared region."""
        to_clear: set[tuple[int, int]] = set(initial_cells)
        queue: list[tuple[int, int]] = list(initial_cells)
        visited_specials: set[tuple[int, int]] = set()

        while queue:
            r, c = queue.pop()
            if (r, c) in visited_specials or not self.in_bounds(r, c):
                continue
            gem = self.grid[r][c]
            if gem is None or gem.special == SpecialType.NONE:
                continue
            visited_specials.add((r, c))

            extra: list[tuple[int, int]] = []
            if gem.special == SpecialType.ROW_BLAST:
                extra = [(r, col) for col in range(self.cols) if self.grid[r][col] is not None]
            elif gem.special == SpecialType.COL_BLAST:
                extra = [(row, c) for row in range(self.rows) if self.grid[row][c] is not None]
            elif gem.special == SpecialType.COLOR_BOMB:
                extra = [
                    (row, col)
                    for row in range(self.rows)
                    for col in range(self.cols)
                    if self.grid[row][col] is not None and self.grid[row][col].kind == gem.kind
                ]

            for cell in extra:
                if cell not in to_clear:
                    to_clear.add(cell)
                    queue.append(cell)

        return to_clear

    def resolve_matches(
        self,
        combo: int = 1,
        preferred_anchors: set[tuple[int, int]] | None = None,
    ) -> MatchResolution | None:
        """Burst matched bubbles, crack frosted shells, chain specials, and spawn earned specials."""
        groups = self.find_matches()
        if not groups:
            return None

        base_cells: set[tuple[int, int]] = set()
        spawns: dict[tuple[int, int], tuple[int, SpecialType]] = {}

        for grp in groups:
            base_cells.update(grp.cells)
            if grp.spawn_special != SpecialType.NONE:
                anchor = grp.anchor
                if preferred_anchors:
                    overlap = grp.cells & preferred_anchors
                    if overlap:
                        anchor = next(iter(overlap))
                if anchor is not None:
                    spawns[anchor] = (grp.kind, grp.spawn_special)

        expanded = self._expand_special_triggers(base_cells)
        return self._clear_cells(expanded, spawns=spawns, combo=combo, pierce_armor=False)

    def clear_explicit_cells(
        self,
        cells: Iterable[tuple[int, int]],
        combo: int = 1,
        pierce_armor: bool = True,
    ) -> MatchResolution:
        """Clear an explicit set of cells (used for color-bomb swaps and power-ups)."""
        expanded = self._expand_special_triggers(cells)
        return self._clear_cells(expanded, spawns={}, combo=combo, pierce_armor=pierce_armor)

    def _clear_cells(
        self,
        cells: set[tuple[int, int]],
        spawns: dict[tuple[int, int], tuple[int, SpecialType]],
        combo: int,
        pierce_armor: bool = False,
    ) -> MatchResolution:
        cleared: dict[tuple[int, int], Gem] = {}
        cracked: dict[tuple[int, int], Gem] = {}

        for r, c in cells:
            gem = self.grid[r][c]
            if gem is None:
                continue
            if not pierce_armor and gem.armor > 0 and (r, c) not in spawns:
                gem.armor -= 1
                cracked[(r, c)] = gem
            else:
                cleared[(r, c)] = gem
                self.grid[r][c] = None

        spawned_specials: dict[tuple[int, int], Gem] = {}
        for (r, c), (kind, sp_type) in spawns.items():
            new_gem = self._new_gem(kind, special=sp_type, armor=0)
            self.grid[r][c] = new_gem
            spawned_specials[(r, c)] = new_gem

        count = len(cleared) + len(cracked)
        bonus_mult = 1.0 + 0.35 * max(0, combo - 1)
        size_bonus = max(0, count - 3) * 20
        score_gained = int((count * (self.base_points // 3) + size_bonus) * bonus_mult)

        return MatchResolution(
            cleared_cells=cleared,
            spawned_specials=spawned_specials,
            score_gained=score_gained,
            combo=combo,
            cracked_cells=cracked,
        )

    def apply_gravity_and_refill(self) -> list[FallMove]:
        """Drop remaining bubbles downward and spawn fresh bubbles from above the top row."""
        moves: list[FallMove] = []

        for c in range(self.cols):
            write_row = self.rows - 1
            for r in range(self.rows - 1, -1, -1):
                gem = self.grid[r][c]
                if gem is not None:
                    if r != write_row:
                        self.grid[write_row][c] = gem
                        self.grid[r][c] = None
                        moves.append(FallMove(col=c, from_row=r, to_row=write_row, gem=gem))
                    write_row -= 1

            spawn_offset = 1
            for r in range(write_row, -1, -1):
                armor = 1 if self._rng.random() < self.frosted_spawn_chance else 0
                gem = self._new_gem(self._rng.randrange(self.num_types), armor=armor)
                self.grid[r][c] = gem
                moves.append(FallMove(col=c, from_row=-spawn_offset, to_row=r, gem=gem))
                spawn_offset += 1

        return moves

    def find_hint(self) -> tuple[tuple[int, int], tuple[int, int]] | None:
        """Return one valid adjacent swap, or None if the board is deadlocked."""
        for r in range(self.rows):
            for c in range(self.cols):
                for dr, dc in ((0, 1), (1, 0)):
                    nr, nc = r + dr, c + dc
                    if not self.in_bounds(nr, nc):
                        continue
                    g1 = self.grid[r][c]
                    g2 = self.grid[nr][nc]
                    if g1 is None or g2 is None:
                        continue
                    if g1.special == SpecialType.COLOR_BOMB or g2.special == SpecialType.COLOR_BOMB:
                        return ((r, c), (nr, nc))
                    if g1.kind == g2.kind:
                        continue
                    self.grid[r][c], self.grid[nr][nc] = g2, g1
                    has_match = bool(self.find_matches())
                    self.grid[r][c], self.grid[nr][nc] = g1, g2
                    if has_match:
                        return ((r, c), (nr, nc))
        return None

    def has_valid_moves(self) -> bool:
        return self.find_hint() is not None

    # --- ML Power-Up Actions ---

    def trigger_fist_bomb(self, center_row: int, center_col: int) -> MatchResolution:
        """Fist Bomb power-up: blasts a 3x3 region (piercing frost armor)."""
        center_row = max(0, min(self.rows - 1, center_row))
        center_col = max(0, min(self.cols - 1, center_col))
        cells = [
            (r, c)
            for r in range(max(0, center_row - 1), min(self.rows, center_row + 2))
            for c in range(max(0, center_col - 1), min(self.cols, center_col + 2))
            if self.grid[r][c] is not None
        ]
        return self.clear_explicit_cells(cells, combo=2, pierce_armor=True)

    def trigger_peace_shuffle(self) -> bool:
        """Peace Shuffle power-up: shuffles bubbles until playable with no instant matches."""
        gems: list[Gem] = [
            self.grid[r][c]
            for r in range(self.rows)
            for c in range(self.cols)
            if self.grid[r][c] is not None
        ]
        if len(gems) < 3:
            return False

        for _ in range(40):
            self._rng.shuffle(gems)
            idx = 0
            for r in range(self.rows):
                for c in range(self.cols):
                    if self.grid[r][c] is not None:
                        self.grid[r][c] = gems[idx]
                        idx += 1
            if not self.find_matches() and self.has_valid_moves():
                return True

        self.reset()
        return True

    def trigger_rock_clear(self, preferred_kind: int | None = None) -> MatchResolution:
        """Rock Clear power-up: wipes all bubbles of the preferred or most common color."""
        if preferred_kind is None:
            counts = Counter(
                self.grid[r][c].kind
                for r in range(self.rows)
                for c in range(self.cols)
                if self.grid[r][c] is not None
            )
            if not counts:
                return MatchResolution({}, {}, 0, 1)
            preferred_kind = counts.most_common(1)[0][0]

        cells = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if self.grid[r][c] is not None and self.grid[r][c].kind == preferred_kind
        ]
        return self.clear_explicit_cells(cells, combo=2, pierce_armor=True)
