"""Unit tests for the Match-3 puzzle board engine."""

from __future__ import annotations

from gesture_crush.game import Gem, Match3Board, SpecialType


def _set_grid(board: Match3Board, matrix: list[list[int]]) -> None:
    gid = 1000
    for r in range(board.rows):
        for c in range(board.cols):
            board.grid[r][c] = Gem(gem_id=gid, kind=matrix[r][c])
            gid += 1


def test_initial_board_has_no_matches_and_valid_moves() -> None:
    board = Match3Board(rows=8, cols=8, num_types=6, seed=123)
    assert board.find_matches() == []
    assert board.has_valid_moves() is True
    assert all(board.grid[r][c] is not None for r in range(8) for c in range(8))


def test_valid_and_invalid_swap() -> None:
    board = Match3Board(rows=4, cols=4, num_types=6, seed=1)
    _set_grid(
        board,
        [
            [0, 1, 0, 0],
            [2, 0, 3, 4],
            [3, 4, 5, 1],
            [4, 5, 1, 2],
        ],
    )
    # Swapping (0,1) and (1,1) puts kind 0 across row 0 -> valid!
    outcome = board.try_swap((0, 1), (1, 1))
    assert outcome.valid is True
    res = board.resolve_matches(combo=1)
    assert res is not None
    assert len(res.cleared_cells) == 4
    assert res.score_gained > 0

    # Invalid swap should revert automatically
    _set_grid(
        board,
        [
            [0, 1, 2, 3],
            [4, 5, 0, 1],
            [2, 3, 4, 5],
            [0, 1, 2, 3],
        ],
    )
    before = [[board.grid[r][c].kind for c in range(4)] for r in range(4)]
    bad = board.try_swap((0, 0), (0, 1))
    assert bad.valid is False
    after = [[board.grid[r][c].kind for c in range(4)] for r in range(4)]
    assert before == after


def test_four_and_five_matches_spawn_specials() -> None:
    board = Match3Board(rows=5, cols=5, num_types=6, seed=7)
    _set_grid(
        board,
        [
            [1, 1, 1, 1, 2],
            [2, 3, 4, 5, 0],
            [0, 2, 3, 4, 5],
            [5, 0, 2, 3, 4],
            [4, 5, 0, 2, 3],
        ],
    )
    res4 = board.resolve_matches(combo=1)
    assert res4 is not None
    assert any(g.special == SpecialType.ROW_BLAST for g in res4.spawned_specials.values())

    _set_grid(
        board,
        [
            [3, 3, 3, 3, 3],
            [2, 1, 4, 5, 0],
            [0, 2, 1, 4, 5],
            [5, 0, 2, 1, 4],
            [4, 5, 0, 2, 1],
        ],
    )
    res5 = board.resolve_matches(combo=1)
    assert res5 is not None
    assert any(g.special == SpecialType.COLOR_BOMB for g in res5.spawned_specials.values())


def test_gravity_refill_and_powerups() -> None:
    board = Match3Board(rows=8, cols=8, num_types=6, seed=99)

    bomb_res = board.trigger_fist_bomb(3, 3)
    assert len(bomb_res.cleared_cells) == 9
    moves = board.apply_gravity_and_refill()
    assert len(moves) > 0
    assert all(board.grid[r][c] is not None for r in range(8) for c in range(8))

    assert board.trigger_peace_shuffle() is True
    assert board.find_matches() == []
    assert board.has_valid_moves() is True

    rock_res = board.trigger_rock_clear()
    assert len(rock_res.cleared_cells) >= 1
    board.apply_gravity_and_refill()
    assert all(board.grid[r][c] is not None for r in range(8) for c in range(8))


def test_frosted_bubbles_take_two_hits_and_level_config_scales() -> None:
    board = Match3Board(rows=4, cols=4, num_types=4, seed=11)
    board.configure_level(num_types=4, initial_frosted=5, frosted_spawn_chance=0.0)
    frosted_count = sum(
        1 for r in range(4) for c in range(4) if board.grid[r][c] and board.grid[r][c].armor == 1
    )
    assert frosted_count == 5

    # Match 3 where middle bubble is frosted: 2 outer pop, middle cracks armor to 0
    _set_grid(
        board,
        [
            [2, 2, 2, 1],
            [0, 1, 3, 0],
            [1, 3, 0, 2],
            [3, 0, 1, 3],
        ],
    )
    board.grid[0][1].armor = 1
    res = board.resolve_matches(combo=1)
    assert res is not None
    assert (0, 0) in res.cleared_cells and (0, 2) in res.cleared_cells
    assert (0, 1) in res.cracked_cells
    assert board.grid[0][1] is not None and board.grid[0][1].armor == 0

