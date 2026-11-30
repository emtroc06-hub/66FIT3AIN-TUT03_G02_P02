"""Final-milestone tests: AI correctness, stress scenarios, time limit and the app.

Run from the project folder:  python -m pytest -q
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "starter"))
sys.path.insert(0, str(ROOT / "scripts"))

import game_engine as ge  # noqa: E402
import student_core as sc  # noqa: E402

STATES = {s["id"]: s for s in json.loads((ROOT / "starter" / "sample_states.json").read_text())["states"]}


def rows(*r):
    return ge.board_from_rows(list(r))


def random_board(rng: random.Random, max_plies: int = 30):
    board, player = ge.new_board(), ge.PLAYER_X
    for _ in range(rng.randint(0, max_plies)):
        nxt = ge.apply_move(board, rng.choice(ge.legal_moves(board)), player)
        if ge.is_terminal(nxt):
            break
        board, player = nxt, ge.other_player(player)
    return board, player


# ------------------------------------------------------------------ search
def test_move_order_is_centre_first():
    assert sc.MOVE_ORDER == (3, 2, 4, 1, 5, 0, 6)
    assert sc.ordered_moves(ge.board_from_rows(STATES["B4_full_column_failure"]["board"])) == [2, 4, 1, 5, 0, 6]


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_alphabeta_matches_minimax(depth):
    rng = random.Random(depth)
    for _ in range(25):
        board, player = random_board(rng)
        mm = sc.minimax(board, player, depth, player)
        ab = sc.alphabeta(board, player, depth, player)
        assert ab[0] == mm[0]
        assert ab[1] == pytest.approx(mm[1])


def test_alphabeta_expands_fewer_nodes_than_minimax():
    board = ge.board_from_rows(STATES["B3_alphabeta_reduction"]["board"])
    sc.reset_node_count()
    sc.minimax(board, "O", 5, "O")
    mm_nodes = sc.node_count
    sc.reset_node_count()
    sc.alphabeta(board, "O", 5, "O")
    assert sc.node_count < mm_nodes / 5


# ------------------------------------------------------------------ evaluation
def test_evaluate_is_zero_sum():
    rng = random.Random(7)
    for _ in range(200):
        board, _ = random_board(rng, 40)
        assert sc.evaluate(board, "X") == pytest.approx(-sc.evaluate(board, "O"))
        expected = (sc.side_score(board, "X") - sc.side_score(board, "O")) / 2
        assert sc.evaluate(board, "X") == pytest.approx(expected)


def test_centre_bonus_uses_column_3():
    centre = ge.apply_move(ge.new_board(), 3, "X")
    side = ge.apply_move(ge.new_board(), 2, "X")
    assert sc.side_score(centre, "X") - sc.side_score(side, "X") == pytest.approx(6.0)


def test_board_advantage_sign():
    x_three = rows(".......", ".......", ".......", ".......", ".......", "XXX.OO.")
    assert sc.board_advantage(x_three) > 0
    assert sc.board_advantage(rows(".......", ".......", ".......", ".......", ".......", "XXXXOOO")) == sc.WIN_SCORE


# ------------------------------------------------------------------ stress scenarios
@pytest.mark.parametrize("depth", [1, 2, 4, 6])
def test_takes_immediate_win_over_block(depth):
    board = rows(".......", ".......", ".......", "X......", "X......", "X..OOO.")
    assert sc.alphabeta(board, "X", depth, "X")[0] == 0


@pytest.mark.parametrize("depth", range(1, 8))
def test_b2_blocks_at_every_depth(depth):
    board = ge.board_from_rows(STATES["B2_depth_sensitive_block"]["board"])
    assert sc.alphabeta(board, "X", depth, "X")[0] == 3


@pytest.mark.parametrize("depth", range(2, 8))
def test_stops_open_three_fork(depth):
    board = rows(".......", ".......", ".......", ".......", ".......", "..XX..O")
    assert sc.alphabeta(board, "O", depth, "O")[0] in (1, 4)


@pytest.mark.parametrize("depth", range(1, 8))
def test_b4_never_plays_full_column(depth):
    board = ge.board_from_rows(STATES["B4_full_column_failure"]["board"])
    assert 3 not in ge.legal_moves(board)
    assert sc.alphabeta(board, "X", depth, "X")[0] in ge.legal_moves(board)
    with pytest.raises(ValueError):
        ge.apply_move(board, 3, "X")


def test_random_tactical_suites_at_depth_4():
    import stress_scenarios as ss

    for i, kind in enumerate(("win", "block", "fork")):
        for name, board, player, good in ss.random_positions(kind, 15, 2026 + i):
            assert sc.alphabeta(board, player, 4, player)[0] in good, (kind, name)


def test_prefers_faster_win():
    # X can win now in column 0 or later elsewhere: the immediate win must score higher.
    board = rows(".......", ".......", ".......", "X......", "X...O..", "X..OO..")
    col, value = sc.alphabeta(board, "X", 5, "X")
    assert col == 0 and value >= sc.WIN_SCORE + 4


# ------------------------------------------------------------------ choose_move / time limit
def test_choose_move_matches_direct_search_without_time_limit():
    board = ge.board_from_rows(STATES["B3_alphabeta_reduction"]["board"])
    res = sc.choose_move(board, "O", 5)
    assert (res.column, res.value) == sc.alphabeta(board, "O", 5, "O")
    assert res.depth_reached == 5 and not res.timed_out


def test_choose_move_respects_time_limit():
    board = ge.board_from_rows(STATES["B1_open_start"]["board"])
    start = time.perf_counter()
    res = sc.choose_move(board, "X", 7, algorithm="minimax", time_limit=0.3)
    assert time.perf_counter() - start < 1.5
    assert res.timed_out and 1 <= res.depth_reached < 7
    assert res.column in ge.legal_moves(board)


def test_choose_move_raises_on_full_board():
    full = rows("XOXOXOX", "XOXOXOX", "OXOXOXO", "OXOXOXO", "XOXOXOX", "XOXOXOX")
    with pytest.raises(ValueError):
        sc.choose_move(full, "X", 3)


def test_depth_7_is_fast_on_benchmarks():
    for state in STATES.values():
        board = ge.board_from_rows(state["board"])
        start = time.perf_counter()
        sc.alphabeta(board, state["to_move"], 7, state["to_move"])
        assert time.perf_counter() - start < 5.0, state["id"]


# ------------------------------------------------------------------ the app (headless)
# The app imports pygame, and the starter sanity test checks that pygame is NOT
# loaded in the test process, so the app is exercised in a separate process.
@pytest.mark.skipif(__import__("importlib.util").util.find_spec("pygame") is None, reason="pygame not installed")
def test_app_smoke_in_subprocess():
    import subprocess

    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    proc = subprocess.run([sys.executable, str(ROOT / "tests" / "app_smoke.py")],
                          capture_output=True, text=True, timeout=180, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "APP SMOKE OK" in proc.stdout
