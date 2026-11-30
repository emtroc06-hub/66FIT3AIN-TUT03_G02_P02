"""AI core for Project 02 (AI Board Game Arena — Connect Four).

Midterm version: evaluate / minimax / alphabeta written by the team.
Final-milestone changes (kept small so the midterm logic is still recognisable):

1. Centre bonus now uses the real centre column (index 3, was index 2).
2. Centre-first move ordering (3, 2, 4, 1, 5, 0, 6) in BOTH searches, so
   Alpha-Beta prunes much earlier and both algorithms still pick the same move.
3. Depth-aware terminal scores: a faster win scores higher and a faster loss
   scores lower, so the AI takes an immediate win and blocks the most urgent
   threat first.
4. Zero-sum evaluation: evaluate(b, p) = (side_score(b, p) - side_score(b, opp)) / 2,
   where side_score is the midterm heuristic. Minimax needs a zero-sum score.
5. Fast terminal test: only the lines through the last move are checked.
6. `choose_move()` — one entry point for the app: iterative deepening with an
   optional time limit, so the UI can never hang on a slow search.

Do not call a hosted LLM to choose a move (see the instructor rubric).
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

# Ensure local imports resolve correctly
sys.path.insert(0, str(Path(__file__).resolve().parent))
import game_engine
from game_engine import COLUMNS, EMPTY, ROWS, Board

# Global counter to track expanded nodes during benchmarking and tournament experiments
node_count: int = 0

#: Score of a won/lost position. Depth left is added so quicker wins rank higher.
WIN_SCORE = 100000.0

#: Centre-first column order shared by Minimax and Alpha-Beta.
CENTRE = COLUMNS // 2
MOVE_ORDER: Tuple[int, ...] = tuple(sorted(range(COLUMNS), key=lambda c: (abs(c - CENTRE), c)))

# Optional search deadline used by choose_move() (None = no time limit).
_deadline: Optional[float] = None


class SearchTimeout(Exception):
    """Raised inside a search when the time limit set by choose_move() runs out."""


def cancel_search() -> None:
    """Ask a running choose_move() (e.g. in the app's worker thread) to stop now."""
    global _deadline
    _deadline = 0.0


def reset_node_count() -> None:
    """Reset the global node expansion counter to 0."""
    global node_count
    node_count = 0


def ordered_moves(board: Board) -> List[int]:
    """Legal columns, centre first: 3, 2, 4, 1, 5, 0, 6."""
    legal = set(game_engine.legal_moves(board))
    return [c for c in MOVE_ORDER if c in legal]


def evaluate_window(window: list[str], player: str, opponent: str) -> float:
    """Score an individual 4-cell window for positional advantage."""
    score = 0.0
    p_count = window.count(player)
    o_count = window.count(opponent)
    e_count = window.count(EMPTY)

    # Friendly token alignments
    if p_count == 4:
        score += 100000.0
    elif p_count == 3 and e_count == 1:
        score += 100.0
    elif p_count == 2 and e_count == 2:
        score += 10.0

    # Defensive counter-block: heavily penalize open opponent 3-in-a-row
    if o_count == 3 and e_count == 1:
        score -= 500.0

    return score


def _build_windows() -> List[Tuple[Tuple[int, int], ...]]:
    """All 69 four-cell lines, built ONCE (midterm version rebuilt them per call)."""
    windows = []
    for r in range(ROWS):  # 2. Horizontal windows (24)
        for c in range(COLUMNS - 3):
            windows.append(tuple((r, c + i) for i in range(4)))
    for c in range(COLUMNS):  # 3. Vertical windows (21)
        for r in range(ROWS - 3):
            windows.append(tuple((r + i, c) for i in range(4)))
    for r in range(ROWS - 3):  # 4. Positive diagonals (12)
        for c in range(COLUMNS - 3):
            windows.append(tuple((r + i, c + i) for i in range(4)))
    for r in range(3, ROWS):  # 5. Negative diagonals (12)
        for c in range(COLUMNS - 3):
            windows.append(tuple((r - i, c + i) for i in range(4)))
    return windows


WINDOWS = _build_windows()


def _build_window_table() -> dict:
    """Score of every possible window (3^4 = 81 patterns) for each player.

    Uses evaluate_window itself, so the numbers are exactly the midterm ones;
    evaluate() then just looks them up instead of recounting every time.
    """
    from itertools import product

    table = {}
    for player in (game_engine.PLAYER_X, game_engine.PLAYER_O):
        opponent = game_engine.other_player(player)
        table[player] = {
            cells: evaluate_window(list(cells), player, opponent)
            for cells in product((EMPTY, game_engine.PLAYER_X, game_engine.PLAYER_O), repeat=4)
        }
    return table


WINDOW_SCORE = _build_window_table()

#: (my window score - their window score) / 2, for every window pattern.
ZERO_SUM_SCORE = {
    p: {cells: (WINDOW_SCORE[p][cells] - WINDOW_SCORE[game_engine.other_player(p)][cells]) / 2.0
        for cells in WINDOW_SCORE[p]}
    for p in WINDOW_SCORE
}


def side_score(board: Board, player: str) -> float:
    """The midterm evaluation, seen from ONE side (not zero-sum on its own).

    Calculates heuristic advantage based on center-column dominance and aligned
    4-cell sliding windows (horizontal, vertical, diagonals). Same scores as the
    midterm version; windows and their scores are precomputed for speed.
    """
    score = 0.0

    # 1. Center Column Preference (column index 3 = the middle of 0..6)
    center_col = [board[r][CENTRE] for r in range(ROWS)]
    score += center_col.count(player) * 6.0

    # 2-5. Every horizontal, vertical and diagonal 4-cell window
    table = WINDOW_SCORE[player]
    for (r0, c0), (r1, c1), (r2, c2), (r3, c3) in WINDOWS:
        score += table[(board[r0][c0], board[r1][c1], board[r2][c2], board[r3][c3])]

    return score


def evaluate(board: Board, player: str) -> float:
    """Zero-sum static evaluation: evaluate(b, X) == -evaluate(b, O).

    Minimax assumes a zero-sum game (good for me = equally bad for you). The
    midterm score was one-sided (+100 for my open three, -500 for theirs), so
    the two players were really optimising different numbers. Averaging both
    points of view fixes that; in tournaments it beats the one-sided version
    at every depth we tested (see data/results/final/heuristic_ab.csv).
    """
    # One pass over the 69 windows with a precomputed zero-sum table; this gives
    # exactly (side_score(b, player) - side_score(b, opponent)) / 2.
    centre = [board[r][CENTRE] for r in range(ROWS)]
    opponent = game_engine.other_player(player)
    score = (centre.count(player) - centre.count(opponent)) * 3.0
    table = ZERO_SUM_SCORE[player]
    for (r0, c0), (r1, c1), (r2, c2), (r3, c3) in WINDOWS:
        score += table[(board[r0][c0], board[r1][c1], board[r2][c2], board[r3][c3])]
    return score


def board_advantage(board: Board) -> float:
    """Advantage for the evaluation bar: > 0 favours X, < 0 favours O."""
    winner = game_engine.check_winner(board)
    if winner == game_engine.PLAYER_X:
        return WIN_SCORE
    if winner == game_engine.PLAYER_O:
        return -WIN_SCORE
    return evaluate(board, game_engine.PLAYER_X)


def _wins_through(board: Board, row: int, col: int, player: str) -> bool:
    """Does the piece at (row, col) complete four in a row for `player`?

    Only the last move can create a new four, so the search checks the lines
    through that one cell instead of scanning the whole board every node.
    """
    for d_row, d_col in ((0, 1), (1, 0), (1, 1), (1, -1)):
        count = 1
        for sign in (1, -1):
            r, c = row + d_row * sign, col + d_col * sign
            while 0 <= r < ROWS and 0 <= c < COLUMNS and board[r][c] == player:
                count += 1
                r += d_row * sign
                c += d_col * sign
        if count >= 4:
            return True
    return False


def _terminal(board: Board, last: Optional[Tuple[int, int, str]]) -> Tuple[bool, Optional[str]]:
    """(is_terminal, winner). `last` = (row, col, player) of the move just played."""
    if last is None:  # root of the search: full check with the engine
        winner = game_engine.check_winner(board)
        return winner is not None or game_engine.is_full(board), winner
    row, col, who = last
    if _wins_through(board, row, col, who):
        return True, who
    return game_engine.is_full(board), None


def _drop_row(board: Board, col: int) -> int:
    """Row where a piece dropped in `col` lands (same gravity rule as the engine)."""
    for r in range(ROWS - 1, -1, -1):
        if board[r][col] == EMPTY:
            return r
    return -1


def _leaf_value(board: Board, depth: int, maximizing_player: str,
                is_term: bool, winner: Optional[str]) -> float:
    """Value of a terminal or horizon node from maximizing_player's view."""
    if is_term:
        if winner == maximizing_player:
            return WIN_SCORE + depth  # quicker win -> more depth left -> higher
        if winner is not None:
            return -(WIN_SCORE + depth)  # quicker loss -> lower
        return 0.0  # Draw
    return float(evaluate(board, maximizing_player))


def _tick() -> None:
    """Count one node and stop the search if the time limit has passed."""
    global node_count
    node_count += 1
    if _deadline is not None and (node_count & 255) == 0 and time.perf_counter() > _deadline:
        raise SearchTimeout


def minimax(
    board: Board,
    player: str,
    depth: int,
    maximizing_player: str,
    _last: Optional[Tuple[int, int, str]] = None,
) -> Tuple[int, float]:
    """Return (best_column, value) using plain Minimax to depth plies.

    `player` is whose turn it is to move at `board`.
    `maximizing_player` names the player whose score is being maximized throughout the tree.
    """
    _tick()

    opponent = game_engine.other_player(player)
    is_term, winner = _terminal(board, _last)

    # Base Cases: terminal state or depth horizon reached
    if depth == 0 or is_term:
        return (-1, _leaf_value(board, depth, maximizing_player, is_term, winner))

    moves = ordered_moves(board)
    is_maximizing = player == maximizing_player
    if is_maximizing:
        value = -float("inf")
        best_col = moves[0] if moves else -1
        for col in moves:
            next_board = game_engine.apply_move(board, col, player)
            last = (_drop_row(board, col), col, player)
            _, new_score = minimax(next_board, opponent, depth - 1, maximizing_player, last)
            if new_score > value:
                value = new_score
                best_col = col
        return best_col, value
    else:
        # Minimizing player (opponent's turn)
        value = float("inf")
        best_col = moves[0] if moves else -1
        for col in moves:
            next_board = game_engine.apply_move(board, col, player)
            last = (_drop_row(board, col), col, player)
            _, new_score = minimax(next_board, opponent, depth - 1, maximizing_player, last)
            if new_score < value:
                value = new_score
                best_col = col
        return best_col, value


def alphabeta(
    board: Board,
    player: str,
    depth: int,
    maximizing_player: str,
    alpha: float = float("-inf"),
    beta: float = float("inf"),
    _last: Optional[Tuple[int, int, str]] = None,
) -> Tuple[int, float]:
    """Return (best_column, value) using Minimax with Alpha-Beta pruning.

    Tracks node expansions via the global `node_count` counter.
    """
    _tick()

    opponent = game_engine.other_player(player)
    is_term, winner = _terminal(board, _last)

    # Base Cases: terminal state or depth horizon reached
    if depth == 0 or is_term:
        return (-1, _leaf_value(board, depth, maximizing_player, is_term, winner))

    moves = ordered_moves(board)
    is_maximizing = player == maximizing_player
    if is_maximizing:
        value = -float("inf")
        best_col = moves[0] if moves else -1
        for col in moves:
            next_board = game_engine.apply_move(board, col, player)
            last = (_drop_row(board, col), col, player)
            _, new_score = alphabeta(
                next_board, opponent, depth - 1, maximizing_player, alpha, beta, last
            )
            if new_score > value:
                value = new_score
                best_col = col
            alpha = max(alpha, value)
            if beta <= alpha:
                break  # Beta cutoff
        return best_col, value
    else:
        # Minimizing player (opponent's turn)
        value = float("inf")
        best_col = moves[0] if moves else -1
        for col in moves:
            next_board = game_engine.apply_move(board, col, player)
            last = (_drop_row(board, col), col, player)
            _, new_score = alphabeta(
                next_board, opponent, depth - 1, maximizing_player, alpha, beta, last
            )
            if new_score < value:
                value = new_score
                best_col = col
            beta = min(beta, value)
            if beta <= alpha:
                break  # Alpha cutoff
        return best_col, value


@dataclass
class SearchResult:
    """What the app shows after every AI move."""

    column: int
    value: float
    nodes: int
    seconds: float
    depth_reached: int
    timed_out: bool


def choose_move(
    board: Board,
    player: str,
    depth: int,
    algorithm: str = "alphabeta",
    time_limit: Optional[float] = None,
) -> SearchResult:
    """Pick a column for `player` with iterative deepening (depth 1, 2, ... depth).

    With a time limit, the deepest search that finished in time is used, so the
    caller always gets a legal move quickly. Without one, this is exactly one
    search at `depth` (same result as calling minimax/alphabeta directly).
    """
    global _deadline
    legal = ordered_moves(board)
    if not legal:
        raise ValueError("No legal moves: the board is full or the game is over.")
    search = alphabeta if algorithm == "alphabeta" else minimax
    start = time.perf_counter()
    reset_node_count()
    best = SearchResult(legal[0], 0.0, 0, 0.0, 0, False)
    depths = range(1, depth + 1) if time_limit else [depth]
    _deadline = start + time_limit if time_limit else None
    try:
        for d in depths:
            col, value = search(board, player, d, player)
            best = SearchResult(col, value, node_count, time.perf_counter() - start, d, False)
            if value >= WIN_SCORE:  # forced win found: no need to look deeper
                break
    except SearchTimeout:
        best.timed_out = True
    finally:
        _deadline = None
    best.nodes = node_count
    best.seconds = time.perf_counter() - start
    return best
