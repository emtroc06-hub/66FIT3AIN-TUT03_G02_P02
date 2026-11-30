"""FROZEN COPY of the midterm student_core.py (for the before/after benchmark only).

Implement Minimax, Alpha-Beta pruning, and an evaluation function here.
Every public function below raises `NotImplementedError` until you replace
its body with your own implementation. Do not call a hosted LLM to choose a
move: see the auto-zero note in the instructor rubric.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Tuple

# Ensure local imports resolve correctly
sys.path.insert(0, str(Path(__file__).resolve().parent))
import game_engine
from game_engine import COLUMNS, EMPTY, ROWS, Board

# Global counter to track expanded nodes during benchmarking and tournament experiments
node_count: int = 0


def reset_node_count() -> None:
    """Reset the global node expansion counter to 0."""
    global node_count
    node_count = 0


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


def evaluate(board: Board, player: str) -> float:
    """Static evaluation of board from player's perspective.

    Calculates heuristic advantage based on center-column dominance and aligned
    4-cell sliding windows (horizontal, vertical, diagonals).
    """
    opponent = game_engine.other_player(player)
    score = 0.0

    # 1. Center Column Preference (Column index 3)
    center_col = [board[r][2] for r in range(ROWS)]
    score += center_col.count(player) * 6.0

    # 2. Horizontal Windows
    for r in range(ROWS):
        row_arr = [board[r][c] for c in range(COLUMNS)]
        for c in range(COLUMNS - 3):
            score += evaluate_window(row_arr[c : c + 4], player, opponent)

    # 3. Vertical Windows
    for c in range(COLUMNS):
        col_arr = [board[r][c] for r in range(ROWS)]
        for r in range(ROWS - 3):
            score += evaluate_window(col_arr[r : r + 4], player, opponent)

    # 4. Positive Diagonals (/)
    for r in range(ROWS - 3):
        for c in range(COLUMNS - 3):
            window = [board[r + i][c + i] for i in range(4)]
            score += evaluate_window(window, player, opponent)

    # 5. Negative Diagonals (\)
    for r in range(3, ROWS):
        for c in range(COLUMNS - 3):
            window = [board[r - i][c + i] for i in range(4)]
            score += evaluate_window(window, player, opponent)

    return score


def minimax(
    board: Board,
    player: str,
    depth: int,
    maximizing_player: str,
) -> Tuple[int, float]:
    """Return (best_column, value) using plain Minimax to depth plies.

    `player` is whose turn it is to move at `board`.
    `maximizing_player` names the player whose score is being maximized throughout the tree.
    """
    global node_count
    node_count += 1

    opponent = game_engine.other_player(player)
    moves = game_engine.legal_moves(board)
    is_term = game_engine.is_terminal(board)

    # Base Cases: terminal state or depth horizon reached
    if depth == 0 or is_term:
        if is_term:
            winner = game_engine.check_winner(board)
            if winner == maximizing_player:
                return (-1, 100000.0)
            elif winner == game_engine.other_player(maximizing_player):
                return (-1, -100000.0)
            else:
                # Draw
                return (-1, 0.0)
        else:
            # Depth limit reached
            return (-1, float(evaluate(board, maximizing_player)))

    is_maximizing = player == maximizing_player
    if is_maximizing:
        value = -float("inf")
        best_col = moves[0] if moves else -1
        for col in moves:
            next_board = game_engine.apply_move(board, col, player)
            _, new_score = minimax(next_board, opponent, depth - 1, maximizing_player)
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
            _, new_score = minimax(next_board, opponent, depth - 1, maximizing_player)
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
) -> Tuple[int, float]:
    """Return (best_column, value) using Minimax with Alpha-Beta pruning.

    Tracks node expansions via the global `node_count` counter.
    """
    global node_count
    node_count += 1

    opponent = game_engine.other_player(player)
    moves = game_engine.legal_moves(board)
    is_term = game_engine.is_terminal(board)

    # Base Cases: terminal state or depth horizon reached
    if depth == 0 or is_term:
        if is_term:
            winner = game_engine.check_winner(board)
            if winner == maximizing_player:
                return (-1, 100000.0)
            elif winner == game_engine.other_player(maximizing_player):
                return (-1, -100000.0)
            else:
                # Draw
                return (-1, 0.0)
        else:
            # Depth limit reached
            return (-1, float(evaluate(board, maximizing_player)))

    is_maximizing = player == maximizing_player
    if is_maximizing:
        value = -float("inf")
        best_col = moves[0] if moves else -1
        for col in moves:
            next_board = game_engine.apply_move(board, col, player)
            _, new_score = alphabeta(
                next_board, opponent, depth - 1, maximizing_player, alpha, beta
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
            _, new_score = alphabeta(
                next_board, opponent, depth - 1, maximizing_player, alpha, beta
            )
            if new_score < value:
                value = new_score
                best_col = col
            beta = min(beta, value)
            if beta <= alpha:
                break  # Alpha cutoff
        return best_col, value