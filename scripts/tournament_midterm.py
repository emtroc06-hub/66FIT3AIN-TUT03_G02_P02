"""Midterm tournament (written by the team for the midterm), run on the frozen midterm core.

Run from the code folder:  python scripts/tournament_midterm.py
Outputs: data/results/midterm/tournament_results.csv / .json
"""
from __future__ import annotations
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

# Ensure local imports resolve correctly
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "starter"))
OUT = ROOT / "data" / "results" / "midterm"

# Midterm experiment: uses the FROZEN midterm AI core (scripts/midterm_student_core.py)
# so the numbers on the midterm slides can be reproduced exactly.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("student_core", ROOT / "scripts" / "midterm_student_core.py")
student_core = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(student_core)

# Attempt engine and agent imports
try:
    import game_engine
    EMPTY = getattr(game_engine, "EMPTY", ".")
    PLAYER_X = getattr(game_engine, "PLAYER_X", "X")
    PLAYER_O = getattr(game_engine, "PLAYER_O", "O")
except ImportError:
    # Fallback constants if run outside directory
    EMPTY = "."
    PLAYER_X = "X"
    PLAYER_O = "O"

# -----------------------------------------------------------------------------
# Agent Move Generators
# -----------------------------------------------------------------------------
def random_agent_move(board: Any, player: str) -> Tuple[int, int, float]:
    """Random agent generator. Returns (chosen_col, nodes_expanded, elapsed_sec)."""
    start_time = time.perf_counter()
    moves = game_engine.legal_moves(board)
    chosen = random.choice(moves) if moves else -1
    elapsed = time.perf_counter() - start_time
    return chosen, 1, elapsed

def minimax_agent_move(board: Any, player: str, depth: int) -> Tuple[int, int, float]:
    """Minimax agent generator. Returns (chosen_col, nodes_expanded, elapsed_sec)."""
    student_core.reset_node_count()
    start_time = time.perf_counter()
    col, _ = student_core.minimax(board, player, depth, player)
    elapsed = time.perf_counter() - start_time
    nodes = getattr(student_core, "node_count", 1)
    return col, nodes, elapsed

def alphabeta_agent_move(board: Any, player: str, depth: int) -> Tuple[int, int, float]:
    """Alpha-Beta agent generator. Returns (chosen_col, nodes_expanded, elapsed_sec)."""
    student_core.reset_node_count()
    start_time = time.perf_counter()
    col, _ = student_core.alphabeta(board, player, depth, player)
    elapsed = time.perf_counter() - start_time
    nodes = getattr(student_core, "node_count", 1)
    return col, nodes, elapsed

# -----------------------------------------------------------------------------
# Game Simulation Engine
# -----------------------------------------------------------------------------
def play_single_game(
    agent_x_fn: Callable[[Any, str], Tuple[int, int, float]],
    agent_o_fn: Callable[[Any, str], Tuple[int, int, float]],
) -> Dict[str, Any]:
    """Simulates a single Connect Four game between Agent X and Agent O."""
    board = game_engine.new_board()
    current_player = PLAYER_X
    stats = {
        PLAYER_X: {"total_nodes": 0, "total_time": 0.0, "move_count": 0},
        PLAYER_O: {"total_nodes": 0, "total_time": 0.0, "move_count": 0},
    }

    while not game_engine.is_terminal(board):
        winner = game_engine.check_winner(board)
        if winner:
            return {"winner": winner, "stats": stats}

        move_fn = agent_x_fn if current_player == PLAYER_X else agent_o_fn
        col, nodes, elapsed = move_fn(board, current_player)
        legal = game_engine.legal_moves(board)

        if col == -1 or col not in legal:
            if not legal:
                break
            col = random.choice(legal)

        stats[current_player]["total_nodes"] += nodes
        stats[current_player]["total_time"] += elapsed
        stats[current_player]["move_count"] += 1

        board = game_engine.apply_move(board, col, current_player)
        current_player = game_engine.other_player(current_player)

    winner = game_engine.check_winner(board)
    return {"winner": winner, "stats": stats}

# -----------------------------------------------------------------------------
# Matchup Suite Runner
# -----------------------------------------------------------------------------
def run_matchup(
    name_1: str,
    fn_1: Callable[[Any, str], Tuple[int, int, float]],
    name_2: str,
    fn_2: Callable[[Any, str], Tuple[int, int, float]],
    num_games: int = 50,
) -> Dict[str, Any]:
    """Runs a series of num_games between two agents, swapping starting turn for fairness."""
    wins_1 = 0
    wins_2 = 0
    draws = 0
    nodes_1, time_1, moves_1 = 0, 0.0, 0
    nodes_2, time_2, moves_2 = 0, 0.0, 0

    print(f"\n{'='*70}")
    print(f" Running Matchup: {name_1} vs {name_2} ({num_games} Games)")
    print(f"{'='*70}")

    for g in range(num_games):
        # Swap turns: even games agent_1 is X (goes first), odd games agent_2 is X
        if g % 2 == 0:
            res = play_single_game(fn_1, fn_2)
            w = res["winner"]
            if w == PLAYER_X:
                wins_1 += 1
            elif w == PLAYER_O:
                wins_2 += 1
            else:
                draws += 1

            s_x, s_o = res["stats"][PLAYER_X], res["stats"][PLAYER_O]
            nodes_1 += s_x["total_nodes"]
            time_1 += s_x["total_time"]
            moves_1 += s_x["move_count"]
            nodes_2 += s_o["total_nodes"]
            time_2 += s_o["total_time"]
            moves_2 += s_o["move_count"]
        else:
            res = play_single_game(fn_2, fn_1)
            w = res["winner"]
            if w == PLAYER_X:
                wins_2 += 1
            elif w == PLAYER_O:
                wins_1 += 1
            else:
                draws += 1

            s_x, s_o = res["stats"][PLAYER_X], res["stats"][PLAYER_O]
            nodes_2 += s_x["total_nodes"]
            time_2 += s_x["total_time"]
            moves_2 += s_x["move_count"]
            nodes_1 += s_o["total_nodes"]
            time_1 += s_o["total_time"]
            moves_1 += s_o["move_count"]

        if (g + 1) % 10 == 0 or (g + 1) == num_games:
            print(f" Progress: {g + 1}/{num_games} games completed...")

    avg_nodes_1 = nodes_1 / max(1, moves_1)
    avg_nodes_2 = nodes_2 / max(1, moves_2)
    avg_time_1_ms = (time_1 / max(1, moves_1)) * 1000.0
    avg_time_2_ms = (time_2 / max(1, moves_2)) * 1000.0
    win_rate_1 = (wins_1 / num_games) * 100.0
    win_rate_2 = (wins_2 / num_games) * 100.0
    draw_rate = (draws / num_games) * 100.0

    # Pruning efficiency calculation
    pruning_ratio = None
    if avg_nodes_1 > 0 and avg_nodes_2 > 0 and "Minimax" in name_1 and "AlphaBeta" in name_2:
        pruning_ratio = (1.0 - (avg_nodes_2 / avg_nodes_1)) * 100.0

    summary = {
        "matchup": f"{name_1} vs {name_2}",
        "num_games": num_games,
        "agent1_name": name_1,
        "agent1_wins": wins_1,
        "agent1_win_rate": win_rate_1,
        "agent1_avg_nodes": avg_nodes_1,
        "agent1_avg_time_ms": avg_time_1_ms,
        "agent2_name": name_2,
        "agent2_wins": wins_2,
        "agent2_win_rate": win_rate_2,
        "agent2_avg_nodes": avg_nodes_2,
        "agent2_avg_time_ms": avg_time_2_ms,
        "draws": draws,
        "draw_rate": draw_rate,
        "pruning_efficiency_pct": pruning_ratio,
    }

    print(f"\n RESULTS:")
    print(f" * {name_1}: {wins_1} wins ({win_rate_1:.1f}%) | Avg Nodes/Move: {avg_nodes_1:.1f} | Avg Time/Move: {avg_time_1_ms:.2f} ms")
    print(f" * {name_2}: {wins_2} wins ({win_rate_2:.1f}%) | Avg Nodes/Move: {avg_nodes_2:.1f} | Avg Time/Move: {avg_time_2_ms:.2f} ms")
    print(f" * Draws: {draws} ({draw_rate:.1f}%)")
    if pruning_ratio is not None:
        print(f" * Pruning Efficiency (Alpha-Beta Node Reduction): {pruning_ratio:.1f}%")

    return summary

# -----------------------------------------------------------------------------
# Main Tournament Suite
# -----------------------------------------------------------------------------
def main():
    print("=" * 70)
    print(" CONNECT FOUR AI TOURNAMENT & BENCHMARK SUITE")
    print("=" * 70)

    all_results = []

    # 1. Matchup 1: Random Agent vs Minimax (Depth 2)
    m1 = run_matchup(
        "RandomAgent",
        random_agent_move,
        "Minimax (d=2)",
        lambda b, p: minimax_agent_move(b, p, depth=2),
        num_games=50,
    )
    all_results.append(m1)

    # 2. Matchup 2: Minimax (Depth 3) vs AlphaBeta (Depth 3)
    m2 = run_matchup(
        "Minimax (d=3)",
        lambda b, p: minimax_agent_move(b, p, depth=3),
        "AlphaBeta (d=3)",
        lambda b, p: alphabeta_agent_move(b, p, depth=3),
        num_games=50,
    )
    all_results.append(m2)

    # 3. Matchup 3a: AlphaBeta (Depth 2) vs AlphaBeta (Depth 4)
    m3a = run_matchup(
        "AlphaBeta (d=2)",
        lambda b, p: alphabeta_agent_move(b, p, depth=2),
        "AlphaBeta (d=4)",
        lambda b, p: alphabeta_agent_move(b, p, depth=4),
        num_games=50,
    )
    all_results.append(m3a)

    # 4. Matchup 3b: AlphaBeta (Depth 4) vs AlphaBeta (Depth 6)
    m3b = run_matchup(
        "AlphaBeta (d=4)",
        lambda b, p: alphabeta_agent_move(b, p, depth=4),
        "AlphaBeta (d=6)",
        lambda b, p: alphabeta_agent_move(b, p, depth=6),
        num_games=50,
    )
    all_results.append(m3b)

    # Export metrics to JSON
    OUT.mkdir(parents=True, exist_ok=True)
    json_path = OUT / "tournament_results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[+] Detailed tournament results exported to: {json_path}")

    # Export metrics to CSV for slides/report
    csv_path = OUT / "tournament_results.csv"
    fieldnames = [
        "matchup",
        "num_games",
        "agent1_name",
        "agent1_wins",
        "agent1_win_rate",
        "agent1_avg_nodes",
        "agent1_avg_time_ms",
        "agent2_name",
        "agent2_wins",
        "agent2_win_rate",
        "agent2_avg_nodes",
        "agent2_avg_time_ms",
        "draws",
        "draw_rate",
        "pruning_efficiency_pct",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    print(f"[+] CSV summary table exported to: {csv_path}")

    print("\nTournament experiments complete!")

if __name__ == "__main__":
    main()