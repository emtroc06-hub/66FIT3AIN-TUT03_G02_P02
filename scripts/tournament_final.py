"""Final-milestone tournament with random openings.

Run from the project folder:

    python scripts/tournament_final.py            # 50 games per matchup
    python scripts/tournament_final.py --games 10 # quick check

Why random openings? Both search agents are deterministic, so without them a
50-game match is really just 2 different games repeated 25 times (that is
what produced the 100 % draws and 25-25 scores at the midterm). Here every
pair of games starts from its own random 4-ply opening (seeded, so the run is
reproducible) and is played twice with the colours swapped, so every game is
different and the first-move advantage cancels out.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "starter"))
import game_engine as ge  # noqa: E402
import student_core as sc  # noqa: E402

RESULTS = ROOT / "data" / "results" / "final"
Agent = Tuple[str, Callable]  # (name, fn(board, player) -> (col, nodes, seconds))


def random_agent(rng: random.Random) -> Agent:
    def move(board, player):
        return rng.choice(ge.legal_moves(board)), 1, 0.0
    return "Random", move


def search_agent(algorithm: str, depth: int) -> Agent:
    fn = sc.alphabeta if algorithm == "alphabeta" else sc.minimax
    label = "Alpha-Beta" if algorithm == "alphabeta" else "Minimax"

    def move(board, player):
        sc.reset_node_count()
        t = time.perf_counter()
        col, _ = fn(board, player, depth, player)
        return col, sc.node_count, time.perf_counter() - t
    return f"{label} d={depth}", move


def random_opening(rng: random.Random, plies: int) -> List[int]:
    while True:
        board, player, moves = ge.new_board(), ge.PLAYER_X, []
        for _ in range(plies):
            col = rng.choice(ge.legal_moves(board))
            board = ge.apply_move(board, col, player)
            moves.append(col)
            player = ge.other_player(player)
        if not ge.is_terminal(board):
            return moves


def play(agent_x: Agent, agent_o: Agent, opening: List[int]) -> Dict:
    board, player = ge.new_board(), ge.PLAYER_X
    for col in opening:
        board = ge.apply_move(board, col, player)
        player = ge.other_player(player)
    stats = {ge.PLAYER_X: [], ge.PLAYER_O: []}
    agents = {ge.PLAYER_X: agent_x, ge.PLAYER_O: agent_o}
    while not ge.is_terminal(board):
        col, nodes, secs = agents[player][1](board, player)
        stats[player].append((nodes, secs))
        board = ge.apply_move(board, col, player)
        player = ge.other_player(player)
    return {"result": ge.result_label(board), "stats": stats, "plies": sum(c != ge.EMPTY for r in board for c in r)}


def matchup(a: Agent, b: Agent, games: int, rng: random.Random, plies: int) -> Dict:
    wins_a = wins_b = draws = 0
    moves = {a[0]: [], b[0]: []}
    for g in range(games // 2):
        opening = random_opening(rng, plies)
        for a_is_x in (True, False):
            x, o = (a, b) if a_is_x else (b, a)
            res = play(x, o, opening)
            moves[x[0]] += res["stats"][ge.PLAYER_X]
            moves[o[0]] += res["stats"][ge.PLAYER_O]
            winner = res["result"]
            if winner == "draw":
                draws += 1
            elif (winner == ge.PLAYER_X) == a_is_x:
                wins_a += 1
            else:
                wins_b += 1
    def avg(name, i):
        vals = [m[i] for m in moves[name]]
        return mean(vals) if vals else 0.0
    return {
        "agent_a": a[0], "agent_b": b[0], "games": 2 * (games // 2),
        "a_wins": wins_a, "draws": draws, "b_wins": wins_b,
        "a_nodes_per_move": round(avg(a[0], 0), 1), "b_nodes_per_move": round(avg(b[0], 0), 1),
        "a_ms_per_move": round(1000 * avg(a[0], 1), 2), "b_ms_per_move": round(1000 * avg(b[0], 1), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--plies", type=int, default=4, help="random opening length")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    plan = [
        (random_agent(random.Random(args.seed + 1)), search_agent("alphabeta", 2)),
        (search_agent("minimax", 3), search_agent("alphabeta", 3)),
        (search_agent("alphabeta", 2), search_agent("alphabeta", 4)),
        (search_agent("alphabeta", 4), search_agent("alphabeta", 6)),
        (search_agent("alphabeta", 5), search_agent("alphabeta", 7)),
    ]
    rows = []
    print("matchup (A vs B) | A wins | draws | B wins | nodes/move A / B | ms/move A / B")
    for a, b in plan:
        t = time.perf_counter()
        r = matchup(a, b, args.games, rng, args.plies)
        rows.append(r)
        print(f"{r['agent_a']} vs {r['agent_b']} | {r['a_wins']} | {r['draws']} | {r['b_wins']} | "
              f"{r['a_nodes_per_move']:,.0f} / {r['b_nodes_per_move']:,.0f} | "
              f"{r['a_ms_per_move']:.1f} / {r['b_ms_per_move']:.1f}   ({time.perf_counter() - t:.0f}s)", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "tournament_final.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(RESULTS / "tournament_final.json", "w", encoding="utf-8") as fh:
        json.dump({"games_per_matchup": args.games, "opening_plies": args.plies, "seed": args.seed,
                   "matchups": rows}, fh, indent=2)


if __name__ == "__main__":
    main()
