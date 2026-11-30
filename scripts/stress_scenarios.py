"""Final-milestone stress scenarios for the Connect Four AI.

Run from the project folder:

    python scripts/stress_scenarios.py            # full run (depths 1-7)
    python scripts/stress_scenarios.py --quick    # depths 1-5, fewer boards

Three kinds of tactical positions are checked at every search depth:

  win    the AI has a move that wins now        -> it must play a winning move
  block  the opponent threatens to win next     -> the AI must block that column
  fork   no one can win now, but some AI moves
         let the opponent set up a double threat -> the AI must pick a safe move

Boards come from random play with a fixed seed (reproducible), plus hand-made
showcase boards and B2/B4 from sample_states.json. For each depth we report
the success rate, the slowest move and the peak memory used by the search.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "starter"))

import game_engine as ge  # noqa: E402
import student_core as sc  # noqa: E402
from game_engine import Board  # noqa: E402

RESULTS = ROOT / "data" / "results" / "final"


# ---------------------------------------------------------------- tactics
def winning_columns(board: Board, player: str) -> Set[int]:
    """Columns where `player` wins immediately."""
    wins = set()
    for col in ge.legal_moves(board):
        if ge.check_winner(ge.apply_move(board, col, player)) == player:
            wins.add(col)
    return wins


def move_is_safe(board: Board, player: str, col: int) -> bool:
    """After `player` plays `col` (and does not win), can the opponent reply
    with an immediate win or create two winning columns at once (a fork)?"""
    after = ge.apply_move(board, col, player)
    if ge.check_winner(after) == player:
        return True
    opp = ge.other_player(player)
    if winning_columns(after, opp):
        return False  # opponent simply wins next move
    for reply in ge.legal_moves(after):
        nxt = ge.apply_move(after, reply, opp)
        if winning_columns(nxt, player):
            continue  # we would win first, so the 'fork' does not matter
        if len(winning_columns(nxt, opp)) >= 2:
            return False
    return True


def classify(board: Board, player: str) -> Optional[Tuple[str, Set[int]]]:
    """Return (kind, set_of_correct_columns) or None if the board is not a test."""
    if ge.is_terminal(board):
        return None
    mine = winning_columns(board, player)
    if mine:
        return "win", mine
    theirs = winning_columns(board, ge.other_player(player))
    if len(theirs) == 1:
        return "block", theirs
    if theirs:
        return None  # already lost (two threats): not a fair test
    legal = ge.legal_moves(board)
    safe = {c for c in legal if move_is_safe(board, player, c)}
    if safe and len(safe) < len(legal):
        return "fork", safe
    return None


def random_positions(kind: str, count: int, seed: int) -> List[Tuple[str, Board, str, Set[int]]]:
    rng = random.Random(seed)
    found, seen = [], set()
    while len(found) < count:
        board, player = ge.new_board(), ge.PLAYER_X
        for _ in range(rng.randint(6, 28)):
            moves = ge.legal_moves(board)
            nxt = ge.apply_move(board, rng.choice(moves), player)
            if ge.is_terminal(nxt):
                break
            board, player = nxt, ge.other_player(player)
        res = classify(board, player)
        if res and res[0] == kind and board not in seen:
            seen.add(board)
            found.append((f"{kind}_{len(found) + 1:02d}", board, player, res[1]))
    return found


def showcase_positions() -> List[Tuple[str, str, Board, str, Set[int]]]:
    """Hand-made boards + benchmark boards that are easy to explain in the defence."""
    states = {s["id"]: s for s in json.load(open(ROOT / "starter" / "sample_states.json"))["states"]}
    rows = lambda *r: ge.board_from_rows(list(r))  # noqa: E731
    boards = [
        ("S1_win_not_block", "win",
         rows(".......", ".......", ".......", "X......", "X......", "X..OOO."), "X"),
        ("S2_block_B2", "block", ge.board_from_rows(states["B2_depth_sensitive_block"]["board"]), "X"),
        ("S3_stop_open_three", "fork",
         rows(".......", ".......", ".......", ".......", ".......", "..XX..O"), "O"),
        ("S4_full_column_B4", "legal", ge.board_from_rows(states["B4_full_column_failure"]["board"]), "X"),
    ]
    out = []
    for name, kind, board, player in boards:
        if kind == "legal":
            ok = set(ge.legal_moves(board))
        else:
            res = classify(board, player)
            assert res and res[0] == kind, (name, res)
            ok = res[1]
        out.append((name, kind, board, player, ok))
    return out


# ---------------------------------------------------------------- runner
def run(depths: List[int], per_kind: int, seed: int, algorithm: str = "alphabeta") -> Dict:
    suites = {k: random_positions(k, per_kind, seed + i) for i, k in enumerate(("win", "block", "fork"))}
    show = showcase_positions()
    search = sc.alphabeta if algorithm == "alphabeta" else sc.minimax
    rows, summary = [], []
    for d in depths:
        for kind, items in suites.items():
            ok = worst = nodes_max = 0
            for name, board, player, good in items:
                sc.reset_node_count()
                t = time.perf_counter()
                col, _ = search(board, player, d, player)
                dt = time.perf_counter() - t
                worst, nodes_max = max(worst, dt), max(nodes_max, sc.node_count)
                ok += col in good
                rows.append([d, kind, name, player, col, sorted(good), col in good, sc.node_count, f"{dt:.4f}"])
            # memory: a separate pass (tracemalloc slows Python down a lot)
            tracemalloc.start()
            for name, board, player, good in items[:10]:
                search(board, player, d, player)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            summary.append({"depth": d, "kind": kind, "solved": ok, "total": len(items),
                            "worst_ms": round(worst * 1000, 1), "max_nodes": nodes_max,
                            "peak_kb": round(peak / 1024, 1)})
        for name, kind, board, player, good in show:
            sc.reset_node_count()
            t = time.perf_counter()
            col, _ = search(board, player, d, player)
            dt = time.perf_counter() - t
            rows.append([d, "showcase", name, player, col, sorted(good), col in good, sc.node_count, f"{dt:.4f}"])
    return {"rows": rows, "summary": summary, "showcase": [(n, k, p, sorted(g)) for n, k, _, p, g in show]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    depths = list(range(1, 6)) if args.quick else list(range(1, 8))
    per_kind = 15 if args.quick else 40
    res = run(depths, per_kind, args.seed)

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "stress_moves.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["depth", "kind", "board", "to_move", "ai_column", "correct_columns", "ok", "nodes", "seconds"])
        w.writerows(res["rows"])
    with open(RESULTS / "stress_summary.json", "w", encoding="utf-8") as fh:
        json.dump(res["summary"], fh, indent=2)

    print("depth | win | block | fork | slowest move | max nodes | peak memory")
    for d in depths:
        part = {s["kind"]: s for s in res["summary"] if s["depth"] == d}
        rate = lambda k: f"{part[k]['solved']}/{part[k]['total']}"  # noqa: E731
        print(f"{d} | {rate('win')} | {rate('block')} | {rate('fork')} | "
              f"{max(p['worst_ms'] for p in part.values()):.0f} ms | "
              f"{max(p['max_nodes'] for p in part.values()):,} | "
              f"{max(p['peak_kb'] for p in part.values()):.0f} KB")
    print("\nShowcase boards (AI column, correct columns):")
    for row in res["rows"]:
        if row[1] == "showcase" and row[0] in (1, 2, 4, depths[-1]):
            print(f"  d={row[0]} {row[2]:<20} -> {row[4]}  correct {row[5]}  {'OK' if row[6] else 'MISS'}")


if __name__ == "__main__":
    main()
