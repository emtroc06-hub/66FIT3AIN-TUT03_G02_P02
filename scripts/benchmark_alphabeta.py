"""Benchmark Minimax vs Alpha-Beta on fixed positions (slides 12-13).

Usage (from the code folder):
    python scripts/benchmark_alphabeta.py           # midterm core (slide numbers)
    python scripts/benchmark_alphabeta.py --final   # final core

Uses the frozen midterm core (scripts/midterm_student_core.py) by default.
Positions: B1-B4 from sample_states.json + 12 random positions (seed 2026).
Node counts are exact and reproducible; times depend on the machine.
"""
import json
import os
import random
import sys
import time

import importlib.util

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STARTER = os.path.join(ROOT, "starter")
sys.path.insert(0, STARTER)

import game_engine as ge  # noqa: E402

if "--final" in sys.argv:
    import student_core as sc  # noqa: E402
else:
    _spec = importlib.util.spec_from_file_location("student_core_midterm",
                                                   os.path.join(ROOT, "scripts", "midterm_student_core.py"))
    sc = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sc)

X, O = "X", "O"
with open(os.path.join(STARTER, "sample_states.json"), encoding="utf-8") as fh:
    STATES = {s["id"]: s for s in json.load(fh)["states"]}


def build_positions(n=16, seed=2026):
    pos = [(i, ge.board_from_rows(s["board"]), s["to_move"]) for i, s in STATES.items()]
    rng = random.Random(seed)
    while len(pos) < n:
        b, p = ge.new_board(), X
        for _ in range(rng.randint(4, 20)):
            nb = ge.apply_move(b, rng.choice(ge.legal_moves(b)), p)
            if ge.is_terminal(nb):
                break
            b, p = nb, ge.other_player(p)
        pos.append((f"random_{len(pos)}", b, p))
    return pos


def timed(search, board, player, depth):
    """Run one search; return (column, nodes visited, seconds)."""
    sc.reset_node_count()
    start = time.perf_counter()
    col, _ = search(board, player, depth, player)
    return col, sc.node_count, time.perf_counter() - start


def main():
    pos = build_positions()
    print("depth | minimax nodes | alpha-beta nodes | nodes saved | minimax ms | alpha-beta ms | same move")
    for d in range(1, 7):
        mn = an = mt = at = same = 0
        for _, b, p in pos:
            c1, n1, t1 = timed(sc.minimax, b, p, d)
            c2, n2, t2 = timed(sc.alphabeta, b, p, d)
            mn, an, mt, at, same = mn + n1, an + n2, mt + t1, at + t2, same + (c1 == c2)
        k = len(pos)
        print(f"{d} | {mn / k:.0f} | {an / k:.0f} | {100 * (1 - an / mn):.1f}% | "
              f"{1000 * mt / k:.1f} | {1000 * at / k:.1f} | {same}/{k}")

    s = STATES["B3_alphabeta_reduction"]
    b3 = ge.board_from_rows(s["board"])
    for search in (sc.minimax, sc.alphabeta):
        col, nodes, sec = timed(search, b3, s["to_move"], 6)
        print(f"B3 depth 6 {search.__name__}: move {col}, {nodes} nodes, {sec:.2f} s")

    s = STATES["B2_depth_sensitive_block"]
    b2 = ge.board_from_rows(s["board"])
    for d in range(1, 7):
        print(f"B2 depth {d}: alpha-beta plays column {sc.alphabeta(b2, X, d, X)[0]} (must block 3)")

    b4 = ge.board_from_rows(STATES["B4_full_column_failure"]["board"])
    print("B4 legal moves:", ge.legal_moves(b4))
    try:
        ge.apply_move(b4, 3, X)
    except ValueError:
        print("B4 apply_move(3) -> ValueError (correct)")


if __name__ == "__main__":
    main()
