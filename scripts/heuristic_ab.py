"""A/B test: midterm one-sided heuristic vs final zero-sum heuristic.

Run from the project folder:

    python scripts/heuristic_ab.py            # 100 games per depth
    python scripts/heuristic_ab.py --games 20 # quick check

Both agents use the same Alpha-Beta search, depth and move ordering; only the
evaluation function differs:
  one-sided : side_score(b, p)                                  (midterm)
  zero-sum  : (side_score(b, p) - side_score(b, opponent)) / 2  (final)
Openings are random (4 plies, seeded) and every opening is played twice with
the colours swapped.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "starter"))
sys.path.insert(0, str(ROOT / "scripts"))
import student_core as sc  # noqa: E402
import tournament_final as T  # noqa: E402

ZERO_SUM = sc.evaluate


def agent(depth: int, evaluation, name: str):
    def move(board, player):
        sc.evaluate = evaluation  # the search looks this name up at call time
        try:
            sc.reset_node_count()
            t = time.perf_counter()
            col, _ = sc.alphabeta(board, player, depth, player)
            return col, sc.node_count, time.perf_counter() - t
        finally:
            sc.evaluate = ZERO_SUM
    return name, move


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = []
    print("depth | one-sided wins | draws | zero-sum wins")
    for d in (2, 4, 5, 6):
        r = T.matchup(agent(d, sc.side_score, f"one-sided d={d}"), agent(d, ZERO_SUM, f"zero-sum d={d}"),
                      args.games, rng, 4)
        rows.append([d, r["a_wins"], r["draws"], r["b_wins"], r["games"]])
        print(f"{d} | {r['a_wins']} | {r['draws']} | {r['b_wins']}", flush=True)
    out = ROOT / "data" / "results" / "final"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "heuristic_ab.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["depth", "one_sided_wins", "draws", "zero_sum_wins", "games"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
