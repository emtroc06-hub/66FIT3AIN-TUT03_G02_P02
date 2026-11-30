"""Head-to-head: midterm AI core vs final AI core (same depth, Alpha-Beta).

Run from the code folder:   python scripts/midterm_vs_final.py [--games 50]
Random 4-ply openings (seeded), each played twice with colours swapped.
Output: data/results/final/midterm_vs_final.csv
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "starter"))
sys.path.insert(0, str(ROOT / "scripts"))
import student_core as final  # noqa: E402
import tournament_final as T  # noqa: E402

_spec = importlib.util.spec_from_file_location("midterm_core", ROOT / "scripts" / "midterm_student_core.py")
midterm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(midterm)


def agent(module, depth: int, name: str):
    def move(board, player):
        module.reset_node_count()
        t = time.perf_counter()
        col, _ = module.alphabeta(board, player, depth, player)
        return col, module.node_count, time.perf_counter() - t
    return name, move


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = []
    print("depth | midterm wins | draws | final wins | nodes/move midterm / final")
    for d in (2, 4, 5):
        r = T.matchup(agent(midterm, d, f"midterm d={d}"), agent(final, d, f"final d={d}"), args.games, rng, 4)
        rows.append([d, r["a_wins"], r["draws"], r["b_wins"], r["games"], r["a_nodes_per_move"], r["b_nodes_per_move"]])
        print(f"{d} | {r['a_wins']} | {r['draws']} | {r['b_wins']} | {r['a_nodes_per_move']:,.0f} / {r['b_nodes_per_move']:,.0f}",
              flush=True)
    out = ROOT / "data" / "results" / "final"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "midterm_vs_final.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["depth", "midterm_wins", "draws", "final_wins", "games", "midterm_nodes_per_move", "final_nodes_per_move"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
