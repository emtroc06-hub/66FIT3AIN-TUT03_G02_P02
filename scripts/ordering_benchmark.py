"""Midterm core vs final core: nodes and time on the same 16 test positions.

Run from the project folder:

    python scripts/ordering_benchmark.py

Positions: B1-B4 from sample_states.json + 12 random positions (seed 2026),
exactly as in starter/benchmark_alphabeta.py. Node counts are exact; times
depend on the machine.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "starter"))
import game_engine as ge  # noqa: E402
import student_core as final  # noqa: E402

spec = importlib.util.spec_from_file_location("midterm_core", ROOT / "scripts" / "midterm_student_core.py")
midterm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(midterm)


def positions(n=16, seed=2026):
    states = json.load(open(ROOT / "starter" / "sample_states.json"))["states"]
    pos = [(s["id"], ge.board_from_rows(s["board"]), s["to_move"]) for s in states]
    rng = random.Random(seed)
    while len(pos) < n:
        b, p = ge.new_board(), ge.PLAYER_X
        for _ in range(rng.randint(4, 20)):
            nb = ge.apply_move(b, rng.choice(ge.legal_moves(b)), p)
            if ge.is_terminal(nb):
                break
            b, p = nb, ge.other_player(p)
        pos.append((f"random_{len(pos)}", b, p))
    return pos


def measure(module, fn_name, board, player, depth):
    module.reset_node_count()
    t = time.perf_counter()
    col, _ = getattr(module, fn_name)(board, player, depth, player)
    return col, module.node_count, time.perf_counter() - t


def main(max_depth: int = 7) -> None:
    pos = positions()
    rows = []
    print("depth | midterm MM | midterm AB | final MM | final AB | final AB vs midterm AB | final AB ms | MM=AB move")
    for d in range(1, max_depth + 1):
        acc = {k: [0, 0.0] for k in ("mid_mm", "mid_ab", "fin_mm", "fin_ab")}
        same = 0
        for name, b, p in pos:
            runs = [("mid_ab", midterm, "alphabeta"), ("fin_ab", final, "alphabeta")]
            if d <= 6:  # plain Minimax at depth 7 takes minutes: skipped
                runs += [("mid_mm", midterm, "minimax"), ("fin_mm", final, "minimax")]
            cols = {}
            for key, mod, fn in runs:
                c, n, t = measure(mod, fn, b, p, d)
                acc[key][0] += n
                acc[key][1] += t
                cols[key] = c
            same += cols.get("fin_mm", cols["fin_ab"]) == cols["fin_ab"]
        k = len(pos)
        avg = {key: (v[0] / k, 1000 * v[1] / k) for key, v in acc.items()}
        save = 100 * (1 - avg["fin_ab"][0] / avg["mid_ab"][0])
        rows.append([d] + [round(avg[x][0], 1) for x in ("mid_mm", "mid_ab", "fin_mm", "fin_ab")]
                    + [round(save, 1), round(avg["mid_ab"][1], 1), round(avg["fin_ab"][1], 1), f"{same}/{k}"])
        mm = lambda x: f"{avg[x][0]:,.0f}" if d <= 6 else "—"  # noqa: E731
        print(f"{d} | {mm('mid_mm')} | {avg['mid_ab'][0]:,.0f} | {mm('fin_mm')} | {avg['fin_ab'][0]:,.0f} | "
              f"{save:.1f}% fewer | {avg['fin_ab'][1]:.1f} | {same}/{k}")
    out = ROOT / "data" / "results" / "final"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ordering_benchmark.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["depth", "midterm_minimax_nodes", "midterm_alphabeta_nodes", "final_minimax_nodes",
                    "final_alphabeta_nodes", "final_vs_midterm_ab_saving_pct", "midterm_ab_ms", "final_ab_ms",
                    "final_mm_eq_ab_move"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
