"""Draw the report figures from the CSV/JSON files in data/results/final/.

Run from the code folder (after the experiment scripts, or with the saved results):

    python scripts/make_figures.py

Writes PNG files to data/figures/:
  fig1_nodes_vs_depth.png     nodes per move: Minimax vs midterm / final Alpha-Beta
  fig2_tournament_final.png   final tournament results (random openings)
  fig3_stress_by_depth.png    stress scenarios solved per search depth
  fig4_heuristic_ab.png       one-sided (midterm) vs zero-sum (final) heuristic
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "results" / "final"
FIGURES = ROOT / "data" / "figures"

# Validated categorical palette (blue, orange, aqua) + neutral for draws.
BLUE, ORANGE, AQUA, NEUTRAL = "#2a78d6", "#eb6834", "#1baf7a", "#c3c2b7"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def read_csv(name):
    with open(RESULTS / name, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fig_nodes_vs_depth() -> None:
    rows = read_csv("ordering_benchmark.csv")
    d = [int(r["depth"]) for r in rows]
    series = [
        ("Minimax", "midterm_minimax_nodes", ORANGE),
        ("Alpha-Beta (midterm)", "midterm_alphabeta_nodes", AQUA),
        ("Alpha-Beta (final, centre-first)", "final_alphabeta_nodes", BLUE),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for label, key, color in series:
        pts = [(x, float(r[key])) for x, r in zip(d, rows) if r[key] not in ("", "0", "0.0")]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5, label=label)
        ax.annotate(f"{ys[-1]:,.0f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_yscale("log")
    ax.set_xlabel("search depth d (plies)")
    ax.set_ylabel("nodes expanded per move (log scale)")
    ax.set_xticks(d)
    ax.set_xlim(0.7, max(d) + 0.9)
    ax.set_title("Nodes per move, average of 16 test positions", loc="left", fontsize=11, color=INK)
    ax.legend(loc="upper left")
    fig.savefig(FIGURES / "fig1_nodes_vs_depth.png")
    plt.close(fig)


def stacked_bars(ax, labels, a, draws, b, a_label, b_label) -> None:
    y = list(range(len(labels)))[::-1]
    totals = [x + dd + z for x, dd, z in zip(a, draws, b)]
    left = [0] * len(labels)
    for vals, color, name in ((a, BLUE, a_label), (draws, NEUTRAL, "draws"), (b, ORANGE, b_label)):
        ax.barh(y, vals, left=left, color=color, height=0.6, label=name, edgecolor="white", linewidth=1.5)
        for yi, v, l0 in zip(y, vals, left):
            if v >= 3:
                ax.text(l0 + v / 2, yi, str(v), ha="center", va="center", fontsize=9,
                        color="white" if color != NEUTRAL else INK)
        left = [l0 + v for l0, v in zip(left, vals)]
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, max(totals))
    ax.grid(axis="y", visible=False)


def fig_tournament() -> None:
    data = json.load(open(RESULTS / "tournament_final.json", encoding="utf-8"))
    ms = data["matchups"]
    labels = [f"{m['agent_a']}  vs  {m['agent_b']}" for m in ms]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    stacked_bars(ax, labels, [m["a_wins"] for m in ms], [m["draws"] for m in ms], [m["b_wins"] for m in ms],
                 "left agent wins", "right agent wins")
    ax.set_xlabel(f"games ({data['games_per_matchup']} per matchup, random {data['opening_plies']}-ply openings, colours swapped)")
    ax.set_title("Final tournament", loc="left", fontsize=11, color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    fig.savefig(FIGURES / "fig2_tournament_final.png")
    plt.close(fig)


def fig_stress() -> None:
    summary = json.load(open(RESULTS / "stress_summary.json", encoding="utf-8"))
    kinds = [("win", "take an immediate win", BLUE), ("block", "block an immediate threat", ORANGE),
             ("fork", "prevent a double threat (fork)", AQUA)]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for kind, label, color in kinds:
        pts = sorted((s["depth"], 100 * s["solved"] / s["total"]) for s in summary if s["kind"] == kind)
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5, label=label)
    ax.set_ylim(50, 103)
    ax.set_xticks(sorted({s["depth"] for s in summary}))
    ax.set_xlabel("search depth d (plies)")
    ax.set_ylabel("positions solved (%)")
    n = max(s["total"] for s in summary)
    ax.set_title(f"Stress scenarios: {n} random positions per type", loc="left", fontsize=11, color=INK)
    ax.legend(loc="lower right")
    fig.savefig(FIGURES / "fig3_stress_by_depth.png")
    plt.close(fig)


def fig_heuristic() -> None:
    rows = read_csv("heuristic_ab.csv")
    labels = [f"depth {r['depth']}" for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    stacked_bars(ax, labels, [int(r["one_sided_wins"]) for r in rows], [int(r["draws"]) for r in rows],
                 [int(r["zero_sum_wins"]) for r in rows], "one-sided (midterm) wins", "zero-sum (final) wins")
    ax.set_xlabel(f"games ({rows[0]['games']} per depth, same search, only the evaluation differs)")
    ax.set_title("Heuristic A/B test", loc="left", fontsize=11, color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3)
    fig.savefig(FIGURES / "fig4_heuristic_ab.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig_nodes_vs_depth()
    fig_tournament()
    fig_stress()
    fig_heuristic()
    print(f"Figures written to {FIGURES}")


if __name__ == "__main__":
    main()
