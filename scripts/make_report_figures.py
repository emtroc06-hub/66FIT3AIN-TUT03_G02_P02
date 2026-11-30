"""Black-and-white figures for the report (the report template is black and white).

Run from the code folder:   python scripts/make_report_figures.py
Reads data/results/final/ and writes data/figures/report/:
  architecture.png      system overview (Figure 3)
  nodes_vs_depth.png    nodes per move vs depth (Figure 4)
  stress_by_depth.png   stress scenarios solved per depth (Figure 5)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "results" / "final"
OUT = ROOT / "data" / "figures" / "report"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 10, "axes.edgecolor": "black", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def box(ax, x, y, w, h, text, dashed=False, size=9.5, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=fill, ec="black", lw=1.0, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.25)


def arrow(ax, p, q, dashed=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.0, color="black",
                                 ls="--" if dashed else "-", shrinkA=2, shrinkB=2))


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.46)
    ax.axis("off")
    cw, gap = 0.22, 0.04
    cols = [("1. User interface", "app.py"), ("2. State handling", "app.py"),
            ("3. AI core", "student_core.py"), ("4. Result view", "app.py")]
    xs = [i * (cw + gap) for i in range(4)]
    for x, (title, f) in zip(xs, cols):
        ax.add_patch(FancyBboxPatch((x, 0.0), cw, 0.45, boxstyle="round,pad=0,rounding_size=0.012",
                                    fc="#efefef", ec="black", lw=0.8))
        ax.text(x + cw / 2, 0.425, title, ha="center", va="center", fontsize=9, weight="bold")
        ax.text(x + cw / 2, 0.397, f, ha="center", va="center", fontsize=7.5, family="monospace")
    bw = cw - 0.024
    X = [x + 0.012 for x in xs]
    box(ax, X[0], 0.17, bw, 0.18, "Mouse and keyboard:\nclick a column,\nmode buttons,\ndepth slider (1–7),\nalgorithm, undo / redo", size=8)
    box(ax, X[1], 0.25, bw, 0.10, "Game history:\nboard, side to move,\nlast move", size=8)
    box(ax, X[1], 0.06, bw, 0.10, "Benchmark loader:\nsample_states.json\n(B1–B4)", size=8)
    box(ax, X[2], 0.28, bw, 0.075, "choose_move():\nworker thread, 5 s limit", size=8)
    box(ax, X[2], 0.175, bw, 0.075, "alphabeta() / minimax():\ncentre-first ordering", size=8)
    box(ax, X[2], 0.07, bw, 0.075, "evaluate():\nzero-sum, 69 windows", size=8)
    ax.text(xs[2] + cw / 2, 0.033, "game_engine.py (provided):\nlegal_moves, apply_move", ha="center",
            va="center", fontsize=7, style="italic")
    box(ax, X[3], 0.27, bw, 0.085, "Board view with\ndrop animation", size=8)
    box(ax, X[3], 0.17, bw, 0.07, "Evaluation bar", size=8)
    box(ax, X[3], 0.05, bw, 0.09, "Stats panel: column,\nvalue, nodes, time,\ndepth reached", size=8)
    arrow(ax, (X[0] + bw, 0.30), (X[1], 0.30))
    arrow(ax, (X[0] + bw, 0.21), (X[1], 0.12))
    arrow(ax, (X[1] + bw / 2, 0.16), (X[1] + bw / 2, 0.25))
    arrow(ax, (X[1] + bw, 0.315), (X[2], 0.315))
    arrow(ax, (X[2] + bw / 2, 0.28), (X[2] + bw / 2, 0.25))
    arrow(ax, (X[2] + bw / 2, 0.175), (X[2] + bw / 2, 0.145))
    arrow(ax, (X[2] + bw, 0.315), (X[3], 0.315))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "architecture.png")
    plt.close(fig)


def nodes_vs_depth() -> None:
    with open(RESULTS / "ordering_benchmark.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    d = [int(r["depth"]) for r in rows]
    series = [("Minimax", "midterm_minimax_nodes", "-", "s", "black"),
              ("Alpha-Beta, midterm", "midterm_alphabeta_nodes", "--", "^", "#555555"),
              ("Alpha-Beta, final", "final_alphabeta_nodes", "-", "o", "black")]
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    for label, key, ls, mk, col in series:
        pts = [(x, float(r[key])) for x, r in zip(d, rows) if r[key] not in ("", "0", "0.0")]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, ls=ls, marker=mk, color=col, lw=1.4, ms=5,
                mfc="white" if label.endswith("final") else col, label=label)
        ax.annotate(f"{ys[-1]:,.0f}", (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8.5)
    ax.set_yscale("log")
    ax.set_xticks(d)
    ax.set_xlim(0.7, max(d) + 0.9)
    ax.set_xlabel("search depth d (plies)")
    ax.set_ylabel("nodes per move (log scale)")
    ax.legend(loc="upper left")
    fig.savefig(OUT / "nodes_vs_depth.png")
    plt.close(fig)


def stress_by_depth() -> None:
    summary = json.load(open(RESULTS / "stress_summary.json", encoding="utf-8"))
    kinds = [("win", "take an immediate win", "-", "o"), ("block", "block an immediate threat", "--", "s"),
             ("fork", "prevent a double threat", ":", "^")]
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    for kind, label, ls, mk in kinds:
        pts = sorted((s["depth"], 100 * s["solved"] / s["total"]) for s in summary if s["kind"] == kind)
        xs, ys = zip(*pts)
        ax.plot(xs, ys, ls=ls, marker=mk, color="black", lw=1.4, ms=5, mfc="white", label=label)
    ax.set_ylim(50, 104)
    ax.set_xticks(sorted({s["depth"] for s in summary}))
    ax.set_xlabel("search depth d (plies)")
    ax.set_ylabel("positions solved (%)")
    ax.legend(loc="lower right")
    fig.savefig(OUT / "stress_by_depth.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    architecture()
    nodes_vs_depth()
    stress_by_depth()
    print(f"Report figures written to {OUT}")


if __name__ == "__main__":
    main()
