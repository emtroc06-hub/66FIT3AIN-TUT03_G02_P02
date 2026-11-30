# Project 02 — AI Board Game Arena (Connect Four)

66FIT3AIN · TUT03 · Group G02 · Project P02  
Members: Trịnh Chí Dũng – 2401240057 · Phạm Việt Hoàng – 2401240078 · Đặng Đình Bảo Sơn – 2401240063  
GitHub repository: https://github.com/emtroc06-hub/66FIT3AIN-TUT03_G02_P02

A Connect Four agent built on **Minimax with Alpha-Beta pruning**, plus a Pygame application
(Human vs AI, AI vs AI, depth slider 1–7, live evaluation bar, benchmark playback).
Everything runs **fully offline**. No LLM or online API is used to choose moves.

## 1. Requirements

- Python **3.11**
- Packages (`requirements.txt`): `pygame` (app), `matplotlib` (figures), `pytest` (tests)

## 2. Install

```bash
python3.11 -m venv .venv
# Windows: .venv\Scripts\activate      macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

All commands below are run from this `code/` folder.

## 3. Run the application (one command)

```bash
python starter/app.py
```

| Control | Action |
|---|---|
| Click a column | Drop a piece (you are **X, blue**; the AI is **O, amber**) |
| Mode buttons / `Tab` | Human vs AI · AI vs AI · Benchmarks |
| Depth slider / keys `1`–`7` | AI search depth |
| Alpha-Beta / Minimax buttons, `M` | Switch the search algorithm |
| `Space` | Benchmarks: let the AI play · AI vs AI: pause / resume |
| `B` | Load the next benchmark board (B1–B4 from `starter/sample_states.json`) |
| `U` / `R` / `N` | Undo / redo / new game |

The AI runs in a background thread with a 5-second limit per move (iterative deepening),
so the window never freezes, even with plain Minimax at depth 7.

## 4. Run the tests

```bash
python -m pytest -q          # expected: 60 passed, 1 xfailed
```

The xfail is the starter test that checks the AI functions are still empty stubs, which
is no longer true once the AI core is implemented.

## 5. Reproduce the experiments, tables and figures

| Command | Output (in `data/`) | Time | Used in report |
|---|---|---|---|
| `python scripts/ordering_benchmark.py` | `results/final/ordering_benchmark.csv` | 3–4 min | Table 4, Figure 4 |
| `python scripts/benchmark_alphabeta.py --final` | printed table (Minimax vs Alpha-Beta, final core) | 2 min | Table 4 (Minimax time) |
| `python scripts/tournament_final.py` | `results/final/tournament_final.csv/.json` | 2 min | Table 5 |
| `python scripts/heuristic_ab.py` | `results/final/heuristic_ab.csv` | 3–5 min | Table 6 |
| `python scripts/stress_scenarios.py` | `results/final/stress_summary.json`, `stress_moves.csv` | 1 min | Table 7, Figure 5 |
| `python scripts/midterm_vs_final.py` | `results/final/midterm_vs_final.csv` | 2 min | Section 5.3 |
| `python scripts/tournament_midterm.py` | `results/midterm/tournament_results.csv/.json` | 3–5 min | Section 5.2 (midterm results) |
| `python scripts/benchmark_alphabeta.py` | printed table on the midterm core (midterm slides) | 2 min | Midterm slides |
| `python scripts/make_report_figures.py` | `figures/report/` (black-and-white report figures) | seconds | Figures 3–5 |
| `python scripts/make_figures.py` | `figures/fig1`–`fig4` (colour versions) | seconds | — |

Figures 1–2 of the report are the screenshots in `data/screenshots/`.

- `tournament_midterm.py`, `benchmark_alphabeta.py` (without `--final`) and the midterm side of
  `ordering_benchmark.py` / `midterm_vs_final.py` use a frozen copy of the midterm core
  (`scripts/midterm_student_core.py`), so the midterm numbers are reproduced exactly.
- Seeds are fixed, so node counts, chosen moves and win/draw/loss counts are reproducible.
  Times depend on the machine.

## 6. What changed since the midterm (`starter/student_core.py`)

1. The centre bonus uses the real centre column (index 3; the midterm used index 2).
2. Centre-first move ordering (3, 2, 4, 1, 5, 0, 6) in both Minimax and Alpha-Beta.
3. Faster terminal test: only the lines through the last move are checked.
4. Depth-aware terminal scores, so a quicker win scores higher.
5. Zero-sum evaluation: `evaluate(b, p) = (side_score(b, p) − side_score(b, opp)) / 2`,
   where `side_score` is the midterm heuristic (+100 / +10 / −500 windows, centre bonus).
6. `choose_move()`: iterative deepening with a time limit, used by the app.

`starter/game_engine.py` is unchanged from the starter code.

## 7. Folder structure

```text
code/
├── README.md
├── requirements.txt
├── starter/          game_engine.py (unchanged), student_core.py (AI core), app.py (Pygame app),
│                     random_agent.py, sample_states.json, game_rules.md
├── scripts/          experiment + figure scripts (section 5), midterm_student_core.py (frozen copy)
├── tests/            starter sanity tests + final tests (search, stress boards, time limit, app)
└── data/
    ├── results/      midterm/ and final/ experiment results (CSV/JSON)
    ├── figures/      report/ (Figures 3–5 of the report) and colour versions fig1–fig4
    └── screenshots/  app screenshots
```
