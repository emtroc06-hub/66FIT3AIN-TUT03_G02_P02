"""Connect Four AI Arena — final Pygame application.

Run from the project folder:

    python starter/app.py

Modes
  Human vs AI   you are X (blue), the AI is O (amber)
  AI vs AI      exhibition: X-AI and O-AI play each other (own depth each)
  Benchmarks    load B1-B4 from sample_states.json and let the AI solve them

Mouse: click a column to drop a piece, drag the sliders, click the buttons.
Keys:  1-7 AI depth · M Minimax/Alpha-Beta · N new game · U undo · R redo
       Space AI move / pause · B next benchmark · Tab next mode · Esc quit

The AI runs in a background thread with a time limit (iterative deepening), so
the window never freezes, even with plain Minimax at depth 7.
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import game_engine as ge  # noqa: E402
import student_core as sc  # noqa: E402
from game_engine import COLUMNS, EMPTY, PLAYER_O, PLAYER_X, ROWS, Board  # noqa: E402

try:
    import pygame
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "pygame is required to run this app. Install it with `pip install -r requirements.txt`."
    ) from exc

STARTER = Path(__file__).resolve().parent
SAMPLE_STATES = STARTER / "sample_states.json"

# ----------------------------------------------------------------------------
# Layout & palette (X = blue, O = amber, as required by the brief)
# ----------------------------------------------------------------------------
WIDTH, HEIGHT = 1200, 760
CELL = 78
BOARD_X, BOARD_Y = 100, 214
BOARD_W, BOARD_H = COLUMNS * CELL, ROWS * CELL
RADIUS = CELL // 2 - 8
BAR_X, BAR_W = 44, 26
PANEL_X, PANEL_W = 700, 460

BG = (15, 23, 42)
PANEL = (30, 41, 59)
PANEL_EDGE = (51, 65, 85)
BOARD_COLOR = (51, 65, 85)
HOLE = (15, 23, 42)
X_COLOR = (37, 99, 235)
X_LIGHT = (147, 197, 253)
O_COLOR = (217, 119, 6)
O_LIGHT = (253, 186, 116)
TEXT = (248, 250, 252)
MUTED = (148, 163, 184)
GOOD = (34, 197, 94)
ACCENT = (99, 102, 241)

TIME_LIMIT = 5.0          # seconds per AI move (iterative deepening keeps the best so far)
DROP_SECONDS = 0.28       # falling-piece animation
AI_VS_AI_DELAY = 0.35     # pause between exhibition moves

MODES = ("Human vs AI", "AI vs AI", "Benchmarks")
HUMAN, AI_SIDE = PLAYER_X, PLAYER_O


def piece_color(token: str):
    return X_COLOR if token == PLAYER_X else O_COLOR if token == PLAYER_O else HOLE


def winning_cells(board: Board) -> List[Tuple[int, int]]:
    """Cells of the first four-in-a-row on the board (for highlighting)."""
    for r in range(ROWS):
        for c in range(COLUMNS):
            p = board[r][c]
            if p == EMPTY:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + i * dr, c + i * dc) for i in range(4)]
                if all(0 <= rr < ROWS and 0 <= cc < COLUMNS and board[rr][cc] == p for rr, cc in cells):
                    return cells
    return []


def landing_row(board: Board, col: int) -> int:
    for r in range(ROWS - 1, -1, -1):
        if board[r][col] == EMPTY:
            return r
    return -1


def load_benchmarks() -> List[dict]:
    with open(SAMPLE_STATES, encoding="utf-8") as fh:
        return json.load(fh)["states"]


# ----------------------------------------------------------------------------
# Small widgets
# ----------------------------------------------------------------------------
@dataclass
class Button:
    rect: pygame.Rect
    label: str
    action: Callable[[], None]
    active: Callable[[], bool] = lambda: False
    enabled: Callable[[], bool] = lambda: True
    color: Tuple[int, int, int] = ACCENT

    def draw(self, screen, font, hover: bool) -> None:
        on, ok = self.active(), self.enabled()
        fill = self.color if on else (PANEL_EDGE if hover and ok else (39, 52, 73))
        pygame.draw.rect(screen, fill, self.rect, border_radius=9)
        if not on:
            pygame.draw.rect(screen, PANEL_EDGE, self.rect, width=1, border_radius=9)
        txt = font.render(self.label, True, TEXT if ok else (90, 104, 126))
        screen.blit(txt, txt.get_rect(center=self.rect.center))


@dataclass
class Slider:
    rect: pygame.Rect
    label: str
    lo: int
    hi: int
    get: Callable[[], int]
    set: Callable[[int], None]
    color: Tuple[int, int, int] = ACCENT
    dragging: bool = False

    def value_at(self, x: int) -> int:
        t = (x - self.rect.x) / max(1, self.rect.w)
        return max(self.lo, min(self.hi, round(self.lo + t * (self.hi - self.lo))))

    def knob_x(self) -> int:
        t = (self.get() - self.lo) / (self.hi - self.lo)
        return int(self.rect.x + t * self.rect.w)

    def draw(self, screen, font, small) -> None:
        y = self.rect.centery
        lab = font.render(f"{self.label}: {self.get()}", True, TEXT)
        screen.blit(lab, (self.rect.x, self.rect.y - 26))
        pygame.draw.line(screen, PANEL_EDGE, (self.rect.x, y), (self.rect.right, y), 6)
        pygame.draw.line(screen, self.color, (self.rect.x, y), (self.knob_x(), y), 6)
        for v in range(self.lo, self.hi + 1):
            tx = int(self.rect.x + (v - self.lo) / (self.hi - self.lo) * self.rect.w)
            t = small.render(str(v), True, MUTED)
            screen.blit(t, t.get_rect(midtop=(tx, y + 10)))
        pygame.draw.circle(screen, TEXT, (self.knob_x(), y), 11)
        pygame.draw.circle(screen, self.color, (self.knob_x(), y), 7)

    def handle(self, event) -> bool:
        grab = self.rect.inflate(24, 30)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and grab.collidepoint(event.pos):
            self.dragging = True
            self.set(self.value_at(event.pos[0]))
            return True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1 and self.dragging:
            self.dragging = False
            return True
        if event.type == pygame.MOUSEMOTION and self.dragging:
            self.set(self.value_at(event.pos[0]))
            return True
        return False


# ----------------------------------------------------------------------------
# Game state with undo / redo history
# ----------------------------------------------------------------------------
@dataclass
class Snapshot:
    board: Board
    to_move: str
    last_move: Optional[Tuple[int, int]] = None  # (row, col)


@dataclass
class Drop:
    col: int
    row: int
    token: str
    start: float


@dataclass
class AIJob:
    generation: int
    player: str
    thread: threading.Thread
    result: Optional[sc.SearchResult] = None
    error: Optional[str] = None


@dataclass
class Stats:
    player: str = ""
    algorithm: str = ""
    column: int = -1
    value: float = 0.0
    nodes: int = 0
    seconds: float = 0.0
    depth: int = 0
    depth_target: int = 0
    timed_out: bool = False


class ArenaApp:
    def __init__(self, screen) -> None:
        self.screen = screen
        self.font = pygame.font.Font(None, 26)
        self.small = pygame.font.Font(None, 21)
        self.big = pygame.font.Font(None, 44)
        self.title_font = pygame.font.Font(None, 38)
        self.benchmarks = load_benchmarks()

        self.mode = 0
        self.algorithm = "alphabeta"
        self.depth = {PLAYER_X: 4, PLAYER_O: 5}
        self.human_first = True
        self.paused = False
        self.bench_index = 0

        self.history: List[Snapshot] = []
        self.redo_stack: List[Snapshot] = []
        self.drop: Optional[Drop] = None
        self.job: Optional[AIJob] = None
        self.generation = 0
        self.stats = Stats()
        self.next_ai_time = 0.0
        self.bar_value = 0.5
        self.hover_col: Optional[int] = None
        self.message = ""
        self.running = True

        self.buttons: List[Button] = []
        self.sliders: List[Slider] = []
        self.new_game()

    # ------------------------------------------------------------------ state
    @property
    def snap(self) -> Snapshot:
        return self.history[-1]

    @property
    def board(self) -> Board:
        return self.snap.board

    def is_over(self) -> bool:
        return ge.is_terminal(self.board)

    def ai_controls(self, player: str) -> bool:
        if MODES[self.mode] == "Human vs AI":
            return player == AI_SIDE
        if MODES[self.mode] == "AI vs AI":
            return True
        return False  # Benchmarks: the AI only moves when asked (Space / button)

    def cancel_ai(self) -> None:
        self.generation += 1
        if self.job and self.job.thread.is_alive():
            sc.cancel_search()

    def reset_to(self, board: Board, to_move: str, message: str = "") -> None:
        self.cancel_ai()
        self.history = [Snapshot(board, to_move)]
        self.redo_stack = []
        self.drop = None
        self.stats = Stats()
        self.message = message
        self.next_ai_time = time.perf_counter() + 0.25
        self.rebuild_widgets()

    def new_game(self) -> None:
        if MODES[self.mode] == "Benchmarks":
            self.load_benchmark(self.bench_index)
            return
        first = PLAYER_X
        if MODES[self.mode] == "Human vs AI" and not self.human_first:
            first = AI_SIDE
        self.paused = False
        self.reset_to(ge.new_board(), first)

    def set_mode(self, index: int) -> None:
        self.mode = index % len(MODES)
        self.new_game()

    def load_benchmark(self, index: int) -> None:
        self.bench_index = index % len(self.benchmarks)
        s = self.benchmarks[self.bench_index]
        self.reset_to(ge.board_from_rows(s["board"]), s["to_move"])

    def play(self, col: int, by_ai: bool = False) -> bool:
        if self.is_over() or self.drop or col not in ge.legal_moves(self.board):
            return False
        row = landing_row(self.board, col)
        player = self.snap.to_move
        new_board = ge.apply_move(self.board, col, player)
        self.history.append(Snapshot(new_board, ge.other_player(player), (row, col)))
        self.redo_stack = []
        self.drop = Drop(col, row, player, time.perf_counter())
        if not by_ai:
            self.message = ""
        return True

    def undo(self) -> None:
        self.cancel_ai()
        self.drop = None
        if len(self.history) <= 1:
            return
        self.redo_stack.append(self.history.pop())
        # In Human vs AI step back to the human's turn, not to the AI's.
        if MODES[self.mode] == "Human vs AI":
            while len(self.history) > 1 and self.snap.to_move != HUMAN:
                self.redo_stack.append(self.history.pop())
        self.paused = MODES[self.mode] == "AI vs AI" or self.paused
        self.next_ai_time = time.perf_counter() + 0.6

    def redo(self) -> None:
        self.cancel_ai()
        if self.redo_stack:
            self.history.append(self.redo_stack.pop())
            self.drop = None
            if MODES[self.mode] == "AI vs AI":
                self.paused = True

    def set_depth(self, player: str, value: int) -> None:
        self.depth[player] = max(1, min(7, value))

    def toggle_algorithm(self) -> None:
        self.algorithm = "minimax" if self.algorithm == "alphabeta" else "alphabeta"

    # ------------------------------------------------------------------ AI
    def start_ai(self, player: str) -> None:
        if self.job and self.job.thread.is_alive():
            return  # previous (cancelled) search is still unwinding
        board, depth, algorithm = self.board, self.depth[player], self.algorithm
        gen = self.generation
        job = AIJob(gen, player, threading.Thread(daemon=True, target=lambda: None))

        def work() -> None:
            try:
                job.result = sc.choose_move(board, player, depth, algorithm, time_limit=TIME_LIMIT)
            except Exception as exc:  # keep the UI alive whatever happens
                job.error = str(exc)

        job.thread = threading.Thread(target=work, daemon=True)
        self.job = job
        self.stats = Stats(player=player, algorithm=algorithm, depth_target=depth)
        job.thread.start()

    def poll_ai(self) -> None:
        job = self.job
        if not job or job.thread.is_alive():
            return
        self.job = None
        if job.generation != self.generation:
            return  # stale result from before undo / new game
        if job.error:
            self.message = f"AI error: {job.error}"
            return
        r = job.result
        self.stats = Stats(job.player, self.algorithm, r.column, r.value, r.nodes, r.seconds,
                           r.depth_reached, self.depth[job.player], r.timed_out)
        self.play(r.column, by_ai=True)

    def ai_thinking(self) -> bool:
        return bool(self.job and self.job.thread.is_alive() and self.job.generation == self.generation)

    def request_ai_move(self) -> None:
        """Space / 'AI move' button: the AI plays for the side to move."""
        if MODES[self.mode] == "AI vs AI":
            self.paused = not self.paused
            return
        if not self.is_over() and not self.drop and not self.ai_thinking():
            self.start_ai(self.snap.to_move)

    def update(self) -> None:
        now = time.perf_counter()
        if self.drop and now - self.drop.start >= DROP_SECONDS:
            self.drop = None
            self.next_ai_time = now + (AI_VS_AI_DELAY if MODES[self.mode] == "AI vs AI" else 0.05)
        self.poll_ai()
        if (
            not self.is_over()
            and not self.drop
            and not self.job
            and self.ai_controls(self.snap.to_move)
            and not (MODES[self.mode] == "AI vs AI" and self.paused)
            and now >= self.next_ai_time
        ):
            self.start_ai(self.snap.to_move)
        # evaluation bar glides toward the current static advantage
        adv = sc.board_advantage(self.board)
        target = 0.5 + 0.5 * math.tanh(adv / 350.0)
        self.bar_value += (target - self.bar_value) * 0.18

    # ------------------------------------------------------------------ input
    def column_at(self, pos) -> Optional[int]:
        x, y = pos
        if BOARD_X <= x < BOARD_X + BOARD_W and BOARD_Y - CELL <= y < BOARD_Y + BOARD_H:
            return (x - BOARD_X) // CELL
        return None

    def human_can_move(self) -> bool:
        if self.is_over() or self.drop or self.ai_thinking():
            return False
        if MODES[self.mode] == "Human vs AI":
            return self.snap.to_move == HUMAN
        return MODES[self.mode] == "Benchmarks"  # free analysis: click for the side to move

    def handle(self, event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
            return
        for s in self.sliders:
            if s.handle(event):
                return
        if event.type == pygame.MOUSEMOTION:
            self.hover_col = self.column_at(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for b in self.buttons:
                if b.rect.collidepoint(event.pos) and b.enabled():
                    b.action()
                    return
            col = self.column_at(event.pos)
            if col is not None and self.human_can_move():
                self.play(col)
        elif event.type == pygame.KEYDOWN:
            self.handle_key(event)

    def handle_key(self, event) -> None:
        k = event.key
        if k == pygame.K_ESCAPE:
            self.running = False
        elif pygame.K_1 <= k <= pygame.K_7:
            side = PLAYER_X if (event.mod & pygame.KMOD_SHIFT and MODES[self.mode] == "AI vs AI") else self.focus_side()
            self.set_depth(side, k - pygame.K_0)
        elif k == pygame.K_m:
            self.toggle_algorithm()
        elif k == pygame.K_n:
            self.new_game()
        elif k in (pygame.K_u, pygame.K_BACKSPACE, pygame.K_LEFT):
            self.undo()
        elif k in (pygame.K_r, pygame.K_RIGHT):
            self.redo()
        elif k == pygame.K_SPACE:
            self.request_ai_move()
        elif k == pygame.K_b:
            if MODES[self.mode] != "Benchmarks":
                self.mode = MODES.index("Benchmarks")
                self.load_benchmark(0)
            else:
                self.load_benchmark(self.bench_index + 1)
        elif k == pygame.K_TAB:
            self.set_mode(self.mode + 1)

    def focus_side(self) -> str:
        """Which AI the 1-7 keys / main slider control in the current mode."""
        if MODES[self.mode] == "Benchmarks":
            return PLAYER_O  # one shared 'AI depth' slider (stored under O)
        return PLAYER_O

    # ------------------------------------------------------------------ widgets
    def rebuild_widgets(self) -> None:
        x, w = PANEL_X + 22, PANEL_W - 44
        self.buttons, self.sliders = [], []
        bw = (w - 16) // 3
        for i, name in enumerate(MODES):
            self.buttons.append(Button(pygame.Rect(x + i * (bw + 8), 74, bw, 38), name,
                                       lambda i=i: self.set_mode(i), lambda i=i: self.mode == i))
        hw = (w - 8) // 2
        self.buttons.append(Button(pygame.Rect(x, 150, hw, 34), "Alpha-Beta",
                                   lambda: setattr(self, "algorithm", "alphabeta"),
                                   lambda: self.algorithm == "alphabeta", color=GOOD))
        self.buttons.append(Button(pygame.Rect(x + hw + 8, 150, hw, 34), "Minimax",
                                   lambda: setattr(self, "algorithm", "minimax"),
                                   lambda: self.algorithm == "minimax", color=GOOD))
        y = 238
        mode = MODES[self.mode]
        if mode == "AI vs AI":
            self.sliders.append(Slider(pygame.Rect(x + 8, y, w - 16, 12), "X-AI depth (blue)", 1, 7,
                                       lambda: self.depth[PLAYER_X], lambda v: self.set_depth(PLAYER_X, v), X_COLOR))
            y += 70
            self.sliders.append(Slider(pygame.Rect(x + 8, y, w - 16, 12), "O-AI depth (amber)", 1, 7,
                                       lambda: self.depth[PLAYER_O], lambda v: self.set_depth(PLAYER_O, v), O_COLOR))
            y += 46
            self.buttons.append(Button(pygame.Rect(x, y, hw, 34), "", self.request_ai_move,
                                       lambda: False, lambda: not self.is_over()))
            self.buttons[-1].label = "Pause"  # label refreshed every frame
            self.play_button = self.buttons[-1]
            self.buttons.append(Button(pygame.Rect(x + hw + 8, y, hw, 34), "Step one move", self.step_once,
                                       enabled=lambda: self.paused and not self.is_over()))
        else:
            label = "AI depth (O, amber)" if mode == "Human vs AI" else "AI search depth"
            self.sliders.append(Slider(pygame.Rect(x + 8, y, w - 16, 12), label, 1, 7,
                                       lambda: self.depth[PLAYER_O], lambda v: self.set_depth(PLAYER_O, v),
                                       O_COLOR if mode == "Human vs AI" else ACCENT))
            y += 46
            if mode == "Human vs AI":
                self.buttons.append(Button(pygame.Rect(x, y, hw, 34), "You start (X)",
                                           lambda: self.set_first(True), lambda: self.human_first, color=X_COLOR))
                self.buttons.append(Button(pygame.Rect(x + hw + 8, y, hw, 34), "AI starts (O)",
                                           lambda: self.set_first(False), lambda: not self.human_first, color=O_COLOR))
            else:
                bw4 = (w - 24) // 4
                for i, s in enumerate(self.benchmarks):
                    self.buttons.append(Button(pygame.Rect(x + i * (bw4 + 8), y, bw4, 34), s["id"][:2],
                                               lambda i=i: self.load_benchmark(i),
                                               lambda i=i: self.bench_index == i))
        self.controls_y = y + 50
        cw = (w - 24) // 4
        cy = 676
        self.buttons.append(Button(pygame.Rect(x, cy, cw, 36), "New (N)", self.new_game))
        self.buttons.append(Button(pygame.Rect(x + cw + 8, cy, cw, 36), "Undo (U)", self.undo,
                                   enabled=lambda: len(self.history) > 1))
        self.buttons.append(Button(pygame.Rect(x + 2 * (cw + 8), cy, cw, 36), "Redo (R)", self.redo,
                                   enabled=lambda: bool(self.redo_stack)))
        self.buttons.append(Button(pygame.Rect(x + 3 * (cw + 8), cy, cw, 36), "AI move", self.request_ai_move,
                                   enabled=lambda: MODES[self.mode] == "Benchmarks" and not self.is_over()
                                   and not self.ai_thinking()))

    def set_first(self, human: bool) -> None:
        self.human_first = human
        self.new_game()

    def step_once(self) -> None:
        if self.paused and not self.is_over() and not self.drop and not self.job:
            self.start_ai(self.snap.to_move)

    # ------------------------------------------------------------------ drawing
    def text(self, s, pos, font=None, color=TEXT, anchor="topleft"):
        surf = (font or self.font).render(s, True, color)
        rect = surf.get_rect(**{anchor: pos})
        self.screen.blit(surf, rect)
        return rect

    def wrap(self, s: str, width: int, font) -> List[str]:
        words, lines, cur = s.split(), [], ""
        for w in words:
            trial = f"{cur} {w}".strip()
            if font.size(trial)[0] <= width:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    def status_line(self) -> Tuple[str, Tuple[int, int, int]]:
        label = {PLAYER_X: "X (blue)", PLAYER_O: "O (amber)"}
        result = ge.result_label(self.board)
        if result == "draw":
            return "Draw — board full. Press N for a new game.", TEXT
        if result:
            who = "You win!" if MODES[self.mode] == "Human vs AI" and result == HUMAN else f"{label[result]} wins!"
            return f"{who}  Press N for a new game.", piece_color(result)
        mover = self.snap.to_move
        if self.ai_thinking():
            dots = "." * (1 + int(time.perf_counter() * 3) % 3)
            return f"AI {label[mover]} is thinking{dots}", piece_color(mover)
        mode = MODES[self.mode]
        if mode == "Human vs AI":
            return ("Your turn — click a column" if mover == HUMAN else f"AI {label[mover]} to move"), piece_color(mover)
        if mode == "AI vs AI":
            return (f"Paused — {label[mover]} to move" if self.paused else f"{label[mover]} to move"), piece_color(mover)
        return f"{label[mover]} to move — press Space for the AI, or click to play", piece_color(mover)

    def draw(self) -> None:
        sc_ = self.screen
        sc_.fill(BG)
        self.text("Connect Four · AI Arena", (BAR_X, 26), self.title_font)
        self.text("Minimax & Alpha-Beta pruning — Project 02 final", (BAR_X, 62), self.small, MUTED)
        msg, col = self.status_line()
        pygame.draw.circle(sc_, col, (BAR_X + 8, 112), 8)
        self.text(msg, (BAR_X + 24, 103), self.font)
        if self.message:
            self.text(self.message, (BAR_X + 24, 130), self.small, MUTED)
        self.draw_eval_bar()
        self.draw_board()
        self.draw_panel()
        pygame.display.flip()

    def draw_eval_bar(self) -> None:
        rect = pygame.Rect(BAR_X, BOARD_Y, BAR_W, BOARD_H)
        pygame.draw.rect(self.screen, O_COLOR, rect, border_radius=8)
        x_h = int(rect.h * self.bar_value)
        if x_h > 0:
            pygame.draw.rect(self.screen, X_COLOR, (rect.x, rect.y, rect.w, x_h),
                             border_top_left_radius=8, border_top_right_radius=8,
                             border_bottom_left_radius=8 if x_h >= rect.h else 0,
                             border_bottom_right_radius=8 if x_h >= rect.h else 0)
        pygame.draw.line(self.screen, TEXT, (rect.x - 4, rect.centery), (rect.right + 4, rect.centery), 2)
        self.text("X", (rect.centerx, rect.y - 22), self.small, X_LIGHT, "midtop")
        self.text("O", (rect.centerx, rect.bottom + 6), self.small, O_LIGHT, "midtop")
        adv = sc.board_advantage(self.board)
        if abs(adv) >= sc.WIN_SCORE:
            label = "X won" if adv > 0 else "O won"
        else:
            label = f"{adv:+.0f}"
        self.text(label, (rect.centerx, rect.bottom + 28), self.small, MUTED, "midtop")
        self.text("eval", (rect.centerx, rect.bottom + 46), self.small, MUTED, "midtop")

    def draw_board(self) -> None:
        sc_ = self.screen
        frame = pygame.Rect(BOARD_X - 10, BOARD_Y - 10, BOARD_W + 20, BOARD_H + 20)
        pygame.draw.rect(sc_, BOARD_COLOR, frame, border_radius=18)
        win = set(winning_cells(self.board)) if self.is_over() else set()
        last = self.snap.last_move
        hidden = (self.drop.row, self.drop.col) if self.drop else None
        for r in range(ROWS):
            for c in range(COLUMNS):
                center = (BOARD_X + c * CELL + CELL // 2, BOARD_Y + r * CELL + CELL // 2)
                token = self.board[r][c]
                if (r, c) == hidden:
                    token = EMPTY
                pygame.draw.circle(sc_, piece_color(token), center, RADIUS)
                if token != EMPTY and (r, c) == last:
                    pygame.draw.circle(sc_, TEXT, center, RADIUS // 4)
                if (r, c) in win:
                    pygame.draw.circle(sc_, GOOD, center, RADIUS + 4, 5)
        # falling piece
        if self.drop:
            t = min(1.0, (time.perf_counter() - self.drop.start) / DROP_SECONDS)
            y0, y1 = BOARD_Y - CELL // 2, BOARD_Y + self.drop.row * CELL + CELL // 2
            y = y0 + (y1 - y0) * t * t
            pygame.draw.circle(sc_, piece_color(self.drop.token), (BOARD_X + self.drop.col * CELL + CELL // 2, int(y)), RADIUS)
        # hover preview for the human
        if self.hover_col is not None and self.human_can_move() and self.hover_col in ge.legal_moves(self.board):
            cx = BOARD_X + self.hover_col * CELL + CELL // 2
            color = X_LIGHT if self.snap.to_move == PLAYER_X else O_LIGHT
            pygame.draw.circle(sc_, color, (cx, BOARD_Y - CELL // 2 - 4), RADIUS - 6, 4)
        # column labels (engine indices 0-6)
        for c in range(COLUMNS):
            self.text(str(c), (BOARD_X + c * CELL + CELL // 2, BOARD_Y + BOARD_H + 16), self.small, MUTED, "midtop")
        self.text("column index (0 = left, 3 = centre)", (BOARD_X + BOARD_W // 2, BOARD_Y + BOARD_H + 40),
                  self.small, MUTED, "midtop")
        if self.is_over() and not self.drop:
            result = ge.result_label(self.board)
            if result == "draw":
                title, col = "Draw!", TEXT
            elif MODES[self.mode] == "Human vs AI":
                title = "You win!" if result == HUMAN else "The AI wins!"
                col = piece_color(result)
            else:
                title, col = f"{result} ({'blue' if result == PLAYER_X else 'amber'}) wins!", piece_color(result)
            banner = pygame.Rect(0, 0, 380, 92)
            banner.center = (BOARD_X + BOARD_W // 2, BOARD_Y + BOARD_H // 2)
            s = pygame.Surface(banner.size, pygame.SRCALPHA)
            s.fill((15, 23, 42, 230))
            sc_.blit(s, banner)
            pygame.draw.rect(sc_, col, banner, 3, border_radius=12)
            self.text(title, (banner.centerx, banner.y + 14), self.big, TEXT, "midtop")
            self.text("N = new game  ·  U = undo", (banner.centerx, banner.y + 58), self.small, MUTED, "midtop")

    def draw_panel(self) -> None:
        sc_ = self.screen
        panel = pygame.Rect(PANEL_X, 20, PANEL_W, HEIGHT - 40)
        pygame.draw.rect(sc_, PANEL, panel, border_radius=16)
        x = PANEL_X + 22
        self.text("Mode", (x, 46), self.small, MUTED)
        self.text("Algorithm", (x, 124), self.small, MUTED)
        mouse = pygame.mouse.get_pos()
        if MODES[self.mode] == "AI vs AI" and hasattr(self, "play_button"):
            self.play_button.label = "Resume (Space)" if self.paused else "Pause (Space)"
        for b in self.buttons:
            b.draw(sc_, self.small if len(b.label) > 12 else self.font, b.rect.collidepoint(mouse))
        for s in self.sliders:
            s.draw(sc_, self.font, self.small)

        y = self.controls_y
        if MODES[self.mode] == "Benchmarks":
            s = self.benchmarks[self.bench_index]
            self.text(f"{s['id']}  ·  {s['to_move']} to move  ·  {s.get('class', '')}", (x, y), self.font)
            y += 28
            lines = self.wrap(s.get("description", ""), PANEL_W - 44, self.small)
            for i, line in enumerate(lines):
                if y > 438:
                    break
                more = i + 1 < len(lines) and y + 20 > 438
                self.text(line + (" …" if more else ""), (x, y), self.small, MUTED)
                y += 20
            y += 8
        elif MODES[self.mode] == "Human vs AI":
            for line in ("You are X (blue). Click a column to drop a piece.",
                         "The AI (O, amber) answers automatically."):
                self.text(line, (x, y), self.small, MUTED)
                y += 20
            y += 10
        else:
            self.text("Exhibition: two AIs play each other automatically.", (x, y), self.small, MUTED)
            y += 30
        self.draw_stats(x, 470)
        self.text("Keys: 1-7 depth · M algorithm · Space AI · B bench · Tab mode",
                  (x, 726), self.small, MUTED)

    def draw_stats(self, x: int, y: int) -> None:
        card = pygame.Rect(x, y, PANEL_W - 44, 190)
        pygame.draw.rect(self.screen, (39, 52, 73), card, border_radius=12)
        st = self.stats
        self.text("Last AI decision", (x + 14, y + 12), self.font)
        if not st.player:
            self.text("No AI move yet.", (x + 14, y + 44), self.small, MUTED)
            return
        algo = "Alpha-Beta" if st.algorithm == "alphabeta" else "Minimax"
        thinking = self.ai_thinking()
        rows = [
            ("Player", f"{st.player} ({'blue' if st.player == PLAYER_X else 'amber'})"),
            ("Algorithm", algo),
            ("Column", "…" if thinking else str(st.column)),
            ("Search value", "…" if thinking else self.fmt_value(st.value)),
            ("Nodes expanded", "…" if thinking else f"{st.nodes:,}"),
            ("Time", "…" if thinking else f"{st.seconds * 1000:,.0f} ms"),
            ("Depth reached", "…" if thinking else f"{st.depth} / {st.depth_target}"
             + ("  (time limit)" if st.timed_out else "")),
        ]
        yy = y + 42
        for k, v in rows:
            if yy > card.bottom - 18:
                break
            self.text(k, (x + 14, yy), self.small, MUTED)
            self.text(v, (x + 190, yy), self.small, TEXT)
            yy += 20

    @staticmethod
    def fmt_value(v: float) -> str:
        if v >= sc.WIN_SCORE:
            return "forced win"
        if v <= -sc.WIN_SCORE:
            return "forced loss"
        return f"{v:+.0f}"


def main() -> None:
    pygame.init()
    pygame.display.set_caption("Connect Four · AI Arena")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    app = ArenaApp(screen)
    clock = pygame.time.Clock()
    while app.running:
        for event in pygame.event.get():
            app.handle(event)
        app.update()
        app.draw()
        clock.tick(60)
    app.cancel_ai()
    pygame.quit()


if __name__ == "__main__":
    main()
