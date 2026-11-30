"""Headless smoke test of the Pygame app (run by tests/test_final.py).

Drives the real ArenaApp with the SDL dummy video driver:
  1. Human vs AI: human move, AI answer, undo / redo
  2. AI vs AI: plays a whole game to the end
  3. Benchmarks: B2 with the depth slider dragged to 1 -> AI must block column 3
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "starter"))

import pygame  # noqa: E402

import app as arena  # noqa: E402


def run_until(a, cond, seconds=10.0):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        for event in pygame.event.get():
            a.handle(event)
        a.update()
        a.draw()
        if cond():
            return True
        time.sleep(0.01)
    return False


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((arena.WIDTH, arena.HEIGHT))
    a = arena.ArenaApp(screen)
    idle = lambda: not a.drop and not a.job  # noqa: E731

    # 1. Human vs AI
    assert arena.MODES[a.mode] == "Human vs AI"
    assert a.play(3)
    assert run_until(a, lambda: len(a.history) == 3 and idle()), "AI did not answer"
    assert a.snap.to_move == arena.HUMAN and a.stats.nodes > 0
    a.undo()
    assert len(a.history) == 1 and a.snap.to_move == arena.HUMAN
    a.redo()
    assert len(a.history) == 2

    # 2. AI vs AI to the end
    a.set_mode(arena.MODES.index("AI vs AI"))
    a.depth.update({"X": 2, "O": 3})
    assert run_until(a, lambda: a.is_over() and not a.drop, seconds=90), "exhibition did not finish"

    # 3. Benchmarks + slider
    a.set_mode(arena.MODES.index("Benchmarks"))
    a.load_benchmark(1)  # B2
    slider = a.sliders[0]
    for etype in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
        a.handle(pygame.event.Event(etype, button=1, pos=(slider.rect.x, slider.rect.centery)))
    assert a.depth["O"] == 1
    a.request_ai_move()
    assert run_until(a, lambda: len(a.history) == 2 and idle()), "benchmark move missing"
    assert a.stats.column == 3, a.stats.column

    a.cancel_ai()
    pygame.quit()
    print("APP SMOKE OK")


if __name__ == "__main__":
    main()
