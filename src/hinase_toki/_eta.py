"""How long is left, from what is done so far."""

from __future__ import annotations

import time
from collections.abc import Sequence


def left(elapsed: float, done: int, total: int, weights: Sequence[float] | None = None) -> float | None:
    """Seconds left after `done` of `total` pieces took `elapsed` s; weights: each piece's size (a phrase's
    seconds), so a long phrase counts for more than a short one. None before anything is done."""
    if done <= 0 or total <= 0:
        return None
    w = list(weights) if weights is not None and len(weights) == total else [1.0] * total
    did = sum(w[:done])
    return elapsed * sum(w[done:]) / did if did > 0 else None


def words(seconds: float | None) -> str:
    """'about 40 s left', 'about 3 min left' ('' when there is nothing to say)."""
    if seconds is None or seconds < 0:
        return ""
    if seconds < 90:
        return f"about {max(5, 5 * round(seconds / 5))} s left"
    return f"about {round(seconds / 60)} min left"


class Clock:
    """A progress callback's memory: started when made (or at `start()`), asked after each piece."""

    def __init__(self, weights: Sequence[float] | None = None) -> None:
        self.weights = weights
        self.t0 = time.perf_counter()

    def start(self) -> None:
        self.t0 = time.perf_counter()

    def line(self, what: str, done: int, total: int) -> str:
        """'phrase 5/14, about 40 s left' (the last piece: 'phrase 14/14')."""
        rest = words(left(time.perf_counter() - self.t0, done, total, self.weights)) if done < total else ""
        return f"{what} {done}/{total}" + (f", {rest}" if rest else "")
