# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Console progress logger for SpotOptim."""

from __future__ import annotations

import sys
import time
from typing import TYPE_CHECKING, List, Literal, Optional, TextIO, Tuple

import numpy as np

from .protocol import BaseLogger, _extract_param_dict

if TYPE_CHECKING:
    from spotoptim.core.protocol import SpotOptimProtocol


class ConsoleLogger(BaseLogger):
    """Print concise optimization progress to a text stream.

    Supports two modes:

    - ``"iteration"``: prints an aligned table row every ``every`` iterations
      showing step, best ``y``, last ``y``, success rate, elapsed time, and
      optionally the best parameter vector.
    - ``"improvement"``: prints a line whenever ``on_eval`` observes a strictly
      better (lower) objective value and records ``(eval_index, y)`` pairs in
      ``self.improvements``.

    Args:
        mode: Logging mode (``"iteration"`` or ``"improvement"``).
        every: Print cadence for ``mode="iteration"``. Defaults to ``1``.
        precision: Decimal digits for objective formatting. Defaults to ``5``.
        show_header: Print a table header in ``mode="iteration"``.
        show_best_x: Append decoded ``best_x`` coordinates to each status line.
        stream: Optional writable text stream. Defaults to ``sys.stdout``.
    """

    def __init__(
        self,
        mode: Literal["iteration", "improvement"] = "iteration",
        every: int = 1,
        precision: int = 5,
        show_header: bool = True,
        show_best_x: bool = False,
        stream: Optional[TextIO] = None,
    ) -> None:
        if mode not in ("iteration", "improvement"):
            raise ValueError(
                f"Unsupported mode {mode!r}. Expected 'iteration' or 'improvement'."
            )
        self.mode = mode
        self.every = max(1, int(every))
        self.precision = max(0, int(precision))
        self.show_header = show_header
        self.show_best_x = show_best_x
        self.stream = stream
        self._t0: Optional[float] = None
        self._iter_count: int = 0
        self._eval_count: int = 0
        self.best_y: float = float("inf")
        self.improvements: List[Tuple[int, float]] = []

    def _emit(self, message: str) -> None:
        target = self.stream if self.stream is not None else sys.stdout
        target.write(message + "\n")
        target.flush()

    def _fmt_y(self, value: float) -> str:
        return f"{value:.{self.precision}f}"

    def on_start(self, optimizer: SpotOptimProtocol) -> None:
        """Reset counters and print the table header when configured."""
        self._t0 = time.perf_counter()
        self._iter_count = 0
        self._eval_count = 0
        self.best_y = float("inf")
        self.improvements = []
        if self.mode == "iteration" and self.show_header:
            header = "step |      best_y |      last_y | succ% | elapsed"
            sep = "-----+-------------+-------------+-------+--------"
            if self.show_best_x:
                header += " | best_x"
                sep += "-+-------"
            self._emit(header)
            self._emit(sep)

    def on_eval(self, optimizer: SpotOptimProtocol, X: np.ndarray, y: float) -> None:
        """Record and print strict improvements in ``mode="improvement"``."""
        eval_idx = self._eval_count
        self._eval_count += 1
        y_val = float(y)
        if not np.isfinite(y_val):
            return
        if y_val < self.best_y:
            self.best_y = y_val
            self.improvements.append((eval_idx, y_val))
            if self.mode == "improvement":
                msg = f"  [new best] eval #{eval_idx}: y = {self._fmt_y(y_val)}"
                if self.show_best_x:
                    params = _extract_param_dict(optimizer, X)
                    msg += f" | x = {params}"
                self._emit(msg)

    def on_iteration(self, optimizer: SpotOptimProtocol) -> None:
        """Print a status row in ``mode="iteration"``."""
        self._iter_count += 1
        if self.mode != "iteration" or (self._iter_count % self.every != 0):
            return
        y_arr = getattr(optimizer, "y_", None)
        if y_arr is None or len(y_arr) == 0:
            return
        elapsed = time.perf_counter() - (self._t0 or time.perf_counter())
        step = int(getattr(optimizer, "counter", len(y_arr)))
        best_y = float(getattr(optimizer, "min_y", np.nanmin(y_arr)))
        last_y = float(y_arr[-1])
        succ = 100.0 * float(getattr(optimizer, "success_rate", 0.0))
        line = (
            f"{step:4d} | {best_y:11.{self.precision}f} | "
            f"{last_y:11.{self.precision}f} | {succ:4.0f}% | {elapsed:6.2f}s"
        )
        if self.show_best_x:
            min_x = getattr(optimizer, "min_X", None)
            if min_x is not None:
                line += f" | {_extract_param_dict(optimizer, min_x)}"
        self._emit(line)

    def on_end(self, optimizer: SpotOptimProtocol) -> None:
        """Print a concise summary when the run finishes."""
        elapsed = time.perf_counter() - (self._t0 or time.perf_counter())
        y_arr = getattr(optimizer, "y_", None)
        n_evals = int(len(y_arr)) if y_arr is not None else self._eval_count
        best_y_raw = getattr(optimizer, "best_y_", None)
        if best_y_raw is None:
            best_y_str = (
                self._fmt_y(self.best_y) if np.isfinite(self.best_y) else "None"
            )
        else:
            best_y_str = self._fmt_y(float(best_y_raw))
        if self.mode == "iteration":
            self._emit(f"Done: {n_evals} evals, best_y={best_y_str} in {elapsed:.2f}s")
        else:
            self._emit(
                f"Done: {n_evals} evals, {len(self.improvements)} improvements, "
                f"best_y={best_y_str} in {elapsed:.2f}s"
            )
