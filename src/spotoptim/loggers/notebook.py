# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Live inline Matplotlib logger for interactive Jupyter notebooks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np

from .protocol import BaseLogger

if TYPE_CHECKING:
    from spotoptim.core.protocol import SpotOptimProtocol


class NotebookPlotLogger(BaseLogger):
    """Update an inline Matplotlib convergence plot during Jupyter runs.

    Both ``matplotlib`` and ``IPython`` are imported lazily inside
    ``on_iteration()`` so importing ``spotoptim`` remains lean. If ``IPython``
    is not installed, ``on_iteration()`` returns cleanly without crashing.

    Args:
        figsize: Matplotlib figure size ``(width, height)``.
        log_y: Use a logarithmic y-axis when positive values are available.
        every: Update cadence in iterations. Defaults to ``1``.
        title: Optional plot title. Defaults to an auto-updating step/best title.
        ylabel: Y-axis label.
        show_evaluations: Plot individual evaluation points alongside the
            best-so-far step curve.
    """

    def __init__(
        self,
        figsize: Tuple[float, float] = (7.0, 3.5),
        log_y: bool = False,
        every: int = 1,
        title: Optional[str] = None,
        ylabel: str = "Objective value",
        show_evaluations: bool = True,
    ) -> None:
        self.figsize = figsize
        self.log_y = log_y
        self.every = max(1, int(every))
        self.title = title
        self.ylabel = ylabel
        self.show_evaluations = show_evaluations
        self._iter_count: int = 0

    def on_start(self, optimizer: SpotOptimProtocol) -> None:
        """Reset iteration counter at run start."""
        self._iter_count = 0

    def on_iteration(self, optimizer: SpotOptimProtocol) -> None:
        """Redraw the inline convergence figure inside an IPython frontend."""
        self._iter_count += 1
        if self._iter_count % self.every != 0:
            return

        y_raw = getattr(optimizer, "y_", None)
        if y_raw is None or len(y_raw) == 0:
            return

        try:
            from IPython.display import clear_output, display
        except ImportError:
            return

        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            raise ImportError(
                "NotebookPlotLogger requires matplotlib. "
                "Install with: pip install 'spotoptim[viz]'"
            ) from e

        y = np.asarray(y_raw, dtype=float).ravel()
        valid = np.isfinite(y)
        if not np.any(valid):
            return

        idx = np.arange(len(y))
        y_safe = np.where(valid, y, np.inf)
        best_so_far = np.minimum.accumulate(y_safe)

        clear_output(wait=True)
        fig, ax = plt.subplots(figsize=self.figsize)
        if self.show_evaluations:
            ax.scatter(
                idx[valid],
                y[valid],
                s=18,
                alpha=0.6,
                label="evaluations",
            )
        ax.step(
            idx[np.isfinite(best_so_far)],
            best_so_far[np.isfinite(best_so_far)],
            where="post",
            linewidth=2,
            label="best so far",
        )
        if self.log_y and np.all(y[valid] > 0):
            ax.set_yscale("log")
        step = int(getattr(optimizer, "counter", len(y)))
        ax.set_xlabel("Evaluation")
        ax.set_ylabel(self.ylabel)
        if self.title is not None:
            ax.set_title(self.title)
        else:
            best_val = best_so_far[np.isfinite(best_so_far)][-1]
            ax.set_title(f"Step {step} | best = {best_val:.5g}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        display(fig)
        plt.close(fig)
