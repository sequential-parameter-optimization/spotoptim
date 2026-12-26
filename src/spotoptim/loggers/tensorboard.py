# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""TensorBoard logger implementing the shared OptimizationLogger protocol."""

from __future__ import annotations

import os
import shutil
from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from .protocol import BaseLogger, _is_noisy

if TYPE_CHECKING:
    from spotoptim.core.protocol import SpotOptimProtocol


class TensorBoardLogger(BaseLogger):
    """Log SpotOptim metrics and hyperparameters to TensorBoard.

    Requires the optional ``torch`` extra::

        pip install 'spotoptim[torch]'

    Args:
        path: Directory for TensorBoard event files. If ``None``, defaults to
            ``runs/spotoptim_<YYYYMMDD_HHMMSS>``.
        clean: If ``True``, removes existing logs before starting.
    """

    def __init__(self, path: Optional[str] = None, clean: bool = False) -> None:
        self._configured_path: Optional[str] = path
        self.path: Optional[str] = path
        self.clean: bool = clean
        self._writer: Any = None
        self._ended: bool = False

    def _clean_logs(self) -> None:
        if not self.clean:
            return
        if self._configured_path is not None:
            if os.path.isdir(self._configured_path):
                shutil.rmtree(self._configured_path, ignore_errors=True)
            return
        runs_dir = "runs"
        if os.path.isdir(runs_dir):
            for entry in os.listdir(runs_dir):
                subdir = os.path.join(runs_dir, entry)
                if os.path.isdir(subdir):
                    shutil.rmtree(subdir, ignore_errors=True)

    def on_start(self, optimizer: SpotOptimProtocol) -> None:
        """Lazy-import ``SummaryWriter`` and open the log directory."""
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as e:
            raise ImportError(
                "TensorBoard logging requires PyTorch and tensorboard. "
                "Install with: pip install 'spotoptim[torch]'"
            ) from e

        self._clean_logs()
        if self._configured_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.path = f"runs/spotoptim_{timestamp}"
        else:
            self.path = self._configured_path

        os.makedirs(self.path, exist_ok=True)
        self._writer = SummaryWriter(log_dir=self.path)
        self._ended = False

    def on_eval(self, optimizer: SpotOptimProtocol, X: np.ndarray, y: float) -> None:
        """Log hyperparameters and objective value for one evaluation."""
        if self._writer is None:
            return
        arr = np.asarray(X).ravel()
        names = getattr(optimizer, "var_name", None)
        hparam_dict = {
            (str(names[i]) if names and i < len(names) else f"x{i}"): float(arr[i])
            for i in range(len(arr))
        }
        metric_dict = {"hp_metric": float(y)}
        self._writer.add_hparams(hparam_dict, metric_dict)
        self._writer.flush()

    def on_iteration(self, optimizer: SpotOptimProtocol) -> None:
        """Log scalar summary metrics for the current iteration."""
        if self._writer is None:
            return
        y_arr = getattr(optimizer, "y_", None)
        if y_arr is None or len(y_arr) == 0:
            return

        step = optimizer.counter
        y_last = y_arr[-1]
        var_name = getattr(optimizer, "var_name", None)
        n_dim = getattr(optimizer, "n_dim", 0)

        if not _is_noisy(optimizer):
            self._writer.add_scalars(
                "y_values", {"min": optimizer.min_y, "last": y_last}, step
            )
            self._writer.add_scalar("success_rate", optimizer.success_rate, step)
            for i in range(n_dim):
                param_name = var_name[i] if var_name else f"x{i}"
                self._writer.add_scalar(
                    f"X_best/{param_name}", optimizer.min_X[i], step
                )
        else:
            self._writer.add_scalars(
                "y_values",
                {
                    "min": optimizer.min_y,
                    "mean_best": optimizer.min_mean_y,
                    "last": y_last,
                },
                step,
            )
            self._writer.add_scalar("y_variance_at_best", optimizer.min_var_y, step)
            self._writer.add_scalar("success_rate", optimizer.success_rate, step)
            for i in range(n_dim):
                param_name = var_name[i] if var_name else f"x{i}"
                self._writer.add_scalar(
                    f"X_mean_best/{param_name}", optimizer.min_mean_X[i], step
                )

        self._writer.flush()

    def on_end(self, optimizer: SpotOptimProtocol) -> None:
        """Flush and close the TensorBoard writer (idempotent)."""
        if self._ended:
            return
        self._ended = True
        if self._writer is not None:
            try:
                self._writer.flush()
                self._writer.close()
            finally:
                self._writer = None
