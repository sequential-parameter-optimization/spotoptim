# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Optional Trackio live-dashboard logger for SpotOptim."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np

from .protocol import (
    BaseLogger,
    _extract_numeric_param_dict,
    _is_noisy,
    _to_json_scalar,
)

if TYPE_CHECKING:
    from spotoptim.core.protocol import SpotOptimProtocol


class TrackioLogger(BaseLogger):
    """Log SpotOptim runs to a local Trackio dashboard (SQLite-backed).

    Requires the optional ``trackio`` package::

        pip install 'spotoptim[trackio]'

    View logged runs locally with::

        trackio show

    Args:
        project: Trackio project name. Defaults to ``"spotoptim"``.
        name: Optional run name.
        space_id: Optional Hugging Face Space ID for syncing.
        resume: Resume mode passed to ``trackio.init``. Defaults to ``"never"``.
        extra_config: Additional key/value entries merged into run config.
        log_evals: If ``True``, log each individual evaluation point under
            ``eval/*`` keys in addition to per-iteration summary metrics.
    """

    def __init__(
        self,
        project: str = "spotoptim",
        name: Optional[str] = None,
        space_id: Optional[str] = None,
        resume: str = "never",
        extra_config: Optional[Dict[str, Any]] = None,
        log_evals: bool = True,
    ) -> None:
        self.project = project
        self.name = name
        self.space_id = space_id
        self.resume = resume
        self.extra_config = dict(extra_config) if extra_config is not None else {}
        self.log_evals = log_evals
        self._trackio: Any = None
        self._ended: bool = False

    def on_start(self, optimizer: SpotOptimProtocol) -> None:
        """Lazy-import ``trackio`` and start a run."""
        try:
            import trackio  # type: ignore[import-not-found]
        except ImportError as e:
            raise ImportError(
                "Trackio logging requires the 'trackio' package. "
                "Install with: pip install 'spotoptim[trackio]' (or pip install trackio)"
            ) from e

        var_name = getattr(optimizer, "all_var_name", None) or getattr(
            optimizer, "var_name", None
        )
        var_type = getattr(optimizer, "all_var_type", None) or getattr(
            optimizer, "var_type", None
        )
        config: Dict[str, Any] = {
            "var_name": [str(v) for v in var_name] if var_name is not None else None,
            "var_type": [str(v) for v in var_type] if var_type is not None else None,
            "max_iter": _to_json_scalar(getattr(optimizer, "max_iter", None)),
            "n_initial": _to_json_scalar(getattr(optimizer, "n_initial", None)),
            "acquisition": _to_json_scalar(getattr(optimizer, "acquisition", None)),
            "seed": _to_json_scalar(getattr(optimizer, "seed", None)),
            "repeats_initial": _to_json_scalar(
                getattr(optimizer, "repeats_initial", 1)
            ),
            "repeats_surrogate": _to_json_scalar(
                getattr(optimizer, "repeats_surrogate", 1)
            ),
        }
        config.update(self.extra_config)

        trackio.init(
            project=self.project,
            name=self.name,
            config=config,
            space_id=self.space_id,
            resume=self.resume,
        )
        self._trackio = trackio
        self._ended = False

    def on_eval(self, optimizer: SpotOptimProtocol, X: np.ndarray, y: float) -> None:
        """Log a single evaluation point if ``log_evals`` is True."""
        if self._trackio is None or not self.log_evals:
            return
        y_val = _to_json_scalar(y)
        metrics: Dict[str, float] = {}
        if isinstance(y_val, (int, float)):
            metrics["eval/y"] = float(y_val)
        for key, val in _extract_numeric_param_dict(optimizer, X).items():
            metrics[f"eval/{key}"] = val
        if metrics:
            self._trackio.log(metrics)

    def on_iteration(self, optimizer: SpotOptimProtocol) -> None:
        """Log per-iteration summary metrics."""
        if self._trackio is None:
            return
        y_arr = getattr(optimizer, "y_", None)
        if y_arr is None or len(y_arr) == 0:
            return

        step = int(getattr(optimizer, "counter", len(y_arr)))
        metrics: Dict[str, float] = {}
        for key, raw in (
            ("y_min", getattr(optimizer, "min_y", None)),
            ("y_last", y_arr[-1]),
            ("success_rate", getattr(optimizer, "success_rate", None)),
        ):
            val = _to_json_scalar(raw)
            if isinstance(val, (int, float)):
                metrics[key] = float(val)

        if _is_noisy(optimizer):
            for key, raw in (
                ("y_mean_best", getattr(optimizer, "min_mean_y", None)),
                ("y_var_best", getattr(optimizer, "min_var_y", None)),
            ):
                val = _to_json_scalar(raw)
                if isinstance(val, (int, float)):
                    metrics[key] = float(val)
            best_x = getattr(optimizer, "min_mean_X", None)
        else:
            best_x = getattr(optimizer, "min_X", None)

        if best_x is not None:
            for k, v in _extract_numeric_param_dict(optimizer, best_x).items():
                metrics[f"best/{k}"] = v

        if metrics:
            self._trackio.log(metrics, step=step)

    def on_end(self, optimizer: SpotOptimProtocol) -> None:
        """Finish the active Trackio run (idempotent)."""
        if self._ended:
            return
        self._ended = True
        if self._trackio is not None:
            try:
                self._trackio.finish()
            finally:
                self._trackio = None
