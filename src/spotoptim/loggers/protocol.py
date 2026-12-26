# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared logging protocol and base class for SpotOptim."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Protocol, Union, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from spotoptim.core.protocol import SpotOptimProtocol


@runtime_checkable
class OptimizationLogger(Protocol):
    """Protocol implemented by SpotOptim optimization loggers.

    Loggers receive lifecycle notifications during an optimization run without
    coupling the core optimizer to any specific backend (JSONL, HTML report,
    Trackio, TensorBoard, MLflow, etc.).
    """

    def on_start(self, optimizer: SpotOptimProtocol) -> None:
        """Called once when an optimization run begins."""
        ...

    def on_eval(self, optimizer: SpotOptimProtocol, X: np.ndarray, y: float) -> None:
        """Called for each evaluated design point ``(X, y)``."""
        ...

    def on_iteration(self, optimizer: SpotOptimProtocol) -> None:
        """Called after the initial design and after each optimization iteration."""
        ...

    def on_end(self, optimizer: SpotOptimProtocol) -> None:
        """Called once when an optimization run finishes or aborts."""
        ...


class BaseLogger:
    """Convenience base class with no-op defaults for ``OptimizationLogger``."""

    def on_start(self, optimizer: SpotOptimProtocol) -> None:
        """No-op start hook."""

    def on_eval(self, optimizer: SpotOptimProtocol, X: np.ndarray, y: float) -> None:
        """No-op evaluation hook."""

    def on_iteration(self, optimizer: SpotOptimProtocol) -> None:
        """No-op iteration hook."""

    def on_end(self, optimizer: SpotOptimProtocol) -> None:
        """No-op end hook."""


def _to_json_scalar(value: Any) -> Union[float, int, str, bool, None]:
    """Convert a NumPy or Python scalar into a JSON-serializable primitive."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    if isinstance(value, np.str_):
        return str(value)
    if isinstance(value, str):
        return value
    return str(value)


def _extract_param_dict(
    optimizer: SpotOptimProtocol, X: np.ndarray
) -> Dict[str, Union[float, int, str, bool, None]]:
    """Convert a 1-D design vector into a JSON-safe ``{name: value}`` dict.

    Handles both reduced-dimension internal vectors and full-dimension vectors,
    and maps integer factor codes back to their string labels when available.
    """
    arr = np.asarray(X).ravel()
    names = getattr(optimizer, "var_name", None)
    all_names = getattr(optimizer, "all_var_name", None)
    factor_maps = getattr(optimizer, "_factor_maps", None) or {}

    if all_names is not None and len(arr) == len(all_names):
        use_names = list(all_names)
    elif names is not None and len(arr) == len(names):
        use_names = list(names)
    else:
        use_names = [f"x{i}" for i in range(len(arr))]

    # Map factor integer codes to labels when the vector matches full dimensions
    red_dim = bool(getattr(optimizer, "red_dim", False))
    ident = getattr(optimizer, "ident", None)
    params: Dict[str, Union[float, int, str, bool, None]] = {}

    # Determine original-dimension index for each element in arr
    if red_dim and ident is not None and len(arr) != len(ident):
        active_indices = [idx for idx, is_fixed in enumerate(ident) if not is_fixed]
    else:
        active_indices = list(range(len(arr)))

    for pos, val in enumerate(arr):
        name = str(use_names[pos]) if pos < len(use_names) else f"x{pos}"
        orig_idx = active_indices[pos] if pos < len(active_indices) else pos
        fmap = factor_maps.get(orig_idx)
        if fmap is not None and not isinstance(val, (str, np.str_)):
            try:
                code = int(round(float(val)))
                if code in fmap:
                    params[name] = str(fmap[code])
                    continue
            except (TypeError, ValueError):
                pass
        params[name] = _to_json_scalar(val)

    return params


def _extract_numeric_param_dict(
    optimizer: SpotOptimProtocol, X: np.ndarray
) -> Dict[str, float]:
    """Convert a 1-D design vector into numeric-only ``{name: float}`` entries."""
    params = _extract_param_dict(optimizer, X)
    numeric: Dict[str, float] = {}
    for key, val in params.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            numeric[key] = float(val)
    return numeric


def _is_noisy(optimizer: SpotOptimProtocol) -> bool:
    """Return True when repeated evaluations are enabled."""
    return (
        getattr(optimizer, "repeats_initial", 1) > 1
        or getattr(optimizer, "repeats_surrogate", 1) > 1
    )
