# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Append-only JSON Lines (JSONL) logger for SpotOptim."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, TextIO, Union

import numpy as np
import pandas as pd

from .protocol import BaseLogger, _extract_param_dict, _is_noisy, _to_json_scalar

if TYPE_CHECKING:
    from spotoptim.core.protocol import SpotOptimProtocol


class JSONLLogger(BaseLogger):
    """Stream optimization events to a local JSON Lines (``.jsonl``) file.

    Each line is a self-contained JSON object with a ``"type"`` field
    (``"start"``, ``"eval"``, ``"iteration"``, or ``"end"``), making it easy
    to tail live runs or load results into pandas/jq/scripts later.

    Args:
        path: Output file path. If ``None``, creates
            ``runs/spotoptim_<YYYYMMDD_HHMMSS>/events.jsonl`` on ``on_start``.
        clean: If ``True``, removes any existing file at ``path`` before writing.
    """

    def __init__(
        self,
        path: Optional[Union[str, Path]] = None,
        clean: bool = False,
    ) -> None:
        self._configured_path: Optional[Path] = Path(path) if path is not None else None
        self.path: Optional[Path] = self._configured_path
        self.clean: bool = clean
        self._fh: Optional[TextIO] = None
        self._eval_index: int = 0
        self._ended: bool = False

    def _write_record(self, record: Dict[str, Any]) -> None:
        if self._fh is None:
            return
        self._fh.write(json.dumps(record, allow_nan=False) + "\n")
        self._fh.flush()

    def on_start(self, optimizer: SpotOptimProtocol) -> None:
        """Open the JSONL file and write run metadata."""
        if self._configured_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.path = Path(f"runs/spotoptim_{timestamp}/events.jsonl")
        else:
            self.path = self._configured_path

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.clean and self.path.exists():
            os.remove(self.path)

        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass

        mode = "w" if self.clean else "a"
        self._fh = open(self.path, mode, encoding="utf-8")
        self._eval_index = 0
        self._ended = False

        var_name = getattr(optimizer, "all_var_name", None) or getattr(
            optimizer, "var_name", None
        )
        var_type = getattr(optimizer, "all_var_type", None) or getattr(
            optimizer, "var_type", None
        )
        record: Dict[str, Any] = {
            "type": "start",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "var_name": [str(v) for v in var_name] if var_name is not None else None,
            "var_type": [str(v) for v in var_type] if var_type is not None else None,
            "max_iter": _to_json_scalar(getattr(optimizer, "max_iter", None)),
            "n_initial": _to_json_scalar(getattr(optimizer, "n_initial", None)),
            "acquisition": _to_json_scalar(getattr(optimizer, "acquisition", None)),
            "seed": _to_json_scalar(getattr(optimizer, "seed", None)),
        }
        self._write_record(record)

    def on_eval(self, optimizer: SpotOptimProtocol, X: np.ndarray, y: float) -> None:
        """Write a single evaluation event."""
        if self._fh is None:
            return

        record: Dict[str, Any] = {
            "type": "eval",
            "eval_index": self._eval_index,
            "x": _extract_param_dict(optimizer, X),
            "y": _to_json_scalar(y),
        }

        y_mo = getattr(optimizer, "y_mo", None)
        if y_mo is not None:
            arr_mo = np.asarray(y_mo)
            if arr_mo.ndim == 2 and self._eval_index < arr_mo.shape[0]:
                record["y_mo"] = [_to_json_scalar(v) for v in arr_mo[self._eval_index]]

        self._write_record(record)
        self._eval_index += 1

    def on_iteration(self, optimizer: SpotOptimProtocol) -> None:
        """Write an iteration summary event."""
        if self._fh is None:
            return
        y_arr = getattr(optimizer, "y_", None)
        if y_arr is None or len(y_arr) == 0:
            return

        record: Dict[str, Any] = {
            "type": "iteration",
            "step": int(getattr(optimizer, "counter", len(y_arr))),
            "min_y": _to_json_scalar(getattr(optimizer, "min_y", None)),
            "last_y": _to_json_scalar(y_arr[-1]),
            "success_rate": _to_json_scalar(getattr(optimizer, "success_rate", None)),
        }
        min_x = getattr(optimizer, "min_X", None)
        if min_x is not None:
            record["best_x"] = _extract_param_dict(optimizer, min_x)

        if _is_noisy(optimizer):
            record["min_mean_y"] = _to_json_scalar(
                getattr(optimizer, "min_mean_y", None)
            )
            record["min_var_y"] = _to_json_scalar(getattr(optimizer, "min_var_y", None))

        self._write_record(record)

    def on_end(self, optimizer: SpotOptimProtocol) -> None:
        """Write the terminal summary record and close the file (idempotent)."""
        if self._ended:
            return
        self._ended = True

        if self._fh is None:
            return

        y_arr = getattr(optimizer, "y_", None)
        best_x = getattr(optimizer, "best_x_", None)
        record: Dict[str, Any] = {
            "type": "end",
            "n_evals": int(len(y_arr)) if y_arr is not None else self._eval_index,
            "n_iter": int(getattr(optimizer, "n_iter_", 0)),
            "best_y": _to_json_scalar(getattr(optimizer, "best_y_", None)),
            "best_x": (
                _extract_param_dict(optimizer, best_x) if best_x is not None else None
            ),
        }
        try:
            self._write_record(record)
        finally:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None


def load_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load JSONL records written by ``JSONLLogger``.

    Args:
        path: Path to the ``.jsonl`` file.

    Returns:
        List of parsed JSON event dictionaries in file order.
    """
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def jsonl_to_dataframe(
    path: Union[str, Path],
    record_type: Literal["eval", "iteration"] = "eval",
) -> pd.DataFrame:
    """Load JSONL events of a given type into a flat ``pandas.DataFrame``.

    Nested ``"x"`` (for ``record_type="eval"``) or ``"best_x"`` (for
    ``record_type="iteration"``) dictionaries are unpacked into top-level
    columns.

    Args:
        path: Path to the ``.jsonl`` file.
        record_type: Event type to filter (``"eval"`` or ``"iteration"``).

    Returns:
        DataFrame with one row per matching JSONL record.
    """
    rows: List[Dict[str, Any]] = []
    nested_key = "x" if record_type == "eval" else "best_x"
    for rec in load_jsonl(path):
        if rec.get("type") != record_type:
            continue
        flat = {k: v for k, v in rec.items() if k != nested_key}
        nested = rec.get(nested_key)
        if isinstance(nested, dict):
            flat.update(nested)
        rows.append(flat)
    return pd.DataFrame(rows)
