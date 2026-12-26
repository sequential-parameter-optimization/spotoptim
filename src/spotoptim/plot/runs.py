# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Offline plotting helpers for JSONL logs written by ``JSONLLogger``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from spotoptim.loggers.jsonl import load_jsonl

PathLike = Union[str, Path]


def _load_best_curve(path: PathLike) -> np.ndarray:
    """Return cumulative best objective values from one JSONL run."""
    ys = [
        float(rec["y"])
        for rec in load_jsonl(path)
        if rec.get("type") == "eval" and rec.get("y") is not None
    ]
    if not ys:
        return np.array([], dtype=float)
    return np.minimum.accumulate(np.asarray(ys, dtype=float))


def plot_jsonl_runs(
    runs: Union[Mapping[str, Sequence[PathLike]], Sequence[PathLike]],
    *,
    n_initial: Optional[int] = None,
    log_y: bool = True,
    band: Literal["minmax", "iqr", "std"] = "minmax",
    design_dims: Optional[Tuple[int, int]] = None,
    design_run: Optional[PathLike] = None,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    ylabel: str = "Best objective value",
    show: bool = True,
) -> Tuple[Any, Any]:
    """Compare one or more saved JSONL optimization runs offline.

    Args:
        runs: Either a mapping ``{label: [path1, path2, ...]}`` of grouped
            multi-seed runs or a sequence ``[path1, path2, ...]`` of individual
            JSONL files.
        n_initial: Optional vertical marker for the end of the initial design.
        log_y: Use logarithmic y-axis when all plotted values are positive.
        band: Spread band for grouped runs (``"minmax"``, ``"iqr"``, or ``"std"``).
        design_dims: Optional ``(i, j)`` column indices to display in the
            right-hand design-point scatter panel. Defaults to ``(0, 1)`` when
            ``design_run`` is provided.
        design_run: Optional path to a JSONL file whose evaluated 2D design
            points are plotted in a second panel colored by objective value.
        figsize: Optional Matplotlib figure size.
        title: Optional title for the convergence panel.
        ylabel: Y-axis label for the convergence panel.
        show: Call ``plt.show()`` when ``True``.

    Returns:
        ``(fig, axes)`` where ``axes`` is a single ``Axes`` or an array of
        two ``Axes`` when ``design_run`` is given.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError(
            "plot_jsonl_runs requires matplotlib. "
            "Install with: pip install 'spotoptim[viz]'"
        ) from e

    if band not in ("minmax", "iqr", "std"):
        raise ValueError(f"Unsupported band {band!r}. Expected 'minmax', 'iqr', 'std'.")

    if isinstance(runs, Mapping):
        grouped: Dict[str, Sequence[PathLike]] = dict(runs)
    else:
        grouped = {Path(p).stem: [p] for p in runs}

    has_design = design_run is not None
    if has_design:
        fig_size = figsize if figsize is not None else (11.0, 4.2)
        fig, axes = plt.subplots(1, 2, figsize=fig_size)
        ax_conv, ax_design = axes[0], axes[1]
    else:
        fig_size = figsize if figsize is not None else (7.0, 4.2)
        fig, axes = plt.subplots(1, 1, figsize=fig_size)
        ax_conv, ax_design = axes, None

    all_positive = True
    for label, paths in grouped.items():
        curves = [_load_best_curve(p) for p in paths]
        curves = [c for c in curves if len(c) > 0]
        if not curves:
            continue
        min_len = min(len(c) for c in curves)
        stacked = np.vstack([c[:min_len] for c in curves])
        if np.any(stacked <= 0):
            all_positive = False
        x_axis = np.arange(1, min_len + 1)

        if stacked.shape[0] == 1:
            ax_conv.plot(x_axis, stacked[0], linewidth=2, label=label)
        else:
            center = np.median(stacked, axis=0)
            if band == "minmax":
                lo = np.min(stacked, axis=0)
                hi = np.max(stacked, axis=0)
            elif band == "iqr":
                lo = np.percentile(stacked, 25, axis=0)
                hi = np.percentile(stacked, 75, axis=0)
            else:
                mean = np.mean(stacked, axis=0)
                std = np.std(stacked, axis=0)
                center = mean
                lo = mean - std
                hi = mean + std
                if np.any(lo <= 0):
                    all_positive = False
            ax_conv.plot(
                x_axis,
                center,
                linewidth=2,
                label=f"{label} (median)" if band != "std" else f"{label} (mean)",
            )
            ax_conv.fill_between(x_axis, lo, hi, alpha=0.2)

    if n_initial is not None:
        ax_conv.axvline(
            n_initial,
            color="gray",
            linestyle="--",
            linewidth=1,
            label="End of initial design",
        )
    if log_y and all_positive:
        ax_conv.set_yscale("log")
    ax_conv.set_xlabel("Evaluation")
    ax_conv.set_ylabel(ylabel)
    ax_conv.set_title(title or "Offline Convergence Comparison")
    ax_conv.legend()
    ax_conv.grid(True, alpha=0.3)

    if ax_design is not None and design_run is not None:
        evals = [
            rec
            for rec in load_jsonl(design_run)
            if rec.get("type") == "eval"
            and isinstance(rec.get("x"), Mapping)
            and rec.get("y") is not None
        ]
        if evals:
            keys = list(evals[0]["x"].keys())
            i, j = design_dims if design_dims is not None else (0, 1)
            k1, k2 = keys[i], keys[j]
            xs1 = np.array([float(rec["x"][k1]) for rec in evals])
            xs2 = np.array([float(rec["x"][k2]) for rec in evals])
            ys = np.array([float(rec["y"]) for rec in evals])
            best_i = int(np.argmin(ys))

            if np.all(ys > 0):
                color_vals = np.log10(np.maximum(ys, 1e-12))
                cbar_label = "log10(y)"
            else:
                color_vals = ys
                cbar_label = "y"

            sc = ax_design.scatter(
                xs1,
                xs2,
                c=color_vals,
                cmap="viridis",
                s=55,
                edgecolor="k",
                linewidth=0.4,
            )
            ax_design.scatter(
                xs1[best_i],
                xs2[best_i],
                marker="*",
                s=220,
                color="crimson",
                edgecolor="white",
                linewidth=0.8,
                label=f"Best ({ys[best_i]:.3f})",
            )
            fig.colorbar(sc, ax=ax_design, label=cbar_label)
            ax_design.set_xlabel(k1)
            ax_design.set_ylabel(k2)
            ax_design.set_title("Evaluated Design Points (from JSONL)")
            ax_design.legend()
            ax_design.grid(True, alpha=0.3)

    plt.tight_layout()
    if show:
        plt.show()
    return fig, axes
