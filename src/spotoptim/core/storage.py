# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Data management utilities for optimization storage, stats, and aggregation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import numpy as np

if TYPE_CHECKING:
    from spotoptim.core.protocol import SpotOptimProtocol


def init_storage(optimizer: SpotOptimProtocol, X0: np.ndarray, y0: np.ndarray) -> None:
    """Initialize storage for optimization.

    Sets up the initial data structures needed for optimization tracking.

    Args:
        optimizer: SpotOptim instance.
        X0 (ndarray): Initial design points in internal scale, shape (n_samples, n_features).
        y0 (ndarray): Function values at X0, shape (n_samples,).
    """
    # repair_natural_X rounds transformed int dims and clips them to the
    # declared bounds (issue #87) so X_ matches what the objective saw.
    optimizer.X_ = optimizer.repair_natural_X(optimizer.inverse_transform_X(X0.copy()))
    optimizer.y_ = y0.copy()
    optimizer.n_iter_ = 0


def update_storage(
    optimizer: SpotOptimProtocol, X_new: np.ndarray, y_new: np.ndarray
) -> None:
    """Update storage (X_, y_) with new evaluation points.

    Appends new design points and their function values to the storage arrays.
    Points are converted from internal scale to original scale before storage.

    Args:
        optimizer: SpotOptim instance.
        X_new (ndarray): New design points in internal scale, shape (n_new, n_features).
        y_new (ndarray): Function values at X_new, shape (n_new,).
    """
    # Natural-scale repair mirrors evaluate_function (issue #87).
    X_new_natural = optimizer.repair_natural_X(optimizer.inverse_transform_X(X_new))
    optimizer.X_ = np.vstack([optimizer.X_, X_new_natural])
    optimizer.y_ = np.append(optimizer.y_, y_new)


def update_stats(optimizer: SpotOptimProtocol) -> None:
    """Update optimization statistics.

    Updates min_y, min_X, counter, and aggregated stats for noisy functions.

    Args:
        optimizer: SpotOptim instance.
    """
    if optimizer.y_ is None or len(optimizer.y_) == 0:
        return

    # Basic stats
    optimizer.min_y = np.min(optimizer.y_)
    optimizer.min_X = optimizer.X_[np.argmin(optimizer.y_)]
    optimizer.counter = len(optimizer.y_)

    # Aggregated stats for noisy functions
    if (optimizer.repeats_initial > 1) or (optimizer.repeats_surrogate > 1):
        optimizer.mean_X, optimizer.mean_y, optimizer.var_y = aggregate_mean_var(
            optimizer, optimizer.X_, optimizer.y_
        )
        # X value of the best mean y value so far
        best_mean_idx = np.argmin(optimizer.mean_y)
        optimizer.min_mean_X = optimizer.mean_X[best_mean_idx]
        # Best mean y value so far
        optimizer.min_mean_y = optimizer.mean_y[best_mean_idx]
        # Variance of the best mean y value so far
        optimizer.min_var_y = optimizer.var_y[best_mean_idx]


def update_success_rate(optimizer: SpotOptimProtocol, y_new: np.ndarray) -> None:
    """Update the rolling success rate of the optimization process.

    A success is counted only if the new value is better (smaller) than the best
    found y value so far. Should be called BEFORE updating optimizer.y_.

    Args:
        optimizer: SpotOptim instance.
        y_new (ndarray): The new function values to consider.
    """
    if not hasattr(optimizer, "_success_history") or optimizer._success_history is None:
        optimizer._success_history = []

    if optimizer.y_ is not None and len(optimizer.y_) > 0:
        best_y_before = min(optimizer.y_)
    else:
        best_y_before = float("inf")

    successes = []
    current_best = best_y_before

    for val in y_new:
        if val < current_best:
            successes.append(1)
            current_best = val
        else:
            successes.append(0)

    optimizer._success_history.extend(successes)
    optimizer._success_history = optimizer._success_history[-optimizer.window_size :]

    window_size = len(optimizer._success_history)
    num_successes = sum(optimizer._success_history)
    optimizer.success_rate = num_successes / window_size if window_size > 0 else 0.0


def get_success_rate(optimizer: SpotOptimProtocol) -> float:
    """Get the current success rate of the optimization process.

    Args:
        optimizer: SpotOptim instance.

    Returns:
        float: The current success rate.
    """
    return float(getattr(optimizer, "success_rate", 0.0) or 0.0)


def aggregate_mean_var(
    optimizer: SpotOptimProtocol, X: np.ndarray, y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate X and y values to compute mean and variance per group.

    For repeated evaluations at the same design point, computes the mean
    function value and variance (using population variance, ddof=0).

    Args:
        optimizer: SpotOptim instance (unused, kept for API consistency).
        X (ndarray): Design points, shape (n_samples, n_features).
        y (ndarray): Function values, shape (n_samples,).

    Returns:
        tuple: (X_agg, y_mean, y_var).
    """
    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError("Invalid input shapes for aggregate_mean_var")

    if X.shape[0] == 0:
        return np.empty((0, X.shape[1])), np.array([]), np.array([])

    _, unique_idx, inverse_idx = np.unique(
        X, axis=0, return_index=True, return_inverse=True
    )

    X_agg = X[unique_idx]

    n_groups = len(unique_idx)
    y_mean = np.zeros(n_groups)
    y_var = np.zeros(n_groups)

    for i in range(n_groups):
        group_mask = inverse_idx == i
        group_y = y[group_mask]
        y_mean[i] = np.mean(group_y)
        y_var[i] = np.var(group_y, ddof=0)

    return X_agg, y_mean, y_var


def compress_upper_outliers(y: np.ndarray, fence: float = 1.5) -> np.ndarray:
    """Apply C1-smooth, strictly monotonic upper-tail compression above a Tukey fence.

    Compresses extreme upper-tail spikes (such as hard-constraint death penalties)
    without distorting the feasible/low-cost region or changing the ordering of
    any points:

        T(y) = y                                      if y <= u
        T(y) = u + iqr * log1p((y - u) / iqr)         if y > u

    where ``u = Q75 + fence * IQR``. When ``max(y) <= u`` (no extreme upper
    outliers), this function is the exact identity. Because ``min(y) <= Q75 <= u``,
    the incumbent value ``y_best`` is always unchanged in physical scale, keeping
    EI/PI acquisition thresholds consistent.

    Args:
        y (ndarray): 1D array of objective values.
        fence (float): Tukey fence multiplier above Q75. Defaults to 1.5.

    Returns:
        ndarray: Transformed (or unchanged) 1D array of the same shape.
    """
    y = np.asarray(y, dtype=float)
    if y.size < 4 or not np.all(np.isfinite(y)):
        return y

    q25, q75 = np.percentile(y, [25, 75])
    iqr = float(q75 - q25)
    if iqr <= 1e-12:
        return y

    u = float(q75 + fence * iqr)
    if float(np.max(y)) <= u:
        return y

    excess = np.maximum(0.0, y - u)
    return np.where(y <= u, y, u + iqr * np.log1p(excess / iqr))
