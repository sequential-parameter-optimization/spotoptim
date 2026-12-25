# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit and regression tests for outlier compression, subset selection, and robot_arm_hard."""

import warnings

import numpy as np

from spotoptim import SpotOptim
from spotoptim.core.storage import compress_upper_outliers
from spotoptim.function.so import robot_arm_hard, sphere


def test_compress_upper_outliers_identity_when_no_outliers():
    """Smooth values with no points above Q75 + 1.5*IQR are returned unchanged."""
    y = np.linspace(0.0, 10.0, 20)
    y_c = compress_upper_outliers(y)
    np.testing.assert_array_equal(y_c, y)


def test_compress_upper_outliers_c1_monotonic_and_preserves_feasible():
    """Extreme upper penalty spikes are compressed while feasible values stay exact."""
    feasible = np.linspace(10.0, 100.0, 16)
    spikes = np.array([1700.0, 4200.0, 6200.0])
    y = np.concatenate([feasible, spikes])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y_c = compress_upper_outliers(y, fence=1.5)

    q25, q75 = np.percentile(y, [25, 75])
    u = q75 + 1.5 * (q75 - q25)
    below = y <= u
    np.testing.assert_array_equal(y_c[below], y[below])
    np.testing.assert_array_equal(np.argsort(y_c), np.argsort(y))
    assert np.max(y_c) < 500.0
    assert np.max(y) == 6200.0

    # Short arrays, constant arrays, and non-finite entries are safe no-ops.
    short = np.array([1.0, 2.0, 1000.0])
    np.testing.assert_array_equal(compress_upper_outliers(short), short)
    const = np.full(10, 5.0)
    np.testing.assert_array_equal(compress_upper_outliers(const), const)
    with_nan = np.array([1.0, 2.0, 3.0, np.nan, 100.0])
    y_nan = compress_upper_outliers(with_nan)
    assert np.isnan(y_nan[3])


def test_fit_select_distant_points_preserves_incumbent_and_unique():
    """Subset selection always preserves the incumbent and returns k unique points."""
    rng = np.random.RandomState(0)
    X = rng.rand(50, 4)
    y = np.sum((X - 0.3) ** 2, axis=1)
    best_idx = int(np.argmin(y))

    opt = SpotOptim(
        fun=sphere,
        bounds=[(0.0, 1.0)] * 4,
        max_surrogate_points=10,
        selection_method="distant",
        seed=0,
    )
    X_sel, y_sel = opt.fit_select_distant_points(X, y, k=10)

    assert X_sel.shape == (10, 4)
    assert y_sel.shape == (10,)
    assert np.min(y_sel) == y[best_idx]
    assert any(np.allclose(row, X[best_idx]) for row in X_sel)
    assert len(np.unique(X_sel, axis=0)) == 10


def test_robot_arm_hard_improves_substantially_out_of_the_box():
    """Exact cookbook robot_arm_hard setup finds a much better solution out of the box."""
    optimizer = SpotOptim(
        fun=robot_arm_hard,
        bounds=[(0.0, 1.0)] * 10,
        max_iter=50,
        n_initial=20,
        seed=42,
        max_surrogate_points=30,
    )
    res = optimizer.optimize()

    init_best = float(np.min(res.y[:20]))
    running_best = np.minimum.accumulate(res.y)
    n_improvements = int(np.sum(running_best[20:] < running_best[19:-1]))

    assert res.fun < 15.0, f"Expected < 15.0 on robot_arm_hard, got {res.fun:.4f}"
    assert res.fun < init_best
    assert n_improvements >= 3


def test_compress_outliers_false_disables_compression():
    """Setting compress_outliers=False passes raw uncompressed y to surrogate.fit."""
    captured = {}

    class RecordingSurrogate:
        def fit(self, X, y):
            captured["y"] = y.copy()
            return self

        def predict(self, X, return_std=False):
            preds = np.zeros(len(X))
            return (preds, np.zeros(len(X))) if return_std else preds

    X = np.linspace(0.0, 1.0, 10).reshape(-1, 1)
    y = np.array([1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 5000.0])

    opt = SpotOptim(
        fun=sphere,
        bounds=[(0.0, 1.0)],
        surrogate=RecordingSurrogate(),
        compress_outliers=False,
        seed=0,
    )
    opt.fit_surrogate(X, y)
    np.testing.assert_array_equal(captured["y"], y)
