# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Regression tests for reusing a SpotOptim instance across multiple optimize() calls."""

import numpy as np
import pytest

from spotoptim import SpotOptim
from spotoptim.function import rosenbrock, sphere
from spotoptim.surrogate.kriging import Kriging


def _rosen(X):
    """Equivalent Rosenbrock implementation matching spotoptim.function.rosenbrock."""
    X = np.atleast_2d(X)
    return np.sum(
        100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1 - X[:, :-1]) ** 2, axis=1
    )


def test_reuse_optimizer_identical_function_reproducible():
    """Reusing an optimizer after reassigning an equivalent fun matches Run 1 and a fresh instance."""
    bounds = [(-2, 2), (-2, 2)]

    opt = SpotOptim(fun=_rosen, bounds=bounds, max_iter=25, n_initial=10, seed=42)
    r1 = opt.optimize()

    opt.fun = rosenbrock
    r2 = opt.optimize()

    opt_fresh = SpotOptim(
        fun=rosenbrock, bounds=bounds, max_iter=25, n_initial=10, seed=42
    )
    r_fresh = opt_fresh.optimize()

    for other in (r1, r_fresh):
        np.testing.assert_array_equal(r2.X, other.X)
        np.testing.assert_array_equal(r2.y, other.y)
        np.testing.assert_array_equal(r2.x, other.x)
        assert r2.fun == other.fun
        assert r2.nfev == other.nfev


@pytest.mark.parametrize("x0_init", [None, np.array([1.0, -1.0])])
def test_reuse_optimizer_with_restarts_restores_seed_and_x0(x0_init):
    """Internal restarts must not leak mutated seed or x0 into subsequent optimize() calls."""

    class StagnatingObj:
        def __init__(self):
            self.calls = 0

        def __call__(self, X):
            X = np.atleast_2d(X)
            self.calls += 1
            if self.calls == 1:
                return np.sum(X**2, axis=1)
            return np.full(len(X), 1000.0)

    bounds = [(-5, 5), (-5, 5)]
    seed = 42

    opt = SpotOptim(
        fun=StagnatingObj(),
        bounds=bounds,
        max_iter=20,
        n_initial=5,
        restart_after_n=2,
        restart_inject_best=True,
        x0=x0_init,
        seed=seed,
    )
    expected_x0 = opt.x0.copy() if opt.x0 is not None else None

    r1 = opt.optimize()
    assert len(opt.restarts_results_) > 1, "Run 1 should have triggered a restart"
    assert opt.seed == seed
    if expected_x0 is None:
        assert opt.x0 is None
    else:
        np.testing.assert_array_equal(opt.x0, expected_x0)

    # Second run with fresh stagnating counter must reproduce Run 1 bit-for-bit
    # and still inject Run 2's own first-cycle best point into its second restart.
    opt.fun = StagnatingObj()
    r2 = opt.optimize()
    assert len(opt.restarts_results_) > 1, "Run 2 should have triggered a restart"
    assert opt.seed == seed
    if expected_x0 is None:
        assert opt.x0 is None
    else:
        np.testing.assert_array_equal(opt.x0, expected_x0)

    np.testing.assert_array_equal(r2.X, r1.X)
    np.testing.assert_array_equal(r2.y, r1.y)
    np.testing.assert_array_equal(r2.x, r1.x)
    assert r2.fun == r1.fun

    run2_first_restart_best = opt.restarts_results_[0].x
    run2_second_restart_first_pt = opt.restarts_results_[1].X[0]
    np.testing.assert_allclose(
        run2_second_restart_first_pt, run2_first_restart_best, atol=1e-6
    )


def test_reuse_optimizer_switching_to_different_function():
    """Switching opt.fun after a run with restarts matches a fresh SpotOptim on the new fun."""

    class StagnatingRosen:
        def __init__(self):
            self.calls = 0

        def __call__(self, X):
            X = np.atleast_2d(X)
            self.calls += 1
            if self.calls == 1:
                return rosenbrock(X)
            return np.full(len(X), 1000.0)

    bounds = [(-2, 2), (-2, 2)]
    opt = SpotOptim(
        fun=StagnatingRosen(),
        bounds=bounds,
        max_iter=20,
        n_initial=5,
        restart_after_n=2,
        restart_inject_best=True,
        seed=7,
    )
    opt.optimize()
    assert len(opt.restarts_results_) > 1

    opt.fun = sphere
    r2 = opt.optimize()

    opt_fresh = SpotOptim(
        fun=sphere,
        bounds=bounds,
        max_iter=20,
        n_initial=5,
        restart_after_n=2,
        restart_inject_best=True,
        seed=7,
    )
    r_fresh = opt_fresh.optimize()

    np.testing.assert_array_equal(r2.X, r_fresh.X)
    np.testing.assert_array_equal(r2.y, r_fresh.y)
    np.testing.assert_array_equal(r2.x, r_fresh.x)
    assert r2.fun == r_fresh.fun


def test_reuse_optimizer_exception_still_restores_seed_and_x0():
    """An exception raised mid-run after a restart must still restore seed and x0."""

    class FailingAfterRestart:
        def __init__(self):
            self.calls = 0

        def __call__(self, X):
            X = np.atleast_2d(X)
            self.calls += 1
            if self.calls == 1:
                return np.sum(X**2, axis=1)
            if self.calls <= 3:
                return np.full(len(X), 1000.0)
            raise RuntimeError("boom after restart")

    initial_x0 = np.array([1.0, -1.0])
    opt = SpotOptim(
        fun=FailingAfterRestart(),
        bounds=[(-5, 5), (-5, 5)],
        max_iter=20,
        n_initial=5,
        restart_after_n=2,
        restart_inject_best=True,
        x0=initial_x0,
        seed=13,
    )
    expected_x0 = opt.x0.copy()

    with pytest.raises(RuntimeError, match="boom after restart"):
        opt.optimize()

    assert opt.seed == 13
    np.testing.assert_array_equal(opt.x0, expected_x0)


def test_reuse_optimizer_with_surrogate_list():
    """Reusing an optimizer configured with a surrogate list produces identical results."""
    bounds = [(-2, 2), (-2, 2)]
    opt = SpotOptim(
        fun=sphere,
        bounds=bounds,
        surrogate=[Kriging(seed=0), Kriging(seed=1)],
        prob_surrogate=[0.5, 0.5],
        max_iter=12,
        n_initial=6,
        seed=42,
    )
    r1 = opt.optimize()
    r2 = opt.optimize()

    np.testing.assert_array_equal(r2.X, r1.X)
    np.testing.assert_array_equal(r2.y, r1.y)
    np.testing.assert_array_equal(r2.x, r1.x)
    assert r2.fun == r1.fun


def test_reuse_optimizer_with_tensorboard(tmp_path):
    """Repeated optimize() calls with TensorBoard logging must not crash with AttributeError."""
    pytest.importorskip("torch.utils.tensorboard")

    opt = SpotOptim(
        fun=sphere,
        bounds=[(-2, 2), (-2, 2)],
        max_iter=8,
        n_initial=5,
        seed=42,
        tensorboard_log=True,
        tensorboard_path=str(tmp_path / "tb"),
    )
    r1 = opt.optimize()
    assert opt.tb_writer is None

    r2 = opt.optimize()
    assert opt.tb_writer is None

    np.testing.assert_array_equal(r2.X, r1.X)
    np.testing.assert_array_equal(r2.y, r1.y)
    assert r2.fun == r1.fun


def test_reuse_optimizer_refreshes_objective_names():
    """Reassigning opt.fun refreshes opt.objective_names on the next optimize() call."""

    class NamedObjective:
        def __init__(self, names):
            self.objective_names = names

        def __call__(self, X):
            return sphere(X)

    opt = SpotOptim(
        fun=NamedObjective(["old_loss"]),
        bounds=[(-2, 2), (-2, 2)],
        max_iter=6,
        n_initial=5,
        seed=0,
    )
    assert opt.objective_names == ["old_loss"]

    opt.fun = NamedObjective(["new_loss"])
    opt.optimize()
    assert opt.objective_names == ["new_loss"]
