# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Analytical test functions for optimization.
"""

from .so import (
    sphere,
    noisy_sphere,
    rosenbrock,
    ackley,
    michalewicz,
    robot_arm_hard,
    lennard_jones,
    robot_arm_obstacle,
    wingwt,
    factor_quadratic,
    FACTOR_QUADRATIC_LEVELS,
)
from .forr08a import aerofoilcd, branin, onevar

__all__ = [
    "sphere",
    "noisy_sphere",
    "rosenbrock",
    "ackley",
    "michalewicz",
    "robot_arm_hard",
    "lennard_jones",
    "robot_arm_obstacle",
    "wingwt",
    "factor_quadratic",
    "FACTOR_QUADRATIC_LEVELS",
    "aerofoilcd",
    "branin",
    "onevar",
    "TorchObjective",
    "SequenceCVObjective",
    "objective_remote",
]

_lazy_map = {
    "TorchObjective": ("spotoptim.function.torch_objective", "TorchObjective"),
    "SequenceCVObjective": (
        "spotoptim.function.sequence_cv_objective",
        "SequenceCVObjective",
    ),
    "objective_remote": ("spotoptim.function.remote", "objective_remote"),
}


def __getattr__(name: str):
    if name in _lazy_map:
        module_path, attr = _lazy_map[name]
        import importlib

        module = importlib.import_module(module_path)
        return getattr(module, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
