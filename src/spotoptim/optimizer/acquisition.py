# SPDX-FileCopyrightText: 2026 bartzbeielstein
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Acquisition function optimization and infill point selection."""

from __future__ import annotations

import warnings

from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np
from scipy.optimize import OptimizeResult, differential_evolution, minimize
from scipy.spatial.distance import cdist

from spotoptim.sampling.design import generate_uniform_design
from spotoptim.tricands import tricands

if TYPE_CHECKING:
    from spotoptim.core.protocol import SpotOptimProtocol


def optimize_acquisition_tricands(optimizer: SpotOptimProtocol) -> np.ndarray:
    """Optimize using geometric infill strategy via triangulation candidates.

    Args:
        optimizer: SpotOptim instance.

    Returns:
        ndarray: The optimized point(s).
    """
    if (
        not hasattr(optimizer, "X_")
        or optimizer.X_ is None
        or len(optimizer.X_) < optimizer.n_dim + 1
    ):
        n_design = max(1, optimizer.acquisition_fun_return_size)
        x0 = generate_uniform_design(optimizer.bounds, n_design, seed=optimizer.rng)

        if optimizer.acquisition_fun_return_size <= 1:
            return x0.flatten()
        return x0

    # Generate candidates
    nmax = max(100 * optimizer.n_dim, optimizer.acquisition_fun_return_size * 50)

    # optimizer.lower/upper are TRANSFORMED-scale bounds, so X_ (natural scale)
    # must be transformed first before normalizing against them — otherwise any
    # log10/sqrt/... dim lands far outside [0, 1] and tricands() raises "X
    # outside of lower/upper bounds" (mirrors try_optimizer_candidates, which
    # already calls optimizer.transform_X before comparing against bounds).
    X_internal = optimizer.transform_X(optimizer.X_)
    span = optimizer.upper - optimizer.lower

    # Normalize to [0, 1] relative to the transformed bounds, clipping away any
    # residual floating-point overshoot at the box edges.
    X_norm = np.clip((X_internal - optimizer.lower) / span, 0.0, 1.0)

    # Generate candidates in [0, 1] space
    X_cands_norm = tricands(
        X_norm,
        nmax=nmax,
        lower=0.0,
        upper=1.0,
        fringe=optimizer.tricands_fringe,
    )

    # Denormalize candidates back to transformed space, clipping into bounds.
    X_cands = np.clip(
        X_cands_norm * span + optimizer.lower, optimizer.lower, optimizer.upper
    )

    # Evaluate acquisition function on all candidates
    acq_values = optimizer._acquisition_function(X_cands.T)

    # Sort indices (smallest is best because of negation)
    sorted_indices = np.argsort(acq_values)

    # Select top n
    top_n = min(optimizer.acquisition_fun_return_size, len(sorted_indices))
    best_indices = sorted_indices[:top_n]
    return X_cands[best_indices]


def prepare_de_kwargs(optimizer: SpotOptimProtocol, x0=None):
    """Prepare kwargs for differential_evolution, extracting options if necessary.

    Args:
        optimizer: SpotOptim instance.
        x0: Initial point (unused, kept for API compatibility).

    Returns:
        dict: Filtered kwargs for differential_evolution.
    """
    kwargs = (optimizer.config.acquisition_optimizer_kwargs or {}).copy()

    # Extract 'options' if present (compatibility with minimize structure)
    if "options" in kwargs and isinstance(kwargs["options"], dict):
        options = kwargs.pop("options")
        kwargs.update(options)

    # Define valid arguments for differential_evolution
    valid_de_args = {
        "strategy",
        "maxiter",
        "popsize",
        "tol",
        "mutation",
        "recombination",
        "seed",
        "callback",
        "disp",
        "polish",
        "init",
        "atol",
        "updating",
        "workers",
        "constraints",
        "x0",
    }

    # Filter kwargs to only include valid DE arguments
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_de_args}

    # Set defaults if not provided
    if "maxiter" not in filtered_kwargs:
        filtered_kwargs["maxiter"] = 1000

    return filtered_kwargs


# Normalized-space margin used to pull a warm-start x0 strictly inside the unit
# interval that scipy's DifferentialEvolutionSolver validates against. It must
# exceed the ~1e-16 rounding granularity of that rescaling by several orders of
# magnitude (robust) while staying negligible in parameter space (faithful).
_DE_X0_NORM_MARGIN = 1e-12


def sanitize_de_x0(
    x0: np.ndarray, bounds: Optional[List[Tuple[float, float]]]
) -> Optional[np.ndarray]:
    """Make a warm-start ``x0`` acceptable to scipy ``differential_evolution``.

    ``DifferentialEvolutionSolver`` does not validate ``x0`` against the raw box
    ``[lower, upper]``. It rescales every coordinate into a unit interval using
    ``scaled = (x0 - mid) * recip + 0.5`` with ``mid = (lower + upper) / 2`` and
    ``recip = 1 / |upper - lower|`` (``0`` when ``lower == upper``), then rejects
    the whole run if any ``scaled`` falls outside ``[0, 1]``.

    An incumbent that legitimately sits *on* a box bound (optimizers converge to
    corners; clipped warm-starts and estimator defaults land exactly on a bound)
    can rescale to a hair outside ``[0, 1]`` purely from floating-point rounding
    — e.g. ``0.01`` on the bound ``(0.01, 100.0)`` normalizes to ``-1.1e-16``.
    A raw-space nudge such as ``np.nextafter`` cannot repair this: one ULP at a
    small bound (``~1.7e-18`` at ``0.01``) is far below the rounding granularity
    of the rescaling at the span's magnitude, so the nudged value normalizes to
    the same out-of-range number. The nudge is simply in the wrong metric.

    This helper therefore clamps in scipy's *own* normalized metric and maps the
    result back with scipy's exact inverse, leaving an already-valid ``x0``
    untouched (bit-for-bit) and returning ``None`` only if a coordinate cannot be
    made interior — in which case the caller drops the optional warm-start.

    Args:
        x0 (ndarray): Candidate warm-start point in internal (transformed) scale,
            shape ``(n_features,)``.
        bounds (list of tuple): Per-dimension ``(lower, upper)`` bounds in
            internal scale, exactly as passed to ``differential_evolution``.

    Returns:
        Optional[ndarray]: ``x0`` unchanged when scipy already accepts it; a
        minimally adjusted copy guaranteed to pass scipy's check; or ``None``
        when no acceptable point exists — ``bounds`` is ``None``, ``x0`` is not
        all finite, or a coordinate cannot be made interior. ``None`` simply
        drops the optional warm-start for that infill.

    Examples:
        ```{python}
        import numpy as np
        from spotoptim.optimizer.acquisition import sanitize_de_x0

        # An incumbent exactly on the lower bound of a wide span: the raw value
        # normalizes just below 0 and scipy would reject it.
        bounds = [(0.01, 100.0)]
        x0 = np.array([0.01])
        fixed = sanitize_de_x0(x0, bounds)
        lb, ub = 0.01, 100.0
        mid, span = 0.5 * (lb + ub), abs(ub - lb)
        scaled = (fixed[0] - mid) / span + 0.5
        print(f"accepted by scipy: {0.0 <= scaled <= 1.0}")
        print(f"distance from incumbent: {fixed[0] - 0.01:.2e}")
        ```
    """
    if bounds is None:
        return None
    x0 = np.asarray(x0, dtype=float).ravel()
    # A non-finite incumbent is pathological; never use it as a warm-start.
    if not np.all(np.isfinite(x0)):
        return None
    lower = np.array([b[0] for b in bounds], dtype=float)
    upper = np.array([b[1] for b in bounds], dtype=float)

    # scipy's exact rescaling constants (see DifferentialEvolutionSolver.__init__
    # and _unscale_parameters): note span uses |upper - lower|, so reversed
    # bounds are handled identically to scipy.
    mid = 0.5 * (lower + upper)
    span = np.abs(lower - upper)
    with np.errstate(divide="ignore", invalid="ignore"):
        recip = np.where(span > 0.0, 1.0 / span, 0.0)

    scaled = (x0 - mid) * recip + 0.5

    # Fast path: scipy already accepts every coordinate -> leave x0 untouched so
    # currently-working runs stay bit-for-bit identical.
    if not np.any((scaled < 0.0) | (scaled > 1.0)):
        return x0

    # Clamp in scipy's normalized metric, then map back with its exact inverse
    # (_scale_parameters: x = mid + (scaled - 0.5) * span).
    scaled = np.clip(scaled, _DE_X0_NORM_MARGIN, 1.0 - _DE_X0_NORM_MARGIN)
    x0_fixed = mid + (scaled - 0.5) * span

    # Defense in depth: re-run scipy's exact check and drop x0 if any residual
    # rounding still leaves a coordinate outside the unit interval. With finite
    # x0 and finite bounds this is algebraically unreachable (the margin is far
    # above the round-trip rounding error); it guards against future drift.
    check = (x0_fixed - mid) * recip + 0.5
    if not np.all(np.isfinite(x0_fixed)) or np.any((check < 0.0) | (check > 1.0)):
        return None
    return x0_fixed


def optimize_acquisition_de(optimizer: SpotOptimProtocol) -> np.ndarray:
    """Optimize using differential evolution.

    Args:
        optimizer: SpotOptim instance.

    Returns:
        ndarray: The optimized point(s).
    """
    # Variables to capture population from callback
    population = None
    population_energies = None

    # Determine which "best" to use
    if (optimizer.repeats_initial > 1 or optimizer.repeats_surrogate > 1) and hasattr(
        optimizer, "min_mean_X"
    ):
        best_x = optimizer.min_mean_X
    else:
        best_x = optimizer.best_x_

    if best_x is not None:
        best_x = optimizer.transform_X(best_x)
        # Make x0 acceptable to scipy's differential_evolution, which validates
        # x0 in a NORMALIZED metric rather than the raw box. An incumbent on a
        # box bound can otherwise be rejected by floating-point rounding; a
        # raw-space nudge (np.nextafter) is in the wrong metric and too small to
        # survive scipy's rescaling when |bound| << span (see sanitize_de_x0).
        best_x = sanitize_de_x0(best_x, optimizer.bounds)
        # Draw unconditionally within this branch so the RNG stream is identical
        # whether or not sanitization succeeds; drop the optional warm-start if
        # it could not be sanitized.
        use_x0 = optimizer.rng.rand() < optimizer.de_x0_prob
        best_X = best_x if (best_x is not None and use_x0) else None
    else:
        best_X = None

    def callback(intermediate_result: OptimizeResult):
        nonlocal population, population_energies
        if hasattr(intermediate_result, "population"):
            population = intermediate_result.population
            population_energies = intermediate_result.population_energies

    result = differential_evolution(
        func=optimizer._acquisition_function,
        bounds=optimizer.bounds,
        seed=optimizer.rng,
        callback=callback,
        x0=best_X,
        vectorized=True,
        **prepare_de_kwargs(optimizer, best_X),
    )

    best_local_x = None
    if best_x is not None and optimizer.bounds is not None:
        lower = np.array([b[0] for b in optimizer.bounds], dtype=float)
        upper = np.array([b[1] for b in optimizer.bounds], dtype=float)
        if (
            best_x.shape == lower.shape
            and np.all(np.isfinite(lower))
            and np.all(np.isfinite(upper))
        ):
            span = upper - lower
            de_val = (
                float(result.fun)
                if np.isfinite(getattr(result, "fun", np.nan))
                else float(optimizer._acquisition_function(result.x))
            )
            best_local_val = de_val
            for scale in (0.05, 0.15, 0.30):
                x_init = np.clip(
                    best_x + optimizer.rng.normal(0.0, scale, size=len(best_x)) * span,
                    lower,
                    upper,
                )
                try:
                    local_res = minimize(
                        fun=optimizer._acquisition_function,
                        x0=x_init,
                        method="L-BFGS-B",
                        bounds=optimizer.bounds,
                        options={"maxiter": 50},
                    )
                    if np.all(np.isfinite(local_res.x)) and np.isfinite(local_res.fun):
                        local_val = float(local_res.fun)
                        if local_val < best_local_val:
                            best_local_val = local_val
                            best_local_x = np.clip(local_res.x, lower, upper)
                except Exception:
                    continue

    if optimizer.acquisition_fun_return_size > 1:
        candidates = (
            [best_local_x, result.x] if best_local_x is not None else [result.x]
        )
        if population is not None and population_energies is not None:
            sorted_indices = np.argsort(population_energies)
            top_n = min(optimizer.acquisition_fun_return_size, len(sorted_indices))
            for idx in sorted_indices:
                if len(candidates) >= top_n:
                    break
                cand = population[idx]
                if not any(
                    np.allclose(cand, existing, atol=1e-12, rtol=0.0)
                    for existing in candidates
                ):
                    candidates.append(cand)
        return np.array(candidates[: optimizer.acquisition_fun_return_size])

    if best_local_x is not None:
        return best_local_x

    return result.x


def optimize_acquisition_scipy(optimizer: SpotOptimProtocol) -> np.ndarray:
    """Optimize using scipy.optimize.minimize interface (default).

    Args:
        optimizer: SpotOptim instance.

    Returns:
        ndarray: The optimized acquisition function values.

    Raises:
        ValueError: If acquisition optimizer is not a string or callable.
    """
    # Generate random x0 within bounds
    low = np.array([b[0] for b in optimizer.bounds])
    high = np.array([b[1] for b in optimizer.bounds])
    x0 = optimizer.rng.uniform(low, high)

    if isinstance(optimizer.acquisition_optimizer, str):
        kwargs = optimizer.config.acquisition_optimizer_kwargs or {}

        run_kwargs = kwargs.copy()
        if "method" not in run_kwargs:
            run_kwargs["method"] = optimizer.acquisition_optimizer

        # Define valid arguments for minimize()
        valid_minimize_args = {
            "args",
            "method",
            "jac",
            "hess",
            "hessp",
            "constraints",
            "tol",
            "callback",
            "options",
        }

        # Move any argument that is NOT a valid minimize() argument into 'options'
        if "options" not in run_kwargs:
            run_kwargs["options"] = {}

        keys_to_move = [k for k in run_kwargs if k not in valid_minimize_args]
        for k in keys_to_move:
            run_kwargs["options"][k] = run_kwargs.pop(k)

        result = minimize(
            fun=optimizer._acquisition_function,
            x0=x0,
            bounds=optimizer.bounds,
            **run_kwargs,
        )
    elif callable(optimizer.acquisition_optimizer):
        result = optimizer.acquisition_optimizer(
            fun=optimizer._acquisition_function, x0=x0, bounds=optimizer.bounds
        )
    else:
        raise ValueError(
            f"Unknown acquisition optimizer type: {type(optimizer.acquisition_optimizer)}"
        )

    if optimizer.acquisition_fun_return_size > 1:
        return result.x.reshape(1, -1)

    return result.x


def try_optimizer_candidates(
    optimizer: SpotOptimProtocol,
    n_needed: int = 1,
    current_batch: Optional[List[np.ndarray]] = None,
) -> List[np.ndarray]:
    """Try candidates proposed by the acquisition result optimizer.

    Args:
        optimizer: SpotOptim instance.
        n_needed (int): Number of candidates needed.
        current_batch (list): Points already selected in current iteration.

    Returns:
        List[ndarray]: List of unique valid candidate points found.
    """
    valid_candidates = []
    if current_batch is None:
        current_batch = []

    try:
        x_next_candidates = optimizer.optimize_acquisition_func()
    except Exception as err:
        # Any acquisition-optimizer failure (e.g. an out-of-bounds tricands
        # candidate on a mixed-scale problem, or a restart-injected factor
        # string reaching a numeric optimizer) degrades to an empty candidate
        # set here, so suggest_next_infill_point() falls through to the
        # existing acquisition_failure_strategy fallback instead of aborting
        # optimize() entirely.
        warnings.warn(
            f"Acquisition optimizer failed ({err}); falling back to the "
            f"{optimizer.acquisition_failure_strategy!r} infill strategy.",
            RuntimeWarning,
            stacklevel=2,
        )
        return []

    # Ensure iterable of 1D arrays
    if x_next_candidates.ndim == 1:
        obs_candidates = [x_next_candidates]
    else:
        obs_candidates = [
            x_next_candidates[i] for i in range(x_next_candidates.shape[0])
        ]

    X_transformed = optimizer.transform_X(optimizer.X_)

    # Helper to check if a point is valid
    def is_valid(p, reference_set):
        # Internal scale: transformed int dims stay continuous (issue #87).
        p_rounded = optimizer.repair_non_numeric(
            p.reshape(1, -1), optimizer.internal_var_type
        )[0]
        p_2d = p_rounded.reshape(1, -1)
        x_new, _ = optimizer.select_new(
            A=p_2d, X=reference_set, tolerance=optimizer.tolerance_x
        )
        return p_rounded if x_new.shape[0] > 0 else None

    for i, x_next in enumerate(obs_candidates):
        if len(valid_candidates) >= n_needed:
            break

        ref_list = [X_transformed]
        if current_batch:
            ref_list.append(np.array(current_batch))
        if valid_candidates:
            ref_list.append(np.array(valid_candidates))

        if len(ref_list) > 1:
            reference_set = np.vstack(ref_list)
        else:
            reference_set = ref_list[0]

        candidate = is_valid(x_next, reference_set)

        if candidate is not None:
            valid_candidates.append(candidate)
        elif optimizer.verbose:
            print(
                f"Optimizer candidate {i + 1}/{len(obs_candidates)} was duplicate/invalid."
            )

    return valid_candidates


def remove_nan(
    optimizer: SpotOptimProtocol,
    X: np.ndarray,
    y: np.ndarray,
    stop_on_zero_return: bool = True,
) -> tuple:
    """Remove rows where y contains NaN or inf values.

    Args:
        optimizer: SpotOptim instance.
        X (ndarray): Design matrix, shape (n_samples, n_features).
        y (ndarray): Objective values, shape (n_samples,).
        stop_on_zero_return (bool): If True, raise error when all values are removed.

    Returns:
        tuple: (X_clean, y_clean) with NaN/inf rows removed.

    Raises:
        ValueError: If all values are NaN/inf and stop_on_zero_return is True.
    """
    finite_mask = np.isfinite(y)

    if not np.any(finite_mask):
        msg = "All objective function values are NaN or inf."
        if stop_on_zero_return:
            raise ValueError(msg)
        else:
            if optimizer.verbose:
                print(f"Warning: {msg} Returning empty arrays.")
            return np.array([]).reshape(0, X.shape[1]), np.array([])

    n_removed = np.sum(~finite_mask)
    if n_removed > 0 and optimizer.verbose:
        print(f"Warning: Removed {n_removed} sample(s) with NaN/inf values")

    return X[finite_mask], y[finite_mask]


def handle_acquisition_failure(optimizer: SpotOptimProtocol) -> np.ndarray:
    """Handle acquisition failure by proposing new design points.

    Args:
        optimizer: SpotOptim instance.

    Returns:
        ndarray: New design point as a fallback, shape (n_features,).
    """
    if optimizer.acquisition_failure_strategy == "random":
        if optimizer.verbose:
            print("Acquisition failure: Using random space-filling design as fallback.")
        x_new_unit = optimizer.lhs_sampler.random(n=1)[0]
        x_new = optimizer.lower + x_new_unit * (optimizer.upper - optimizer.lower)

    # Internal scale: transformed int dims stay continuous (issue #87).
    return optimizer.repair_non_numeric(
        x_new.reshape(1, -1), optimizer.internal_var_type
    )[0]


def try_fallback_strategy(
    optimizer: SpotOptimProtocol,
    max_attempts: int = 10,
    current_batch: Optional[List[np.ndarray]] = None,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Try fallback strategy (e.g. random search) to find a unique point.

    Args:
        optimizer: SpotOptim instance.
        max_attempts (int): Maximum number of fallback attempts.
        current_batch (list): Points already selected in current iteration.

    Returns:
        Tuple[Optional[ndarray], ndarray]:
            - The first element is the unique valid candidate point if found, else None.
            - The second element is the last attempted point.
    """
    x_last = None
    if current_batch is None:
        current_batch = []

    X_transformed = optimizer.transform_X(optimizer.X_)

    for attempt in range(max_attempts):
        if optimizer.verbose:
            print(
                f"Fallback attempt {attempt + 1}/{max_attempts}: Using fallback strategy"
            )
        x_next = optimizer._handle_acquisition_failure()

        # Internal scale: transformed int dims stay continuous (issue #87).
        x_next_rounded = optimizer.repair_non_numeric(
            x_next.reshape(1, -1), optimizer.internal_var_type
        )[0]
        x_last = x_next_rounded

        x_next_2d = x_next_rounded.reshape(1, -1)

        ref_list = [X_transformed]
        if len(current_batch) > 0:
            ref_list.append(np.array(current_batch))

        if len(ref_list) > 1:
            reference_set = np.vstack(ref_list)
        else:
            reference_set = ref_list[0]

        x_new, _ = optimizer.select_new(
            A=x_next_2d, X=reference_set, tolerance=optimizer.tolerance_x
        )

        if x_new.shape[0] > 0:
            return x_next_rounded, x_last

    return None, x_last


def optimize_acquisition_func(optimizer: SpotOptimProtocol) -> np.ndarray:
    """Optimize the acquisition function to find the next point to evaluate.

    Args:
        optimizer: SpotOptim instance.

    Returns:
        ndarray: The optimized point(s).
    """
    if optimizer.acquisition_optimizer == "tricands":
        return optimizer._optimize_acquisition_tricands()
    elif optimizer.acquisition_optimizer == "differential_evolution":
        return optimizer._optimize_acquisition_de()
    elif optimizer.acquisition_optimizer == "de_tricands":
        val = optimizer.rng.rand()
        if val < optimizer.prob_de_tricands:
            return optimizer._optimize_acquisition_de()
        else:
            return optimizer._optimize_acquisition_tricands()
    else:
        return optimizer._optimize_acquisition_scipy()


def select_new(
    optimizer: SpotOptimProtocol, A: np.ndarray, X: np.ndarray, tolerance: float = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """Select rows from A that are not in X.

    Args:
        optimizer: SpotOptim instance.
        A (ndarray): Array with new values.
        X (ndarray): Array with known values.
        tolerance (float): Tolerance value for comparison. Defaults to 0.

    Returns:
        tuple: (new_values, is_new_mask).
    """
    if len(X) == 0:
        return A, np.ones(len(A), dtype=bool)

    dists = cdist(A, X, metric=optimizer.min_tol_metric)
    is_duplicate = np.any(dists <= tolerance, axis=1)
    ind = is_duplicate
    return A[~ind], ~ind


def suggest_next_infill_point(optimizer: SpotOptimProtocol) -> np.ndarray:
    """Suggest next point to evaluate (dispatcher).

    Args:
        optimizer: SpotOptim instance.

    Returns:
        ndarray: Next point(s) to evaluate in Transformed and Mapped Space.
            Shape is (n_infill_points, n_features).
    """
    # 1. Optimizer candidates
    candidates = []
    opt_candidates = optimizer._try_optimizer_candidates(
        n_needed=optimizer.n_infill_points, current_batch=candidates
    )
    candidates.extend(opt_candidates)

    if len(candidates) >= optimizer.n_infill_points:
        return np.vstack(candidates)

    # 2. Try fallback strategy to fill remaining slots
    while len(candidates) < optimizer.n_infill_points:
        cand, x_last = optimizer._try_fallback_strategy(
            max_attempts=10, current_batch=candidates
        )
        if cand is not None:
            candidates.append(cand)
        else:
            if optimizer.verbose:
                print(
                    "Warning: Could not fill all infill points with unique candidates."
                )
            break

    if len(candidates) > 0:
        return np.vstack(candidates)

    # 3. Return last attempt (duplicate) if absolutely nothing found
    if optimizer.verbose:
        print(
            "Warning: Could not find unique point after optimization candidates "
            "and fallback attempts. Returning last candidate (duplicate)."
        )

    if x_last is None:
        x_next = optimizer._handle_acquisition_failure()
        return x_next.reshape(1, -1)

    return x_last.reshape(1, -1)
