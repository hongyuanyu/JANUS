"""Bounded continuous optimization without an Optuna study."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from operator import index
from typing import Callable

import numpy as np

from ._engine import _Engine, dynamic_normalize_params


@dataclass(frozen=True)
class OptimizeResult:
    """Best evaluated point, objective value, evaluated points and reason for stopping.

    During a callback, stop_reason is None unless the target or budget is reached.
    Each callback receives a separate copy of the best point.
    """

    x: np.ndarray
    fun: float
    nfev: int
    stop_reason: str | None = None


def _initialize(bounds, x0, seed):
    limits = np.array(bounds, dtype=float, copy=True)
    if (limits.ndim != 2 or not len(limits) or limits.shape[1] != 2
            or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1])):
        raise ValueError("Expected one finite (lower, upper) pair per parameter, lower < upper.")
    low, high = limits.T
    with np.errstate(over="ignore"):
        spans = high - low
    if not np.isfinite(spans).all() or np.any(spans < 2.0 / np.finfo(float).max):
        raise ValueError("Bound widths are outside the numeric range. Rescale the parameters.")
    start = None
    if x0 is not None:
        start = np.array(x0, dtype=float, copy=True)
        if (start.shape != low.shape or not np.isfinite(start).all()
                or np.any(start < low) or np.any(start > high)):
            raise ValueError("x0 must contain one finite value within bounds per parameter.")

    # Use exactly the same per-range scaling as the Optuna sampler.
    ranges = {s: dynamic_normalize_params({"low": 0., "high": s})["high"]
              for s in set(spans.tolist())}
    upper = np.array([ranges[s] for s in spans])
    width = spans / upper
    center = upper / 2 if start is None else np.clip((start - low) / width, 0., upper)
    return _Engine(np.zeros_like(upper), upper, center, seed=seed), low, high, width, start


def minimize(objective, bounds, *, max_evals: int, seed: int | None = None,
             x0=None, target: float | None = None,
             callback: Callable[[OptimizeResult], bool | None] | None = None,
             vectorized: bool = False) -> OptimizeResult:
    """Minimize a scalar loss or the sum of squares of a signed residual vector.

    Supply one finite (lower, upper) pair per continuous parameter. By default
    objective(x) receives a 1-D NumPy array and returns a finite scalar or a
    nonempty 1-D array of signed errors with fixed length and order.

    max_evals counts evaluated points, including x0 and any partial population.
    x0 initializes the search center and is the first point evaluated.
    Stop when the best loss is <= target, or when callback(result) returns True.
    A callback observes the current best after each point or vectorized batch.

    With vectorized=True the input has shape (n, d). Return (n,) for scalar
    losses or (n, m) for residuals. A whole population is evaluated at once,
    except for a possible shorter final batch. Stops take effect after the
    entire batch. Sequential within-population refinement is unavailable.
    """
    if isinstance(max_evals, (bool, np.bool_)):
        raise ValueError("max_evals must be a positive integer.")
    try:
        max_evals = index(max_evals)
    except TypeError:
        raise TypeError("max_evals must be a positive integer.") from None
    if max_evals < 1:
        raise ValueError("max_evals must be a positive integer.")
    if target is not None:
        if np.ndim(target) or np.asarray(target).dtype.kind not in "iuf" or not isfinite(target):
            raise ValueError("target must be a finite scalar.")
        target = float(target)
    if callback is not None and not callable(callback):
        raise TypeError("callback must be callable.")
    if not isinstance(vectorized, (bool, np.bool_)):
        raise TypeError("vectorized must be a boolean.")

    opt, low, high, width, start = _initialize(bounds, x0, seed)
    best = np.inf
    shape = None
    offset = 0
    while True:
        opt._generate()
        batch = opt._pending_xs[:max_evals - offset]
        points = np.clip(low + batch * width, low, high)
        if offset == 0 and start is not None:
            # Keep the original point exact, even at a bound.
            batch[0] = opt._es.mean
            points[0] = start
        if vectorized:
            values = np.asarray(objective(points.copy()), dtype=float)
            if values.ndim not in (1, 2) or len(values) != len(batch) or not values.size:
                raise ValueError(
                    f"Expected vectorized output ({len(batch)},) for scalar losses or "
                    f"({len(batch)}, m) for signed residuals, m >= 1."
                )
        for i, point in enumerate(points):
            if vectorized:
                value = values[i]
            else:
                if i and opt._projection is not None and opt._refine(i):
                    point = np.clip(low + batch[i] * width, low, high)
                value = np.asarray(objective(point.copy()), dtype=float)
            if value.ndim > 1 or not value.size:
                raise ValueError("Expected a finite scalar or a nonempty, finite residual vector.")
            if shape is not None and value.shape != shape:
                raise ValueError("The objective output shape changed during optimization.")
            shape = value.shape
            if value.ndim:
                errors = value.copy()
                with np.errstate(over="ignore", invalid="ignore"):
                    loss = float(errors @ errors)
            else:
                errors, loss = None, float(value)
            if not isfinite(loss):
                raise ValueError("The objective or sum of squared residuals must be finite.")
            if loss < best:
                best_x, best = point.copy(), loss
            count = offset + i + 1
            opt._unbatched[count - 1] = (batch[i], loss)
            opt._record(batch[i], loss, errors, errors is not None)

            if vectorized and i + 1 < len(batch):
                continue
            reason = None
            if target is not None and best <= target:
                reason = "target"
            elif count == max_evals:
                reason = "max_evals"
            if callback is not None:
                stop = callback(OptimizeResult(best_x.copy(), best, count, reason))
                if stop is not None and not isinstance(stop, (bool, np.bool_)):
                    raise TypeError("callback must return True, False or None.")
                if stop and reason is None:
                    reason = "callback"
            if reason is not None:
                return OptimizeResult(best_x, best, count, reason)
        opt._update_es()
        offset += len(batch)
