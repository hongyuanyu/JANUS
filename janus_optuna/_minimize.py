"""Bounded optimization without a trial database."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from operator import index

import numpy as np
from optuna.distributions import FloatDistribution
from optuna.study import StudyDirection


@dataclass(frozen=True)
class OptimizeResult:
    """Best evaluated point, its loss and the number of objective calls."""

    x: np.ndarray
    fun: float
    nfev: int


def minimize(objective, bounds, *, max_evals, seed=None):
    """Minimize a scalar or a vector of signed residuals over finite box bounds.

    The objective receives a 1-D NumPy array and returns either a finite scalar
    (minimized directly) or a nonempty 1-D vector of fixed length (minimized
    as a sum of squares). The result includes partial final populations.
    Requires the single-objective extra. No study or trial storage is created.
    """
    from janus_optuna.janus import JanusSampler

    if isinstance(max_evals, bool) or index(max_evals) < 1:
        raise ValueError("max_evals must be a positive integer.")
    limits = np.asarray(bounds, dtype=float)
    if (limits.ndim != 2 or not len(limits) or limits.shape[1] != 2
            or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1])):
        raise ValueError("Expected one finite (lower, upper) pair per parameter, lower < upper.")
    space = {i: FloatDistribution(lo, hi) for i, (lo, hi) in enumerate(limits)}
    opt = JanusSampler(seed=seed)._new_optimizer(space, [], StudyDirection.MINIMIZE)
    # All parameters here are continuous, so we can transform a whole batch at once.
    width = (limits[:, 1] - limits[:, 0]) / opt._hi_np
    best = np.inf
    shape = None
    for start in range(0, max_evals, opt._popsize):
        opt._generate()
        batch = opt._pending_xs[:max_evals - start]
        points = np.clip(limits[:, 0] + batch * width, limits[:, 0], limits[:, 1])
        for i, point in enumerate(points):
            if i and opt._projection is not None and opt._refine(i):
                point = np.clip(limits[:, 0] + batch[i] * width, limits[:, 0], limits[:, 1])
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
            opt._unbatched[start + i] = (batch[i], loss)
            opt._record(batch[i], loss, errors, errors is not None)
        if start + len(batch) < max_evals:
            opt._update_es()
    return OptimizeResult(best_x, best, max_evals)
