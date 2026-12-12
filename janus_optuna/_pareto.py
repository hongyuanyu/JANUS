"""Pareto filtering shared by both JANUS samplers."""

import numpy as np


def _nondominated_indices(losses: np.ndarray) -> np.ndarray:
    """Return the indices of all finite, nondominated rows, including ties.

    All columns must be oriented toward minimization.
    """
    losses = np.asarray(losses, dtype=float)
    keep = np.all(np.isfinite(losses), axis=1)
    for i, point in enumerate(losses):
        if keep[i]:
            dominated = np.all(losses >= point, axis=1) & np.any(losses > point, axis=1)
            keep[dominated] = False
    return np.flatnonzero(keep)
