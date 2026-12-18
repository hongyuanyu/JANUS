"""Small adapter for CMA state needed by JANUS and Ray Tune checkpoints."""

import numpy as np
from cmaes import CMA


class JanusCMA(CMA):
    """Keep cmaes internals in one place. Sampling and updates use ask/tell."""

    @property
    def sigma(self):
        return self._sigma

    @property
    def covariance(self):
        return self._C

    @covariance.setter
    def covariance(self, matrix):
        self._C = matrix
        # The optional reshape strategy changes the sampling distribution.
        self._B = self._D = None

    def whitened_norm(self, displacement):
        basis, scales = self._eigen_decomposition()
        return np.linalg.norm((basis.T @ displacement) / np.maximum(scales, 1e-15))

    def __getstate__(self):
        # cmaes deliberately omits the random stream when pickling. Restoring
        # an outstanding Tune batch requires the exact next random draw.
        state = super().__getstate__()
        state["janus_rng"] = self._rng
        return state

    def __setstate__(self, state):
        rng = state.pop("janus_rng")
        super().__setstate__(state)
        self._rng = rng
