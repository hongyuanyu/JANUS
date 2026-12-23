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

    def _sample_solution(self):
        # Applying the diagonal to the random vector first avoids one dense
        # matrix-matrix product per offspring in cmaes 0.13.1.
        basis, scales = self._eigen_decomposition()
        z = self._rng.randn(self._n_dim)
        return self._mean + self._sigma * (basis @ (scales * z))

    def whitened_norm(self, displacement):
        basis, scales = self._eigen_decomposition()
        return np.linalg.norm((basis.T @ displacement) / np.maximum(scales, 1e-15))

    def __getstate__(self):
        # cmaes drops the RNG and packs one triangle of the covariance.
        # Its two halves can differ by a rounding bit after adaptation.
        # Keep both to resume a pending population exactly, including Tune.
        return vars(self).copy()

    def __setstate__(self, state):
        if "janus_rng" in state:  # 0.2 checkpoints
            rng = state.pop("janus_rng")
            super().__setstate__(state)
            self._rng = rng
        else:
            vars(self).update(state)
