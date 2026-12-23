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

    def _eigen_decomposition(self):
        # A fresh isotropic run already has a known eigensystem. Respect a
        # supplied covariance and any change made before the first draw.
        if (self.generation == 0 and self._B is None
                and np.count_nonzero(self._C) == self._n_dim
                and np.all(self._C.diagonal() == 1.0)):
            self._B = self._C.copy()
            self._D = np.ones(self._n_dim)
        return super()._eigen_decomposition()

    def _sample_solution(self):
        # Applying the diagonal to the random vector first avoids one dense
        # matrix-matrix product per offspring in cmaes 0.13.1.
        basis, scales = self._eigen_decomposition()
        z = self._rng.randn(self._n_dim)
        return self._mean + self._sigma * (basis @ (scales * z))

    def ask_population(self):
        """Draw the usual clipped population in a single RNG call."""
        if self._n_max_resampling:
            return np.array([self.ask() for _ in range(self._popsize)])
        basis, scales = self._eigen_decomposition()
        noise = self._rng.randn(self._popsize, self._n_dim) * scales
        # Preserve the per-point matvec order, including across checkpoints.
        steps = (basis @ noise[..., None])[..., 0]
        points = self._mean + self._sigma * steps
        if self._bounds is not None:
            np.clip(points, self._bounds[:, 0], self._bounds[:, 1], out=points)
        return points

    def tell(self, solutions):
        # Clipping, rounding and external proposals can move points far off
        # a nearly collapsed axis. Bound the standardized displacement on
        # that axis before CMA's exponential step-size update. Keep the
        # original evaluated points, rankings and all unaffected variances.
        basis, scales = self._eigen_decomposition()
        # Rejected explorers do not contribute to the mean step. Including
        # them here would undo successful contraction on stiff problems.
        solutions.sort(key=lambda pair: pair[1])
        offsets = np.asarray([x for x, _ in solutions[:self._mu]]) - self._mean
        # Leave room for squaring both covariance scales and their inverses.
        floor = np.finfo(float).tiny ** 0.25
        self._sigma = max(self._sigma, floor)
        needed = np.maximum(np.max(np.abs(offsets @ basis), axis=0) / (8 * self._sigma), floor)
        mask = scales < needed
        if mask.any():
            axes = basis[:, mask]
            delta = needed[mask] ** 2 - scales[mask] ** 2
            self._C += (axes * delta) @ axes.T
            self._D = np.maximum(scales, needed)
        super().tell(solutions)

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
