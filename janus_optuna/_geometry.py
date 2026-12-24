"""Linear algebra shared by the JANUS samplers. No optimizer dependencies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def check_damping(value):
    if value == "auto":
        return value
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError("Damping must be 'auto' or a finite nonnegative number.")
    return value


def _scale(errors):
    magnitude = np.max(np.abs(errors))
    if magnitude and (magnitude < 1e-80 or magnitude > 1e80):
        return magnitude
    return 1.0


def safe_scale(errors):
    """Preserve relative weights while avoiding extreme squares in auto mode."""
    scale = _scale(errors)
    return errors if scale == 1.0 else errors / scale


def _observed_svd(matrix, source):
    """Use the pre-projection scale so roundoff cannot become a new direction."""
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    tol = max(source.shape) * np.finfo(s.dtype).eps * np.linalg.norm(source)
    rank = np.count_nonzero(s > tol)
    return u[:, :rank], s[:rank], vt[:rank]


def _certifies_full_column_rank(matrix):
    """A shifted Gram test can certify independence. Otherwise use the SVD."""
    gram = matrix.T @ matrix
    gram.flat[::len(gram) + 1] -= max(matrix.shape) * np.finfo(gram.dtype).eps * np.trace(gram)
    try:
        np.linalg.cholesky(gram)
        return True
    except np.linalg.LinAlgError:
        return False


@dataclass
class Projection:
    """Factored inverse and the last uncorrected prediction x - H r."""

    basis: np.ndarray
    left: np.ndarray
    gain: np.ndarray
    right: np.ndarray
    scale: float
    residual: np.ndarray
    point: np.ndarray

    def refine(self, x, errors):
        """Use the latest secant without forming or accumulating dense updates."""
        r = errors if self.scale == 1.0 else errors / self.scale
        delta = r - self.residual
        denom = delta @ delta
        if not denom:
            return None
        raw = x - (self.left @ ((self.right @ r) / self.gain)) @ self.basis
        # H' = H + (dx - H dr) dr.T / ||dr||². The numerator's first
        # factor is exactly the difference between two raw predictions.
        corrected = raw - (raw - self.point) * ((delta @ r) / denom)
        self.point, self.residual = raw, r
        return corrected


def fit_projected(points, errors):
    """Fit one inverse on observed directions and, if identified, a metric."""
    scale = _scale(errors)
    if scale != 1.0:
        errors = errors / scale
    loss = np.einsum("ij,ij->i", errors, errors)
    best = loss.argmin()
    if loss[best] == 0 or np.all(errors == errors[0]):
        return None, None
    # Equalize the norms of the individual contributions to the anchor.
    weights = np.sqrt(loss[best] / loss)
    weights /= weights.sum()
    x, r = weights @ points, weights @ errors
    # Subtract a reference first so constant coordinates cancel exactly.
    delta, change = points - points[best], errors - errors[best]
    delta -= weights @ delta
    change -= weights @ change
    full = False
    if len(points) <= points.shape[1] and _certifies_full_column_rank((points[1:] - points[0]).T):
        # Both matrices span or lie in the hyperplane normal to weights.
        # The minimum-norm coefficients already belong to that hyperplane.
        basis, response = delta, change
    else:
        u, s, vt = _observed_svd(delta, delta)
        if not s.size:
            return None, None
        basis, response = s[:, None] * vt, u.T @ change
        full = len(s) == points.shape[1]
    left, gain, right = _observed_svd(response, change)
    if not gain.size:
        return None, None
    point = x - (left @ ((right @ r) / gain)) @ basis
    model = Projection(basis, left, gain, right, scale, r, point)
    if not full:
        return model, None
    jac = (response.T / s) @ vt
    uncertainty = np.sum((change - u @ response)**2) / np.sum(change**2)
    return model, Geometry.from_jacobian(jac, uncertainty)


def regress(z, y, ridge):
    """Ridge coefficients for centered data, solving on the smaller side."""
    n, d = z.shape
    if ridge == 0:
        return np.linalg.lstsq(z, y, rcond=None)[0]
    if n < d:
        return z.T @ np.linalg.solve(z @ z.T + ridge * np.eye(n), y)
    return np.linalg.solve(z.T @ z + ridge * np.eye(d), z.T @ y)


@dataclass
class Geometry:
    """Eigenpairs of J.T @ J, with implicit zero eigenvalues outside the basis."""

    axes: np.ndarray  # orthonormal rows
    values: np.ndarray
    auto: float

    @classmethod
    def from_metric(cls, metric):
        values, axes = np.linalg.eigh(metric)
        return cls(axes.T, np.maximum(values, 0.0), 1.0)

    @classmethod
    def from_jacobian(cls, jac, uncertainty):
        m, d = jac.shape
        if 2 * m < d:
            _, s, axes = np.linalg.svd(jac, full_matrices=False)
            result = cls(axes, s**2, 0.0)
        else:
            result = cls.from_metric(jac.T @ jac)
        # Both curvature and damping scale quadratically with the residual units.
        result.auto = max(1e-6, uncertainty) * (result.values.sum() / d)
        return result

    def _spectrum(self, damping):
        lam = self.auto if damping == "auto" else damping
        axes, denom = self.axes, self.values + lam
        if lam == 0:
            # Use the numerical range of the metric for the Moore-Penrose inverse.
            keep = denom > self.axes.shape[1] * np.finfo(denom.dtype).eps * denom.max()
            axes, denom = axes[keep], denom[keep]
        if not denom.size or np.any(denom <= 0) or not np.isfinite(denom).all():
            raise np.linalg.LinAlgError("No usable curvature")
        return axes, denom, lam

    def step(self, gradient, damping):
        """Take the minimum-norm step in the supported directions."""
        axes, denom, _ = self._spectrum(damping)
        return -axes.T @ ((axes @ gradient) / denom)

    def _variances(self, damping, trace):
        axes, denom, lam = self._spectrum(damping)
        missing = axes.shape[1] - len(denom)
        if missing and lam == 0:
            raise np.linalg.LinAlgError("Singular exploration metric")
        # Relative weights avoid overflow when the curvature is very small.
        weights = (lam if missing else denom.min()) / denom
        scale = trace / (weights.sum() + missing)
        return weights * scale, scale if missing else 0.0

    def transform(self, noise, damping, trace, jitter=0.0):
        """Apply the symmetric square root, retaining isotropic null-space noise."""
        weights, complement = self._variances(damping, trace)
        base = np.sqrt(complement + jitter)
        shift = np.sqrt(weights + jitter) - base
        return base * noise + ((noise @ self.axes.T) * shift) @ self.axes

    def covariance(self, damping, trace):
        weights, complement = self._variances(damping, trace)
        result = (self.axes.T * (weights - complement)) @ self.axes
        result.flat[::result.shape[0] + 1] += complement
        return result


def fit_scalar(points, scores, ridge):
    """Local quadratic with an isotropic trend and a regularized curvature correction.

    The model is anchored at the best observation. Its kernel avoids building
    all d(d+1)/2 quadratic features. Only positive curvature guides the step.
    """
    n, d = points.shape
    if n < d + 2:
        return None
    best = np.argmin(scores)
    delta = points - points[best]
    radius = np.sqrt(np.sum(delta**2) / n)
    y = scores - scores[best]
    if radius == 0 or y.max() == 0:
        return None
    y = y / y.max()
    z = delta / radius
    gram = z @ z.T
    trend = np.column_stack((z, 0.5 * np.diag(gram)))
    if not _certifies_full_column_rank(trend) and np.linalg.matrix_rank(trend) < d + 1:
        return None
    system = np.zeros((n + d + 1, n + d + 1))
    system[:n, :n] = 0.5 * gram**2 + (ridge / n) * np.eye(n)
    system[:n, n:] = trend
    system[n:, :n] = trend.T
    rhs = np.r_[y, np.zeros(d + 1)]
    # At zero ridge the anchor contributes a zero row and column. The
    # minimum-norm solve also handles repeated sites without adding jitter.
    if ridge == 0:
        coeff = np.linalg.lstsq(system, rhs, rcond=None)[0]
    else:
        coeff = np.linalg.solve(system, rhs)
    hess = z.T @ (coeff[:n, None] * z) + coeff[-1] * np.eye(d)
    geo = Geometry.from_metric(hess / radius**2)
    peak = geo.values.max()
    if peak <= 0:
        return None
    keep = geo.values > 1e-10 * peak
    axes = geo.axes[keep]
    gradient = axes.T @ (axes @ (coeff[n:-1] / radius))
    geo.auto = peak * 1e-6
    return gradient, geo


def fit_residuals(z, sd, residuals, ridge):
    """Use the unexplained fraction of residual variation as relative damping."""
    if np.all(residuals == residuals[0]):
        return None
    centered = residuals - residuals.mean(axis=0)
    coef = regress(z, centered, ridge)
    jac = coef.T / sd
    if not np.any(jac):
        return None
    uncertainty = np.sum((centered - z @ coef)**2) / np.sum(centered**2)
    return jac, Geometry.from_jacobian(jac, uncertainty)
