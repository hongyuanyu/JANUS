"""Dense references for the optimized regression and sampling paths."""
import numpy as np
import pytest

from janus_optuna._geometry import Geometry, fit_residuals, fit_scalar, regress, safe_scale


@pytest.mark.parametrize("n,d,m", [(9, 20, 3), (40, 6, 13), (40, 9, 2), (16, 8, 8)])
def test_geometry_matches_dense_reference(n, d, m):
    rng = np.random.default_rng(32)
    z = rng.normal(size=(n, d))
    z -= z.mean(axis=0)
    sd = np.geomspace(0.2, 5.0, d)
    r = rng.normal(size=(n, m))
    jac, geo = fit_residuals(z, sd, r, 0.5)
    expected = np.linalg.solve(z.T @ z + 0.5 * np.eye(d), z.T @ (r - r.mean(0))).T / sd
    np.testing.assert_allclose(jac, expected, atol=1e-12)
    assert geo.axes.shape == (m if 2*m < d else d, d)
    for damping in ("auto", 0.3):
        lam = geo.auto if damping == "auto" else damping
        inv = np.linalg.inv(jac.T @ jac + lam * np.eye(d))
        grad = jac.T @ r[0]
        np.testing.assert_allclose(geo.step(grad, damping), -inv @ grad, atol=1e-10)
        cov = inv * 3.5 / np.trace(inv)
        np.testing.assert_allclose(geo.covariance(damping, 3.5), cov, atol=1e-10)
        factor = geo.transform(np.eye(d), damping, 3.5, jitter=1e-8)
        np.testing.assert_allclose(factor.T @ factor, cov + 1e-8 * np.eye(d), atol=1e-10)


@pytest.mark.parametrize("m", [2, 15])
def test_changing_units_preserves_step_and_covariance(m):
    rng = np.random.default_rng(7)
    z = rng.normal(size=(35, 8))
    z -= z.mean(axis=0)
    r = z @ rng.normal(size=(8, m)) + rng.normal(size=(35, m)) * .03
    def compute(scale):
        errors = safe_scale(scale * r)
        jac, geo = fit_residuals(z, np.ones(8), errors, 1.0)
        return geo.step(jac.T @ errors[0], "auto"), geo.covariance("auto", 1.0)
    step, cov = compute(1.0)
    for c in (1e-150, .001, -5., 1e3, 1e150):
        scaled, sample = compute(c)
        np.testing.assert_allclose(step, scaled, atol=1e-10)
        np.testing.assert_allclose(cov, sample, atol=1e-10)


def test_uninformative_data_and_zero_ridge():
    z = np.ones((9, 4))
    assert fit_residuals(z, np.ones(4), np.full((9, 2), .1), 1.) is None
    assert fit_scalar(z, np.arange(9.), 1.) is None
    np.testing.assert_allclose(regress(z, np.ones(9), 0), .25)
    singular = Geometry.from_jacobian(np.array([[1., 2., 0.]]), .1)
    with pytest.raises(np.linalg.LinAlgError):
        singular.transform(np.eye(3), 0, 1.)


def test_scalar_rank_check_handles_collinear_and_anisotropic_samples():
    x = np.random.default_rng(2).normal(size=(50, 3))
    x[:, 2] = x[:, 1]
    assert fit_scalar(x, (x**2).sum(axis=1), 1.) is None
    # A resolvable column can be too small for the Gram matrix rank test.
    x[:, 2] = 1e-9 * np.linspace(-1., 1., len(x))
    assert fit_scalar(x, (x**2).sum(axis=1), 1.) is not None


def test_local_quadratic_uses_only_positive_curvature_and_is_offset_invariant():
    x = np.random.default_rng(111).normal(size=(40, 5))
    y = np.sum((x - .25)**2, axis=1)
    for scores in (y, 7*y-500):
        g, geo = fit_scalar(x, scores, 1.)
        assert np.all(geo.values >= 0)
        np.testing.assert_allclose(x[y.argmin()] + geo.step(g, "auto"), .25, atol=2e-6)
    assert fit_scalar(x, y * 0, 1.) is None
