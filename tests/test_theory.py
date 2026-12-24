"""Check residual projections, scalar fits and recovery probes on small examples."""

from itertools import permutations, product

import numpy as np
import pytest
from numpy.testing import assert_allclose

from janus_optuna._geometry import fit_projected, fit_scalar
from janus_optuna._restart import ScalarRecovery


def test_three_response_directions_need_four_generic_sites_for_full_coverage():
    rng = np.random.default_rng(104)
    sites = rng.normal(size=(4, 100))
    jac = np.linalg.qr(rng.normal(size=(100, 3)))[0].T
    target = np.array([1., -2., 3.])

    def residual(x):
        return np.r_[jac @ x - target, 2.]  # The last channel is unreachable.

    for n in (3, 4):
        window = sites[:n]
        model, _ = fit_projected(window, np.array([residual(x) for x in window]))
        best = residual(model.point)
        for x in window:
            diff = jac @ (x - model.point)
            assert_allclose(residual(x) @ residual(x), best @ best + diff @ diff)
        if n == 3:
            assert best @ best > 4.01
        else:
            assert_allclose(best, [0., 0., 0., 2.], atol=1e-12)


def test_numerical_truncation_loses_the_discarded_residual_energy():
    sites = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    jac = np.diag([1e18, 1.])
    b = np.array([0., 3.])
    model, _ = fit_projected(sites, sites @ jac.T + b)
    assert model.gain.size == 1
    # The full model has a root at (0, -3). Only the first channel survives.
    discarded = np.diag([0., 1.]) @ model.residual
    actual = jac @ model.point + b
    assert_allclose(actual @ actual, discarded @ discarded, atol=1e-12)
    assert_allclose(actual @ actual, 9.)


def test_undetected_direction_can_require_opposite_solutions():
    # Four queries in R^4 reveal one of two response directions.
    sites = np.vstack((np.zeros(4), np.eye(4)[:3]))
    predictions = []
    for sign in (-1, 1):
        jac = np.array([[1., 0., 0., 0.], [0., 0., 0., sign]])
        predictions.append(sites @ jac.T + [0., 1.])
        full = np.vstack((sites, [0., 0., 0., 2.]))
        model, _ = fit_projected(full, full @ jac.T + [0., 1.])
        assert_allclose(model.point[[0, 3]], [0., -sign], atol=1e-12)
    assert_allclose(*predictions)


@pytest.mark.parametrize("n", [4, 13])
def test_raw_step_commutes_with_invertible_parameter_changes(n):
    rng = np.random.default_rng(303)
    x = rng.normal(size=(n, 6))
    r = rng.normal(size=(n, 4))
    transform = np.eye(6) + np.triu(rng.normal(size=(6, 6)), 1)
    offset = rng.normal(size=6)
    embed = np.linalg.qr(rng.normal(size=(7, 4)))[0]
    order = rng.permutation(n)
    raw, _ = fit_projected(x, r)
    changed, _ = fit_projected(x[order] @ transform.T + offset, -3 * r[order] @ embed.T)
    assert_allclose(changed.point, transform @ raw.point + offset, atol=1e-11)


def test_identical_scalar_scores_hide_two_different_roots():
    x = np.array([[0.], [1.]])
    first, second = 1 + x, 1 - 3 * x
    assert_allclose(first**2, second**2)
    assert_allclose(fit_projected(x, first)[0].point, [-1.])
    assert_allclose(fit_projected(x, second)[0].point, [1 / 3])


def test_clipping_and_nonlinearity_can_each_lose_to_the_best_sample():
    x = np.array([[0., 0.], [1., 0.], [1., 1.]])
    jac = np.array([[1., 2.], [1., 0.]])
    r = x @ jac.T - [3., 2.]
    model, _ = fit_projected(x, r)
    assert_allclose(model.point, [2., .5])
    clipped = jac @ np.clip(model.point, 0, 1) - [3., 2.]
    assert_allclose([clipped @ clipped, (r**2).sum(1).min()], [2., 1.])

    t = np.array([[0.], [1.]])
    model, _ = fit_projected(t, 1 + t**2)
    assert_allclose(model.point, [-1.])
    assert_allclose(1 + model.point**2, [2.])


def test_two_noncommuting_projections_account_for_all_feedback_gain():
    x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    jac = np.array([[2., 0., 1.], [0., 1., 2.], [0., 0., 3.]])
    b = np.array([1., 2., -1.])
    r = x @ jac.T + b
    model, _ = fit_projected(x, r)
    projector = np.diag([1., 1., 0.])
    prev = model.residual.copy()
    for point in (np.array([1., -1., 2.]), np.array([-2., .5, 1.])):
        now = jac @ point + b
        v = now - prev
        line = now - v * (v @ now) / (v @ v)
        removed = projector @ line
        actual = jac @ model.refine(point, now) + b
        assert_allclose(actual, line - removed, atol=1e-12)
        assert_allclose(now @ now - actual @ actual,
                        (v @ now)**2 / (v @ v) + removed @ removed)
        assert actual @ actual <= min(now @ now, prev @ prev) + 1e-12
        prev = now


def test_same_affine_coefficients_control_noisy_nonlinear_steps_after_clipping():
    sites = np.array([[.1], [.4], [.7]])
    noise = np.array([[.003], [-.001], [.002]])
    values = 1 + sites**2 + noise
    model, _ = fit_projected(sites, values)
    a = 1 / values[:, 0]
    a /= a.sum()
    centered = np.eye(len(a)) - a
    u = centered @ sites
    u /= np.linalg.norm(u)
    inverse = centered.T @ u @ np.linalg.pinv(values.T @ centered.T @ u)
    x1 = np.array([.05])
    r1 = 1 + x1**2 + .001
    theta = r1[0] / (r1 - a @ values)[0]
    for point, weights in ((model.point, np.r_[a, 0.]),
                           (model.refine(x1, r1), np.r_[theta * a, 1 - theta])):
        x = np.r_[sites[:, 0], x1]
        r = np.r_[values[:, 0], r1]
        c = weights.copy()
        c[:-1] -= inverse[:, 0] * (weights @ r)
        y = np.clip(point[0], .05, 1.)
        assert point[0] < 0
        assert_allclose([c.sum(), c @ x], [1., point[0]])
        error = abs(1 + y**2 - c @ r)
        bound = abs(2 * y * (y - point[0])) + abs(c) @ (abs(r - (1 + x**2)) + (x - y)**2)
        assert error <= bound + 1e-12


@pytest.mark.parametrize("h", [.25, .0625, .015625])
def test_vanishing_noise_can_saturate_the_error_bound(h):
    sites = np.array([[h], [h + h**2]])
    model, _ = fit_projected(sites, np.array([[h], [h + h**3]]))
    assert_allclose(model.point, [h - 1])
    assert_allclose(abs(model.point), [h**(-2) * h**2 * (1 - h)])


@pytest.mark.parametrize("noise", [0., 1e-6])
def test_quadratic_local_bound_in_one_active_coordinate(noise):
    # G(t) = t + t^2/2, with G'(0) = 1 and Lipschitz constant 1.
    for h in (.1, .01, .001):
        sites = np.array([[h / 2, 1., 2.], [h, -2., 3.]])
        t = sites[:, 0]
        r = t + t**2 / 2 + np.array([-noise, noise])
        model, _ = fit_projected(sites, r[:, None])
        a = (1 / r) / (1 / r).sum()
        gamma = np.linalg.norm(t - a @ t) / (np.sqrt(2) * h)
        eta = noise + h**2 / 2
        assert 2 * eta < gamma * h
        coefficient_bound = (h + eta) / (gamma * h - 2 * eta)
        assert abs(model.point[0]) <= 2 * eta * (1 + 1 / gamma + coefficient_bound)
        if not noise:
            assert_allclose(model.point[0], h**2 / (4 + 3 * h), atol=1e-14)


@pytest.mark.parametrize("ridge", [0., 1., 50.])
def test_isotropic_quadratic_needs_noncospherical_sites(ridge):
    sites = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    optimum = np.array([.2, .3])

    def fit():
        return fit_scalar(sites, ((sites - optimum)**2).sum(1), ridge)

    assert fit() is None
    sites[-1] = [2., 0.]
    gradient, geometry = fit()
    assert_allclose(geometry.step(gradient, 0), optimum, atol=1e-12)
    assert_allclose(geometry.step(gradient, "auto") - optimum,
                    -optimum / 1000001, atol=1e-12)


def test_full_quadratic_recovery_with_cross_terms():
    sites = np.array([[0., 0.], [1., 0.], [-1., 0.], [0., 1.], [0., -1.], [1., 1.]])
    optimum = np.array([.1, -.2])
    delta = sites - optimum
    hessian = np.array([[3., 1.], [1., 2.]])
    scores = .5 * ((delta @ hessian) * delta).sum(1)
    gradient, geometry = fit_scalar(sites, scores, 0.)
    fitted = (geometry.axes.T * geometry.values) @ geometry.axes
    assert_allclose(fitted, hessian / np.ptp(scores), atol=1e-12)
    assert_allclose(geometry.step(gradient, 0.), optimum, atol=1e-12)


def test_joint_probe_bound_by_exact_enumeration():
    # At a threshold of 1/2, each middle-stratum jitter has two equiprobable
    # outcomes. Enumerate them and both column permutations without Monte Carlo.
    recovery = ScalarRecovery(np.zeros(2), np.ones(2), 3)
    recovery.before = recovery.best = 1.
    recovery.remaining = 1
    assert recovery.scouting

    class Draws:
        def random(self, shape):
            return next(self.draws).reshape(shape)

    rng = Draws()
    counts = []
    orders = list(permutations(range(3)))
    for perm in product(orders, repeat=2):
        keys = (np.array(perm).T + .5) / 3
        for jitter in product((.25, .75), repeat=6):
            rng.draws = iter([np.array(jitter), keys])
            batch = recovery.probes(rng)
            counts.append(np.all(batch < .5, axis=1).sum())
    hits = np.array(counts)
    p = .25
    assert_allclose(hits.mean(), 3 * p)
    assert (hits**2).mean() <= 3 * p + 6 * p**2
    assert (hits > 0).mean() >= 3 * p / (1 + 2 * p)
