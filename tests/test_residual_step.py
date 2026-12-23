"""Inverse residual corrections use the existing population budget."""

import numpy as np
import optuna
import pytest

from janus_optuna import JanusSampler, minimize
from janus_optuna._geometry import fit_projected
from janus_optuna.janus import _backend_error

needs_cma = pytest.mark.skipif(_backend_error is not None, reason="Requires the so extra")


@pytest.mark.parametrize("scale", [1.0, 1e-180, 1e180])
def test_low_rank_affine_step_with_unattainable_offset(scale):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(16, 60))
    jac = rng.normal(size=(60, 4))
    mix = np.linalg.qr(rng.normal(size=(80, 4)))[0]
    target = x.mean(axis=0) @ jac + 0.1
    errors = (x @ jac - target) @ mix.T
    # This channel affects the loss but cannot change with x.
    errors = np.column_stack((errors, np.full(len(x), 3.0)))
    model, geometry = fit_projected(x, scale * errors)
    step = model.point
    assert geometry is None
    assert step is not None
    np.testing.assert_allclose(step @ jac, target, atol=1e-11)


def test_skip_unsupported_or_unreliable_directions():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(20, 32))
    assert fit_projected(x, np.full((20, 5), 0.1)) == (None, None)
    assert fit_projected(np.ones_like(x), rng.normal(size=(20, 12))) == (None, None)
    assert fit_projected(x, x[:, :2] - x[2, :2]) == (None, None)

    # All settings see exactly the same two readings. D.T @ Y vanishes,
    # even though both D and Y vary. Roundoff must not create an inverse.
    sites = np.arange(6, dtype=float).reshape(-1, 1).repeat(2, axis=0)
    readings = np.tile([[1.0], [2.0]], (6, 1))
    assert fit_projected(sites, readings) == (None, None)


@pytest.mark.parametrize("n,d,m", [(8, 14, 3), (12, 12, 15), (30, 6, 3), (30, 6, 11)])
def test_projection_matches_constrained_sample_space_reference(n, d, m):
    rng = np.random.default_rng(123)
    x = rng.normal(size=(n, d))
    r = rng.normal(size=(n, m))
    weights = 1 / np.linalg.norm(r, axis=1)
    weights /= weights.sum()
    dx, dr = x - weights @ x, r - weights @ r
    projector = dx @ np.linalg.pinv(dx)
    coeff = np.linalg.lstsq(dr.T @ projector, -(weights @ r), rcond=None)[0]
    expected = weights @ x + coeff @ dx
    model, geometry = fit_projected(x, r)
    point = model.point
    np.testing.assert_allclose(point, expected, atol=1e-11)
    if n <= d:
        assert geometry is None
        direct = np.linalg.lstsq(dr.T, -(weights @ r), rcond=None)[0]
        np.testing.assert_allclose(point, weights @ x + direct @ dx, atol=1e-11)
    else:
        jac = np.linalg.lstsq(dx, dr, rcond=None)[0].T
        metric = (geometry.axes.T * geometry.values) @ geometry.axes
        np.testing.assert_allclose(metric, jac.T @ jac, atol=1e-11)
        if m >= d:
            gn = np.linalg.lstsq(jac, -(weights @ r), rcond=None)[0]
            np.testing.assert_allclose(point, weights @ x + gn, atol=1e-11)


def test_directions_ignore_redundant_coordinates_and_observation_order():
    rng = np.random.default_rng(71)
    x = rng.normal(size=(28, 4))
    x[:, 3] = x[:, 2]
    r = rng.normal(size=(28, 6))
    rotation = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    order = rng.permutation(len(x))
    model, geo = fit_projected(x, r)
    rotated, _ = fit_projected(x[order], -1000 * r[order] @ rotation)
    p, q = model.point, rotated.point
    assert geo is None
    assert p[3] == pytest.approx(p[2])
    np.testing.assert_allclose(q, p, atol=1e-11)


@needs_cma
def test_first_new_population_can_solve_rotated_redundant_system():
    d = 100
    rng = np.random.default_rng(9)
    basis = np.linalg.qr(rng.normal(size=(d, 3)))[0]
    target = rng.uniform(-0.6, 0.6, d) @ basis
    mix = np.linalg.qr(rng.normal(size=(64, 3)))[0]
    calls = []

    def residual(x):
        calls.append(x)
        return mix @ (x @ basis - target)

    budget = 4 + int(3 * np.log(d)) + 1
    result = minimize(residual, [(-1, 1)] * d, max_evals=budget, seed=0)
    assert result.nfev == len(calls) == budget
    assert result.fun < 1e-22
    np.testing.assert_array_equal(result.x, calls[-1])
    assert np.max(np.abs(calls)) <= 1.0


@needs_cma
def test_unreachable_target_respects_bounds():
    def objective(x):
        assert np.isfinite(x).all() and np.max(np.abs(x)) <= 1.0
        return x[:2] + 1000

    minimize(objective, [(-1, 1)] * 32, max_evals=80, seed=2)


@needs_cma
@pytest.mark.parametrize("mode", ["signed", "manual", "component", "int", "missing", "failure"])
def test_proposal_respects_optuna_controls_and_failure_fallback(monkeypatch, mode):
    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("failed solve")

    if mode == "failure":
        monkeypatch.setattr(np.linalg, "svd", fail)
    sampler = JanusSampler(seed=32, **({"fuse_start": 200} if mode == "manual" else {}))
    space = {i: optuna.distributions.FloatDistribution(-1, 1) for i in range(32)}
    if mode == "int":
        space[0] = optuna.distributions.IntDistribution(-1, 1)
    opt = sampler._new_optimizer(space, [], optuna.study.StudyDirection.MINIMIZE)
    opt._generate()
    for i, x in enumerate(opt._pending_xs):
        r = x[:2] - 0.5 * opt._hi_np[:2]
        signed = mode != "component"
        recorded = r if signed else r**2
        if i == 1 and mode == "missing":
            recorded = None
        opt._record(x, float(r @ r), recorded, signed)
    opt._generation = 1
    opt._generate()
    assert opt._n_injected == int(mode == "signed")
    assert opt._gn_fail == int(mode == "failure")
    assert np.all(np.isfinite(opt._pending_xs))
