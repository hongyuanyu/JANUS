"""Inverse residual corrections use the existing population budget."""

import numpy as np
import optuna
import pytest

from janus_optuna import JanusSampler, minimize
from janus_optuna._geometry import residual_step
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
    step = residual_step(x, scale * errors)
    assert step is not None
    np.testing.assert_allclose(step @ jac, target, atol=1e-11)


def test_skip_unsupported_or_unreliable_directions():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(20, 32))
    assert residual_step(x, np.full((20, 5), 0.1)) is None
    assert residual_step(x, rng.normal(size=(20, 12))) is None
    # No new point when the best residual is already zero.
    assert residual_step(x, x[:, :2] - x[2, :2]) is None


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
        monkeypatch.setattr(np.linalg, "lstsq", fail)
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
