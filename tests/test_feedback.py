"""Feedback must use observed improvements and stay inside the original budget."""

import pickle

import numpy as np
import optuna
import pytest

from janus_optuna import JanusSampler, minimize
from janus_optuna._geometry import fit_projected
from janus_optuna.janus import _backend_error

requires_cma = pytest.mark.skipif(_backend_error is not None, reason="Requires the so extra")


@pytest.mark.parametrize("scale", [1e-180, 1.0, 1e180])
@pytest.mark.parametrize("n,d", [(9, 16), (20, 4)])
def test_one_secant_matches_explicit_inverse(scale, n, d):
    rng = np.random.default_rng(77)
    points, errors = rng.normal(size=(n, d)), rng.normal(size=(n, 6))
    model, _ = fit_projected(points, scale * errors)
    inverse = model.basis.T @ (model.left / model.gain) @ model.right
    previous_r = model.residual.copy()
    previous_x = model.point + inverse @ previous_r
    for _ in range(3):
        x, r = rng.normal(size=d), rng.normal(size=6)
        dr = scale * r / model.scale - previous_r
        dx = x - previous_x
        updated = inverse + np.outer(dx - inverse @ dr, dr) / (dr @ dr)
        np.testing.assert_allclose(updated @ dr, dx, atol=1e-12)
        expected = x - updated @ (scale * r / model.scale)
        np.testing.assert_allclose(model.refine(x, scale * r), expected, atol=1e-12)
        previous_x, previous_r = x, scale * r / model.scale
    assert model.refine(x, scale * r) is None


def test_dependent_wide_window_still_uses_the_observed_span():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 3)) @ rng.normal(size=(3, 15))
    r = rng.normal(size=(8, 4))
    model, geometry = fit_projected(x, r)
    weights = 1 / np.linalg.norm(r, axis=1)
    weights /= weights.sum()
    dx, dr = x - weights @ x, r - weights @ r
    projector = dx @ np.linalg.pinv(dx)
    coeff = np.linalg.lstsq(dr.T @ projector, -(weights @ r), rcond=None)[0]
    np.testing.assert_allclose(model.point, weights @ x + coeff @ dx, atol=1e-11)
    assert geometry is None


def optimizer(**settings):
    space = {i: optuna.distributions.FloatDistribution(0, 1) for i in range(3)}
    sampler = JanusSampler(seed=1, cma_opts={"popsize": 8}, **settings)
    opt = sampler._new_optimizer(space, [], optuna.study.StudyDirection.MINIMIZE)
    opt._generate()
    for i, x in enumerate(opt._pending_xs):
        errors = np.tanh(x - 0.4)
        opt._record(x, float(errors @ errors), errors, True)
        opt._unbatched[i] = x, float(errors @ errors)
    opt._update_es()
    opt.ask(0)
    return opt


def observe(opt, i, score, errors, signed=True):
    x = opt._pending_xs[i]
    opt._unbatched[i] = x, score
    opt._record(x, score, errors, signed)


@requires_cma
def test_automatic_center_uses_the_bounded_proposal_without_moving_native_draws():
    auto, mean = optimizer(), optimizer(cmix_candidate_center="mean")
    np.testing.assert_array_equal(auto._pending_xs[:-3], mean._pending_xs[:-3])
    # The two runs share all random draws. Compare coordinates unaffected by clipping.
    a, b = auto._pending_xs[-3:], mean._pending_xs[-3:]
    inside = (a > 0) & (a < auto._hi_np) & (b > 0) & (b < auto._hi_np)
    assert np.any(inside)
    shift = auto._pending_xs[0] - mean._es.mean
    np.testing.assert_allclose((a - b)[inside], np.broadcast_to(shift, a.shape)[inside], atol=1e-12)


@requires_cma
def test_feedback_is_bounded_resumable_and_leaves_exploration_slots():
    opt = optimizer()
    initial = opt._pending_xs.copy()
    for i in range(4):
        errors = np.array([0.01, -0.02, 0.03]) / (i + 1)
        observe(opt, i, -i - 1, errors)
        clone = pickle.loads(pickle.dumps(opt))
        assert opt.ask(i + 1) == clone.ask(i + 1)
        if i < 3:
            x = opt._pending_xs[i + 1]
            assert not np.array_equal(x, initial[i + 1])
            assert np.all((x >= opt._lo_np) & (x <= opt._hi_np))
            es = opt._es
            assert es.whitened_norm((x - es.mean) / es.sigma) <= np.sqrt(3) + 1e-12
    assert opt._n_injected == 4
    np.testing.assert_array_equal(opt._pending_xs[4:], initial[4:])


@requires_cma
@pytest.mark.parametrize("mode", [
    "no_record", "zero", "missing", "dimension", "unsigned", "delayed",
    "off_policy", "parallel", "manual", "nonfinite",
])
def test_feedback_stops_on_unusable_input(mode):
    settings = {"parallel": dict(n_jobs=2), "manual": dict(cmix_candidate_frac=0.5)}
    opt = optimizer(**settings.get(mode, {}))
    initial = opt._pending_xs.copy()
    errors = {"missing": None, "zero": np.zeros(3), "dimension": np.ones(2)}.get(mode, np.ones(3))
    if mode == "nonfinite":
        opt._projection.refine = lambda *args: np.full(3, np.nan)
    if mode != "delayed":
        observe(opt, 0, 1e6 if mode == "no_record" else -1.0, errors, mode != "unsigned")
        if mode == "off_policy":
            opt._win_x[-1] = np.zeros(3)
    opt.ask(1)
    assert opt._projection is None
    observe(opt, 1, -2, np.ones(3))
    opt.ask(2)
    np.testing.assert_array_equal(opt._pending_xs, initial)


@requires_cma
def test_minimize_evaluates_the_corrected_point_in_a_partial_population():
    calls = []

    def objective(x):
        calls.append(x.copy())
        return np.tanh(x - 0.4)

    # Three dimensions give seven members. The second generation ends at slot 1.
    result = minimize(objective, [(0.0, 1.0)] * 3, max_evals=9, seed=1)
    assert len(calls) == result.nfev == 9
    assert np.linalg.norm(calls[-1] - 0.4) < np.linalg.norm(calls[-2] - 0.4)
    np.testing.assert_array_equal(calls[-1], result.x)
    repeated = minimize(objective, [(0.0, 1.0)] * 3, max_evals=9, seed=1)
    np.testing.assert_array_equal(calls[:9], calls[9:])
    assert repeated.fun == result.fun
