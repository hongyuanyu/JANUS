import pickle

import numpy as np
import optuna
import pytest

from janus_optuna import JanusMooCmixSampler, JanusSampler, OptimizeResult, minimize

pytest.importorskip("cmaes")
from cmaes import CMA

from janus_optuna._cma import JanusCMA


@pytest.mark.parametrize("budget", [1, 7, 68, 111])
def test_minimize_respects_exact_budget_and_partial_population(budget):
    visited = []
    def objective(x):
        assert x.shape == (3,) and np.all(np.abs(x) <= 2.)
        visited.append(x.copy())
        return float(-len(visited))
    result = minimize(objective, [(-2., 2.)]*3, max_evals=budget, seed=7)
    assert isinstance(result, OptimizeResult)
    assert len(visited) == result.nfev == budget
    assert result.fun == -budget
    np.testing.assert_array_equal(result.x, visited[-1])


def test_minimize_signed_vector_and_determinism():
    target = np.linspace(-.5, .5, 10)
    buf = np.empty_like(target)
    def shared(x):
        # Applications may reuse a single simulator output buffer.
        np.subtract(x, target, out=buf)
        return buf
    a = minimize(shared, [(-2., 2.)]*10, max_evals=120, seed=3)
    b = minimize(lambda x: x - target, [(-2., 2.)]*10, max_evals=120, seed=3)
    np.testing.assert_array_equal(a.x, b.x)
    assert a.fun == pytest.approx(np.sum((a.x - target)**2), abs=1e-20)
    assert a.fun < 1.e-10


def test_minimize_scalar_one_dimension():
    result = minimize(lambda x: (x[0]-.7)**2 - 10., [(-1, 1)], max_evals=100, seed=4)
    assert result.x[0] == pytest.approx(.7, abs=1e-5)
    assert result.fun == pytest.approx(-10.)


@pytest.mark.parametrize("bounds", [[], [1, 2], [(2, 1)], [(np.nan, 1)], [(-1, np.inf)]])
def test_bounds_validation(bounds):
    with pytest.raises(ValueError, match="lower"):
        minimize(sum, bounds, max_evals=2)


@pytest.mark.parametrize("value", [[], [[1.]], np.inf, [np.nan], [1.e300]])
def test_invalid_values(value):
    with pytest.raises(ValueError, match="finite"):
        minimize(lambda x: value, [(-1, 1)], max_evals=2)


def test_changing_output_and_invalid_budget():
    values = iter([0., [1.]])
    with pytest.raises(ValueError, match="shape"):
        minimize(lambda x: next(values), [(-1, 1)], max_evals=2)
    with pytest.raises(ValueError, match="max_evals"):
        minimize(sum, [(-1, 1)], max_evals=0)


@pytest.mark.parametrize("key,value", [("gn_lambda", -1), ("cmix_lambda", np.nan),
                                      ("gn_ridge", -1), ("fuse_every", 0)])
def test_reject_bad_settings(key, value):
    with pytest.raises(ValueError):
        JanusSampler(**{key: value})


def test_backend_draws_and_bounds_agree():
    options = dict(mean=np.zeros(4), sigma=.7, seed=13,
                   bounds=np.tile([-1., 1.], (4, 1)), n_max_resampling=0)
    reference, fast = CMA(**options), JanusCMA(**options)
    rng = np.random.default_rng(4)
    for _ in range(4):
        for _ in range(fast.population_size):
            np.testing.assert_allclose(reference.ask(), fast.ask(), atol=1e-13)
        batch = [(p, float(p @ p)) for p in rng.uniform(-1., 1., (fast.population_size, 4))]
        reference.tell(batch.copy())
        fast.tell(batch.copy())


@pytest.mark.parametrize("dist", [optuna.distributions.FloatDistribution(1e-16, 1e-8, log=True),
                                  optuna.distributions.IntDistribution(1, 10000, log=True)])
def test_log_midpoint_and_round_trip(dist):
    space = {"x": dist}
    opt = JanusSampler(seed=1)._new_optimizer(space, [], optuna.study.StudyDirection.MINIMIZE)
    center = np.sqrt(dist.low * dist.high)
    assert np.isclose(opt._from_cma("x", opt._hi_np[0]/2), center, atol=0.)
    moo = JanusMooCmixSampler(seed=4)
    transforms = moo._build_transforms(space, ["x"])
    assert moo._to_norm(center, transforms["x"]) == pytest.approx(0.5)
    for t, expected in [(0, dist.low), (.5, center), (1., dist.high)]:
        got = moo._from_norm_vector([t], space, ["x"], transforms)
        assert np.isclose(got["x"], expected, atol=0.)
        assert np.isclose(opt._from_cma("x", opt._to_cma("x", expected)), expected, atol=0.)


def test_automatic_fit_and_restore():
    sampler = JanusSampler(seed=11)
    study = optuna.create_study(sampler=sampler)
    def objective(t):
        x = t.suggest_float("x", -1., 1.)
        t.set_user_attr("signed_residuals", [x] * 100)
        return x**2
    study.optimize(objective, n_trials=48)
    opt = sampler.optimizer_dict[0]
    assert opt._n_injected >= 2
    clone = pickle.loads(pickle.dumps(opt))
    opt._generate()
    clone._generate()
    np.testing.assert_array_equal(opt._pending_xs, clone._pending_xs)
    opt._record(np.ones(1), 1., np.ones(2), True)
    assert opt._geometry is None


def test_scalar_fallback_when_residuals_are_unavailable():
    study = optuna.create_study(sampler=JanusSampler(seed=3))
    study.optimize(lambda t: (t.suggest_float("x", -1., 1.) - .25)**2, n_trials=50)
    assert study.sampler.optimizer_dict[0]._last_pseudo_mode == "local_quadratic"
    assert study.best_value < 1.e-8
