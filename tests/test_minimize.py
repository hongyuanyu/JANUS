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
                                      ("gn_ridge", -1), ("fuse_every", 0),
                                      ("cmix_candidate_frac", np.nan),
                                      ("cmix_candidate_frac", 1.01),
                                      ("cmix_candidate_frac", -0.1),
                                      ("cmix_candidate_frac", "invalid")])
def test_reject_bad_settings(key, value):
    with pytest.raises(ValueError):
        JanusSampler(**{key: value})


@pytest.mark.parametrize("variance", [0., 1.e-20])
def test_collapsed_axis_does_not_overflow(variance):
    es = JanusCMA(mean=np.full(2, .5), sigma=.1, seed=9)
    es.covariance = np.diag([variance, 1.])
    batch = [(np.array([.6 + i * .001, .5]), i) for i in range(es.population_size)]
    original = np.array([x.copy() for x, _ in batch])
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        es.tell(batch)
        assert 0 < es.sigma < 10
        assert np.isfinite(es.ask()).all()
    np.testing.assert_array_equal(original, [x for x, _ in batch])
    assert .6 <= es.mean[0] < .61


@pytest.mark.parametrize("d", [1, 5, 20, 41])
def test_batch_matches_individual_draws(d):
    es = JanusCMA(mean=np.zeros(d), sigma=.7, seed=31,
                  bounds=np.tile([-.5, 1.], (d, 1)), n_max_resampling=0)
    for _ in range(4):
        reference = pickle.loads(pickle.dumps(es))
        expected = np.array([reference.ask() for _ in range(es.population_size)])
        batch = es.ask_population()
        np.testing.assert_array_equal(batch, expected)
        es.tell([(x, float(x @ x)) for x in batch])


def test_rejected_outlier_does_not_inflate_variance():
    es = JanusCMA(mean=np.full(2, .5), sigma=.1, seed=31)
    es.covariance = np.diag([1.e-12, 1.])
    batch = [(np.array([.5, .51]), i) for i in range(es.population_size)]
    batch[-1][0][0] = .9
    es.tell(batch)
    assert es.covariance[0, 0] < 1.e-10


def test_identity_start_skips_eigensolve_and_respects_custom_covariance(monkeypatch):
    eigh = np.linalg.eigh
    calls = []

    def traced(matrix):
        calls.append(matrix.shape)
        return eigh(matrix)

    monkeypatch.setattr(np.linalg, "eigh", traced)
    es = JanusCMA(mean=np.zeros(8), sigma=.2, seed=6, n_max_resampling=0)
    first = es.ask_population()
    assert not calls
    es.tell([(x, float(x @ x)) for x in first])
    es.ask()
    assert calls == [(8, 8)]
    cov = np.array([[1., .3], [.3, 1.]])
    custom = JanusCMA(mean=np.zeros(2), sigma=.1, seed=7, cov=cov)
    custom.ask()
    assert calls[-1] == (2, 2)


def test_scale_reuse_preserves_individual_offsets(monkeypatch):
    from janus_optuna import janus

    original = janus.dynamic_normalize_params
    calls = []

    def traced(params):
        calls.append(params)
        return original(params)

    monkeypatch.setattr(janus, "dynamic_normalize_params", traced)
    space = {i: optuna.distributions.FloatDistribution(i, i + 5.) for i in range(100)}
    space[100] = optuna.distributions.FloatDistribution(1., 3.)
    opt = JanusSampler(seed=17)._new_optimizer(space, [], optuna.study.StudyDirection.MINIMIZE)
    assert len(calls) == 2
    for i in range(100):
        assert opt._from_cma(i, opt._hi_np[i] / 2) == pytest.approx(i + 2.5)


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
        # An irreducible channel keeps the fit active even if a proposal
        # hits x=0 exactly. Zero-residual windows deliberately skip the fit.
        t.set_user_attr("signed_residuals", [x] * 99 + [0.1])
        return 99 * x**2 + 0.01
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
    assert study.sampler.optimizer_dict[0]._n_cmix == 0


@pytest.mark.parametrize("fraction", ["auto", 0, .4])
def test_scalar_budget_and_numeric_override(fraction):
    opt = JanusSampler(seed=13, cmix_candidate_frac=fraction)._new_optimizer(
        {"x": optuna.distributions.FloatDistribution(0., 1.)}, [],
        optuna.study.StudyDirection.MINIMIZE)
    for x in np.linspace(.1, .9, 40):
        opt._record(np.array([x]), (x - .4)**2, None, False)
    for gen in (10, 11):
        opt._generation = gen
        opt._generate()
    assert opt._n_injected == 2
    assert (opt._n_cmix > 0) == (fraction == .4)


def test_incomplete_window_stops_metric_sampling():
    opt = JanusSampler(seed=5, fuse_every=4)._new_optimizer(
        {"x": optuna.distributions.FloatDistribution(0., 1.)}, [],
        optuna.study.StudyDirection.MINIMIZE)
    for x in np.linspace(.1, .9, 40):
        opt._record(np.array([x]), (x - .4)**2, np.array([x - .4]), True)
    opt._generate()
    count = opt._n_cmix
    assert count > 0
    opt._record(np.array([.5]), .01, None, False)
    opt._generation = 1
    opt._generate()
    assert opt._n_cmix == count
