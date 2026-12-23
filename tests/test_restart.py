"""Recovery uses ordinary, budgeted generations and never drops the incumbent."""

import pickle

import numpy as np
import optuna
import pytest

from janus_optuna import JanusSampler, minimize
from janus_optuna._restart import ScalarRecovery


def test_improving_population_prevents_early_restart():
    state = ScalarRecovery(np.zeros(2), np.ones(2), 3)
    point = np.full(2, 0.5)
    for t in range(3 * state.patience):
        # The first point wins, but the median still improves.
        assert not state.observe([(point, 0.0), (point, 1 / (t + 1)), (point, 2.0)])
    assert state.stale == state.remaining == 0


@pytest.mark.parametrize("improve", [False, True])
def test_probe_and_restart_decisions(improve):
    rng = np.random.default_rng(12)
    low, high = np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.5, 2.0])
    best = high / 2
    state = ScalarRecovery(low, high, 8)
    for _ in range(state.patience + 1):
        assert not state.observe([(best, 1.0)] * 8)
    assert state.remaining == state.probe_batches
    if improve:
        state.observe([(best, 1.0)] * 8)
        better = state.probes(rng)[0]
        assert not state.observe([(better, -1.0)] * 8)
        assert state.remaining == state.probe_batches - 1
        best = better
    scouts = []
    while state.remaining:
        points = state.probes(rng)
        assert np.all((points >= low) & (points <= high))
        if state.scouting:
            assert not improve
            strata = np.floor(len(points) * (points - low) / (high - low))
            expected = np.broadcast_to(np.arange(len(points))[:, None], strata.shape)
            np.testing.assert_array_equal(np.sort(strata, axis=0), expected)
            scouts.append(points[0].copy())
        else:
            assert (np.count_nonzero(points != best, axis=1) <= 1).all()
        done = state.observe([(x, 2.0 + state.remaining) for x in points])
        assert done == (state.remaining == 0)
    center, scale = state.start(rng)
    assert state.restarts == 1
    assert state.stale == 0 and np.isinf(state.run_best)
    np.testing.assert_array_equal(state.point, best)
    if improve:
        np.testing.assert_array_equal(center, best)
        assert scale == pytest.approx(0.001)
    else:
        assert len(scouts) == state.probe_batches // 4
        np.testing.assert_array_equal(center, scouts[-1])
        assert np.all((center > low) & (center < high))
        assert not np.array_equal(center, best)
        assert scale == pytest.approx(1 / 6)


def test_joint_search_keeps_best_discovery_across_batches_and_resets():
    state = ScalarRecovery(np.zeros(3), np.ones(3), 6)
    rng = np.random.default_rng(3)
    best = np.full(3, 0.5)
    for _ in range(state.patience + 1):
        state.observe([(best, 1.0)] * 6)
    while not state.scouting:
        state.observe([(best, 1.0)] * 6)
    first = state.probes(rng)
    candidate = first[0].copy()
    state.observe([(x, 1.1) for x in first])
    first[:] = 0.0
    clone = pickle.loads(pickle.dumps(state))
    while clone.remaining:
        clone.observe([(best, 2.0)] * 6)
    mean, _ = clone.start(rng)
    np.testing.assert_array_equal(mean, candidate)
    np.testing.assert_array_equal(clone.point, best)
    for _ in range(clone.patience + 1):
        clone.observe([(best, 2.0)] * 6)
    assert clone.scout_point is None and np.isinf(clone.scout_score)


def test_joint_improvement_gets_local_refinement():
    state = ScalarRecovery(np.zeros(4), np.ones(4), 8)
    rng = np.random.default_rng(6)
    best = np.full(4, 0.1)
    for _ in range(state.patience + 1):
        state.observe([(best, -1.0)] * 8)
    while not state.scouting:
        state.observe([(best, -1.0)] * 8)
    batch = state.probes(rng)
    state.observe([(x, -2.0) for x in batch])
    assert not state.scouting
    assert state.remaining == state.probe_batches - 1
    while state.remaining:
        assert not state.scouting
        state.observe([(best, 0.0)] * 8)
    mean, scale = state.start(rng)
    np.testing.assert_array_equal(mean, batch[0])
    assert scale == pytest.approx(0.001)


@pytest.fixture
def sampler():
    pytest.importorskip("cmaes")
    return JanusSampler(seed=19)


def test_plateau_keeps_best_and_exact_budget(sampler):
    def run():
        seen = []

        def plateau(x):
            seen.append(x.copy())
            return -1.0 if len(seen) == 1 else 1.0

        result = minimize(plateau, [(-2.0, 2.0)] * 2, max_evals=451, seed=42)
        assert result.nfev == len(seen) == 451
        assert result.fun == -1.0
        np.testing.assert_array_equal(result.x, seen[0])
        return seen

    first = run()
    np.testing.assert_array_equal(first, run())
    # One batch sets the best, another 24 show no progress.
    start = 25 * 6
    assert np.all(np.count_nonzero(np.asarray(first[start : start + 6]) != first[0], axis=1) <= 1)


def test_resume_during_probes_and_clear_stale_fit(sampler):
    space = {i: optuna.distributions.FloatDistribution(0.0, 1.0) for i in range(2)}
    opt = sampler._new_optimizer(space, [], optuna.study.StudyDirection.MINIMIZE)

    def advance(o):
        o._generate()
        xs = o._pending_xs
        for i, x in enumerate(xs):
            o._record(x, 1.0, None, False)
            o._unbatched[i] = (x, 1.0)
        o._update_es()
        return xs

    for _ in range(opt._recovery.patience + 2):
        advance(opt)
    assert opt._recovery.remaining > 0
    copy = pickle.loads(pickle.dumps(opt))
    old_es = opt._es
    for _ in range(opt._recovery.remaining):
        np.testing.assert_array_equal(advance(opt), advance(copy))
    assert opt._recovery.restarts == 1
    assert opt._es is not old_es and opt._es.generation == 0
    assert not (opt._win_x or opt._win_f or opt._win_r or opt._unbatched)
    assert opt._geometry is None
    np.testing.assert_array_equal(advance(opt), advance(copy))


def test_recovery_in_optuna_maximize(sampler):
    def plateau(trial):
        trial.suggest_float("x", 1e-5, 1.0, log=True)
        return 3.0 if trial.number == 0 else 1.0

    study = optuna.create_study(sampler=sampler, direction="maximize")
    study.optimize(plateau, n_trials=140)
    opt = sampler.optimizer_dict[0]
    assert study.best_trial.number == 0
    assert opt._recovery.restarts == 1
    assert opt._recovery.best == -3.0
    assert len(opt._seen) == 139


def test_residuals_and_discrete_spaces_keep_original_policy(sampler):
    direction = optuna.study.StudyDirection.MINIMIZE
    for dist in (
        optuna.distributions.IntDistribution(0, 5),
        optuna.distributions.FloatDistribution(0.0, 1.0, step=0.1),
    ):
        assert sampler._new_optimizer({"x": dist}, [], direction)._recovery is None
    space = {"x": optuna.distributions.FloatDistribution(0.0, 1.0)}
    for other in (JanusSampler(n_jobs=2), JanusSampler(cmix_candidate_frac=0.4)):
        assert other._new_optimizer(space, [], direction)._recovery is None
    opt = sampler._new_optimizer(space, [], direction)
    assert opt._recovery is not None
    opt._record(np.array([0.25]), 0.25, np.array([0.5]), True)
    assert opt._recovery is None
