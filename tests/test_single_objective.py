import numpy as np
import optuna
import pytest

from janus_optuna import JanusSampler
from janus_optuna.janus import _backend_error, _JanusOptimizer


@pytest.mark.skipif(_backend_error is None, reason="Backend is installed")
def test_optional_backend_message():
    with pytest.raises(ImportError, match="needs cmaes"):
        JanusSampler()


def test_archive_uses_nondominated_residuals():
    optimizer = _JanusOptimizer.__new__(_JanusOptimizer)
    optimizer._signed = False
    optimizer._win_r = [[1, 1], [2, 2], [0, 3]]
    optimizer._win_x = [[0], [1], [2]]
    optimizer._archive_cursor = 0
    centers = optimizer._archive_centers(2)
    assert sorted(x.item() for x in centers) == [0, 2]


@pytest.mark.skipif(_backend_error is not None, reason="Requires the so extra")
@pytest.mark.parametrize("mode", ["components", "legacy", "scalar", "mixed", "signed", "switch"])
def test_seeded_optimization(mode):
    def objective(trial):
        x = trial.suggest_float("x", -2, 2)
        y = trial.suggest_int("y", -3, 3)
        trial.suggest_categorical("category", ["a", "b"])
        if trial.number == 0:
            trial.suggest_float("conditional", 0, 1)
        losses = [x**2, y**2]
        if mode == "signed" or (mode == "switch" and trial.number % 2 == 0):
            trial.set_user_attr("signed_residuals", [x, y])
        elif mode in ("components", "switch") or (mode == "mixed" and trial.number % 2 == 0):
            trial.set_user_attr("component_losses", losses)
        elif mode == "legacy":
            trial.set_user_attr("rae", losses)
        return -sum(losses)

    def run():
        sampler = JanusSampler(seed=7, fuse_start=12, fuse_every=2)
        study = optuna.create_study(sampler=sampler, direction="maximize")
        study.optimize(objective, n_trials=48)
        optimizer = sampler.optimizer_dict[0]
        assert optimizer._n_injected > 0
        expected = "gn_residual" if mode in ("components", "legacy", "signed") else "linear"
        assert optimizer._last_pseudo_mode == expected
        assert (optimizer._n_cmix > 0) == (expected == "gn_residual")
        return [trial.params for trial in study.trials]

    numpy_state = np.random.get_state()
    first = run()
    assert np.array_equal(numpy_state[1], np.random.get_state()[1])
    assert first == run()


@pytest.mark.skipif(_backend_error is not None, reason="Requires the so extra")
def test_signed_residuals_preserve_direction() -> None:
    # Squaring all four corners gives identical observations. Signed residuals
    # make the linear map identifiable and the exact Gauss-Newton step goes to zero.
    def corners(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -2, 2)
        y = trial.suggest_float("y", -2, 2)
        trial.set_user_attr("signed_residuals", [x, y])
        return x**2 + y**2

    sampler = JanusSampler(
        seed=3, cma_opts={"popsize": 4}, n_startup_trials=4,
        gn_ridge=0.0, gn_lambda=0.0, fuse_start=4, fuse_every=1, kappa=100.0,
    )
    study = optuna.create_study(sampler=sampler)
    for x in (-1, 1):
        for y in (-1, 1):
            study.enqueue_trial({"x": x, "y": y})
    study.optimize(corners, n_trials=5)
    assert study.trials[4].value == pytest.approx(0.0, abs=1e-10)


@pytest.mark.skipif(_backend_error is not None, reason="Requires the so extra")
@pytest.mark.parametrize("signed", [False, True])
def test_zero_regularization_keeps_an_identifiable_local_step(signed):
    def objective(trial):
        r = trial.suggest_float("x", -2., 2.) - .25
        if signed:
            r += 2 * trial.suggest_float("y", -2., 2.)
            trial.set_user_attr("signed_residuals", [r, 0.])
        return r * r

    sampler = JanusSampler(seed=6, cma_opts={"popsize": 4}, n_startup_trials=4,
                           gn_ridge=0., gn_lambda=0., fuse_start=4, fuse_every=1, kappa=100.)
    study = optuna.create_study(sampler=sampler)
    for x, y in [(-1., -1.), (0., 1.), (1., -1.), (1., 1.)]:
        study.enqueue_trial({"x": x, "y": y} if signed else {"x": x})
    study.optimize(objective, n_trials=5)
    # From (1,-1) the shortest correction of x + 2y = 0.25 is (0.25,0.5).
    expected = {"x": 1.25, "y": -.5} if signed else {"x": .25}
    assert study.trials[4].params == pytest.approx(expected)


@pytest.mark.skipif(_backend_error is not None, reason="Requires the so extra")
def test_completed_points_are_batched_once() -> None:
    sampler = JanusSampler(seed=5, cma_opts={"popsize": 4}, n_startup_trials=10)
    study = optuna.create_study(sampler=sampler)

    def score(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -1, 1, step=0.25)
        y = trial.suggest_int("y", -4, 4, step=2)
        return x**2 + y**2

    # Two complete populations plus two points left for the next update.
    study.optimize(score, n_trials=11)
    opt = sampler.optimizer_dict[0]
    assert opt._generation == 2
    assert set(opt._unbatched) == {8, 9}
    study.optimize(score, n_trials=2)
    assert opt._generation == 3
    assert not opt._unbatched
    assert len(opt._win_x) == 12
    assert all(t.params["x"] * 4 % 1 == 0 and t.params["y"] % 2 == 0 for t in study.trials)


@pytest.mark.skipif(_backend_error is not None, reason="Requires the so extra")
def test_numpy_cma_covariance_and_resume():
    import pickle

    from janus_optuna._cma import JanusCMA

    es = JanusCMA(mean=np.zeros(2), sigma=1.0, seed=9)
    assert es.whitened_norm(np.array([2.0, 0.0])) == pytest.approx(2.0)
    es.covariance = np.diag([4.0, 1.0])
    assert es.whitened_norm(np.array([2.0, 0.0])) == pytest.approx(1.0)
    es.ask()
    restored = pickle.loads(pickle.dumps(es))
    for _ in range(3):
        np.testing.assert_array_equal(restored.ask(), es.ask())


@pytest.mark.skipif(_backend_error is not None, reason="Requires the so extra")
def test_reshape_updates_the_numpy_cma_distribution():
    def objective(trial):
        x = trial.suggest_float("x", -2.0, 2.0)
        y = trial.suggest_float("y", -2.0, 2.0)
        trial.set_user_attr("signed_residuals", [x, 3 * y])
        return x**2 + 9 * y**2

    sampler = JanusSampler(seed=2, cmix_mode="reshape", fuse_start=6, fuse_every=1)
    study = optuna.create_study(sampler=sampler)
    study.optimize(objective, n_trials=24)
    optimizer = sampler.optimizer_dict[0]
    assert optimizer._n_cmix > 0
    assert np.all(np.linalg.eigvalsh(optimizer._es.covariance) > 0)
    assert all(-2 <= v <= 2 for trial in study.trials for v in trial.params.values())
