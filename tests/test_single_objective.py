import numpy as np
import optuna
import pytest

from janus_optuna import JanusSampler
from janus_optuna.janus import _JanusOptimizer, _backend_error


@pytest.mark.skipif(_backend_error is None, reason="Backend is installed")
def test_optional_backend_message():
    with pytest.raises(ImportError, match="torch and evotorch"):
        JanusSampler()


def test_archive_uses_nondominated_residuals():
    optimizer = _JanusOptimizer.__new__(_JanusOptimizer)
    optimizer._win_r = [[1, 1], [2, 2], [0, 3]]
    optimizer._win_x = [[0], [1], [2]]
    optimizer._archive_cursor = 0
    centers = optimizer._archive_centers(2)
    assert sorted(x.item() for x in centers) == [0, 2]


@pytest.mark.skipif(_backend_error is not None, reason="Requires the so extra")
@pytest.mark.parametrize("mode", ["components", "legacy", "scalar", "mixed"])
def test_seeded_optimization(mode):
    import torch

    def objective(trial):
        x = trial.suggest_float("x", -2, 2)
        y = trial.suggest_int("y", -3, 3)
        trial.suggest_categorical("category", ["a", "b"])
        if trial.number == 0:
            trial.suggest_float("conditional", 0, 1)
        losses = [x**2, y**2]
        if mode == "components" or (mode == "mixed" and trial.number % 2 == 0):
            trial.set_user_attr("component_losses", losses)
        elif mode == "legacy":
            trial.set_user_attr("rae", losses)
        return -sum(losses)

    def run():
        sampler = JanusSampler(seed=7, fuse_start=12, fuse_every=2)
        study = optuna.create_study(sampler=sampler, direction="maximize")
        study.optimize(objective, n_trials=48)
        optimizer = sampler.optimizer_dict[0]
        assert optimizer._n_injected > 0 and optimizer._n_cmix > 0
        expected = "gn_residual" if mode in ("components", "legacy") else "linear"
        assert optimizer._last_pseudo_mode == expected
        return [trial.params for trial in study.trials]

    torch_state = torch.random.get_rng_state()
    numpy_state = np.random.get_state()
    first = run()
    assert torch.equal(torch_state, torch.random.get_rng_state())
    assert np.array_equal(numpy_state[1], np.random.get_state()[1])
    assert first == run()
