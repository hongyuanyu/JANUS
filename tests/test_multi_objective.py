from itertools import product

import numpy as np
import optuna
import pytest
from optuna.distributions import FloatDistribution
from optuna.trial import create_trial

from janus_optuna import JanusMooCmixSampler
from janus_optuna._pareto import _nondominated_indices
from janus_optuna.janus_moo_cmix import _fit_component_metric


@pytest.mark.parametrize("directions", list(product(["minimize", "maximize"], repeat=2)))
def test_front_and_sampling_center_match_optuna(directions):
    sampler = JanusMooCmixSampler(seed=0)
    study = optuna.create_study(directions=directions, sampler=sampler)
    space = {"x": FloatDistribution(0, 1), "y": FloatDistribution(0, 1)}
    signs = np.array([1 if d == "minimize" else -1 for d in directions])
    for i, loss in enumerate([[2, 2], [1, 1], [1, 1], [0, 2], [3, 3], [1, 2]]):
        study.add_trial(create_trial(
            params={"x": i / 10, "y": 1 - i / 10},
            distributions=space,
            values=signs * loss,
        ))
    expected = study.best_trials
    front = _nondominated_indices(sampler._losses(study, study.trials))
    assert list(front) == sorted(t.number for t in expected) == [1, 2, 3]
    transforms = sampler._build_transforms(space, list(space))
    center = sampler._choose_center(study, study.trials, list(space), transforms)
    np.testing.assert_allclose(center, [0.2, 0.8])


def test_dominance_with_duplicates_and_nonfinite_values():
    rows = [[1, 1, 1], [2, 2, 2], [1, 0, 2], [1, 1, 1], [0, np.nan, 1]]
    assert list(_nondominated_indices(rows)) == [0, 2, 3]
    assert _nondominated_indices([[np.inf, 1], [np.nan, 0]]).size == 0


@pytest.mark.parametrize("components", ["complete", "mixed", "none"])
def test_infill_with_optional_components(components):
    def objective(trial):
        x = trial.suggest_float("x", -1, 1, step=0.1)
        y = trial.suggest_int("y", 0, 6, step=2)
        if components == "complete":
            trial.set_user_attr("component_losses", [x**2, y**2])
        elif components == "mixed":
            trial.set_user_attr("component_losses", [x**2] if trial.number % 2 else [x**2, y**2])
        return x**2, y

    sampler = JanusMooCmixSampler(
        seed=0, cmix_start_trial=8, cmix_prob=1, population_size=4,
    )
    study = optuna.create_study(directions=["minimize", "maximize"], sampler=sampler)
    study.optimize(objective, n_trials=18)
    assert sampler._cmix_hits == 10
    assert sampler._last_cmix_mode == ("component_losses" if components == "complete" else "diag_quadratic")
    assert all(t.params["y"] in (0, 2, 4, 6) for t in study.trials)
    assert all(np.isclose(t.params["x"] * 10, round(t.params["x"] * 10)) for t in study.trials)


def test_signed_metric_recovers_jacobian_for_equal_scores():
    x = np.array(list(product([-1.0, 1.0], repeat=2)))
    jacobian = np.diag([2.0, -3.0])
    r = x @ jacobian.T
    signed = _fit_component_metric(x, r, 0.0, signed=True)
    # LAPACK can leave roundoff in the analytically zero off-diagonal entries.
    np.testing.assert_allclose(signed, jacobian.T @ jacobian, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(_fit_component_metric(x, r**2, 0.0), 0.0)


@pytest.mark.parametrize(
    ("missing", "squared", "expected"),
    [(False, True, "signed_residuals"), (True, True, "component_losses"),
     (True, False, "diag_quadratic"), (False, False, "signed_residuals")],
)
def test_multi_objective_never_mixes_signs_and_magnitudes(missing, squared, expected):
    def objective(trial):
        x = trial.suggest_float("x", -1, 1)
        y = trial.suggest_float("y", -1, 1)
        if not missing or trial.number != 1:
            trial.set_user_attr("signed_residuals", [x + y, x - y, y])
        if squared or (missing and trial.number == 1):
            trial.set_user_attr("component_losses", [(x + y)**2, (x - y)**2, y**2])
        return (x + y)**2 + (x - y)**2, y**2

    sampler = JanusMooCmixSampler(seed=1, cmix_start_trial=8, cmix_prob=1, population_size=4)
    study = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler)
    study.optimize(objective, n_trials=9)
    assert sampler._cmix_hits == 1
    assert sampler._last_cmix_mode == expected
