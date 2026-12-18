"""Ray Tune callback tests. No Ray cluster is needed."""

import numpy as np
import optuna
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("ray.tune")
pytest.importorskip("evotorch")

from ray import tune
from ray.tune.search import ConcurrencyLimiter
from ray.tune.search.optuna import OptunaSearch

from janus_optuna import JanusSampler
from janus_optuna.ray_tune import JanusSearch

SPACE = {k: optuna.distributions.FloatDistribution(-2.0, 2.0) for k in ("x", "y")}
CORNERS = [{"x": x, "y": y} for x in (-1.0, 1.0) for y in (-1.0, 1.0)]


def sampler():
    return JanusSampler(
        seed=3,
        n_startup_trials=4,
        cma_opts={"popsize": 4},
        fuse_start=4,
        fuse_every=1,
        gn_ridge=0.0,
        gn_lambda=0.0,
        kappa=100.0,
    )


def test_scalar_warm_starts_and_colliding_metrics_are_rejected():
    search = JanusSearch(seed=1)
    with pytest.raises(ValueError, match="distinct"):
        search.set_search_properties("signed_residuals", "min", {})
    search = JanusSearch(SPACE, seed=1)
    with pytest.raises(ValueError, match="points_to_evaluate"):
        search.add_evaluated_point(CORNERS[0], 2.0)
    assert len(search._ot_study.trials) == 0


def test_identical_losses_opposite_residuals():
    # Every corner has the same loss. Only the signed vector identifies the origin.
    guided = JanusSearch(SPACE, sampler=sampler(), points_to_evaluate=CORNERS)
    scalar = OptunaSearch(
        SPACE, sampler=sampler(), points_to_evaluate=CORNERS, metric="loss", mode="min"
    )
    for s in (guided, scalar):
        for i, xy in enumerate(CORNERS):
            assert s.suggest(str(i)) == xy
            s.on_trial_complete(str(i), {"loss": 2.0, "signed_residuals": [xy["x"], xy["y"]]})
    guess = guided.suggest("next")
    assert guess == pytest.approx({"x": 0, "y": 0}, abs=1e-6)
    assert scalar.suggest("next") != pytest.approx(guess, abs=1e-6)
    assert guided._sampler.optimizer_dict[0]._last_pseudo_mode == "gn_residual"
    assert [t.value for t in guided._ot_study.trials[:4]] == [2] * 4
    assert all("signed_residuals" not in t.user_attrs for t in scalar._ot_study.trials)


def test_out_of_order_reports_keep_trial_ids_and_signs():
    search = JanusSearch(sampler=sampler(), mode="max", metric="reward", residual_key="errors")
    limited = ConcurrencyLimiter(search, max_concurrent=4, batch=True)
    assert limited.set_search_properties(
        "reward", "max", {"x": tune.uniform(-2, 2), "y": tune.uniform(-2, 2)}
    )
    configs = [limited.suggest(str(i)) for i in range(4)]
    for i in (2, 0, 3, 1):
        limited.on_trial_result(str(i), {"training_iteration": 1, "reward": 0, "errors": [9]})
        xy = configs[i]
        final = np.array([xy["x"], 0, xy["y"]])
        limited.on_trial_complete(str(i), {"reward": -float(i), "errors": final})
    search.on_trial_complete("0", {"reward": 100.0, "errors": [8, 8, 8]})
    for i, t in enumerate(search._ot_study.trials):
        assert t.value == -i
        assert t.params == configs[i]
        assert t.user_attrs == {"signed_residuals": [configs[i]["x"], 0, configs[i]["y"]]}


@pytest.mark.parametrize("bad", [None, [], 1, [[1, 2]], [1], [1, np.nan], [np.inf, 2], ["x", 1]])
def test_bad_final_vector_cannot_silently_replace_signed_feedback(bad):
    search = JanusSearch(SPACE, seed=2)
    search.suggest("ok")
    search.on_trial_complete("ok", {"loss": 1, "signed_residuals": [-1, 0]})
    search.suggest("bad")
    search.on_trial_result(
        "bad", {"loss": 0.2, "training_iteration": 1, "signed_residuals": [1, 2]}
    )
    final = {"loss": 0.5}
    if bad is not None:
        final["signed_residuals"] = bad
    with pytest.warns(RuntimeWarning, match="signed_residuals"):
        search.on_trial_complete("bad", final)
    assert search._ot_study.trials[1].state == optuna.trial.TrialState.FAIL
    assert not search._ot_study.trials[1].user_attrs
    assert search._ot_study.best_value == 1


def test_failed_pruned_and_nonfinite_observations_are_excluded():
    search = JanusSearch(SPACE, seed=1)
    search.suggest("failed")
    search.on_trial_complete("failed", {"loss": 1, "signed_residuals": [1]}, error=True)
    search.suggest("pruned")
    search.on_trial_complete("pruned", {})
    search.suggest("invalid")
    with pytest.warns(RuntimeWarning, match="finite"):
        search.on_trial_complete("invalid", {"loss": np.nan, "signed_residuals": [1]})
    assert [t.state.name for t in search._ot_study.trials] == ["FAIL", "PRUNED", "FAIL"]
    assert search._residual_size is None


def test_checkpoint_with_an_outstanding_trial(tmp_path):
    def send(s, i, xy):
        errors = [xy["x"] - 0.25, xy["y"] + 0.5]
        s.on_trial_complete(
            str(i), {"loss": sum(e**2 for e in errors), "signed_residuals": errors}
        )

    original = JanusSearch(SPACE, seed=9)
    for i in range(54):
        send(original, i, original.suggest(str(i)))
    pending = original.suggest("54")
    checkpoint = str(tmp_path / "janus.pkl")
    original.save(checkpoint)
    restored = JanusSearch(SPACE, seed=1)
    restored.restore(checkpoint)
    assert restored._residual_size == 2
    for s in (original, restored):
        send(s, 54, pending)
    for i in range(55, 79):
        xy = original.suggest(str(i))
        assert restored.suggest(str(i)) == xy
        for s in (original, restored):
            send(s, i, xy)
    assert restored._sampler.optimizer_dict[0]._last_pseudo_mode == "gn_residual"
    assert len(restored._ot_study.trials) == 79
