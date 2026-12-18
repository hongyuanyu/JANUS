"""Exercise the external ask/tell example when pymoo is installed."""

import numpy as np
import pytest

pytest.importorskip("pymoo", minversion="0.6.2")

from examples.pymoo_residuals import ColorCalibration, compare, run


def test_residuals_follow_illuminant_and_patch_order():
    problem = ColorCalibration()
    x = np.full((1, 4), 0.5)
    out = problem.evaluate(x, return_as_dictionary=True)
    r = out["signed_residuals"].reshape(1, 2, 24, 3)
    np.testing.assert_allclose(r[0], problem.images - problem.target)
    np.testing.assert_allclose((r**2).mean(axis=(2, 3)), out["F"])
    assert (r[0, 0, :, 0] > 0).all() and (r[0, 1, :, 0] < 0).all()


@pytest.mark.parametrize("strategy", ["baseline", "metric", "direction"])
def test_fixed_pymoo_budget_and_repeatability(strategy):
    algorithm, n = run(generations=6, strategy=strategy)
    other, repeat_n = run(generations=6, strategy=strategy)
    assert algorithm.evaluator.n_eval == other.evaluator.n_eval == 6 * 24
    assert n == repeat_n == (0 if strategy == "baseline" else 3)
    x = algorithm.pop.get("X")
    assert np.logical_and(x >= 0, x <= 1).all()
    np.testing.assert_array_equal(x, other.pop.get("X"))
    r = algorithm.pop.get("signed_residuals").reshape(len(x), 2, -1)
    np.testing.assert_allclose((r**2).mean(axis=-1), algorithm.pop.get("F"))


def test_paired_report_uses_the_same_budget():
    row = compare(seed=10)
    assert row["seed"] == 10
    for strategy in ("baseline", "metric", "direction"):
        assert row[f"{strategy}_evaluations"] == 288
        assert row[f"{strategy}_replacements"] == (0 if strategy == "baseline" else 9)
        assert 0 < row[f"{strategy}_hv_0.02_0.02"] < 0.02**2
        assert np.isfinite(row[f"{strategy}_best_mean_mse"])
