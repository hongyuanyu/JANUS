"""Tests for the public array interface and compatibility with Optuna clients."""

import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from janus_opt import OptimizeResult, minimize
from janus_optuna import JanusOptions, JanusSampler
from janus_optuna import minimize as original_minimize


pytest.importorskip("cmaes")
BOX = [(-2.0, 3.0), (-3.0, 4.0)]


def test_standalone_import_no_optuna():
    assert minimize is original_minimize
    subprocess.run(
        [sys.executable, "-c", """
import sys
sys.modules["optuna"] = None
from janus_opt import minimize
out = minimize(lambda x: x - 0.5, [(-1, 1)] * 3, max_evals=50, seed=42)
assert out.fun < 1e-10
"""], cwd=Path(__file__).resolve().parents[1], check=True,
    )


def test_start_is_scored_exactly_and_included_in_budget():
    start = np.array([-2.0, 3.171717171717])
    saved = start.copy()
    seen = []

    def loss(x):
        seen.append(x.copy())
        x[:] = np.nan
        return -2

    result = minimize(loss, BOX, x0=start, max_evals=1, seed=8)
    assert result.nfev == len(seen) == 1
    assert result.stop_reason == "max_evals"
    for actual in (result.x, seen[0], start):
        np.testing.assert_array_equal(actual, saved)


def test_start_also_centers_the_population():
    def collect(x0):
        points = []
        minimize(lambda x: points.append(x) or 1., BOX, x0=x0, max_evals=6, seed=12)
        return np.array(points)

    a, b = collect([0., 0.]), collect([.25, .5])
    assert not np.array_equal(a[1:], b[1:])
    np.testing.assert_array_equal(a, collect([0., 0.]))


@pytest.mark.parametrize("value", [[1], [[1, 2]], [4, 1], [0, -4], [np.nan, 2], [0, np.inf]])
def test_reject_invalid_initial_point_before_call(value):
    with pytest.raises(ValueError, match="x0"):
        minimize(lambda x: pytest.fail("unexpected evaluation"), BOX, max_evals=4, x0=value)


@pytest.mark.parametrize("value", [np.nan, np.inf, [0.0], "zero", True])
def test_target_validation(value):
    with pytest.raises(ValueError, match="target"):
        minimize(sum, BOX, max_evals=6, target=value)


@pytest.mark.parametrize("loss, target", [(lambda x: -4., -4.), (lambda x: [-3., 4.], 25.)])
def test_target_stops_at_equality_and_reports_the_last_value(loss, target):
    events = []
    r = minimize(loss, BOX, x0=[1., 2.], max_evals=20, target=target, callback=events.append)
    assert len(events) == r.nfev == 1
    assert isinstance(r, OptimizeResult)
    assert events[0].stop_reason == r.stop_reason == "target"
    assert events[0].fun == r.fun == target
    np.testing.assert_array_equal(r.x, [1., 2.])


def test_callback_cannot_corrupt_optimizer_and_can_stop_mid_generation():
    seen = []

    def stop(result):
        seen.append((result.fun, result.nfev))
        result.x[:] = np.nan
        return result.nfev == 9

    r = minimize(lambda x: x, BOX, seed=3, max_evals=30, callback=stop)
    reference = minimize(lambda x: x, BOX, seed=3, max_evals=9)
    np.testing.assert_array_equal(r.x, reference.x)
    assert r.fun == reference.fun and r.stop_reason == "callback"
    assert r.nfev == len(seen) == 9
    assert [n for _, n in seen] == list(range(1, 10))
    assert np.all(np.diff([f for f, _ in seen]) <= 0)


def test_callback_error_is_visible():
    def fail(result):
        raise RuntimeError("logged a failure")

    with pytest.raises(RuntimeError, match="logged"):
        minimize(sum, BOX, max_evals=5, callback=fail)
    with pytest.raises(TypeError, match="callback"):
        minimize(sum, BOX, max_evals=5, callback=lambda result: "continue")


def test_batch_counts_points_including_the_last_short_population():
    seen, progress = [], []

    def loss(points):
        seen.append(points.copy())
        scores = np.sum(points ** 2, axis=1)
        points[:] = np.nan
        return scores

    r = minimize(loss, BOX, seed=7, max_evals=13, vectorized=True,
                 x0=[.1, -.3], callback=progress.append)
    np.testing.assert_array_equal(seen[0][0], [.1, -.3])
    assert [len(rows) for rows in seen] == [6, 6, 1]
    assert [p.nfev for p in progress] == [6, 12, 13]
    assert r.nfev == 13 and r.stop_reason == "max_evals"
    points = np.vstack(seen)
    expected = np.sum(points ** 2, axis=1)
    assert r.fun == expected.min()
    np.testing.assert_array_equal(r.x, points[expected.argmin()])


def test_batch_keeps_better_points_after_the_first_target_hit():
    batches = []

    def errors(points):
        batches.append(points.copy())
        return np.column_stack([np.arange(len(points) - 1, -1, -1), np.ones(len(points))])

    result = minimize(errors, BOX, seed=7, max_evals=15, target=100, vectorized=True)
    assert len(batches) == 1
    assert result.stop_reason == "target" and result.nfev == 6 and result.fun == 1
    np.testing.assert_array_equal(result.x, batches[0][-1])


def test_batch_signed_linear_fit_and_callback():
    xstar = np.array([0.5, 1.5])
    result = minimize(lambda points: points - xstar, BOX, max_evals=50,
                      vectorized=True, seed=4, callback=lambda r: r.nfev >= 12)
    assert result.stop_reason == "callback" and result.nfev == 12
    np.testing.assert_allclose(result.x, xstar, atol=1e-10)


@pytest.mark.parametrize("output", [3.0, [0.0], np.zeros((6, 0)), np.zeros((6, 1, 1))])
def test_batch_shape_validation(output):
    with pytest.raises(ValueError, match="vectorized"):
        minimize(lambda x: output, BOX, max_evals=20, vectorized=True)


def test_feedback_shape_cannot_change_between_batches():
    outputs = iter((np.ones((6, 1)), np.ones(2)))
    with pytest.raises(ValueError, match="shape"):
        minimize(lambda x: next(outputs), BOX, max_evals=8, vectorized=True)


def test_scalar_batch_matches_sequential_path_including_recovery():
    single, batches = [], []
    minimize(lambda x: single.append(x) or 1., BOX, max_evals=401, seed=5)
    minimize(lambda x: batches.append(x) or np.ones(len(x)), BOX, max_evals=401,
             seed=5, vectorized=True)
    np.testing.assert_array_equal(np.vstack(batches), single)


def test_sampler_options_support_legacy_positional_keywords_and_checkpoint():
    opts = JanusOptions(fuse_every=2, fuse_start=7, kappa=2.0)
    legacy = JanusSampler(None, None, 3, None, 1, None, True, 1, 2, 7, 2.)
    keyword = JanusSampler(seed=3, fuse_every=2, fuse_start=7, kappa=2.)
    current = JanusSampler(seed=3, options=opts)
    assert legacy.options == keyword.options == current.options == opts
    old_state = vars(current).copy()
    old_state.pop("options")
    old_state.update({"_" + k: v for k, v in vars(opts).items()})
    restored = JanusSampler.__new__(JanusSampler)
    restored.__setstate__(old_state)
    assert pickle.loads(pickle.dumps(restored)).options == opts
    with pytest.raises(TypeError, match="JanusOptions"):
        JanusSampler(options=opts, kappa=3.)
    with pytest.raises(TypeError, match="typo"):
        JanusSampler(typo=2)
