"""Ray Tune integration for single-objective JANUS with signed residuals."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from ray.tune.search.optuna import OptunaSearch

from .janus import JanusSampler


def _check_metric(metric: str, mode: str, residual_key: str) -> None:
    if not isinstance(metric, str) or not metric or mode not in ("min", "max"):
        raise ValueError("JANUS requires one scalar metric and mode='min' or 'max'.")
    if not isinstance(residual_key, str) or not residual_key or residual_key == metric:
        raise ValueError("residual_key must be a nonempty key distinct from metric.")


class JanusSearch(OptunaSearch):
    """Send the final signed error vector to JANUS before Optuna closes a trial.

    Report the scalar metric and a finite, fixed-length vector together, e.g.
    ``tune.report({"loss": float(r @ r), "signed_residuals": r.tolist()})``.
    The scalar is passed to Optuna unchanged. Only the residuals are used to
    estimate the Jacobian. Keep their order and units fixed across trials.

    A missing or invalid vector on an otherwise scored trial triggers a warning
    and marks that observation as failed in Optuna. For a scalar-only objective
    use Ray's OptunaSearch with a JanusSampler instead.
    """

    def __init__(
        self,
        space: Any = None,
        metric: str = "loss",
        mode: str = "min",
        *,
        residual_key: str = "signed_residuals",
        sampler: JanusSampler | None = None,
        seed: int | None = None,
        points_to_evaluate: list[dict[str, Any]] | None = None,
    ) -> None:
        _check_metric(metric, mode, residual_key)
        if sampler is None:
            sampler = JanusSampler(seed=seed)
        elif seed is not None:
            raise ValueError("Pass the seed to the supplied sampler.")
        self.residual_key = residual_key
        self._residual_size: int | None = None
        super().__init__(
            space=space,
            metric=metric,
            mode=mode,
            sampler=sampler,
            points_to_evaluate=points_to_evaluate,
        )

    def set_search_properties(self, metric, mode, config, **spec):
        _check_metric(metric or self.metric, mode or self.mode, self.residual_key)
        return super().set_search_properties(metric, mode, config, **spec)

    def add_evaluated_point(
        self, parameters, value, error=False, pruned=False, intermediate_values=None
    ):
        # OptunaSearch's import API only accepts scalar rewards. A single such
        # row would disable the signed fit for the entire rolling window.
        if not error and not pruned:
            raise ValueError("Use points_to_evaluate to collect signed residuals for warm starts.")
        return super().add_evaluated_point(parameters, value, error, pruned, intermediate_values)

    def on_trial_complete(
        self, trial_id: str, result: dict[str, Any] | None = None, error: bool = False
    ) -> None:
        # Ray owns the trial ID mapping and persists it together with our state.
        # A retried callback must never modify an already finished Optuna trial.
        if trial_id in self._completed_trials:
            return
        if error or not result or result.get(self.metric) is None:
            super().on_trial_complete(trial_id, result=None, error=error)
            return

        try:
            score = float(result[self.metric])
            if not np.isfinite(score):
                raise ValueError(f"{self.metric} must be finite")
            residuals = np.asarray(result.get(self.residual_key), dtype=float)
            if residuals.ndim != 1 or not residuals.size or not np.isfinite(residuals).all():
                raise ValueError("expected a nonempty, finite 1-D vector")
            if self._residual_size is not None and residuals.size != self._residual_size:
                raise ValueError(f"expected {self._residual_size} entries, got {residuals.size}")
        except (TypeError, ValueError, OverflowError) as exc:
            super().on_trial_complete(trial_id, result=None, error=True)
            warnings.warn(
                f"JANUS excluded trial {trial_id} from Optuna. Check the scalar metric "
                f"and {self.residual_key!r} in the final report ({exc}).",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        # Optuna forbids changing user attributes after Study.tell(). Never
        # infer a vector from an intermediate report or from another trial.
        self._ot_trials[trial_id].set_user_attr("signed_residuals", residuals.tolist())
        self._residual_size = residuals.size
        super().on_trial_complete(trial_id, result=result)
