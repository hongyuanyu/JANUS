from __future__ import annotations

from typing import Any

import numpy as np
import optuna
from optuna.distributions import BaseDistribution, FloatDistribution, IntDistribution
from optuna.samplers import NSGAIISampler
from optuna.search_space import IntersectionSearchSpace
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial, TrialState

from janus_optuna._geometry import Geometry, check_damping, fit_residuals, regress, safe_scale
from janus_optuna._pareto import _nondominated_indices

_EPS = 1e-12


def _standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < _EPS, 1.0, sd)
    return (X - mu) / sd, mu, sd


def _fit_diag_quadratic_metric(X: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray | None:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    finite = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    X = X[finite]
    y = y[finite]
    if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] <= 0:
        return None

    Z, _mu, sd = _standardize(X)
    design = np.c_[Z, 0.5 * Z * Z]
    # Center to eliminate the unpenalized intercept before the ridge solve.
    try:
        coef = regress(design - design.mean(axis=0), y - y.mean(), ridge)
    except np.linalg.LinAlgError:
        return None

    hdiag = np.maximum(np.abs(coef[Z.shape[1]:]), _EPS) / (sd * sd)
    return np.diag(hdiag)


def _fit_residual_jacobian(
    X: np.ndarray, residuals: np.ndarray, ridge: float
) -> np.ndarray | None:
    X = np.asarray(X, dtype=float)
    S = np.asarray(residuals, dtype=float)
    if S.ndim == 1:
        S = S[:, None]
    if X.ndim != 2 or S.ndim != 2 or X.shape[0] != S.shape[0]:
        return None
    finite = np.all(np.isfinite(X), axis=1) & np.all(np.isfinite(S), axis=1)
    X = X[finite]
    S = S[finite]
    if X.shape[0] < 4 or X.shape[1] == 0 or S.shape[1] == 0:
        return None

    Z, _mu, sd = _standardize(X)
    S = S - S.mean(axis=0)
    try:
        J = regress(Z, S, ridge).T / sd
    except np.linalg.LinAlgError:
        return None
    return J if np.isfinite(J).all() else None


def _fit_component_metric(
    X: np.ndarray, components: np.ndarray, ridge: float, *, signed: bool = False
) -> np.ndarray | None:
    residuals = components if signed else np.sqrt(np.maximum(components, 0.0))
    J = _fit_residual_jacobian(X, residuals, ridge)
    if J is None:
        return None
    metric = J.T @ J
    if not np.all(np.isfinite(metric)):
        return None
    return 0.5 * (metric + metric.T)


def _inverse_metric_cov(metric: np.ndarray, damping: float, sigma: float) -> np.ndarray | None:
    dim = metric.shape[0]
    try:
        cov = np.linalg.inv(metric + damping * np.eye(dim))
    except np.linalg.LinAlgError:
        return None
    cov = 0.5 * (cov + cov.T)
    trace = float(np.trace(cov))
    if not np.isfinite(trace) or trace <= _EPS:
        return None
    cov *= (max(sigma, _EPS) ** 2 * dim) / trace
    cov += 1e-8 * np.eye(dim)
    return cov


def _crowding_like(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    n, m = values.shape
    dist = np.zeros(n, dtype=float)
    if n <= 2:
        dist[:] = np.inf
        return dist
    for j in range(m):
        order = np.argsort(values[:, j], kind="mergesort")
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = values[order[-1], j] - values[order[0], j]
        if not np.isfinite(span) or span <= _EPS:
            continue
        dist[order[1:-1]] += (values[order[2:], j] - values[order[:-2], j]) / span
    return dist


class JanusMooCmixSampler(NSGAIISampler):
    """NSGA-II selection with JANUS-style Cmix candidate generation for MOO.

    NSGA-II still owns Pareto selection. This sampler occasionally replaces a
    child with an inverse-curvature Gaussian sample. A complete window of
    signed_residuals takes priority over squared component_losses. If neither
    window is usable, the default fallback fits a diagonal quadratic.

    The defaults are intentionally conservative: short warm-up, low replacement
    probability, small normalized step size, and Pareto-front center selection.
    For Optuna-scale runs (often ~1000 trials), the warm-up is measured in a few
    populations rather than the long 60-generation delay used by 20k-evaluation
    pymoo experiments.
    """

    def __init__(
        self,
        *,
        population_size: int = 100,
        seed: int | None = None,
        cmix_prob: float = 0.02,
        cmix_window: int | str = "auto",
        cmix_ridge: float = 1.0,
        cmix_lambda: float | str = "auto",
        cmix_sigma: float = 0.002,
        cmix_start_generation: int = 3,
        cmix_start_trial: int | None = 100,
        component_attr: str = "component_losses",
        scalar_fallback: str = "diag_quadratic",
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(population_size=population_size, seed=seed, **kwargs)
        self._verbose = bool(verbose)
        self._cmix_prob = float(cmix_prob)
        self._cmix_window = 3 * int(population_size) if str(cmix_window).lower() == "auto" else int(cmix_window)
        self._cmix_ridge = float(cmix_ridge)
        if not np.isfinite(self._cmix_ridge) or self._cmix_ridge < 0:
            raise ValueError("cmix_ridge must be finite and nonnegative.")
        self._cmix_lambda = check_damping(cmix_lambda)
        self._cmix_sigma = float(cmix_sigma)
        if cmix_start_trial is None:
            self._cmix_start_trial = max(self._cmix_window, max(0, int(cmix_start_generation)) * int(population_size))
        else:
            self._cmix_start_trial = max(0, int(cmix_start_trial))
        self._component_attr = component_attr
        self._scalar_fallback = str(scalar_fallback or "diag_quadratic").lower()
        self._search_space = IntersectionSearchSpace()
        self._cmix_rng = np.random.default_rng(seed)
        self._last_cmix_mode = "none"
        self._cmix_hits = 0
        self._cmix_fail = 0

    def infer_relative_search_space(
        self,
        study: optuna.study.Study,
        trial: FrozenTrial,
    ) -> dict[str, BaseDistribution]:
        return {name: dist for name, dist in self._search_space.calculate(study).items() if not dist.single()}

    def sample_relative(
        self,
        study: optuna.study.Study,
        trial: FrozenTrial,
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, Any]:
        nsga_params = super().sample_relative(study, trial, search_space)
        if trial.number < self._cmix_start_trial:
            return nsga_params
        if len(search_space) > 1 and self._cmix_rng.random() < self._cmix_prob:
            params = self._sample_cmix(study, search_space)
            if params:
                self._cmix_hits += 1
                return params
            self._cmix_fail += 1
        return nsga_params

    def _sample_cmix(
        self,
        study: optuna.study.Study,
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, Any] | None:
        param_names = sorted(search_space.keys())
        transforms = self._build_transforms(search_space, param_names)
        if transforms is None:
            return None

        trials = [
            trial for trial in study._get_trials(deepcopy=False, use_cache=True)
            if trial.state == TrialState.COMPLETE and trial.values is not None
        ]
        rows: list[list[float]] = []
        used_trials: list[FrozenTrial] = []
        for completed in trials[-max(4, self._cmix_window):]:
            if not np.isfinite(completed.values).all():
                continue
            try:
                row = [self._to_norm(completed.params[name], transforms[name]) for name in param_names]
            except (KeyError, TypeError, ValueError):
                continue
            rows.append(row)
            used_trials.append(completed)

        if len(rows) < 4:
            return None
        X = np.asarray(rows, dtype=float)
        z, _, sd = _standardize(X)
        geometry = None
        # Fit one representation across the entire window. Mixing signed errors
        # and magnitudes would introduce artificial changes at sign crossings.
        for key in dict.fromkeys(("signed_residuals", self._component_attr)):
            try:
                components = np.asarray([t.user_attrs[key] for t in used_trials], dtype=float)
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if components.ndim != 2 or not components.size or not np.isfinite(components).all():
                continue
            signed = key == "signed_residuals"
            if not signed and np.any(components < 0):
                continue
            errors = components if signed else np.sqrt(components)
            if self._cmix_lambda == "auto":
                errors = safe_scale(errors)
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    fit = fit_residuals(z, sd, errors, self._cmix_ridge)
            except (np.linalg.LinAlgError, FloatingPointError):
                continue
            if fit is not None:
                _, geometry = fit
                self._last_cmix_mode = "signed_residuals" if signed else "component_losses"
                break
        if geometry is None and self._scalar_fallback in ("diag_quadratic", "diagq", "quad"):
            values = self._losses(study, used_trials).mean(axis=1)
            metric = _fit_diag_quadratic_metric(X, values, self._cmix_ridge)
            if metric is not None:
                geometry = Geometry.from_metric(metric)
                self._last_cmix_mode = "diag_quadratic"
        if geometry is None:
            self._last_cmix_mode = "none"
            return None

        center = self._choose_center(study, used_trials, param_names, transforms)
        if center is None:
            center = X.mean(axis=0)
        trace = max(self._cmix_sigma, _EPS)**2 * len(param_names)
        for _ in range(8):
            noise = self._cmix_rng.standard_normal(len(param_names))
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    sample = center + geometry.transform(noise, self._cmix_lambda, trace, jitter=1e-8)
            except (np.linalg.LinAlgError, FloatingPointError):
                return None
            sample = np.clip(sample, 0.0, 1.0)
            params = self._from_norm_vector(sample, search_space, param_names, transforms)
            if params is not None:
                return params
        return None

    def _build_transforms(
        self,
        search_space: dict[str, BaseDistribution],
        param_names: list[str],
    ) -> dict[str, dict[str, Any]] | None:
        transforms: dict[str, dict[str, Any]] = {}
        for name in param_names:
            dist = search_space[name]
            if not isinstance(dist, (FloatDistribution, IntDistribution)):
                return None
            low = float(dist.low)
            high = float(dist.high)
            if not np.isfinite(low) or not np.isfinite(high) or high <= low:
                return None
            transforms[name] = {
                "low": np.log(low) if dist.log else low,
                "high": np.log(high) if dist.log else high,
                "log": dist.log,
                "step": getattr(dist, "step", None),
                "is_int": isinstance(dist, IntDistribution),
            }
        return transforms

    def _to_norm(self, value: Any, transform: dict[str, Any]) -> float:
        if transform["log"]:
            value = np.log(value)
        return (float(value) - transform["low"]) / (transform["high"] - transform["low"])

    def _from_norm_vector(
        self,
        sample: np.ndarray,
        search_space: dict[str, BaseDistribution],
        param_names: list[str],
        transforms: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        params: dict[str, Any] = {}
        for idx, name in enumerate(param_names):
            transform = transforms[name]
            value = transform["low"] + float(sample[idx]) * (transform["high"] - transform["low"])
            dist = search_space[name]
            if transform["log"]:
                value = float(np.exp(value))
            step = transform.get("step")
            if step is not None:
                value = dist.low + round((value - dist.low) / float(step)) * float(step)
            if transform["is_int"]:
                value = round(value)
                value = int(min(max(value, dist.low), dist.high))
            else:
                value = float(min(max(value, dist.low), dist.high))
            if not dist._contains(dist.to_internal_repr(value)):
                return None
            params[name] = value
        return params

    @staticmethod
    def _losses(study: optuna.study.Study, trials: list[FrozenTrial]) -> np.ndarray:
        values = np.array([trial.values for trial in trials], dtype=float)
        for j, direction in enumerate(study.directions):
            if direction == StudyDirection.MAXIMIZE:
                values[:, j] *= -1
        return values

    def _choose_center(
        self,
        study: optuna.study.Study,
        trials: list[FrozenTrial],
        param_names: list[str],
        transforms: dict[str, dict[str, Any]],
    ) -> np.ndarray | None:
        if not trials:
            return None
        values = self._losses(study, trials)
        front_idx = _nondominated_indices(values)
        if not front_idx.size:
            return None
        crowding = _crowding_like(values[front_idx])
        order = np.argsort(-crowding, kind="mergesort")
        top = [trials[i] for i in front_idx[order[:5]]]
        rows = [[self._to_norm(trial.params[name], transforms[name]) for name in param_names] for trial in top]
        return np.asarray(rows, dtype=float).mean(axis=0)

    def after_trial(
        self,
        study: optuna.study.Study,
        trial: FrozenTrial,
        state: TrialState,
        values: list[float] | None,
    ) -> None:
        if self._verbose and trial.number > 0 and trial.number % max(1, self._population_size) == 0:
            print(
                f"[JANUS-MOO-CMIX] trial={trial.number}, hit={self._cmix_hits}, "
                f"fail={self._cmix_fail}, mode={self._last_cmix_mode}",
                flush=True,
            )
        return super().after_trial(study, trial, state, values)
