"""JANUS search in normalized coordinates, independent of the trial interface.

The residual model proposes a projected least-squares step. Once the samples
span the parameter space, its curvature can also guide exploration. A scalar
objective instead uses a local fit to the observed scores.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from janus_optuna._geometry import (
    Geometry,
    check_damping,
    fit_projected,
    fit_residuals,
    fit_scalar,
    regress,
    safe_scale,
)
from janus_optuna._pareto import _nondominated_indices
from janus_optuna._restart import ScalarRecovery

try:
    from janus_optuna._cma import JanusCMA
except ImportError as error:
    _backend_error = error
else:
    _backend_error = None

_EPS = 1e-10


def dynamic_normalize_params(params, norm_min=0, norm_max_range=[1, 2]):
    low, high = params['low'], params['high']
    step = params.get('step', None)
    original_range = high - low
    best = {'nm': None, 'sf': None, 'st': None}
    min_dp = float('inf')
    for x in range(int(norm_max_range[0] * 100), int(norm_max_range[1] * 100) + 1):
        nm = x * 0.01
        sf = (nm - norm_min) / original_range
        dp = len(str(sf).partition('.')[2])
        if dp < min_dp:
            min_dp = dp
            best = {'nm': nm, 'sf': sf, 'st': round(step * sf, 10) if step else None}
    return {'low': norm_min, 'high': best['nm'], 'step': best['st'], 'scale': best['sf']}


def resolve_pca_k(pca_k, n, d, min_extra=10):
    if isinstance(pca_k, str) and pca_k.lower() == "auto":
        budget = max(1, n - int(min_extra))
        q_sample = int((math.sqrt(1.0 + 8.0 * budget) - 3.0) // 2)
        q_dim = int(math.ceil(math.sqrt(float(d))))
        return int(max(1, min(d, q_sample, q_dim)))
    return int(max(1, min(int(pca_k), d)))



def _pseudo_target(f, target="raw"):
    f = np.asarray(f, dtype=float).reshape(-1)
    target = str(target or "raw").lower()
    if target in ("rank", "ranks", "rank_normalized"):
        order = np.argsort(f)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(f.size, dtype=float)
        if f.size > 1:
            ranks = ranks / float(f.size - 1)
        return ranks - float(np.mean(ranks))
    if target in ("log", "log_shift", "log1p"):
        shift = float(np.min(f))
        y = np.log1p(np.maximum(f - shift, 0.0))
        return y - float(np.mean(y))
    return f - float(np.mean(f))


def _standardize(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-9
    return (X - mu) / sd, mu, sd


def _positive_hessian_metric(H, mode, fit_r2=0.0):
    H = 0.5 * (np.asarray(H, dtype=float) + np.asarray(H, dtype=float).T)
    if not np.all(np.isfinite(H)):
        return None
    try:
        evals, evecs = np.linalg.eigh(H)
    except np.linalg.LinAlgError:
        return None
    pos = evals > max(float(np.max(np.abs(evals))), 1.0) * 1e-10
    if not np.any(pos):
        return None
    lam = evals[pos]
    V = evecs[:, pos]
    JtJ = V @ np.diag(lam) @ V.T
    return {"JtJ": 0.5 * (JtJ + JtJ.T), "mode": mode, "rank": int(lam.size), "fit_r2": float(fit_r2)}


def _linear_pseudo(Z, y, sd, ridge):
    try:
        w = regress(Z, y, ridge)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(w)):
        return None
    g = w / sd
    JtJ = np.outer(g, g)
    return {"JtJ": JtJ, "mode": "linear", "rank": 1, "fit_r2": 0.0}


def _fit_full_quadratic(Z, y, sd, ridge):
    n, d = Z.shape
    if n < d * (d + 3) // 2 + 2:
        return None
    iu = np.triu_indices(d)
    Phi = np.concatenate([Z, Z[:, iu[0]] * Z[:, iu[1]]], axis=1)
    try:
        coef = np.linalg.solve(Phi.T @ Phi + float(ridge) * np.eye(Phi.shape[1]), Phi.T @ y)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(coef)):
        return None
    yhat = Phi @ coef
    sst = float(np.sum(y ** 2))
    fit_r2 = 0.0 if sst <= _EPS else max(0.0, 1.0 - float(np.sum((y - yhat) ** 2)) / sst)
    hvec = coef[d:]
    H_std = np.zeros((d, d), dtype=float)
    H_std[iu] = hvec
    H_std = H_std + H_std.T
    inv_sd = 1.0 / sd
    H = H_std * inv_sd[:, None] * inv_sd[None, :]
    return _positive_hessian_metric(H, "quadratic", fit_r2=fit_r2)


def _fit_diag_quadratic(Z, y, sd, ridge):
    n, d = Z.shape
    if n < 2 * d + 10:
        return None
    Phi = np.concatenate([Z, Z * Z], axis=1)
    try:
        coef = np.linalg.solve(Phi.T @ Phi + float(ridge) * np.eye(2 * d), Phi.T @ y)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(coef)):
        return None
    yhat = Phi @ coef
    sst = float(np.sum(y ** 2))
    fit_r2 = 0.0 if sst <= _EPS else max(0.0, 1.0 - float(np.sum((y - yhat) ** 2)) / sst)
    hdiag = np.maximum(2.0 * coef[d:] / (sd * sd), 0.0)
    if not np.any(hdiag > 0):
        return None
    return {"JtJ": np.diag(hdiag), "mode": "diag_quadratic", "rank": int(np.count_nonzero(hdiag > 0)), "fit_r2": float(fit_r2)}


def _fit_pca_quadratic(Z, y, sd, pca_k, ridge):
    n, d = Z.shape
    if isinstance(pca_k, str) and pca_k.lower() in ("none", "off", "false", "0"):
        return None
    if not isinstance(pca_k, str) and int(pca_k) <= 0:
        return None
    q = int(max(1, min(resolve_pca_k(pca_k, n, d, min_extra=10), n - 2)))
    try:
        _, _, vt = np.linalg.svd(Z, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if vt.shape[0] < q:
        return None
    basis = vt[:q].T
    U = Z @ basis
    iu = np.triu_indices(q)
    Phi = np.concatenate([U, U[:, iu[0]] * U[:, iu[1]]], axis=1)
    if n < Phi.shape[1] + 2:
        return None
    try:
        coef = np.linalg.solve(Phi.T @ Phi + float(ridge) * np.eye(Phi.shape[1]), Phi.T @ y)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(coef)):
        return None
    yhat = Phi @ coef
    sst = float(np.sum(y ** 2))
    fit_r2 = 0.0 if sst <= _EPS else max(0.0, 1.0 - float(np.sum((y - yhat) ** 2)) / sst)
    hvec = coef[q:]
    H_sub = np.zeros((q, q), dtype=float)
    H_sub[iu] = hvec
    H_sub = H_sub + H_sub.T
    H_std = basis @ H_sub @ basis.T
    inv_sd = 1.0 / sd
    H = H_std * inv_sd[:, None] * inv_sd[None, :]
    out = _positive_hessian_metric(H, "pca_quadratic", fit_r2=fit_r2)
    if out is not None:
        out["q"] = int(q)
    return out


def pseudo_metric(X, f, mode="linear", ridge=1.0, pca_k="auto", target="raw"):
    X = np.asarray(X, dtype=float)
    f = np.asarray(f, dtype=float).reshape(-1)
    if X.ndim != 2 or f.ndim != 1 or X.shape[0] != f.shape[0]:
        return None
    finite = np.all(np.isfinite(X), axis=1) & np.isfinite(f)
    X = X[finite]
    f = f[finite]
    if X.shape[0] < 4 or X.shape[1] <= 0:
        return None
    Z, _mu, sd = _standardize(X)
    y = _pseudo_target(f, target=target)
    mode = str(mode or "linear").lower()
    linear = lambda: _linear_pseudo(Z, y, sd, ridge)
    if mode in ("none", "off", "false"):
        return None
    if mode in ("linear", "lin"):
        return linear()
    if mode in ("quadratic", "quad"):
        return _fit_full_quadratic(Z, y, sd, ridge) or linear()
    if mode in ("diag_quadratic", "diagq", "diagonal_quadratic"):
        return _fit_diag_quadratic(Z, y, sd, ridge) or linear()
    if mode in ("pca_quadratic", "pcaq"):
        return _fit_pca_quadratic(Z, y, sd, pca_k, ridge) or linear()
    if mode in ("diag_pca_quadratic", "diag_pcaq", "diagpca"):
        diag = _fit_diag_quadratic(Z, y, sd, ridge)
        pca = _fit_pca_quadratic(Z, y, sd, pca_k, ridge)
        if diag is None and pca is None:
            return linear()
        if diag is None:
            return pca
        if pca is None or pca.get("mode") == "linear":
            return diag
        JtJ = diag["JtJ"] + pca["JtJ"]
        return {
            "JtJ": 0.5 * (JtJ + JtJ.T),
            "mode": "diag_pca_quadratic",
            "rank": int(diag.get("rank", 0) + pca.get("rank", 0)),
            "fit_r2": max(float(diag.get("fit_r2", 0.0)), float(pca.get("fit_r2", 0.0))),
            "q": pca.get("q"),
        }
    return linear()


@dataclass(frozen=True)
class JanusOptions:
    """Optional local model and exploration settings for JanusSampler.

    Defaults select the fit, damping, history length and update frequency.
    Override only for controlled experiments. Field order preserves the
    optional positional arguments accepted by the 0.3.x sampler.
    """

    fuse_every: int | str = "auto"
    fuse_start: int | str = "auto"
    kappa: float = 1.0
    gn_window: int | str = "auto"
    gn_lambda: float | str = "auto"
    gn_ridge: float = 1.0
    cmix_w: float | str = "auto"
    cmix_lambda: float | str = "auto"
    cmix_w_base: float = 0.5
    cmix_w_min: float = 0.01
    cmix_w_max: float = 0.20
    pseudo_mode: str = "auto"
    gn_pseudo_mode: str | None = None
    cmix_pseudo_mode: str | None = None
    pseudo_target: str = "raw"
    pca_k: int | str = "auto"
    cmix_mode: str = "portfolio"
    cmix_candidate_frac: float | str = "auto"
    cmix_candidate_center: str = "auto"
    cmix_candidate_cov: str = "metric"
    verbose: bool = False

    def __post_init__(self):
        if not np.isfinite(self.gn_ridge) or self.gn_ridge < 0:
            raise ValueError("gn_ridge must be finite and nonnegative.")
        if self.fuse_every != "auto" and (
                not isinstance(self.fuse_every, (int, np.integer)) or self.fuse_every < 1):
            raise ValueError("Use a positive integer or 'auto' for fuse_every.")
        if self.cmix_candidate_frac != "auto":
            try:
                fraction = float(self.cmix_candidate_frac)
            except (TypeError, ValueError, OverflowError):
                raise ValueError("Use 'auto' or a fraction in [0, 1] for cmix_candidate_frac.") from None
            if not 0 <= fraction <= 1:
                raise ValueError("cmix_candidate_frac must be in [0, 1].")
            object.__setattr__(self, "cmix_candidate_frac", fraction)
        object.__setattr__(self, "gn_lambda", check_damping(self.gn_lambda))
        object.__setattr__(self, "cmix_lambda", check_damping(self.cmix_lambda))


class _Engine:
    """Shared population updates for continuous vectors and the Optuna adapter."""

    _recovery = _projection = None
    _sequential = False
    _continuous = True
    _best_score = math.inf

    def __init__(self, lo, hi, init_mean, sigma0=None, cma_opts=None, seed=None,
                 options=JanusOptions(), recover=True):
        if _backend_error is not None:
            raise ImportError(
                "JANUS needs cmaes. Run pip install . from the repository root."
            ) from _backend_error
        if seed is None:
            seed = random.randint(1, 2 ** 31 - 1)
        self._verbose = bool(options.verbose)
        self._sequential = recover
        self._fuse_every = options.fuse_every
        self._fuse_start = options.fuse_start
        self._kappa = options.kappa
        self._gn_window = options.gn_window
        self._gn_lambda = options.gn_lambda
        self._gn_ridge = options.gn_ridge
        self._cmix_w = options.cmix_w
        self._cmix_lambda = options.cmix_lambda
        self._cmix_w_base = options.cmix_w_base
        self._cmix_w_min = options.cmix_w_min
        self._cmix_w_max = options.cmix_w_max
        self._pseudo_mode = options.pseudo_mode
        self._gn_pseudo_mode = options.gn_pseudo_mode or options.pseudo_mode
        self._cmix_pseudo_mode = options.cmix_pseudo_mode or options.pseudo_mode
        self._pseudo_target = options.pseudo_target
        self._pca_k = options.pca_k
        self._cmix_mode = str(options.cmix_mode or "candidates").lower()
        self._cmix_candidate_frac = options.cmix_candidate_frac
        self._cmix_candidate_center = str(options.cmix_candidate_center or "mean").lower()
        self._cmix_candidate_cov = str(options.cmix_candidate_cov or "metric").lower()
        self._rng = np.random.default_rng(int(seed) % (2 ** 32 - 1))
        self._archive_cursor = 0

        d = self._d = len(hi)
        self._sqrt_d = math.sqrt(d)
        self._popsize = (cma_opts or {}).get("popsize") or (4 + int(3 * math.log(d)))
        self._lo_np, self._hi_np = lo, hi
        stdev_init = max(float((hi - lo).min()) / 6.0, _EPS) if sigma0 is None else float(sigma0)
        self._es = self._new_es(init_mean, stdev_init, int(seed) % (2**32 - 1))
        if (recover and self._gn_pseudo_mode == "auto" and self._cmix_candidate_frac == "auto"
                and self._continuous):
            self._recovery = ScalarRecovery(lo, hi, self._popsize)

        self._generation = 0
        self._pending_xs = None
        self._win_x = []; self._win_r = []; self._win_f = []
        self._signed = False
        self._unbatched = {}
        self._n_injected = 0
        self._last_clip = 0.0
        self._gn_fail = 0
        self._geometry = None
        self._last_pseudo_mode = None
        self._pca_hits = 0
        self._pca_fail = 0
        self._n_cmix = 0
        self._cmix_fail = 0
        self._cmix_w_eff = None        # resolved numeric weight (set when m is known)

    def _new_es(self, mean, sigma, seed):
        return JanusCMA(
            mean=mean, sigma=sigma, population_size=self._popsize, seed=seed,
            bounds=np.column_stack((self._lo_np, self._hi_np)), n_max_resampling=0,
        )

    def _restart(self):
        mean, sigma = self._recovery.start(self._rng)
        self._es = self._new_es(mean, sigma, int(self._rng.integers(2**32)))
        # History from other basins must not steer the new local fit. Keep
        # trial ownership, the evaluation count and the global incumbent.
        self._win_x.clear()
        self._win_f.clear()
        self._win_r.clear()
        self._geometry = self._last_pseudo_mode = None

    def _resolve_cmix_w(self, m):
        """Resolve cmix_w to a numeric weight. 'auto' scales with how overdetermined
        the Jacobian regression is: w = w_base · min(m, window) / d, clipped.
        At AWB (m=111, window=300, d=1135): 0.5·111/1135 ≈ 0.049."""
        if self._cmix_w_eff is not None:
            return self._cmix_w_eff
        if isinstance(self._cmix_w, str) and self._cmix_w.lower() == "auto":
            r = float(min(m, self._resolve_gn_window(m)))
            w = self._cmix_w_base * r / float(self._d)
            auto_min = self._cmix_w_base / float(self._d)
            w = float(min(max(w, auto_min), self._cmix_w_max))
        else:
            w = float(self._cmix_w)
        self._cmix_w_eff = w
        return w

    def _resolve_gn_window(self, m=None):
        setting = self._gn_window
        if not (isinstance(setting, str) and setting.lower() == "auto"):
            return int(max(self._popsize, setting))
        min_window = max(4 * self._popsize, 80)
        if m is None:
            target = 2 * self._d if self._gn_pseudo_mode == "auto" else 300
        else:
            # More observations per point need not delay the first useful fit.
            target = 3 * min(self._d, int(m))
        return int(min(max(target, min_window), 1200))

    def _resolve_fuse_start(self, window):
        setting = self._fuse_start
        if not (isinstance(setting, str) and setting.lower() == "auto"):
            return int(max(self._popsize, min(int(setting), window)))
        return int(max(2 * self._popsize, min(200, max(self._popsize, window // 2))))

    def _record(self, x, score, residuals, signed):
        self._improved = score < self._best_score
        if self._improved:
            self._best_score = score
        if residuals is not None:
            self._recovery = None
        if residuals is not None and signed != self._signed:
            # A single model must never mix signed errors with their magnitudes.
            self._win_r = [None] * len(self._win_x)
            self._signed = signed
            self._geometry = None
        if self._last_pseudo_mode == "gn_residual" and self._win_r:
            previous = self._win_r[-1]
            if residuals is None or previous is None or len(previous) != len(residuals):
                self._geometry = None
        self._win_x.append(x)
        self._win_r.append(residuals)
        self._win_f.append(score)

    def _harvest(self):
        """Keep only the recent window after the current evaluations are recorded."""
        window = self._current_window()
        if len(self._win_x) > window:
            self._win_x = self._win_x[-window:]
            self._win_r = self._win_r[-window:]
            self._win_f = self._win_f[-window:]

    def _current_window(self):
        latest = self._win_r[-1] if self._win_r else None
        return self._resolve_gn_window(len(latest) if latest is not None else None)

    def _has_components(self):
        latest = self._win_r[-1] if self._win_r else None
        return latest is not None and all(
            row is not None and len(row) == len(latest) for row in self._win_r
        )

    @property
    def _last_JtJ(self):
        """Materialize the local metric only for diagnostics and replays."""
        if self._geometry is None:
            return None
        basis = self._geometry.axes
        return (basis.T * self._geometry.values) @ basis

    def _fit_flags(self):
        has_components = self._has_components()
        project = (has_components and self._signed and self._continuous
                   and self._gn_pseudo_mode == self._gn_lambda == "auto" and self._gn_ridge == 1.0)
        return has_components, project

    def _assemble_gn(self, flags=None):
        has_components, project = flags or self._fit_flags()
        self._projection = None
        self._geometry = None
        self._last_pseudo_mode = None
        model = None
        fuse_start = (self._popsize if project and self._fuse_start == "auto"
                      else self._resolve_fuse_start(self._current_window()))
        if len(self._win_x) < max(fuse_start, self._popsize):
            return None
        X = np.array(self._win_x)
        self._resolve_cmix_w(len(self._win_r[-1]) if has_components else 1)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if project:
                    self._last_pseudo_mode = "gn_residual"
                    model, geometry = fit_projected(X, np.asarray(self._win_r))
                    elite = model.point if model is not None else None
                else:
                    elite, geometry = self._fit_local(X, has_components)
                if self._cmix_pseudo_mode != self._gn_pseudo_mode and self._cmix_mode != "reshape":
                    other = self._pseudo(X, self._cmix_pseudo_mode)
                    if other is not None and other["mode"] != "linear":
                        geometry = Geometry.from_metric(other["JtJ"])
        except (np.linalg.LinAlgError, FloatingPointError):
            self._gn_fail += 1
            return None
        if elite is None or not np.isfinite(elite).all():
            return None
        self._geometry = geometry
        self._projection = model
        return np.clip(elite, self._lo_np, self._hi_np)

    def _pseudo(self, X, mode):
        return pseudo_metric(X, self._win_f, mode=mode, ridge=self._gn_ridge,
                             pca_k=self._pca_k, target=self._pseudo_target)

    def _can_fit_quadratic(self):
        return (self._gn_pseudo_mode == "auto" and len(self._win_x) >= self._d + 2
                and self._continuous)

    def _fit_local(self, X, has_components):
        pseudo = None
        if not has_components and self._can_fit_quadratic():
            y = _pseudo_target(self._win_f, target=self._pseudo_target)
            model = fit_scalar(X, y, self._gn_ridge)
            if model is not None:
                gradient, geometry = model
                self._last_pseudo_mode = "local_quadratic"
                return X[np.argmin(self._win_f)] + geometry.step(gradient, self._gn_lambda), geometry
        z, _, sd = _standardize(X)
        if not has_components and self._gn_pseudo_mode in ("linear", "lin", "auto"):
            # A scalar linear fit has rank one. Avoid constructing a dense
            # outer product or fitting the same gradient twice.
            y = _pseudo_target(self._win_f, target=self._pseudo_target)
            gradient = regress(z, y, self._gn_ridge) / sd
            norm = np.linalg.norm(gradient)
            if not norm:
                return None, None
            geometry = Geometry((gradient / norm)[None, :], np.array([norm**2]), 1.0)
            self._last_pseudo_mode = "linear"
            ib = np.argmin(self._win_f)
            return X[ib] + geometry.step(gradient, self._gn_lambda), geometry
        if self._gn_pseudo_mode not in ("linear", "lin", "auto"):
            pseudo = self._pseudo(X, self._gn_pseudo_mode)
        if pseudo is not None and (not has_components or pseudo["mode"] != "linear"):
            self._last_pseudo_mode = pseudo["mode"]
            if "pca" in self._last_pseudo_mode:
                self._pca_hits += 1
            ib = int(np.argmin(self._win_f))
            y = _pseudo_target(self._win_f, target=self._pseudo_target)
            gradient = regress(z, y, self._gn_ridge) / sd
            geometry = Geometry.from_metric(pseudo["JtJ"])
        elif has_components:
            values = np.asarray(self._win_r)
            errors = values if self._signed else np.sqrt(np.maximum(values, 0.0))
            if self._gn_lambda == self._cmix_lambda == "auto":
                errors = safe_scale(errors)
            fit = fit_residuals(z, sd, errors, self._gn_ridge)
            if fit is None:
                return None, None
            jac, geometry = fit
            self._last_pseudo_mode = "gn_residual"
            ib = int(np.argmin(np.sum(errors**2, axis=1)))
            gradient = jac.T @ errors[ib]
        else:
            return None, None
        # Along the damped step the fitted quadratic decreases up to t=1.
        # The host bounds the step using its own current search radius.
        return X[ib] + geometry.step(gradient, self._gn_lambda), geometry

    def _archive_centers(self, count):
        if count <= 0 or not self._win_x or not self._has_components():
            return []
        R = np.asarray(self._win_r, dtype=float)
        if self._signed:
            R = R**2
        X = np.asarray(self._win_x, dtype=float)
        if R.ndim != 2 or X.ndim != 2 or R.shape[0] != X.shape[0]:
            return []
        finite = np.all(np.isfinite(R), axis=1) & np.all(np.isfinite(X), axis=1)
        if not np.any(finite):
            return []
        R = R[finite]
        X = X[finite]
        order = np.argsort(np.mean(R, axis=1), kind="mergesort")[: min(R.shape[0], max(200, 8 * count))]
        R = R[order]
        X = X[order]
        keep = _nondominated_indices(R)
        archive_x = X[keep]
        archive_r = R[keep]
        if archive_x.shape[0] == 0:
            return []
        if archive_x.shape[0] > 1:
            lo = np.min(archive_r, axis=0)
            hi = np.max(archive_r, axis=0)
            norm_r = (archive_r - lo) / np.maximum(hi - lo, 1e-12)
            selected = [int(np.argmin(np.mean(norm_r, axis=1)))]
            while len(selected) < min(count, archive_x.shape[0]):
                dist = np.min(
                    np.linalg.norm(norm_r[:, None, :] - norm_r[np.asarray(selected)][None, :, :], axis=2),
                    axis=1,
                )
                dist[np.asarray(selected)] = -1.0
                selected.append(int(np.argmax(dist)))
            archive_x = archive_x[np.asarray(selected)]
        centers = [archive_x[(self._archive_cursor + i) % archive_x.shape[0]] for i in range(count)]
        self._archive_cursor = (self._archive_cursor + count) % max(1, archive_x.shape[0])
        return centers

    def _cmix_candidate_samples(self, count, elite_np=None):
        if count <= 0 or self._geometry is None:
            return None
        center = self._es.mean
        if (self._cmix_candidate_center == "auto" and self._projection is not None
                and elite_np is not None):
            center = elite_np
        elif self._cmix_candidate_center == "archive":
            centers = self._archive_centers(count)
            if centers:
                center = np.asarray(centers)
        elif self._cmix_candidate_center == "best" and self._win_x:
            center = self._win_x[int(np.argmin(self._win_f))]
        elif self._cmix_candidate_center == "elite" and elite_np is not None:
            center = elite_np
        trace = float(np.trace(self._es.covariance))
        if not np.isfinite(trace) or trace <= 0:
            return None
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                noise = self._rng.standard_normal((count, self._d))
                guided = self._geometry.transform(noise, self._cmix_lambda, trace)
                samples = center + self._es.sigma * guided
        except (np.linalg.LinAlgError, FloatingPointError):
            self._cmix_fail += 1
            return None
        if not np.isfinite(samples).all():
            self._cmix_fail += 1
            return None
        self._n_cmix += count
        return np.clip(samples, self._lo_np, self._hi_np)

    def _cmix_shape_C(self):
        w = self._cmix_w_eff
        if self._geometry is None or w is None or w <= 0.0:
            return
        C = self._es.covariance
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                T = self._geometry.covariance(self._cmix_lambda, np.trace(C))
        except (np.linalg.LinAlgError, FloatingPointError):
            self._cmix_fail += 1
            return
        if not np.isfinite(T).all():
            self._cmix_fail += 1
            return
        self._es.covariance = (1.0 - w) * C + w * (T + T.T) * 0.5
        self._n_cmix += 1

    def _bounded_elite(self, fused_np):
        es = self._es
        displacement = fused_np - es.mean
        norm = es.whitened_norm(displacement / max(es.sigma, _EPS))
        cap = self._kappa * self._sqrt_d
        self._last_clip = cap / norm if norm > max(cap, 1e-12) else 1.0
        return np.clip(es.mean + self._last_clip * displacement, self._lo_np, self._hi_np)

    def _update_es(self):
        self._harvest()
        size = self._popsize
        if len(self._unbatched) < size:
            return
        # Delayed trials can finish out of order. Leave the last partial batch queued.
        numbers = sorted(self._unbatched)
        if len(numbers) > size:
            # Delayed results may belong to several populations.
            self._recovery = None
        for start in range(0, len(numbers) - size + 1, size):
            batch = numbers[start : start + size]
            solutions = [self._unbatched[n] for n in batch]
            recovery = self._recovery
            if recovery is not None and recovery.remaining:
                # Recovery probes are sampled separately from the CMA distribution.
                solutions.sort(key=lambda pair: pair[1])
            else:
                self._es.tell(solutions)  # also ranks in place
            if recovery is not None and recovery.observe(solutions):
                self._restart()
            for n in batch:
                del self._unbatched[n]
            self._pending_xs = None
            self._generation += 1
            if self._verbose and self._generation % 5 == 0:
                weff = self._cmix_w_eff if self._cmix_w_eff is not None else -1.0
                print(f"[JANUS] gen={self._generation}, win={len(self._win_x)}, "
                      f"sigma={float(self._es.sigma):.6f}, injected={self._n_injected}, "
                      f"cmix={self._n_cmix}, w={weff:.4f}, "
                      f"last_clip={self._last_clip:.3f}, gn_fail={self._gn_fail}, "
                      f"cmix_fail={self._cmix_fail}, pseudo={self._last_pseudo_mode}, "
                      f"pca_hit={self._pca_hits}, pca_fail={self._pca_fail}", flush=True)

    def _refine(self, i):
        """Replace only the next unused CMA slot after a sequential record."""
        model, self._projection = self._projection, None
        if (i != self._next_slot or i >= self._popsize // 2 or len(self._unbatched) != i
                or not self._improved or not self._signed):
            return False
        x, errors = self._win_x[-1], self._win_r[-1]
        if (errors is None or errors.shape != model.residual.shape or not np.any(errors)
                or np.max(np.abs(x - self._pending_xs[i - 1])) > 32 * np.finfo(float).eps):
            return False
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                point = model.refine(x, errors)
                if point is None or not np.isfinite(point).all():
                    return False
                point = self._bounded_elite(np.clip(point, self._lo_np, self._hi_np))
        except (np.linalg.LinAlgError, FloatingPointError):
            self._gn_fail += 1
            return False
        if np.array_equal(point, x):
            return False
        self._pending_xs[i] = point
        self._projection, self._next_slot = model, i + 1
        self._n_injected += 1
        return True

    def _generate(self):
        self._projection = None
        if self._recovery is not None and self._recovery.remaining:
            self._pending_xs = self._recovery.probes(self._rng)
            return
        elite = None
        has_components, project = self._fit_flags()
        interval = self._fuse_every
        if interval == "auto":
            ready = len(self._win_x) > self._d if has_components else self._can_fit_quadratic()
            interval = 1 if ready or project else 4
        if self._generation % interval == 0:
            elite = self._assemble_gn((has_components, project))
            if self._cmix_mode == "reshape":
                self._cmix_shape_C()
        xs = self._es.ask_population()
        if elite is not None:
            xs[0] = self._bounded_elite(elite)
            if self._cmix_candidate_center == "auto":
                elite = xs[0]
            self._n_injected += 1
        if self._cmix_mode in ("candidates", "candidate", "portfolio", "hybrid"):
            fraction = self._cmix_candidate_frac
            if fraction == "auto":
                # A scalar fit can suggest a step long before it estimates
                # curvature well enough to steer a whole population.
                fraction = 0.4 if self._last_pseudo_mode == "gn_residual" and has_components else 0.0
            count = round(self._popsize * fraction)
            count = max(0, min(self._popsize - 1, count))
            candidates = self._cmix_candidate_samples(count, elite_np=elite)
            if candidates is not None and len(candidates):
                xs[-len(candidates):] = candidates
        # Custom portfolios and concurrent workers keep their original slots.
        if not self._sequential or self._cmix_candidate_frac != "auto":
            self._projection = None
        self._next_slot = 1
        self._pending_xs = xs
