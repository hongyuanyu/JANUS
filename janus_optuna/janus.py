"""
JANUS sampler with the NumPy-based cmaes backend.

Unified Gauss-Newton metric framework: ONE estimated Jacobian J drives BOTH
halves of the search.

  EXPLOIT: a projected least-squares step, bounded in whitened coordinates.
  Record improvements can reuse the inverse with the latest secant.

  EXPLORE (CMIX): the SAME GN curvature metric creates a
  tail of inverse-curvature candidates:
      T  = (JᵀJ + λ_mix I)⁻¹
      x_tail ~ N(center, σ² · trace_normalize(T))
  This keeps CMA's native covariance adaptation intact while adding targeted
  low-curvature exploration.

For least squares, pass signed_residuals to preserve the direction of each
error. The sampler also accepts squared component_losses (or legacy rae).
Scalar-only studies use a local fit to the objective trace.
"""
from __future__ import annotations
import math
import random
from functools import cached_property

import numpy as np
import optuna
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.samplers import BaseSampler
from optuna.search_space import IntersectionSearchSpace
from optuna.study import StudyDirection
from optuna.trial import TrialState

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


class JanusSampler(BaseSampler):
    """CMA-ES with Jacobian-guided proposals for a single Optuna objective.

    Use one or more shared numerical parameters. Store signed errors in
    trial.user_attrs["signed_residuals"] before squaring them. Alternatively
    supply nonnegative component_losses or just the scalar objective.
    x0 maps names to starting values in the original search space. sigma0
    sets the initial step size in normalized CMA-ES coordinates.
    With automatic settings, continuous signed residuals use a single
    projected least-squares model. A full-rank fit guides exploration around
    its bounded proposal. Sequential record improvements can refine that
    proposal within the population. Numeric gn_lambda selects the damped fit.
    Scalar objectives use a single bounded local proposal per refit.
    Stalled continuous scalar searches can probe the incumbent and restart
    within the same evaluation budget.
    """

    def __init__(self, x0=None, sigma0=None, seed=None, cma_opts=None,
                 n_startup_trials=1, independent_sampler=None,
                 warn_independent_sampling=True, n_jobs=1,
                 fuse_every="auto", fuse_start="auto", kappa=1.0,
                 gn_window="auto", gn_lambda="auto", gn_ridge=1.0,
                 cmix_w="auto", cmix_lambda="auto",
                 cmix_w_base=0.5, cmix_w_min=0.01, cmix_w_max=0.20,
                 pseudo_mode="auto", gn_pseudo_mode=None, cmix_pseudo_mode=None,
                 pseudo_target="raw",
                 pca_k="auto", cmix_mode="portfolio", cmix_candidate_frac="auto",
                 cmix_candidate_center="auto", cmix_candidate_cov="metric",
                 verbose=False):
        if _backend_error is not None:
            raise ImportError(
                "JanusSampler needs cmaes. Install the 'so' extra "
                "with pip install '.[so]' from the repository root."
            ) from _backend_error
        if not np.isfinite(gn_ridge) or gn_ridge < 0:
            raise ValueError("gn_ridge must be finite and nonnegative.")
        if n_jobs < 1 or (fuse_every != "auto" and (
                not isinstance(fuse_every, (int, np.integer)) or fuse_every < 1)):
            raise ValueError("Use positive n_jobs and a positive integer or 'auto' for fuse_every.")
        if sigma0 is not None and (not np.isfinite(sigma0) or sigma0 <= 0):
            raise ValueError("sigma0 must be positive and finite.")
        if cmix_candidate_frac != "auto":
            try:
                cmix_candidate_frac = float(cmix_candidate_frac)
            except (TypeError, ValueError, OverflowError):
                raise ValueError("Use 'auto' or a fraction in [0, 1] for cmix_candidate_frac.") from None
            if not 0 <= cmix_candidate_frac <= 1:
                raise ValueError("cmix_candidate_frac must be in [0, 1].")
        self._verbose = bool(verbose)
        self._x0 = x0
        self._sigma0 = sigma0
        if seed is None:
            seed = random.randint(1, 2 ** 31 - 1)
        self._seed = seed
        self._cma_opts = cma_opts or {}
        self._n_startup_trials = n_startup_trials
        self._independent_sampler = independent_sampler or optuna.samplers.RandomSampler(seed=seed)
        self._warn_independent_sampling = warn_independent_sampling
        self._search_space = IntersectionSearchSpace()
        self._n_jobs = n_jobs
        self._fuse_every = fuse_every
        self._fuse_start = fuse_start
        self._kappa = kappa
        self._gn_window = gn_window
        self._gn_lambda = check_damping(gn_lambda)
        self._gn_ridge = gn_ridge
        self._cmix_w = cmix_w
        self._cmix_lambda = check_damping(cmix_lambda)
        self._cmix_w_base = cmix_w_base
        self._cmix_w_min = cmix_w_min
        self._cmix_w_max = cmix_w_max
        self._pseudo_mode = pseudo_mode
        self._gn_pseudo_mode = gn_pseudo_mode or pseudo_mode
        self._cmix_pseudo_mode = cmix_pseudo_mode or pseudo_mode
        self._pseudo_target = pseudo_target
        self._pca_k = pca_k
        self._cmix_mode = cmix_mode
        self._cmix_candidate_frac = cmix_candidate_frac
        self._cmix_candidate_center = cmix_candidate_center
        self._cmix_candidate_cov = cmix_candidate_cov
        self.optimizer_dict = {}

    def reseed_rng(self):
        self._seed = random.randint(1, 2 ** 31 - 1)
        self._independent_sampler.reseed_rng()

    def infer_relative_search_space(self, study, trial):
        return {
            name: dist for name, dist in self._search_space.calculate(study).items()
            if isinstance(dist, (FloatDistribution, IntDistribution)) and not dist.single()
        }

    def sample_independent(self, study, trial, param_name, param_distribution):
        self._raise_error_if_multi_objective(study)
        return self._independent_sampler.sample_independent(study, trial, param_name, param_distribution)

    def sample_relative(self, study, trial, search_space):
        self._raise_error_if_multi_objective(study)
        if not search_space:
            return {}
        completed = self._get_trials(study)
        if len(completed) < self._n_startup_trials:
            return {}
        popsize = self._cma_opts.get("popsize") or (4 + int(3 * math.log(len(search_space))))
        thread_id = trial.number % self._n_jobs

        opt = self.optimizer_dict.get(thread_id)
        if opt is None or opt._search_space != search_space:
            opt = self._new_optimizer(search_space, completed, study.direction, thread_id)
        else:
            opt._completed_trials = completed
        opt._update_es()
        self.optimizer_dict[thread_id] = opt
        return opt.ask(trial.number % popsize)

    def _new_optimizer(self, search_space, completed, direction, thread_id=0):
        return _JanusOptimizer(
            search_space, completed, direction, self._x0, self._sigma0, self._cma_opts,
            self._seed + thread_id, self._fuse_every, self._fuse_start, self._kappa,
            self._gn_window, self._gn_lambda, self._gn_ridge, self._cmix_w, self._cmix_lambda,
            self._cmix_w_base, self._cmix_w_min, self._cmix_w_max, self._pseudo_mode,
            self._gn_pseudo_mode, self._cmix_pseudo_mode, self._pseudo_target, self._pca_k,
            self._cmix_mode, self._cmix_candidate_frac, self._cmix_candidate_center,
            self._cmix_candidate_cov, self._verbose, recover=self._n_jobs == 1,
        )

    def before_trial(self, study, trial):
        self._independent_sampler.before_trial(study, trial)

    def after_trial(self, study, trial, state, values):
        self._independent_sampler.after_trial(study, trial, state, values)

    def _get_trials(self, study):
        return [t for t in study._get_trials(deepcopy=False, use_cache=True)
                if t.state == TrialState.COMPLETE]


class _JanusOptimizer:
    # Class defaults also allow older checkpoints to finish pending batches.
    _recovery = _projection = None
    _sequential = False
    _best_score = math.inf

    def __init__(self, search_space, completed_trials, study_direction, x0, sigma0,
                 cma_opts, seed, fuse_every, fuse_start, kappa,
                 gn_window, gn_lambda, gn_ridge, cmix_w, cmix_lambda,
                 cmix_w_base=0.5, cmix_w_min=0.01, cmix_w_max=0.20,
                 pseudo_mode="linear", gn_pseudo_mode=None, cmix_pseudo_mode=None,
                 pseudo_target="raw",
                 pca_k="auto", cmix_mode="candidates", cmix_candidate_frac="auto",
                 cmix_candidate_center="auto", cmix_candidate_cov="metric",
                 verbose=False, recover=True):
        self._verbose = bool(verbose)
        self._search_space = search_space
        self._param_names = list(sorted(search_space.keys()))
        self._study_direction = study_direction
        self._completed_trials = completed_trials
        self._sequential = recover
        self._fuse_every = fuse_every
        self._fuse_start = fuse_start
        self._kappa = kappa
        self._gn_window = gn_window
        self._gn_lambda = gn_lambda
        self._gn_ridge = gn_ridge
        self._cmix_w = cmix_w                 # may be "auto" until first GN assembly resolves it
        self._cmix_lambda = cmix_lambda
        self._cmix_w_base = cmix_w_base
        self._cmix_w_min = cmix_w_min
        self._cmix_w_max = cmix_w_max
        self._pseudo_mode = pseudo_mode
        self._gn_pseudo_mode = gn_pseudo_mode or pseudo_mode
        self._cmix_pseudo_mode = cmix_pseudo_mode or pseudo_mode
        self._pseudo_target = pseudo_target
        self._pca_k = pca_k
        self._cmix_mode = str(cmix_mode or "candidates").lower()
        self._cmix_candidate_frac = cmix_candidate_frac
        self._cmix_candidate_center = str(cmix_candidate_center or "mean").lower()
        self._cmix_candidate_cov = str(cmix_candidate_cov or "metric").lower()
        self._rng = np.random.default_rng(int(seed) % (2 ** 32 - 1))
        self._archive_cursor = 0

        self._param_transforms = {}
        # Repeated bounds are common in large vector problems. Reuse the scale
        # within this optimizer while retaining a separate bias per parameter.
        scales = {}
        for name in self._param_names:
            dist = search_space[name]
            if isinstance(dist, (FloatDistribution, IntDistribution)):
                low, high = (math.log(dist.low), math.log(dist.high)) if dist.log else (dist.low, dist.high)
                key = (high - low, dist.step)
                if key not in scales:
                    scales[key] = dynamic_normalize_params({'low': low, 'high': high, 'step': dist.step})
                norm = scales[key]
                self._param_transforms[name] = {'bias': low, 'scale': norm['scale'],
                                                 'low': norm['low'], 'high': norm['high']}
        d = len(self._param_names)
        self._d = d
        self._sqrt_d = math.sqrt(d)
        self._popsize = cma_opts.get("popsize") or (4 + int(3 * math.log(d)))

        lo = np.array([self._param_transforms[n]['low'] for n in self._param_names], float)
        hi = np.array([self._param_transforms[n]['high'] for n in self._param_names], float)
        self._lo_np, self._hi_np = lo, hi
        init_mean = (lo + hi) / 2.0
        if x0 is not None:
            for i, name in enumerate(self._param_names):
                if name in x0:
                    init_mean[i] = float(self._to_cma(name, x0[name]))
        stdev_init = max(float((hi - lo).min()) / 6.0, _EPS) if sigma0 is None else float(sigma0)
        self._es = self._new_es(init_mean, stdev_init, int(seed) % (2**32 - 1))
        if (recover and self._gn_pseudo_mode == "auto" and cmix_candidate_frac == "auto"
                and self._continuous):
            self._recovery = ScalarRecovery(lo, hi, self._popsize)

        self._generation = 0
        self._pending_xs = None
        self._win_x = []; self._win_r = []; self._win_f = []
        self._signed = False
        self._unbatched = {}
        self._seen = set()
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
        for t in self._completed_trials:
            if t.number in self._seen or t.value is None:
                continue
            self._seen.add(t.number)
            # Share the normalized point between CMA-ES and the local fit.
            x = np.array([self._to_cma(n, t.params[n]) for n in self._param_names], float)
            score = -t.value if self._study_direction == StudyDirection.MAXIMIZE else t.value
            self._unbatched[t.number] = (x, score)
            if not np.isfinite(score):
                self._projection = None
                continue
            raw = t.user_attrs.get("signed_residuals")
            signed = raw is not None
            if raw is None:
                raw = t.user_attrs.get("component_losses")
            if raw is None:
                raw = t.user_attrs.get("rae")
            try:
                residuals = np.asarray(raw, dtype=float)
                if (residuals.ndim != 1 or not residuals.size or not np.isfinite(residuals).all()
                        or (not signed and np.any(residuals < 0))):
                    residuals = None
            except (ValueError, TypeError, OverflowError):
                residuals = None
            self._record(x, score, residuals, signed)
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

    @cached_property
    def _continuous(self):
        return all(isinstance(dist, FloatDistribution) and dist.step is None
                   for dist in self._search_space.values())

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

    def ask(self, idx):
        if self._pending_xs is None:
            self._generate()
        idx %= self._popsize
        if idx and self._projection is not None:
            self._refine(idx)
        x = self._pending_xs[idx]
        if not np.all(np.isfinite(x)):
            self._cmix_fail += 1
            x = self._lo_np + self._rng.random(self._d) * (self._hi_np - self._lo_np)
        x = np.clip(x, self._lo_np, self._hi_np)
        return {n: self._from_cma(n, v) for n, v in zip(self._param_names, x)}

    def _to_cma(self, name, val):
        dist = self._search_space[name]
        if isinstance(dist, (IntDistribution, FloatDistribution)):
            t = self._param_transforms[name]
            if dist.log:
                val = math.log(max(val, dist.low))
            return min(max((val - t['bias']) * t['scale'], t['low']), t['high'])
        return float(val)

    def _from_cma(self, name, val):
        dist = self._search_space[name]
        if isinstance(dist, (FloatDistribution, IntDistribution)):
            t = self._param_transforms[name]
            v = val / t['scale'] + t['bias']
            if dist.log:
                v = math.exp(min(v, math.log(dist.high)))
            v = min(max(v, dist.low), dist.high)
            if isinstance(dist, IntDistribution):
                if dist.step:
                    v = np.round((v - dist.low) / dist.step) * dist.step + dist.low
                return int(min(max(v, dist.low), dist.high))
            else:
                if dist.step:
                    v = np.round((v - dist.low) / dist.step) * dist.step + dist.low
                    return float(min(max(v, dist.low), dist.high))
                return float(v)
        return val
