"""Optuna interface and trial conversion for single-objective JANUS."""

from __future__ import annotations

import math
import random
from dataclasses import fields
from functools import cached_property

import numpy as np
import optuna
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.samplers import BaseSampler
from optuna.search_space import IntersectionSearchSpace
from optuna.study import StudyDirection
from optuna.trial import TrialState

from janus_optuna._engine import (
    JanusOptions,
    _Engine,
    _backend_error,
    _standardize as _standardize,
    dynamic_normalize_params,
    pseudo_metric as pseudo_metric,
    resolve_pca_k as resolve_pca_k,
)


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

    For advanced settings, pass options=JanusOptions(...). The 0.3.x
    positional and keyword forms remain supported when options is omitted.
    """

    def __init__(self, x0=None, sigma0=None, seed=None, cma_opts=None,
                 n_startup_trials=1, independent_sampler=None,
                 warn_independent_sampling=True, n_jobs=1,
                 *legacy, options: JanusOptions | None = None, **advanced):
        if _backend_error is not None:
            raise ImportError(
                "JanusSampler needs cmaes. Install with pip install . from the repository root."
            ) from _backend_error
        if n_jobs < 1:
            raise ValueError("n_jobs must be positive.")
        if sigma0 is not None and (not np.isfinite(sigma0) or sigma0 <= 0):
            raise ValueError("sigma0 must be positive and finite.")
        if options is None:
            options = JanusOptions(*legacy, **advanced)
        elif not isinstance(options, JanusOptions) or legacy or advanced:
            raise TypeError("Use either options=JanusOptions(...) or individual advanced settings.")
        self.options = options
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
        self.optimizer_dict = {}

    def __setstate__(self, state):
        # Older pickles stored advanced settings as individual attributes.
        if "options" not in state:
            state["options"] = JanusOptions(**{
                f.name: state.pop("_" + f.name, f.default) for f in fields(JanusOptions)
            })
        self.__dict__.update(state)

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
            self._seed + thread_id, options=self.options, recover=self._n_jobs == 1,
        )

    def before_trial(self, study, trial):
        self._independent_sampler.before_trial(study, trial)

    def after_trial(self, study, trial, state, values):
        self._independent_sampler.after_trial(study, trial, state, values)

    def _get_trials(self, study):
        return [t for t in study._get_trials(deepcopy=False, use_cache=True)
                if t.state == TrialState.COMPLETE]


class _JanusOptimizer(_Engine):
    """Convert Optuna distributions and completed trials into normalized observations."""

    def __init__(self, search_space, completed_trials, study_direction, x0, sigma0,
                 cma_opts, seed, *, options, recover):
        self._search_space = search_space
        self._param_names = list(sorted(search_space.keys()))
        self._study_direction = study_direction
        self._completed_trials = completed_trials
        self._seen = set()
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
        lo = np.array([self._param_transforms[n]['low'] for n in self._param_names], float)
        hi = np.array([self._param_transforms[n]['high'] for n in self._param_names], float)
        init_mean = (lo + hi) / 2.0
        if x0 is not None:
            for i, name in enumerate(self._param_names):
                if name in x0:
                    init_mean[i] = float(self._to_cma(name, x0[name]))
        super().__init__(lo, hi, init_mean, sigma0, cma_opts, seed, options, recover)

    @cached_property
    def _continuous(self):
        return all(isinstance(dist, FloatDistribution) and dist.step is None
                   for dist in self._search_space.values())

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
        super()._harvest()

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
