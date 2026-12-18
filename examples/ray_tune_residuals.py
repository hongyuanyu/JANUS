"""Fit a 3x3 color correction matrix to 24 synthetic RGB patches with Ray Tune.

Install with pip install ".[ray]". Run with --compare for a local, paired
searcher comparison without starting Ray, or without it to launch a Tuner.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import optuna
from ray import tune
from ray.tune.search import ConcurrencyLimiter
from ray.tune.search.optuna import OptunaSearch

from janus_optuna import JanusSampler
from janus_optuna.ray_tune import JanusSearch

POPULATION = 10
PATCHES = np.random.default_rng(42).uniform(0.1, 0.9, (24, 3))
REFERENCE = PATCHES @ np.array([[1.12, -0.07, -0.05], [-0.08, 1.19, -0.11], [0.03, -0.13, 1.10]]).T
BOUNDS = {f"m{i}{j}": (0.6, 1.4) if i == j else (-0.4, 0.4) for i in range(3) for j in range(3)}


def evaluate(config):
    matrix = np.array([config[name] for name in BOUNDS]).reshape(3, 3)
    errors = (PATCHES @ matrix.T - REFERENCE).ravel()
    return {"loss": float(errors @ errors), "signed_residuals": errors.tolist()}


def trainable(config):
    tune.report(evaluate(config))


def make_sampler(seed):
    return JanusSampler(
        seed=seed, n_startup_trials=POPULATION, cma_opts={"popsize": POPULATION}, gn_window=80
    )


def compare(seed, budget):
    """Exercise the searchers with the same initial population and evaluation budget."""
    space = {
        name: optuna.distributions.FloatDistribution(*bounds) for name, bounds in BOUNDS.items()
    }
    scalar = OptunaSearch(space=space, metric="loss", mode="min", sampler=make_sampler(seed))
    signed = JanusSearch(space=space, sampler=make_sampler(seed))
    best = [np.inf, np.inf]
    for i in range(budget):
        configs = [search.suggest(str(i)) for search in (scalar, signed)]
        if i < POPULATION:
            assert configs[0] == configs[1]
        for k, search in enumerate((scalar, signed)):
            report = evaluate(configs[k])
            search.on_trial_complete(str(i), result=report)
            best[k] = min(best[k], report["loss"])
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Use the searcher API locally")
    parser.add_argument("--runs", type=int, default=10, help="Paired seeds for --compare")
    parser.add_argument("--trials", type=int, default=160)
    parser.add_argument("--csv", type=Path, help="Save the paired runs from --compare")
    args = parser.parse_args()
    if args.trials < 1 or args.runs < 1:
        parser.error("Use positive values for trials and runs.")
    if args.csv and not args.compare:
        parser.error("--csv requires --compare.")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.compare:
        rows = []
        for seed in range(args.runs):
            scalar, signed = compare(seed, args.trials)
            rows.append((scalar, signed))
            print(f"seed={seed}  scalar={scalar:.6g}  signed={signed:.6g}")
        if args.csv:
            with args.csv.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(
                    ["seed", "trials_per_search", "scalar_best_loss", "signed_best_loss"]
                )
                for seed, (scalar, signed) in enumerate(rows):
                    writer.writerow([seed, args.trials, scalar, signed])
        scalar, signed = np.median(rows, axis=0)
        print(
            f"Median best loss after {args.trials} trials: scalar={scalar:.6g} signed={signed:.6g}"
        )
        return

    search = JanusSearch(sampler=make_sampler(0))
    tuner = tune.Tuner(
        trainable,
        param_space={name: tune.uniform(*bounds) for name, bounds in BOUNDS.items()},
        tune_config=tune.TuneConfig(
            metric="loss",
            mode="min",
            search_alg=ConcurrencyLimiter(search, max_concurrent=POPULATION, batch=True),
            num_samples=args.trials,
            trial_dirname_creator=lambda trial: trial.trial_id,
            reuse_actors=True,
        ),
    )
    results = tuner.fit()
    if results.errors:
        raise RuntimeError(f"{len(results.errors)} trials failed.")
    print("Best loss", results.get_best_result(metric="loss", mode="min").metrics["loss"])


if __name__ == "__main__":
    main()
