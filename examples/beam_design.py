"""Explore mass and deflection, or compare JANUS with NSGA-II on paired seeds."""

import argparse

import numpy as np
import optuna

from janus_optuna import JanusMooCmixSampler


def objective(trial: optuna.Trial) -> tuple[float, float]:
    """Rectangular cantilever with fixed material, length and tip load."""
    width = trial.suggest_float("relative_width", 0.5, 2.0)
    height = trial.suggest_float("relative_height", 0.5, 2.0)
    mass = width * height
    deflection = 1.0 / (width * height**3)
    trial.set_user_attr("component_losses", [mass, deflection])
    return mass, deflection


def run_study(seed=0, n_trials=300, *, baseline=False):
    if baseline:
        sampler = optuna.samplers.NSGAIISampler(population_size=32, seed=seed)
    else:
        sampler = JanusMooCmixSampler(population_size=32, cmix_prob=0.05, seed=seed)
    study = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    return study


def lightest(study, limit=1.0):
    feasible = (trial for trial in study.best_trials if trial.values[1] <= limit)
    return min(feasible, key=lambda trial: trial.values[0], default=None)


def compare(seeds, n_trials):
    """Report every paired result, including runs without a feasible design."""
    print("Seed    NSGA-II      JANUS")
    pairs = []
    for seed in range(seeds):
        results = []
        for baseline in (True, False):
            best = lightest(run_study(seed, n_trials, baseline=baseline))
            results.append(best.values[0] if best is not None else np.nan)
        pairs.append(results)
        print(f"{seed:4d}  {results[0]:9.5f}  {results[1]:9.5f}")

    masses = np.array(pairs)
    valid = np.isfinite(masses).all(axis=1)
    print(f"Feasible pairs: {valid.sum()}/{seeds} (nan = no feasible design)")
    if valid.any():
        base, janus = masses[valid].T
        ties = np.isclose(base, janus, rtol=0, atol=1e-12)
        wins = np.count_nonzero((janus < base) & ~ties)
        losses = np.count_nonzero((janus > base) & ~ties)
        print(f"Mean mass: NSGA-II {base.mean():.5f}, JANUS {janus.mean():.5f}")
        print(f"JANUS wins / ties / losses: {wins} / {ties.sum()} / {losses}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=300, help="evaluations per study")
    parser.add_argument("--compare", type=int, metavar="SEEDS", help="run both samplers")
    args = parser.parse_args()
    if args.trials < 1 or (args.compare is not None and args.compare < 1):
        parser.error("The trial and seed counts must be positive.")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.compare:
        compare(args.compare, args.trials)
        return
    study = run_study(n_trials=args.trials)
    best = lightest(study)
    if best is None:
        print("No design met the deflection limit within this budget.")
        return
    print(f"Distinct Pareto outcomes: {len({tuple(t.values) for t in study.best_trials})}")
    print(f"Relative width and height: {best.params}")
    print(f"Mass {best.values[0]:.1%} of reference, deflection {best.values[1]:.1%} of reference")


if __name__ == "__main__":
    main()
