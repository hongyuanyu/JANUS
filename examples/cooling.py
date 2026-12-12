"""Infer two cooling parameters from illustrative temperature readings."""

import numpy as np
import optuna

from janus_optuna import JanusSampler


MINUTES = np.array([0, 2, 5, 10, 20])
OBSERVED_C = np.array([80.0, 66.2, 51.6, 36.9, 25.1])


def objective(trial: optuna.Trial) -> float:
    ambient = trial.suggest_float("ambient_c", 15.0, 30.0)
    tau = trial.suggest_float("tau_min", 2.0, 15.0)
    predicted = ambient + (OBSERVED_C[0] - ambient) * np.exp(-MINUTES / tau)
    squared_errors = (predicted - OBSERVED_C) ** 2
    trial.set_user_attr("component_losses", squared_errors.tolist())
    return float(squared_errors.mean())


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=JanusSampler(seed=0))
    study.optimize(objective, n_trials=150)
    print(f"Ambient temperature: {study.best_params['ambient_c']:.2f} C")
    print(f"Cooling time constant: {study.best_params['tau_min']:.2f} min")
    print(f"RMSE: {np.sqrt(study.best_value):.3f} C")
