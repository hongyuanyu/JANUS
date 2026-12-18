"""Single-objective JANUS example.

JanusSampler plugs into Optuna as a drop-in relative sampler. It uses a CMA-ES
host (evotorch backend) and, every few generations, injects a Gauss-Newton
exploitation candidate plus inverse-curvature exploration candidates estimated
from the recent evaluation trace.

Record the signed offsets in ``signed_residuals``. Their signs distinguish
points on opposite sides of the target with identical squared errors.

From the repository root, install the optional backend with ``pip install -e ".[so]"``.
"""

import numpy as np
import optuna

from janus_optuna import JanusSampler

optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial: optuna.Trial) -> float:
    # A 10-D shifted sphere with an explicit residual decomposition.
    d = 10
    shift = 0.5
    x = np.array([trial.suggest_float(f"x{i}", -5.0, 5.0) for i in range(d)])
    residuals = x - shift

    # Exposing residuals lets JANUS estimate the local Jacobian directly.
    trial.set_user_attr("signed_residuals", residuals.tolist())

    return float(residuals @ residuals)


def main() -> None:
    sampler = JanusSampler(seed=0, n_startup_trials=16)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=300)

    print(f"Best value: {study.best_value:.6e}")
    print("Best params (first 3):",
          {k: round(v, 4) for k, v in list(study.best_params.items())[:3]})


if __name__ == "__main__":
    main()
