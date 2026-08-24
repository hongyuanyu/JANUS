"""Single-objective JANUS example.

JanusSampler plugs into Optuna as a drop-in relative sampler. It uses a CMA-ES
host (evotorch backend) and, every few generations, injects a Gauss-Newton
exploitation candidate plus inverse-curvature exploration candidates estimated
from the recent evaluation trace.

Optional but recommended: expose a residual/component vector per trial via
``trial.set_user_attr("component_losses", [...])``. When present, JANUS estimates
the local Jacobian directly from these residuals; otherwise it falls back to a
local linear/quadratic fit on the recent window of scalar objective values.

Requires the optional backend:  pip install "janus-optuna[so]"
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
    residuals = (x - shift) ** 2  # per-coordinate residuals r_i(x)

    # Exposing residuals lets JANUS estimate the local Jacobian directly.
    trial.set_user_attr("component_losses", residuals.tolist())

    return float(residuals.sum())


def main() -> None:
    sampler = JanusSampler(seed=0, n_startup_trials=16)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=300)

    print(f"Best value: {study.best_value:.6e}")
    print("Best params (first 3):",
          {k: round(v, 4) for k, v in list(study.best_params.items())[:3]})


if __name__ == "__main__":
    main()
