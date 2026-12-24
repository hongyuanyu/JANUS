"""JANUS optimization and Optuna integrations.

JANUS guides black-box optimization using recent evaluations of a scientific
model or simulation. It estimates local sensitivities without simulator
gradients or offline training. Two samplers integrate JANUS with Optuna.

Exposes:
    minimize              -- array interface for scalar losses or signed residuals.
    JanusSampler          -- single-objective sampler (NumPy-based cmaes backend).
    JanusMooCmixSampler   -- multi-objective sampler (NSGA-II host).

Run ``python -m pip install .`` from the repository root for all three interfaces.
"""

from janus_optuna._engine import JanusOptions
from janus_optuna._minimize import OptimizeResult, minimize

__all__ = ["JanusOptions", "JanusSampler", "JanusMooCmixSampler", "OptimizeResult", "minimize"]

__version__ = "0.4.0"


def __getattr__(name):
    # Direct minimization needs no Optuna imports.
    if name == "JanusMooCmixSampler":
        from janus_optuna.janus_moo_cmix import JanusMooCmixSampler

        return JanusMooCmixSampler
    if name == "JanusSampler":
        from janus_optuna.janus import JanusSampler

        return JanusSampler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
