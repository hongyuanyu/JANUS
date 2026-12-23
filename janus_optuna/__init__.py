"""JANUS: Jacobian-Aligned Newton-Unified Search for AI4Science.

JANUS guides black-box optimization using recent evaluations of a scientific
model or simulation. It estimates local sensitivities without simulator
gradients or offline training. Two samplers integrate JANUS with Optuna.

Exposes:
    JanusSampler          -- single-objective sampler (NumPy-based cmaes backend).
    JanusMooCmixSampler   -- multi-objective sampler (NSGA-II host).

The single-objective sampler requires cmaes. Install it
from the repository root with ``python -m pip install ".[so]"``. The
multi-objective sampler needs only Optuna and NumPy.
"""

from janus_optuna._minimize import OptimizeResult, minimize
from janus_optuna.janus_moo_cmix import JanusMooCmixSampler

__all__ = ["JanusSampler", "JanusMooCmixSampler", "OptimizeResult", "minimize"]

__version__ = "0.3.3"


def __getattr__(name):
    # Lazily import JanusSampler so that MOO-only users do not need cmaes.
    if name == "JanusSampler":
        from janus_optuna.janus import JanusSampler

        return JanusSampler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
