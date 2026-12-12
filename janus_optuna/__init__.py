"""JANUS: Jacobian-Aligned Newton-Unified Search for black-box optimization.

A plug-and-play, training-free Optuna sampler. JANUS estimates a local Jacobian
from the recent evaluation trace and uses the *same* Jacobian for both a damped
Gauss-Newton exploitation candidate and a trace-preserving exploration metric,
handing a few extra geometry-guided candidates to the host optimizer without
replacing its selection, survival, covariance adaptation, or step-size control.

Exposes:
    JanusSampler          -- single-objective sampler (CMA-ES host, evotorch backend).
    JanusMooCmixSampler   -- multi-objective sampler (NSGA-II host).

The single-objective ``JanusSampler`` requires the optional ``torch`` +
``evotorch`` backend (``pip install "janus-optuna[so]"``). The multi-objective
``JanusMooCmixSampler`` needs only optuna + numpy. Importing this package never
fails if torch/evotorch are missing: accessing ``JanusSampler`` without them
raises a clear ImportError at use time instead.
"""

from janus_optuna.janus_moo_cmix import JanusMooCmixSampler

__all__ = ["JanusSampler", "JanusMooCmixSampler"]

__version__ = "0.2.0"


def __getattr__(name):
    # Lazily import JanusSampler so that MOO-only users do not need torch/evotorch.
    if name == "JanusSampler":
        from janus_optuna.janus import JanusSampler

        return JanusSampler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
