"""JANUS for continuous objectives. The array interface does not import Optuna."""

from janus_optuna import OptimizeResult, __version__, minimize

__all__ = ["minimize", "OptimizeResult", "__version__"]
