"""
ALE: an active learning emulator.

The main classes can be imported straight from the package:

    from ale import Parameter, ParameterSet, Emulator

Emulator, EmulatorComponent, ModelSpec and the active-learning classes
(ActiveLearning, Observations, Thresholds) are loaded only when first used,
because they bring in PyTorch and scikit-learn; the parameter and output classes stay
quick to import on their own.
"""

from .output import Output
from .output_set import OutputSet
from .parameter import Parameter
from .parameter_map import ParameterMap
from .parameter_set import ParameterSet

__all__ = ["Parameter", "ParameterSet", "ParameterMap", "Output", "OutputSet", "Emulator", "EmulatorComponent",
           "ModelSpec", "ActiveLearning", "Observations", "Thresholds"]

_LAZY = {"Emulator": ".emulator", "EmulatorComponent": ".component", "ModelSpec": ".component",
         "ActiveLearning": ".active", "Observations": ".active", "Thresholds": ".active"}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(_LAZY[name], __name__), name)
        globals()[name] = value  # later lookups skip this function
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
