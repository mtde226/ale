"""
Emulator algorithms: regressors and classifiers behind one interface (see base.py).

Use make_regressor / make_classifier to build one by name, optionally as an
ensemble; REGRESSORS and CLASSIFIERS list what is available.
"""

from .base import (  # noqa: F401
    CALIBRATION_METHODS, CLASSIFIERS, ONE_SIGMA_COVERAGE, REGRESSORS, Calibration, Classifier, EmulatorWarning,
    Ensemble, EnsembleClassifier, PROBABILITY_CALIBRATIONS, ProbabilityCalibration, Regressor, TemperatureScaling,
    load_algorithm, load_model, mixture_moments, mutual_information, predictive_entropy,
)
from . import neural, classical, sparse_gp  # noqa: F401  (register the algorithms)
from .neural import resolve_device  # noqa: F401


def make_regressor(name: str, n_members: int = 1, bootstrap: bool = False, random_state=None, **options):
    """
    Build a regressor by name ("neural_network", "random_forest",
    "gaussian_process", "gradient_boosting", "sparse_gp", "rbf").

    n_members > 1 makes an ensemble. Neural networks train their members
    together inside one model (pass n_members straight through); other
    algorithms are wrapped in an Ensemble, with bootstrap=True required for
    deterministic ones.
    """
    try:
        cls = REGRESSORS[name]
    except KeyError:
        raise ValueError(f"Unknown regressor '{name}'; available: {sorted(REGRESSORS)}.") from None
    if name == "neural_network":
        if bootstrap:
            raise ValueError("Neural-network members already differ by initialisation and shuffling; "
                             "bootstrap is not supported for them.")
        return cls(n_members=n_members, random_state=random_state, **options)
    if n_members <= 1:
        return cls(random_state=random_state, **options)
    return Ensemble(lambda seed: cls(random_state=seed, **options), n_members, bootstrap, random_state)


def make_classifier(name: str, n_members: int = 1, bootstrap: bool = False, random_state=None, **options):
    """Build a classifier by name ("neural_network", "random_forest", "gradient_boosting", "gaussian_process")."""
    try:
        cls = CLASSIFIERS[name]
    except KeyError:
        raise ValueError(f"Unknown classifier '{name}'; available: {sorted(CLASSIFIERS)}.") from None
    if name == "neural_network":
        if bootstrap:
            raise ValueError("bootstrap is not supported for neural-network members.")
        return cls(n_members=n_members, random_state=random_state, **options)
    if n_members <= 1:
        return cls(random_state=random_state, **options)
    return EnsembleClassifier(lambda seed: cls(random_state=seed, **options), n_members, bootstrap, random_state)
