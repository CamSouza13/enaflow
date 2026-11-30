"""Stock-based quantities."""
from __future__ import annotations

import numpy as np

from .model import Model

__all__ = ["residence_time", "turnover_rate"]


def residence_time(model: Model) -> np.ndarray:
    """Mean residence time per compartment, ``storage / throughflow``.

    Units are the storage unit divided by the flow unit. Compartments with
    zero throughflow return ``inf``.
    """
    if model.storage is None:
        raise ValueError("model has no storage values")
    T = model.throughflow_in
    with np.errstate(divide="ignore"):
        return np.where(T > 0, model.storage / np.where(T > 0, T, 1.0), np.inf)


def turnover_rate(model: Model) -> np.ndarray:
    """Turnover rate per compartment, ``throughflow / storage``."""
    if model.storage is None:
        raise ValueError("model has no storage values")
    X = model.storage
    with np.errstate(divide="ignore"):
        return np.where(X > 0, model.throughflow_in / np.where(X > 0, X, 1.0), np.inf)
