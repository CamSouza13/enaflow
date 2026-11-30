"""Information-theoretic indices of Ulanowicz (1986), following the conventions
of ``enaAscendency`` in enaR (Borrett and Lau 2014)."""
from __future__ import annotations

import numpy as np

from .model import Model

__all__ = ["ascendency"]


def _xlog2(weight: np.ndarray, ratio_num: np.ndarray, ratio_den: np.ndarray) -> np.ndarray:
    out = np.zeros_like(weight, dtype=float)
    mask = weight > 0
    out[mask] = weight[mask] * np.log2(ratio_num[mask] / ratio_den[mask])
    return out


def ascendency(model: Model) -> dict[str, float]:
    """Ascendency, capacity, overhead, and related indices (bits; base-2 logs).

    Returns
    -------
    H : flow diversity.
    AMI : average mutual information.
    Hr : residual diversity, ``H - AMI``.
    CAP : development capacity, ``TSTp * H``.
    ASC : ascendency, ``TSTp * AMI``.
    OH : overhead, ``CAP - ASC``.
    ASC.CAP, OH.CAP : shares of capacity.
    robustness : ``-a ln(a)`` with ``a = ASC / CAP`` (Ulanowicz 2009).
    ELD : effective link density, ``2 ** (Hr / 2)``.
    TD : trophic depth, ``2 ** AMI``.
    A.*, OH.*, CAP.* : contributions from boundary inputs, internal flows,
        exports, and respiration.
    """
    n = model.n
    T = model.extended()
    tstp = T.sum()
    if tstp <= 0:
        raise ValueError("model has no flows")
    row = T.sum(axis=1)[:, None] * np.ones_like(T)
    col = T.sum(axis=0)[None, :] * np.ones_like(T)

    p = T / tstp
    H = float(-_xlog2(p, p, np.ones_like(p)).sum())
    ami_terms = _xlog2(p, T * tstp, row * col)
    asc_terms = ami_terms * tstp
    oh_terms = -_xlog2(T, T**2, row * col)

    AMI = float(ami_terms.sum())
    CAP = H * tstp
    ASC = AMI * tstp
    OH = float(oh_terms.sum())
    a = ASC / CAP

    parts = {
        "input": (slice(n + 2, n + 3), slice(0, n)),
        "internal": (slice(0, n), slice(0, n)),
        "export": (slice(0, n), slice(n, n + 1)),
        "respiration": (slice(0, n), slice(n + 1, n + 2)),
    }
    out = {
        "H": H,
        "AMI": AMI,
        "Hr": H - AMI,
        "CAP": CAP,
        "ASC": ASC,
        "OH": OH,
        "ASC.CAP": a,
        "OH.CAP": OH / CAP,
        "robustness": float(-a * np.log(a)) if a > 0 else 0.0,
        "ELD": float(2.0 ** ((H - AMI) / 2.0)),
        "TD": float(2.0**AMI),
    }
    for label, idx in parts.items():
        out[f"A.{label}"] = float(asc_terms[idx].sum())
        out[f"OH.{label}"] = float(oh_terms[idx].sum())
        out[f"CAP.{label}"] = out[f"A.{label}"] + out[f"OH.{label}"]
    return out
