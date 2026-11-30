"""Structural (topological) analysis of the flow network."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .model import Model

__all__ = ["adjacency", "structure_analysis"]


def adjacency(model: Model) -> np.ndarray:
    """Binary adjacency matrix, ``A[i, j] = 1`` when a flow runs from i to j."""
    return (model.flow > 0).astype(int)


def structure_analysis(model: Model) -> dict[str, float]:
    """Structural statistics.

    Returns
    -------
    n : number of compartments.
    L : number of direct links.
    C : connectance, ``L / n**2``.
    LD : link density, ``L / n``.
    lam1A : dominant eigenvalue (spectral radius) of the adjacency matrix,
        the asymptotic rate of pathway proliferation.
    mlam1A : multiplicity of the dominant eigenvalue magnitude.
    rho : damping ratio, ``lam1A / |lam2A|``; NaN when undefined.
    d : ``|lam1A - LD|``.
    no.scc : number of strongly connected components, singletons included.
    no.scc.big : number of strongly connected components with more than one node.
    pscc : fraction of compartments inside those larger components.
    """
    A = adjacency(model)
    n = model.n
    L = int(A.sum())
    exact = np.sort(np.abs(np.linalg.eigvals(A.astype(float))))[::-1]
    mags = np.round(exact, 7)  # rounded only to count repeated magnitudes
    lam1 = float(exact[0])
    mult = int(np.count_nonzero(mags == mags[0]))
    if n - mult > 0 and mags[mult] > 0:
        rho = lam1 / float(exact[mult])
    else:
        rho = float("nan")
    n_comp, labels = connected_components(csr_matrix(A), directed=True, connection="strong")
    sizes = np.bincount(labels, minlength=n_comp)
    big = sizes[sizes > 1]
    return {
        "n": float(n),
        "L": float(L),
        "C": L / n**2,
        "LD": L / n,
        "lam1A": lam1,
        "mlam1A": float(mult),
        "rho": rho,
        "d": abs(lam1 - L / n),
        "no.scc": float(n_comp),
        "no.scc.big": float(len(big)),
        "pscc": float(big.sum() / n),
    }
