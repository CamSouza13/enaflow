"""Network model container for Ecological Network Analysis (ENA)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = ["Model", "UnbalancedModelError", "load_example", "from_transfers", "to_dot"]


class UnbalancedModelError(ValueError):
    """Raised when an analysis that assumes steady state receives an unbalanced model."""


def _vector(values: Sequence[float] | None, n: int, label: str) -> np.ndarray:
    if values is None:
        return np.zeros(n)
    arr = np.asarray(values, dtype=float)
    if arr.shape != (n,):
        raise ValueError(f"{label} must have length {n}, got shape {arr.shape}")
    if np.any(~np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values")
    if np.any(arr < 0):
        raise ValueError(f"{label} contains negative values")
    return arr


@dataclass(frozen=True)
class Model:
    """A compartment flow network.

    Orientation: ``flow[i, j]`` is the flow from compartment ``i`` to
    compartment ``j`` (row to column).

    Parameters
    ----------
    names : compartment names.
    flow : (n, n) internal flow matrix.
    input : boundary inputs to each compartment.
    export : boundary losses of usable material or energy.
    respiration : dissipative boundary losses.
    storage : standing stock of each compartment (optional).
    living : flags marking living compartments (optional).
    """

    names: tuple[str, ...]
    flow: np.ndarray
    input: np.ndarray
    export: np.ndarray
    respiration: np.ndarray
    storage: np.ndarray | None = None
    living: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict, compare=False)

    def __init__(
        self,
        names: Sequence[str],
        flow: Sequence[Sequence[float]],
        input: Sequence[float] | None = None,
        export: Sequence[float] | None = None,
        respiration: Sequence[float] | None = None,
        storage: Sequence[float] | None = None,
        living: Sequence[bool] | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        names = tuple(str(x) for x in names)
        n = len(names)
        if n == 0:
            raise ValueError("a model needs at least one compartment")
        if len(set(names)) != n:
            raise ValueError("compartment names must be unique")
        F = np.array(flow, dtype=float)
        if F.shape != (n, n):
            raise ValueError(f"flow must have shape ({n}, {n}), got {F.shape}")
        if np.any(~np.isfinite(F)) or np.any(F < 0):
            raise ValueError("flow must be finite and non-negative")
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "flow", F)
        object.__setattr__(self, "input", _vector(input, n, "input"))
        object.__setattr__(self, "export", _vector(export, n, "export"))
        object.__setattr__(self, "respiration", _vector(respiration, n, "respiration"))
        object.__setattr__(
            self, "storage", None if storage is None else _vector(storage, n, "storage")
        )
        if living is not None:
            liv = np.asarray(living, dtype=bool)
            if liv.shape != (n,):
                raise ValueError(f"living must have length {n}")
            object.__setattr__(self, "living", liv)
        else:
            object.__setattr__(self, "living", None)
        object.__setattr__(self, "meta", dict(meta or {}))
        for arr in (self.flow, self.input, self.export, self.respiration, self.storage, self.living):
            if arr is not None:
                arr.setflags(write=False)

    # ------------------------------------------------------------------ basics
    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def output(self) -> np.ndarray:
        """Total boundary output (export plus respiration)."""
        return self.export + self.respiration

    @property
    def throughflow_in(self) -> np.ndarray:
        """Boundary input plus all internal inflows, per compartment."""
        return self.input + self.flow.sum(axis=0)

    @property
    def throughflow_out(self) -> np.ndarray:
        """Boundary output plus all internal outflows, per compartment."""
        return self.output + self.flow.sum(axis=1)

    def imbalance_percent(self) -> np.ndarray:
        """Steady-state error per compartment, as a percent of out-throughflow.

        Compartments with zero throughflow in both directions report 0.
        """
        tin, tout = self.throughflow_in, self.throughflow_out
        diff = np.abs(tin - tout)
        with np.errstate(divide="ignore", invalid="ignore"):
            pe = np.where(tout > 0, 100.0 * diff / tout, np.where(diff > 0, np.inf, 0.0))
        return pe

    def is_balanced(self, tol_percent: float = 5.0) -> bool:
        """True when every compartment's steady-state error is below ``tol_percent``.

        The 5 percent default matches the ``ssCheck`` default in enaR.
        """
        return bool(np.all(self.imbalance_percent() < tol_percent))

    def require_balanced(self, tol_percent: float = 5.0) -> None:
        if not self.is_balanced(tol_percent):
            worst = int(np.argmax(self.imbalance_percent()))
            raise UnbalancedModelError(
                f"model is not at steady state within {tol_percent}% "
                f"(worst compartment: {self.names[worst]!r}, "
                f"{self.imbalance_percent()[worst]:.3g}%)"
            )

    def extended(self) -> np.ndarray:
        """Extended (n+3, n+3) flow matrix used for information indices.

        Rows and columns 0..n-1 are compartments. Column n holds exports,
        column n+1 holds respiration, and row n+2 holds boundary inputs.
        """
        n = self.n
        T = np.zeros((n + 3, n + 3))
        T[:n, :n] = self.flow
        T[:n, n] = self.export
        T[:n, n + 1] = self.respiration
        T[n + 2, :n] = self.input
        return T

    # ---------------------------------------------------------------- I/O
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Model":
        keys = ("names", "flow", "input", "export", "respiration", "storage", "living")
        meta = {k: v for k, v in data.items() if k not in keys}
        return cls(**{k: data.get(k) for k in keys if k in data}, meta=meta)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.meta)
        out.update(
            names=list(self.names),
            flow=self.flow.tolist(),
            input=self.input.tolist(),
            export=self.export.tolist(),
            respiration=self.respiration.tolist(),
        )
        if self.storage is not None:
            out["storage"] = self.storage.tolist()
        if self.living is not None:
            out["living"] = self.living.tolist()
        return out

    @classmethod
    def from_json(cls, path: str | Path) -> "Model":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def to_json(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1)


def load_example(name: str = "oyster_reef") -> Model:
    """Load a bundled example model. Available: ``oyster_reef``, ``cone_spring``."""
    ref = resources.files("enaflow").joinpath("data", f"{name}.json")
    if not ref.is_file():
        raise KeyError(f"no bundled model named {name!r}")
    return Model.from_dict(json.loads(ref.read_text(encoding="utf-8")))


def from_transfers(transfers, boundary: str = "external", respiration_sinks: Sequence[str] = ()) -> Model:
    """Build a model from a list of transfers.

    transfers : rows of ``(source, sink, amount)``, or a table with those
        columns. Repeated pairs are summed.
    boundary : name standing for everything outside the system. Transfers
        from it become boundary inputs and transfers to it become exports.
    respiration_sinks : names of external sinks whose inflows count as
        dissipative losses rather than exports (for example ``"atmosphere"``).
    """
    if hasattr(transfers, "itertuples"):
        rows = [(r.source, r.sink, float(r.amount)) for r in transfers.itertuples(index=False)]
    else:
        rows = [(s, t, float(a)) for s, t, a in transfers]
    outside = {boundary, *respiration_sinks}
    names = sorted({n for s, t, _ in rows for n in (s, t) if n not in outside})
    if not names:
        raise ValueError("no internal compartments found")
    idx = {n: i for i, n in enumerate(names)}
    k = len(names)
    flow = np.zeros((k, k))
    inp, exp, resp = np.zeros(k), np.zeros(k), np.zeros(k)
    for s, t, a in rows:
        if a < 0:
            raise ValueError("transfer amounts must be non-negative")
        if s in outside and t in outside:
            raise ValueError("a transfer cannot run between two external names")
        if s in outside:
            if s != boundary:
                raise ValueError(f"{s!r} is a sink and cannot supply a transfer")
            inp[idx[t]] += a
        elif t == boundary:
            exp[idx[s]] += a
        elif t in outside:
            resp[idx[s]] += a
        else:
            if s == t:
                raise ValueError("a compartment cannot transfer to itself")
            flow[idx[s], idx[t]] += a
    return Model(names, flow, input=inp, export=exp, respiration=resp)


def to_dot(model: Model, digits: int = 3) -> str:
    """Graphviz DOT text for a model, with flows as edge labels."""
    q = lambda s: '"' + str(s).replace('"', r'\"') + '"'
    f = lambda v: f"{v:.{digits}g}"
    lines = ["digraph flows {", "  rankdir=LR;", "  node [shape=box];", '  outside_in [shape=plaintext, label="inputs"];',
             '  outside_out [shape=plaintext, label="outputs"];']
    for i, name in enumerate(model.names):
        lines.append(f"  {q(name)};")
        if model.input[i] > 0:
            lines.append(f"  outside_in -> {q(name)} [label={q(f(model.input[i]))}, style=dashed];")
        if model.output[i] > 0:
            lines.append(f"  {q(name)} -> outside_out [label={q(f(model.output[i]))}, style=dashed];")
    for i, src in enumerate(model.names):
        for j, dst in enumerate(model.names):
            if model.flow[i, j] > 0:
                lines.append(f"  {q(src)} -> {q(dst)} [label={q(f(model.flow[i, j]))}];")
    lines.append("}")
    return "\n".join(lines) + "\n"
