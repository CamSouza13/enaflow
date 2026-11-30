"""enaflow: flow-based Ecological Network Analysis in Python."""
from .ascendency import ascendency
from .flow import FlowResult, flow_analysis
from .model import Model, UnbalancedModelError, from_transfers, load_example, to_dot
from .storage import residence_time, turnover_rate
from .structure import adjacency, structure_analysis

__version__ = "0.1.0"
__all__ = [
    "Model",
    "UnbalancedModelError",
    "load_example",
    "from_transfers",
    "to_dot",
    "FlowResult",
    "flow_analysis",
    "ascendency",
    "adjacency",
    "structure_analysis",
    "residence_time",
    "turnover_rate",
]
