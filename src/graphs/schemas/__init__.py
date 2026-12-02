"""Public graph schemas loaded without eager cross-module imports."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llms.contracts import InspectorInput
    from llms.inspector_capability import InspectorCapability, InspectorName

    from .graph_context import GraphContext
    from .graph_state import GraphState, StopReason
    from .input import Input
    from .inspection_attempt import InspectionAttempt, InspectionOutcome

_EXPORTS = {
    "GraphContext": (".graph_context", "GraphContext"),
    "GraphState": (".graph_state", "GraphState"),
    "StopReason": (".graph_state", "StopReason"),
    "Input": (".input", "Input"),
    "InspectionAttempt": (".inspection_attempt", "InspectionAttempt"),
    "InspectionOutcome": (".inspection_attempt", "InspectionOutcome"),
    "InspectorInput": ("llms.contracts", "InspectorInput"),
    "InspectorCapability": (
        "llms.inspector_capability",
        "InspectorCapability",
    ),
    "InspectorName": ("llms.inspector_capability", "InspectorName"),
}
__all__ = [
    "GraphContext",
    "GraphState",
    "StopReason",
    "Input",
    "InspectionAttempt",
    "InspectionOutcome",
    "InspectorInput",
    "InspectorCapability",
    "InspectorName",
]


def __getattr__(name: str) -> Any:
    """Load a requested public schema on first access.

    Args:
        name (str): Public schema name.
    Returns:
        Any: The exported schema or shared type.
    Raises:
        AttributeError: The name is not exported.
    """
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = _EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value
