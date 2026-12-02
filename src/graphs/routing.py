"""Route assessed investigations to inspection or finalization."""

from typing import Literal

from langgraph.runtime import Runtime

from graphs.investigation_policy import (
    can_investigate_gap, require_turn_history,
)
from graphs.schemas import GraphContext, GraphState


def route_after_gap_identification(
    state: GraphState,
    runtime: Runtime[GraphContext],
) -> Literal["find_evidence", "finalize_root_cause"]:
    """Choose inspection or finalization after gap assessment.

    Args:
        state (GraphState): Assessed investigation state.
        runtime (Runtime[GraphContext]): Inspection budget configuration.

    Returns:
        Literal["find_evidence", "finalize_root_cause"]: Next graph node.

    Raises:
        ValueError: Evidence is pending or an eligible gap was not selected.
    """
    state = GraphState.model_validate(state)
    context = GraphContext.model_validate(runtime.context)

    if state.pending_evidence_ids:
        raise ValueError("Extract pending evidence before routing.")

    if state.stop_reason is not None:
        return "finalize_root_cause"

    require_turn_history(state)
    used = len(state.evidence_turns)
    if used >= context.evidence_turn_budget:
        return "finalize_root_cause"

    if state.investigating_gap_id is not None:
        return "find_evidence"

    ready = any(
        gap.status == "open"
        and can_investigate_gap(state, context, gap.id)
        and all(
            state.gaps[key].status == "resolved"
            for key in gap.depends_on_gap_ids
        )
        for gap in state.gaps.values()
    )
    if ready:
        raise ValueError(
            "Gap assessment must select an eligible gap before routing."
        )

    return "finalize_root_cause"
