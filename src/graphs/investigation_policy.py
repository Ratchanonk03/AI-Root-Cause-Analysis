"""Keep budget accounting and productive gap selection consistent."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphs.schemas import GraphContext, GraphState
    from graphs.schemas.inspection_attempt import InspectionAttempt


def _has_new_evidence(attempt: "InspectionAttempt") -> bool:
    """Check whether a response added evidence absent from its input.

    Args:
        attempt (InspectionAttempt): Recorded inspection.
    Returns:
        bool: Whether the response contains a new observation.
    """
    if attempt.output is None:
        return False
    known = {item.id for item in attempt.input.existing_evidence_list}
    return any(
        item.id not in known for item in attempt.output.new_evidence_list
    )


def require_turn_history(state: "GraphState") -> None:
    """Reject execution of legacy states whose turn usage is unknown.

    Args:
        state (GraphState): Investigation being resumed.
    Raises:
        ValueError: Inspection attempts have no associated turn.
    """
    assigned = {
        attempt_id for turn in state.evidence_turns
        for attempt_id in turn.inspection_attempt_ids
    }
    if assigned != {item.id for item in state.inspection_attempts}:
        raise ValueError(
            "Inspection history requires complete evidence-turn history; "
            "legacy state cannot resume under a turn budget."
        )


def can_investigate_gap(
    state: "GraphState", context: "GraphContext", gap_id: str,
) -> bool:
    """Check source availability and new leads without another model call.

    Args:
        state (GraphState): Current evidence and history.
        context (GraphContext): Available inspectors.
        gap_id (str): Gap being considered.
    Returns:
        bool: Whether at least one inspector can make a productive request.
    """
    attempts = {item.id: item for item in state.inspection_attempts}
    for index in range(len(state.evidence_turns) - 1, -1, -1):
        turn = state.evidence_turns[index]
        if turn.gap_id != gap_id:
            continue
        if not turn.inspection_attempt_ids:
            later = state.evidence_turns[index + 1:]
            later_attempts = (
                attempts[attempt_id]
                for later_turn in later
                for attempt_id in later_turn.inspection_attempt_ids
            )
            if not any(_has_new_evidence(item) for item in later_attempts):
                return False
        break
    known_ids = {item.id for item in state.evidences.values()}
    for capability in context.inspector_capabilities:
        if not capability.available:
            continue
        previous = next((
            item for item in reversed(state.inspection_attempts)
            if item.gap_id == gap_id
            and item.inspector == capability.inspector
        ), None)
        if previous is None or known_ids - {
            item.id for item in previous.input.existing_evidence_list
        }:
            return True
    return False
