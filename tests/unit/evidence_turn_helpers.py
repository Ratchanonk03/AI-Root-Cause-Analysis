"""Build explicit turn history for graph test fixtures."""

from data_models.root_cause.evidence_turn import (
    EvidencePlan,
    EvidenceTurn,
    InspectorQuery,
)


def make_turn(attempts, turn_id="turn-1", gap_id=None):
    """Associate fixture attempts with one evidence turn.

    Args:
        attempts (list[InspectionAttempt]): Attempts sharing a gap.
        turn_id (str, optional): Turn identity. Defaults to "turn-1".
        gap_id (str | None, optional): Gap for an empty turn. Defaults to None.
    Returns:
        EvidenceTurn: Explicit budget and provenance fixture.
    """
    gap_id = gap_id or attempts[0].gap_id
    queries = [
        InspectorQuery(
            inspector=attempt.inspector,
            **attempt.input.evidence_request.model_dump(),
        )
        for attempt in attempts
    ]
    return EvidenceTurn(
        id=turn_id,
        gap_id=gap_id,
        plan=EvidencePlan(gap_id=gap_id, queries=queries),
        inspection_attempt_ids=[item.id for item in attempts],
    )
