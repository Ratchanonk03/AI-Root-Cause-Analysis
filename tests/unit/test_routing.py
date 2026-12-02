"""Check deterministic conditional-edge routing after gap assessment."""

import pytest
from evidence_turn_helpers import make_turn
from inspection_helpers import make_graph_context
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import ValidationError

from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.sources.log_source import LogSource
from data_models.root_cause.reasoning import GapItem
from graphs.routing import route_after_gap_identification
from graphs.schemas import GraphContext, GraphState, Input, InspectionAttempt
from llms.inspector_capability import InspectorCapability


@pytest.fixture
def state() -> GraphState:
    """Provide an eligible question and both execution outcomes.

    Returns:
        GraphState: Selected open gap with one execution counted.
    """
    gap = GapItem(
        id="gap-1",
        question="What caused the assertion to fail?",
        impact="Determine the underlying defect.",
        rank=1,
        status="open",
    )
    evidence = EvidenceItem(
        source=LogSource(source_type="log", module_run_id="module"),
        evidence_type="log_message",
        content="Assertion failed.",
        alias="E1",
    )
    attempts = [
        InspectionAttempt(
            id=f"attempt-{index}",
            gap_id=gap.id,
            inspector="code",
            input={
                "evidence_request": {
                    "target": "repository",
                    "objective": "Inspect assertion",
                    "preferred_types": [],
                }
            },
            outcome="error",
            executed=executed,
            error="Inspection preparation or execution failed.",
        )
        for index, executed in enumerate((True, False))
    ]
    result = GraphState(
        input=Input(report_id="report", testcase_id="case"),
        gaps={gap.id: gap},
        investigating_gap_id=gap.id,
        evidences={str(evidence.id): evidence},
        inspection_attempts=attempts,
    )

    result.evidence_turns = [make_turn(result.inspection_attempts)]
    return result


@pytest.fixture
def runtime() -> Runtime[GraphContext]:
    """Provide a budget with room for another inspection.

    Returns:
        Runtime[GraphContext]: Routing context with two slots.
    """
    return Runtime(
        context=make_graph_context(
            inspector_capabilities=[
                InspectorCapability(
                    inspector="code",
                    available=True,
                    scope="Repository",
                )
            ],
            evidence_turn_budget=2,
        )
    )


def test_selected_ready_gap_routes_to_inspection(state, runtime):
    before = state.model_dump(mode="json")
    assert route_after_gap_identification(state, runtime) == "find_evidence"
    assert state.model_dump(mode="json") == before


def test_legacy_history_cannot_silently_reset_turn_budget(state, runtime):
    state.evidence_turns = []
    with pytest.raises(ValueError, match="legacy state cannot resume"):
        route_after_gap_identification(state, runtime)


def test_rewording_without_new_evidence_has_no_actionable_continuation(
    state,
    runtime,
):
    state.investigating_gap_id = None
    for attempt in state.inspection_attempts:
        attempt.input.existing_evidence_list = list(state.evidences.values())
    assert (
        route_after_gap_identification(state, runtime) == "finalize_root_cause"
    )


def test_empty_plan_is_not_repeated_without_later_evidence(state, runtime):
    state.investigating_gap_id = None
    state.evidence_turns.append(make_turn([], "empty-turn", "gap-1"))
    runtime = Runtime(
        context=runtime.context.model_copy(
            update={
                "evidence_turn_budget": 3,
            }
        )
    )
    assert (
        route_after_gap_identification(state, runtime) == "finalize_root_cause"
    )


@pytest.mark.parametrize("budget", [0, 1])
def test_zero_or_used_budget_routes_to_finalization(state, budget):
    runtime = Runtime(
        context=make_graph_context(
            inspector_capabilities=[],
            evidence_turn_budget=budget,
        )
    )
    assert (
        route_after_gap_identification(state, runtime) == "finalize_root_cause"
    )


@pytest.mark.parametrize(
    "reason",
    [
        "budget_reached",
        "gaps_blocked",
        "exhausted",
        "conclusion_supported",
    ],
)
def test_recorded_stop_routes_to_finalization(state, runtime, reason):
    state.investigating_gap_id = None
    state.stop_reason = reason
    assert (
        route_after_gap_identification(state, runtime) == "finalize_root_cause"
    )


def test_blocked_and_waiting_questions_have_no_eligible_continuation(
    state,
    runtime,
):
    blocked = state.gaps["gap-1"]
    blocked.status = "blocked"
    blocked.rank = None
    blocked.blocked_reason = "Repository access is unavailable."
    waiting = GapItem(
        id="gap-2",
        question="Which check should replace the assertion?",
        impact="Identify the correction.",
        rank=1,
        status="open",
        depends_on_gap_ids=[blocked.id],
    )
    state.gaps[waiting.id] = waiting
    state.investigating_gap_id = None
    assert (
        route_after_gap_identification(state, runtime) == "finalize_root_cause"
    )


def test_missing_selection_with_ready_gap_is_an_error(state, runtime):
    state.investigating_gap_id = None
    with pytest.raises(ValueError, match="must select an eligible gap"):
        route_after_gap_identification(state, runtime)


@pytest.mark.parametrize("invalid", ["closed", "dependency", "unknown"])
def test_invalid_selected_gap_is_rejected(state, runtime, invalid):
    if invalid == "closed":
        state.gaps["gap-1"].status = "blocked"
        state.gaps["gap-1"].blocked_reason = "Unavailable."
    elif invalid == "dependency":
        state.gaps["other"] = GapItem(
            id="other",
            question="Which target?",
            impact="Identify scope.",
            rank=2,
            status="open",
        )
        state.gaps["gap-1"].depends_on_gap_ids = ["other"]
    else:
        state.investigating_gap_id = "unknown"
    with pytest.raises(ValidationError):
        route_after_gap_identification(state, runtime)


def test_no_questions_routes_to_finalization(runtime):
    state = GraphState(input=Input(report_id="report", testcase_id="case"))
    assert (
        route_after_gap_identification(state, runtime) == "finalize_root_cause"
    )


def test_pending_evidence_prevents_finalization_even_when_budget_used(state):
    state.pending_evidence_ids = [next(iter(state.evidences.values())).id]
    runtime = Runtime(
        context=make_graph_context(
            inspector_capabilities=[],
            evidence_turn_budget=0,
        )
    )
    with pytest.raises(ValueError, match="Extract pending evidence"):
        route_after_gap_identification(state, runtime)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "budget,expected",
    [
        (2, "find_evidence"),
        (1, "finalize_root_cause"),
    ],
)
async def test_router_runs_as_a_conditional_edge(state, budget, expected):
    visited = []

    def assess(state: GraphState) -> dict:
        return {}

    def inspect(state: GraphState) -> dict:
        visited.append("find_evidence")
        return {}

    def finalize(state: GraphState) -> dict:
        visited.append("finalize_root_cause")
        return {}

    builder = StateGraph(GraphState, context_schema=GraphContext)
    builder.add_node("identify_gap", assess)
    builder.add_node("find_evidence", inspect)
    builder.add_node("finalize_root_cause", finalize)
    builder.add_edge(START, "identify_gap")
    builder.add_conditional_edges(
        "identify_gap", route_after_gap_identification
    )
    builder.add_edge("find_evidence", END)
    builder.add_edge("finalize_root_cause", END)
    await builder.compile().ainvoke(
        state,
        context=make_graph_context(
            inspector_capabilities=[],
            evidence_turn_budget=budget,
        ),
    )
    assert visited == [expected]
