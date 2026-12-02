"""Validate root-cause graph schemas without external inspections."""

from typing import Any
from uuid import uuid4

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite
from pydantic import ValidationError

from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.sources.log_source import LogSource
from data_models.root_cause.reasoning import (
    FactItem,
    GapItem,
    HypothesisItem,
    ReasonItem,
)
from data_models.root_cause.root_cause_item import RootCauseItem
from graphs.schemas import GraphState, Input, InspectionAttempt
from llms.contracts import EvidenceResponse, InspectorInput
from resources.graph_resources import Resource


@pytest.fixture
def request_input() -> Input:
    """Provide selectors for a test execution.

    Returns:
        Input: Report and test-case execution selectors.
    """
    return Input(report_id="report-1", testcase_run_id="case-run-1")


@pytest.fixture
def evidence() -> EvidenceItem:
    """Provide one report observation with an exact source.

    Returns:
        EvidenceItem: A cited failure message.
    """
    return EvidenceItem(
        source=LogSource(
            source_type="log",
            testcase_run_id="case-run-1",
            module_run_id="module-run-1",
            log_index=13,
        ),
        evidence_type="log_message",
        content="Self should not exist",
    )


@pytest.fixture
def gap() -> GapItem:
    """Provide an unanswered repository-item question.

    Returns:
        GapItem: An open investigation gap.
    """
    return GapItem(
        id="G1",
        question="Which repository item does Self identify?",
        impact="Distinguish test expectations from actual behavior.",
        rank=1,
        status="open",
    )


def make_attempt(**changes: Any) -> InspectionAttempt:
    """Build a code inspection attempt with selected overrides.

    Args:
        **changes (Any): Fields replacing the default attempt values.

    Returns:
        InspectionAttempt: Validated inspection history entry.
    """
    values = {
        "id": "A1",
        "gap_id": "G1",
        "inspector": "code",
        "outcome": "success",
        "executed": True,
        "input": InspectorInput(
            evidence_request={
                "target": "repository",
                "objective": "Identify the Self item",
                "preferred_types": [],
            }
        ),
        "output": EvidenceResponse(status="success"),
    }
    return InspectionAttempt.model_validate({**values, **changes})


@pytest.mark.parametrize("report_field", ["report_name", "report_id"])
@pytest.mark.parametrize(
    "case_field", ["testcase_name", "testcase_id", "testcase_run_id"]
)
def test_input_accepts_each_selector_combination(report_field, case_field):
    request = Input.model_validate(
        {report_field: "report", case_field: "case"}
    )

    assert getattr(request, case_field) == "case"


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"report_id": "report-1"},
        {"testcase_id": "case-1"},
        {"report_id": " ", "testcase_id": "case-1"},
        {"report_id": "report-1", "testcase_name": " "},
        {"report_id": "report-1", "testcase_id": "case-1", "unknown": 1},
    ],
)
def test_input_rejects_missing_blank_or_unknown_fields(values):
    with pytest.raises(ValidationError):
        Input.model_validate(values)


def test_input_preserves_multiple_selectors_and_strips_whitespace():
    request = Input(
        report_name=" Report A ",
        report_id="R1",
        testcase_name="Case A",
        testcase_id="C1",
        testcase_run_id="run-1",
    )

    assert request.model_dump() == {
        "report_name": "Report A",
        "report_id": "R1",
        "testcase_name": "Case A",
        "testcase_id": "C1",
        "testcase_run_id": "run-1",
    }


def test_input_cannot_be_modified(request_input):
    with pytest.raises(ValidationError, match="frozen"):
        request_input.report_id = "another-report"


@pytest.mark.parametrize("value", [None, object()])
def test_resource_rejects_removed_vector_store(value):
    with pytest.raises(ValidationError, match="extra_forbidden"):
        Resource(vector_db=value)


@pytest.mark.parametrize("values", [{"lookup_path": " "}, {"unknown": 1}])
def test_resource_rejects_blank_or_unknown_fields(values):
    with pytest.raises(ValidationError):
        Resource.model_validate(values)


@pytest.mark.parametrize(
    "inspector,input_type",
    [
        ("report", InspectorInput),
        ("image", InspectorInput),
        ("code", InspectorInput),
        ("azure_dev_ops", InspectorInput),
    ],
)
def test_attempt_round_trip_preserves_exact_inspector_input(
    inspector, input_type, evidence
):
    request = input_type(
        evidence_request={
            "target": "failure",
            "objective": "Identify Self",
            "preferred_types": [],
        }
    )

    attempt = make_attempt(
        inspector=inspector,
        input=request,
        output=EvidenceResponse(
            status="success", new_evidence_list=[evidence]
        ),
    )
    restored = InspectionAttempt.model_validate_json(attempt.model_dump_json())

    assert type(restored.input) is input_type
    assert restored.output.new_evidence_list[0].content == evidence.content


def test_attempt_accepts_the_same_request_for_each_inspector():
    request = InspectorInput(
        evidence_request={
            "target": "failure",
            "objective": "Identify Self",
            "preferred_types": [],
        }
    )
    for name in ("report", "image", "code", "azure_dev_ops"):
        attempt = make_attempt(inspector=name, input=request)
        assert attempt.input == request


@pytest.mark.parametrize("outcome", ["success", "partial", "exhausted"])
def test_attempt_accepts_matching_inspector_responses(outcome):
    attempt = make_attempt(
        outcome=outcome, output=EvidenceResponse(status=outcome)
    )

    assert attempt.executed is True


@pytest.mark.parametrize("outcome", ["error", "unavailable"])
@pytest.mark.parametrize("executed", [False, True])
def test_attempt_records_failures_before_or_after_execution(outcome, executed):
    attempt = make_attempt(
        outcome=outcome,
        executed=executed,
        output=None,
        error="Repository access failed",
    )

    assert attempt.executed is executed


@pytest.mark.parametrize(
    "changes",
    [
        {"executed": False},
        {"executed": "true"},
        {"output": None},
        {"outcome": "partial"},
        {"error": "Unexpected error"},
        {"outcome": "error", "error": "Failure"},
        {"outcome": "error", "output": None},
        {"outcome": "unavailable", "output": None},
        {"outcome": "error", "output": None, "error": " "},
        {"outcome": "rejected"},
        {"inspector": "unknown"},
        {"id": " "},
        {"gap_id": " "},
        {"recheck_reason": " "},
        {"unknown": 1},
    ],
)
def test_attempt_rejects_inconsistent_or_invalid_records(changes):
    with pytest.raises(ValidationError):
        make_attempt(**changes)


def test_attempt_defaults_to_not_executed():
    attempt = InspectionAttempt(
        id="A1",
        gap_id="G1",
        inspector="code",
        outcome="error",
        input=InspectorInput(
            evidence_request={
                "target": "repository",
                "objective": "Read the validation",
                "preferred_types": [],
            }
        ),
        error="Gap is not open",
    )

    assert attempt.executed is False


def test_graph_state_defaults_are_independent(request_input, evidence):
    first = GraphState(input=request_input)
    second = GraphState(input=request_input)
    first.evidences[str(evidence.id)] = evidence
    first.resource.report_id = "resolved-report"

    assert second.evidences == {}
    assert second.resource.report_id is None


def test_graph_state_preserves_distinct_observations_with_distinct_ids(
    request_input, evidence
):
    another = evidence.model_copy(update={"content": "Different observation"})
    state = GraphState(
        input=request_input,
        evidences={str(item.id): item for item in (evidence, another)},
        pending_evidence_ids=[evidence.id],
    )

    assert evidence.id != another.id
    assert len(state.evidences) == 2


def test_graph_state_rejects_mismatched_evidence_key(request_input, evidence):
    with pytest.raises(ValidationError, match="Evidence dictionary key"):
        GraphState(input=request_input, evidences={"wrong-key": evidence})


@pytest.mark.parametrize("field", ["pending_evidence_ids", "facts"])
def test_graph_state_rejects_unknown_evidence_references(request_input, field):
    missing_id = uuid4()
    value = (
        [missing_id]
        if field == "pending_evidence_ids"
        else {
            "F1": FactItem(
                id="F1", statement="Observed", evidence_ids=[missing_id]
            )
        }
    )

    with pytest.raises(ValidationError, match="unknown IDs"):
        GraphState.model_validate({"input": request_input, field: value})


@pytest.mark.parametrize("field", ["facts", "hypotheses", "gaps"])
def test_graph_state_rejects_mismatched_dictionary_keys(
    request_input, evidence, gap, field
):
    items = {
        "facts": FactItem(
            id="F1", statement="Observed", evidence_ids=[evidence.id]
        ),
        "hypotheses": HypothesisItem(
            id="H1",
            claim="Possible cause",
            root_cause_type="TEST_SCRIPT_BUG",
            status="possible",
        ),
        "gaps": gap,
    }

    with pytest.raises(ValidationError, match="dictionary key"):
        GraphState.model_validate(
            {
                "input": request_input,
                "evidences": {str(evidence.id): evidence},
                field: {"wrong-key": items[field]},
            }
        )


def test_graph_state_rejects_blank_fact_statement(request_input, evidence):
    fact = FactItem(id="F1", statement=" ", evidence_ids=[evidence.id])

    with pytest.raises(ValidationError, match="requires a statement"):
        GraphState(
            input=request_input,
            evidences={str(evidence.id): evidence},
            facts={"F1": fact},
        )


@pytest.mark.parametrize("reference", ["gap", "fact"])
def test_graph_state_rejects_unknown_hypothesis_references(
    request_input, reference
):
    hypothesis = HypothesisItem(
        id="H1",
        claim="Possible cause",
        root_cause_type="TEST_SCRIPT_BUG",
        status="possible",
        gap_ids=["missing-gap"] if reference == "gap" else [],
        reasons=(
            [
                ReasonItem(
                    explanation="Observed behavior supports the claim",
                    fact_ids=["missing-fact"],
                    stance="supports",
                )
            ]
            if reference == "fact"
            else []
        ),
    )

    with pytest.raises(ValidationError, match="unknown IDs"):
        GraphState(input=request_input, hypotheses={"H1": hypothesis})


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"status": "resolved", "rank": None}, "resolving facts"),
        ({"resolving_fact_ids": ["missing-fact"]}, "unknown IDs"),
        ({"status": "blocked", "rank": None}, "requires a reason"),
        (
            {"status": "blocked", "rank": None, "blocked_reason": " "},
            "requires a reason",
        ),
    ],
)
def test_graph_state_rejects_invalid_gap_resolution(
    request_input, gap, changes, error
):
    revised_gap = GapItem.model_validate({**gap.model_dump(), **changes})

    with pytest.raises(ValidationError, match=error):
        GraphState(input=request_input, gaps={gap.id: revised_gap})


@pytest.mark.parametrize("problem", ["gap", "duplicate", "evidence"])
def test_graph_state_rejects_invalid_inspection_references(
    request_input, gap, evidence, problem
):
    attempt = make_attempt(
        output=EvidenceResponse(
            status="success",
            new_evidence_list=[evidence],
        )
    )
    attempts = [attempt, attempt] if problem == "duplicate" else [attempt]
    values = {
        "input": request_input,
        "gaps": {} if problem == "gap" else {gap.id: gap},
        "evidences": (
            {} if problem == "evidence" else {str(evidence.id): evidence}
        ),
        "inspection_attempts": attempts,
    }

    with pytest.raises(ValidationError):
        GraphState.model_validate(values)


@pytest.mark.parametrize("status", ["missing", "resolved", "blocked"])
def test_graph_state_rejects_nonopen_selection(
    request_input, gap, evidence, status
):
    fact = FactItem(id="F1", statement="Observed", evidence_ids=[evidence.id])
    gaps = {}
    if status != "missing":
        revised_gap = GapItem.model_validate(
            {
                **gap.model_dump(),
                "status": status,
                "rank": None,
                "resolving_fact_ids": [fact.id]
                if status == "resolved"
                else [],
                "blocked_reason": (
                    "Source unavailable" if status == "blocked" else None
                ),
            }
        )
        gaps[gap.id] = revised_gap

    with pytest.raises(ValidationError, match="must exist and be open"):
        GraphState(
            input=request_input,
            gaps=gaps,
            evidences={str(evidence.id): evidence},
            facts={fact.id: fact},
            investigating_gap_id=gap.id,
        )


def test_graph_state_rejects_selection_after_stopping(request_input, gap):
    with pytest.raises(ValidationError, match="cannot select a gap"):
        GraphState(
            input=request_input,
            gaps={gap.id: gap},
            investigating_gap_id=gap.id,
            stop_reason="budget_reached",
        )


def test_graph_state_requires_stop_reason_for_final_result(request_input):
    result = RootCauseItem(facts=[], reasons=[], limitations=[])

    with pytest.raises(ValidationError, match="requires a stop reason"):
        GraphState(input=request_input, result=result)


@pytest.mark.parametrize(
    "reason",
    ["conclusion_supported", "gaps_blocked", "exhausted", "budget_reached"],
)
def test_graph_state_accepts_reviewed_stop_reasons(request_input, reason):
    result = RootCauseItem(facts=[], reasons=[], limitations=[])

    assert (
        GraphState(
            input=request_input, stop_reason=reason, result=result
        ).stop_reason
        == reason
    )


@pytest.mark.parametrize(
    "reason",
    ["no_progress", "no_actionable_gap", "evidence_turn_budget_reached"],
)
def test_graph_state_rejects_removed_stop_reasons(request_input, reason):
    with pytest.raises(ValidationError):
        GraphState(input=request_input, stop_reason=reason)


def test_graph_state_revalidates_assembled_update(
    request_input, evidence, gap
):
    state = GraphState(input=request_input, gaps={gap.id: gap})
    attempt = make_attempt(
        output=EvidenceResponse(
            status="success",
            new_evidence_list=[evidence],
        )
    )
    candidate = {**state.model_dump(), "inspection_attempts": [attempt]}

    with pytest.raises(ValidationError, match="unknown IDs"):
        GraphState.model_validate(candidate)

    updated = GraphState.model_validate(
        {
            **candidate,
            "evidences": {str(evidence.id): evidence},
        }
    )

    assert updated.inspection_attempts[0].output.new_evidence_list == [
        evidence
    ]
    assert state.inspection_attempts == []


def test_graph_state_revalidates_existing_state_instance(request_input):
    state = GraphState(input=request_input)
    state.pending_evidence_ids.append(uuid4())

    with pytest.raises(ValidationError, match="unknown IDs"):
        GraphState.model_validate(state)


def test_pydantic_state_runs_in_compiled_langgraph(request_input, evidence):
    def complete_extraction(state: GraphState) -> dict[str, Any]:
        """Validate and explicitly clear the pending evidence queue.

        Args:
            state (GraphState): Current investigation state.

        Returns:
            dict[str, Any]: Pending evidence replacement.
        """
        assert isinstance(state.resource, Resource)
        assert isinstance(state.input, Input)
        update = {"pending_evidence_ids": []}
        GraphState.model_validate({**state.model_dump(), **update})
        return {"pending_evidence_ids": Overwrite([])}

    builder = StateGraph(GraphState)
    builder.add_node("extract_facts", complete_extraction)
    builder.add_edge(START, "extract_facts")
    builder.add_edge("extract_facts", END)
    graph = builder.compile()
    state = GraphState(
        input=request_input,
        evidences={str(evidence.id): evidence},
        pending_evidence_ids=[evidence.id],
    )

    result = GraphState.model_validate(graph.invoke(state))

    assert result.pending_evidence_ids == []
    registered = result.evidences[str(evidence.id)]
    assert registered.alias == "E1"
    assert registered.model_dump(exclude={"alias"}) == evidence.model_dump(
        exclude={"alias"}
    )


@pytest.mark.parametrize(
    "values",
    [
        {"objective": "Retired code request"},
        {
            "evidence_request": {
                "target": " ",
                "objective": "Inspect",
                "preferred_types": [],
            }
        },
        {
            "evidence_request": {
                "target": "control",
                "objective": " ",
                "preferred_types": [],
            }
        },
        {
            "evidence_request": {
                "target": "control",
                "objective": "Inspect",
                "preferred_types": [],
            },
            "snapshot_id": "retired-snapshot-input",
        },
    ],
)
def test_shared_inspector_request_rejects_invalid_or_retired_fields(values):
    with pytest.raises(ValidationError):
        InspectorInput.model_validate(values)
