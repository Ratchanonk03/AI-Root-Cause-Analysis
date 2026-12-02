"""Exercise gap assessment and dependency-aware selection without services."""

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest
from inspection_helpers import make_graph_context
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import ValidationError

from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.sources.log_source import LogSource
from data_models.root_cause.reasoning import (
    FactItem,
    GapItem,
    HypothesisItem,
    ReasonItem,
)
from graphs.nodes import IdentifyGapNode
from graphs.nodes.identify_gap_node import GapIdentificationOutput
from graphs.schemas import (
    GraphContext,
    GraphState,
    Input,
    InspectionAttempt,
    InspectorCapability,
)
from llms.contracts import EvidenceResponse


def response(parsed: Any, error: Exception | None = None) -> dict[str, Any]:
    """Build a structured model response envelope.

    Args:
        parsed (Any): Parsed output or deliberately invalid value.
        error (Exception | None, optional): Parser failure. Defaults to None.

    Returns:
        dict[str, Any]: Raw response, parsed output, and parsing error.
    """
    return {
        "parsed": parsed,
        "parsing_error": error,
        "raw": AIMessage(content=json.dumps(parsed, default=str)),
    }


def proposal(**changes: Any) -> dict[str, Any]:
    """Build a complete revision of the waiting gap.

    Args:
        **changes (Any): Fields replacing default proposal values.

    Returns:
        dict[str, Any]: Gap record using model-facing aliases.
    """
    return {
        "alias": "G2",
        "question": "What does the assertion expect?",
        "impact": "Distinguish script and application defects.",
        "status": "open",
        "rank": 1,
        "related_fact_aliases": ["F1"],
        "resolving_fact_aliases": [],
        "depends_on_gap_aliases": ["G3"],
        "hypothesis_aliases": ["H1"],
        "blocked_reason": None,
        **changes,
    }


@pytest.fixture
def state() -> GraphState:
    """Provide a waiting high-priority gap and a ready prerequisite.

    Returns:
        GraphState: Valid investigation with evidence and report history.
    """
    evidence = EvidenceItem(
        source=LogSource(source_type="log", module_run_id="module-1"),
        evidence_type="log_message",
        content="The assertion failed.",
        alias="E1",
    )
    fact = FactItem(
        id="stored-fact",
        statement="The report records an assertion failure.",
        evidence_ids=[evidence.id],
    )
    gaps = [
        GapItem(
            id="symptom",
            question="What failed?",
            impact="Identify symptom.",
            status="resolved",
            rank=None,
            resolving_fact_ids=[fact.id],
        ),
        GapItem(
            id="expectation",
            question="What does the assertion expect?",
            impact="Distinguish script and application defects.",
            status="open",
            rank=1,
            related_fact_ids=[fact.id],
            depends_on_gap_ids=["target"],
        ),
        GapItem(
            id="target",
            question="Which control is targeted?",
            impact="Identify the implementation to inspect.",
            status="open",
            rank=2,
        ),
    ]
    hypotheses = [
        HypothesisItem(
            id="script",
            claim="The assertion expectation may be obsolete.",
            root_cause_type="TEST_SCRIPT_BUG",
            status="possible",
            reasons=[
                ReasonItem(
                    explanation="The assertion failed.",
                    fact_ids=[fact.id],
                    stance="supports",
                )
            ],
            gap_ids=["expectation"],
        ),
        HypothesisItem(
            id="application",
            claim="The control may behave incorrectly.",
            root_cause_type="APPLICATION_BUG",
            status="possible",
        ),
    ]
    attempt = InspectionAttempt(
        id="report-search",
        gap_id="expectation",
        inspector="report",
        outcome="exhausted",
        executed=True,
        input={
            "evidence_request": {
                "target": "module-1",
                "objective": "Find assertion details.",
                "preferred_types": [],
            },
            "existing_evidence_list": [evidence],
        },
        output=EvidenceResponse(
            status="exhausted",
            response_message="The report has no assertion source code.",
            limitations=["Report content only."],
        ),
    )
    return GraphState(
        input=Input(report_id="report-1", testcase_run_id="case-1"),
        evidences={str(evidence.id): evidence},
        facts={fact.id: fact},
        hypotheses={item.id: item for item in hypotheses},
        gaps={item.id: item for item in gaps},
        inspection_attempts=[attempt],
        investigating_gap_id="target",
    )


@pytest.fixture
def runtime() -> Runtime[GraphContext]:
    """Provide access to code despite an exhausted report search.

    Returns:
        Runtime[GraphContext]: Capabilities supplied for this investigation.
    """
    return Runtime(
        context=make_graph_context(
            inspector_capabilities=[
                InspectorCapability(
                    inspector="report",
                    available=True,
                    scope="Current report only.",
                ),
                InspectorCapability(
                    inspector="code",
                    available=True,
                    scope="Configured repository.",
                ),
            ]
        )
    )


@pytest.fixture
def model() -> MagicMock:
    """Provide a mocked structured-output model.

    Returns:
        MagicMock: Model exposing an asynchronous invocation mock.
    """
    model = MagicMock(spec=BaseChatModel)
    model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=response({"gaps": []}),
    )
    return model


@pytest.fixture
def invoke(model) -> AsyncMock:
    """Expose the structured model invocation.

    Args:
        model (MagicMock): Injected model fixture.

    Returns:
        AsyncMock: Invocation controlled by each test.
    """
    return model.with_structured_output.return_value.ainvoke


@pytest.mark.parametrize("limit", [-1, True, False, 1.5, "3", None])
def test_constructor_rejects_invalid_retry_limits(model, limit):
    with pytest.raises(ValueError, match="non-negative integer"):
        IdentifyGapNode(model, max_retries=limit)
    model.with_structured_output.assert_not_called()


def test_constructor_binds_assessment_schema(model):
    IdentifyGapNode(model)
    model.with_structured_output.assert_called_once_with(
        GapIdentificationOutput,
        include_raw=True,
    )


@pytest.mark.anyio
async def test_empty_reasoning_skips_model(model, invoke, runtime):
    state = GraphState(input=Input(report_id="r", testcase_id="t"))
    assert await IdentifyGapNode(model)(state, {}, runtime) == {}
    invoke.assert_not_awaited()


@pytest.mark.anyio
async def test_invalid_state_fails_before_invocation(
    state,
    model,
    invoke,
    runtime,
):
    state.gaps["expectation"].depends_on_gap_ids = ["missing"]
    with pytest.raises(ValidationError, match="unknown IDs"):
        await IdentifyGapNode(model)(state, {}, runtime)
    invoke.assert_not_awaited()


@pytest.mark.anyio
async def test_request_includes_capabilities_history_and_all_reasoning(
    state,
    model,
    invoke,
    runtime,
):
    config = {"tags": ["gap-assessment"]}
    await IdentifyGapNode(model)(state, config, runtime)
    payload = json.loads(invoke.await_args.args[0][1].content)

    assert invoke.await_args.kwargs["config"] is config
    assert len(payload["hypotheses"]) == 2
    assert payload["facts"] == [
        {
            "alias": "F1",
            "statement": state.facts["stored-fact"].statement,
        }
    ]
    assert payload["hypotheses"][0]["gap_aliases"] == ["G2"]
    assert payload["hypotheses"][0]["reasons"][0]["fact_aliases"] == ["F1"]
    assert payload["gaps"][0]["resolving_fact_aliases"] == ["F1"]
    assert payload["gaps"][1]["depends_on_gap_aliases"] == ["G3"]
    assert payload["gaps"][1]["rank"] == 1
    assert payload["gaps"][1]["hypothesis_aliases"] == ["H1"]
    attempt = payload["inspection_attempts"][0]
    assert attempt["alias"] == "A1"
    assert attempt["gap_alias"] == "G2"
    assert attempt["executed"] is True
    assert attempt["outcome"] == "exhausted"
    assert attempt["input"] == {
        "evidence_request": {
            "target": "module-1",
            "objective": "Find assertion details.",
            "preferred_types": [],
        },
    }
    assert attempt["output"]["limitations"] == ["Report content only."]
    assert "new_evidence_list" not in attempt["output"]
    assert payload["inspector_capabilities"][1] == {
        "inspector": "code",
        "available": True,
        "scope": "Configured repository.",
        "unavailable_reason": None,
    }
    assert payload["investigating_gap_alias"] == "G3"
    assert payload["next_gap_alias"] == "G4"
    assert "resource" not in payload


@pytest.mark.anyio
async def test_unchanged_response_reselects_ready_prerequisite(
    state,
    model,
    runtime,
):
    state.investigating_gap_id = None
    before = state.model_dump(mode="json")
    update = await IdentifyGapNode(model)(state, {}, runtime)

    assert update == {
        "gaps": {},
        "hypotheses": {},
        "investigating_gap_id": "target",
    }
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_resolving_prerequisite_selects_previously_waiting_gap(
    state,
    model,
    invoke,
    runtime,
):
    invoke.return_value = response(
        {
            "gaps": [
                proposal(
                    alias="G3",
                    question="Which control is targeted?",
                    status="resolved",
                    rank=None,
                    resolving_fact_aliases=["F1"],
                    depends_on_gap_aliases=[],
                    hypothesis_aliases=[],
                )
            ]
        }
    )
    update = await IdentifyGapNode(model)(state, {}, runtime)

    assert update["investigating_gap_id"] == "expectation"
    assert update["gaps"]["target"].resolving_fact_ids == ["stored-fact"]
    assert state.gaps["target"].status == "open"


@pytest.mark.anyio
async def test_blocked_prerequisite_leaves_no_eligible_gap(
    state,
    model,
    invoke,
    runtime,
):
    invoke.return_value = response(
        {
            "gaps": [
                proposal(
                    alias="G3",
                    question="Which control is targeted?",
                    status="blocked",
                    rank=None,
                    blocked_reason="Required repository is unavailable.",
                    depends_on_gap_aliases=[],
                    hypothesis_aliases=[],
                )
            ]
        }
    )
    update = await IdentifyGapNode(model)(state, {}, runtime)

    assert update["investigating_gap_id"] is None
    assert "expectation" not in update["gaps"]
    assert "stop_reason" not in update


@pytest.mark.anyio
async def test_new_same_batch_dependencies_and_ids_ignore_response_order(
    state,
    model,
    invoke,
    runtime,
):
    prerequisite = proposal(
        alias="G4",
        question="Which version introduced the control?",
        rank=3,
        depends_on_gap_aliases=[],
    )
    dependent = proposal(
        alias="G5",
        question="Was that version expected?",
        rank=4,
        depends_on_gap_aliases=["G4"],
        hypothesis_aliases=["H2"],
    )
    invoke.side_effect = [
        response({"gaps": [dependent, prerequisite]}),
        response({"gaps": [prerequisite, dependent]}),
    ]
    node = IdentifyGapNode(model)
    first = await node(state, {}, runtime)
    second = await node(state, {}, runtime)

    assert first["gaps"] == second["gaps"]
    by_question = {item.question: item for item in first["gaps"].values()}
    new_prerequisite = by_question[prerequisite["question"]]
    new_dependent = by_question[dependent["question"]]
    assert UUID(new_prerequisite.id).version == 5
    assert new_dependent.depends_on_gap_ids == [new_prerequisite.id]
    assert new_prerequisite.id in first["hypotheses"]["script"].gap_ids
    assert new_dependent.id in first["hypotheses"]["application"].gap_ids


@pytest.mark.anyio
async def test_revision_preserves_identity_and_updates_only_links(
    state,
    model,
    invoke,
    runtime,
):
    invoke.return_value = response(
        {
            "gaps": [
                proposal(
                    question="Which exact absence check is configured?",
                    hypothesis_aliases=["H2"],
                )
            ]
        }
    )
    before = state.model_dump(mode="json")
    update = await IdentifyGapNode(model)(state, {}, runtime)

    assert list(update["gaps"]) == ["expectation"]
    assert update["hypotheses"]["script"].gap_ids == []
    assert update["hypotheses"]["application"].gap_ids == ["expectation"]
    for item_id, revised in update["hypotheses"].items():
        assert revised.model_dump(exclude={"gap_ids"}) == (
            state.hypotheses[item_id].model_dump(exclude={"gap_ids"})
        )
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_unchanged_gap_is_not_reemitted(state, model, invoke, runtime):
    invoke.return_value = response({"gaps": [proposal()]})
    update = await IdentifyGapNode(model)(state, {}, runtime)
    assert update["gaps"] == {}
    assert update["hypotheses"] == {}


@pytest.mark.anyio
async def test_first_gap_is_created_and_selected(
    state,
    model,
    invoke,
    runtime,
):
    state.gaps = {}
    state.inspection_attempts = []
    state.investigating_gap_id = None
    state.hypotheses["script"].gap_ids = []
    invoke.return_value = response(
        {
            "gaps": [
                proposal(
                    alias="G1",
                    depends_on_gap_aliases=[],
                )
            ]
        }
    )

    update = await IdentifyGapNode(model)(state, {}, runtime)
    gap = next(iter(update["gaps"].values()))

    assert UUID(gap.id).version == 5
    assert update["investigating_gap_id"] == gap.id
    assert update["hypotheses"]["script"].gap_ids == [gap.id]
    assert state.gaps == {}


@pytest.mark.anyio
async def test_resolved_gap_can_reopen_with_same_identity(
    state,
    model,
    invoke,
    runtime,
):
    invoke.return_value = response(
        {
            "gaps": [
                proposal(
                    alias="G1",
                    question="Which failure preceded the assertion?",
                    rank=3,
                    depends_on_gap_aliases=[],
                )
            ]
        }
    )

    update = await IdentifyGapNode(model)(state, {}, runtime)

    assert update["gaps"]["symptom"].status == "open"
    assert update["gaps"]["symptom"].resolving_fact_ids == []
    assert update["investigating_gap_id"] == "target"


@pytest.mark.anyio
async def test_no_open_gaps_clears_selection(state, model, invoke, runtime):
    invoke.return_value = response(
        {
            "gaps": [
                proposal(
                    status="resolved", rank=None, resolving_fact_aliases=["F1"]
                ),
                proposal(
                    alias="G3",
                    question="Which control is targeted?",
                    status="resolved",
                    rank=None,
                    resolving_fact_aliases=["F1"],
                    depends_on_gap_aliases=[],
                ),
            ]
        }
    )

    update = await IdentifyGapNode(model)(state, {}, runtime)

    assert update["investigating_gap_id"] is None
    assert "stop_reason" not in update
    assert "result" not in update


@pytest.mark.anyio
async def test_invalid_later_gap_does_not_commit_valid_changes(
    state,
    model,
    invoke,
    runtime,
):
    before = state.model_dump(mode="json")
    invoke.return_value = response(
        {
            "gaps": [
                proposal(
                    question="A narrower assertion question?",
                    hypothesis_aliases=["H2"],
                ),
                proposal(
                    alias="G4",
                    question="A new question?",
                    rank=3,
                    depends_on_gap_aliases=["G99"],
                ),
            ]
        }
    )

    with pytest.raises(ValueError, match="Unknown dependency gap"):
        await IdentifyGapNode(model, max_retries=0)(state, {}, runtime)

    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_empty_hypothesis_aliases_remove_links(
    state,
    model,
    invoke,
    runtime,
):
    invoke.return_value = response({"gaps": [proposal(hypothesis_aliases=[])]})
    update = await IdentifyGapNode(model)(state, {}, runtime)
    assert update["hypotheses"]["script"].gap_ids == []
    assert update["gaps"] == {}


@pytest.mark.anyio
@pytest.mark.parametrize(
    "changes",
    [
        {"question": " "},
        {"impact": " "},
        {"alias": "N1"},
        {"alias": "G04"},
        {"alias": "G99", "question": "A new question?"},
        {"alias": "G4"},
        {"rank": None},
        {"rank": True},
        {"rank": 1.5},
        {"rank": 2},
        {"rank": 4},
        {"related_fact_aliases": ["F99"]},
        {"related_fact_aliases": ["F1", "F1"]},
        {"resolving_fact_aliases": ["F99"]},
        {"hypothesis_aliases": ["H99"]},
        {"hypothesis_aliases": ["H1", "H1"]},
        {"depends_on_gap_aliases": ["G99"]},
        {"depends_on_gap_aliases": ["G3", "G3"]},
        {"depends_on_gap_aliases": ["G2"]},
        {"status": "resolved", "rank": None},
        {"status": "blocked", "rank": None},
        {"status": "blocked", "rank": None, "blocked_reason": " "},
        {"status": "blocked", "rank": 1, "blocked_reason": "Unavailable"},
        {"id": "model-assigned-id"},
    ],
)
async def test_invalid_proposals_fail_atomically(
    state,
    model,
    invoke,
    runtime,
    changes,
):
    before = state.model_dump(mode="json")
    invoke.return_value = response({"gaps": [proposal(**changes)]})
    with pytest.raises(ValueError):
        await IdentifyGapNode(model, max_retries=0)(state, {}, runtime)
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_cycle_against_unchanged_gap_is_rejected(
    state,
    model,
    invoke,
    runtime,
):
    invoke.return_value = response(
        {
            "gaps": [
                proposal(
                    alias="G3",
                    question="Which control is targeted?",
                    rank=2,
                    depends_on_gap_aliases=["G2"],
                )
            ]
        }
    )
    with pytest.raises(ValueError, match="cycle"):
        await IdentifyGapNode(model, max_retries=0)(state, {}, runtime)


@pytest.mark.anyio
async def test_same_batch_cycle_is_rejected(state, model, invoke, runtime):
    invoke.return_value = response(
        {
            "gaps": [
                proposal(
                    alias="G4",
                    question="New first?",
                    rank=3,
                    depends_on_gap_aliases=["G5"],
                ),
                proposal(
                    alias="G5",
                    question="New second?",
                    rank=4,
                    depends_on_gap_aliases=["G4"],
                ),
            ]
        }
    )
    with pytest.raises(ValueError, match="cycle"):
        await IdentifyGapNode(model, max_retries=0)(state, {}, runtime)


@pytest.mark.anyio
@pytest.mark.parametrize("duplicate_question", [False, True])
async def test_duplicate_gap_alias_or_new_identity_is_rejected(
    state,
    model,
    invoke,
    runtime,
    duplicate_question,
):
    first = proposal(
        alias="G4",
        question="A new question?",
        rank=3,
        depends_on_gap_aliases=[],
    )
    second = {**first, "alias": "G5"} if duplicate_question else first
    invoke.return_value = response({"gaps": [first, second]})
    with pytest.raises(ValueError):
        await IdentifyGapNode(model, max_retries=0)(state, {}, runtime)


@pytest.mark.anyio
async def test_resolution_requires_reranking_remaining_open_gaps(
    state,
    model,
    invoke,
    runtime,
):
    resolved = proposal(
        status="resolved", rank=None, resolving_fact_aliases=["F1"]
    )
    reranked = proposal(
        alias="G3",
        question="Which control is targeted?",
        rank=1,
        depends_on_gap_aliases=[],
        hypothesis_aliases=[],
    )
    invoke.side_effect = [
        response({"gaps": [resolved]}),
        response({"gaps": [resolved, reranked]}),
    ]
    update = await IdentifyGapNode(model, max_retries=1)(state, {}, runtime)
    assert invoke.await_count == 2
    assert update["investigating_gap_id"] == "target"


@pytest.mark.anyio
async def test_correction_keeps_aliases_and_context_stable(
    state,
    model,
    invoke,
    runtime,
):
    invalid = response({"gaps": [proposal(hypothesis_aliases=["H99"])]})
    invoke.side_effect = [invalid, response({"gaps": []})]
    await IdentifyGapNode(model, max_retries=1)(state, {}, runtime)
    first = invoke.await_args_list[0].args[0]
    second = invoke.await_args_list[1].args[0]
    correction = json.loads(second[2].content)

    assert first[1].content == second[1].content
    assert "Attempt 2 of 2" in second[0].content
    assert "H99" in correction["validation_error"]
    assert correction["available_aliases"]["gaps"] == ["G1", "G2", "G3"]
    assert correction["next_gap_alias"] == "G4"
    assert correction["previous_response"] == invalid["raw"].model_dump(
        mode="json",
    )


@pytest.mark.anyio
async def test_parsing_and_schema_errors_can_be_corrected(
    state,
    model,
    invoke,
    runtime,
):
    invoke.side_effect = [
        response(None, ValueError("Malformed JSON")),
        response({"gaps": [], "hypotheses": []}),
        response(GapIdentificationOutput()),
    ]
    update = await IdentifyGapNode(model, max_retries=2)(state, {}, runtime)
    assert invoke.await_count == 3
    assert update["investigating_gap_id"] == "target"


@pytest.mark.anyio
async def test_retry_exhaustion_preserves_all_state(
    state,
    model,
    invoke,
    runtime,
):
    before = state.model_dump(mode="json")
    invoke.return_value = response({"gaps": [proposal(rank=None)]})
    with pytest.raises(ValueError, match="require a rank"):
        await IdentifyGapNode(model)(state, {}, runtime)
    assert invoke.await_count == 4
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
@pytest.mark.parametrize("failure_type", [RuntimeError, ValueError])
async def test_provider_errors_propagate_without_correction(
    state,
    model,
    invoke,
    runtime,
    failure_type,
):
    failure = failure_type("Provider failed")
    invoke.side_effect = failure
    with pytest.raises(failure_type) as caught:
        await IdentifyGapNode(model)(state, {}, runtime)
    assert caught.value is failure
    invoke.assert_awaited_once()


@pytest.mark.anyio
async def test_zero_budget_does_not_change_gap_status_or_selection(
    state,
    model,
    runtime,
):
    runtime = Runtime(
        context=runtime.context.model_copy(
            update={"evidence_turn_budget": 0},
        )
    )
    update = await IdentifyGapNode(model)(state, {}, runtime)
    assert update == {
        "gaps": {},
        "hypotheses": {},
        "investigating_gap_id": "target",
    }


@pytest.mark.anyio
async def test_compiled_graph_injects_context_and_reduces_changes(
    state,
    model,
    invoke,
    runtime,
):
    before = state.model_dump(mode="json")
    invoke.return_value = response(
        {
            "gaps": [
                proposal(
                    alias="G3",
                    question="Which control is targeted?",
                    status="resolved",
                    rank=None,
                    resolving_fact_aliases=["F1"],
                    depends_on_gap_aliases=[],
                    hypothesis_aliases=["H2"],
                )
            ]
        }
    )
    builder = StateGraph(GraphState, context_schema=GraphContext)
    builder.add_node("identify_gap", IdentifyGapNode(model))
    builder.add_edge(START, "identify_gap")
    builder.add_edge("identify_gap", END)
    result = GraphState.model_validate(
        await builder.compile().ainvoke(state, context=runtime.context)
    )

    assert result.gaps["target"].status == "resolved"
    assert result.gaps["expectation"] == state.gaps["expectation"]
    assert result.hypotheses["script"] == state.hypotheses["script"]
    assert result.hypotheses["application"].gap_ids == ["target"]
    assert result.investigating_gap_id == "expectation"
    for name in ("facts", "evidences", "inspection_attempts", "resource"):
        assert getattr(result, name) == getattr(state, name)
    assert state.model_dump(mode="json") == before
