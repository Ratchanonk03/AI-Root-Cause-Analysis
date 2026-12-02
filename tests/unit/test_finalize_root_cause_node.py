"""Exercise final report synthesis with mocked structured model responses."""

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from evidence_turn_helpers import make_turn
from inspection_helpers import make_graph_context
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Overwrite

from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.sources.log_source import LogSource
from data_models.root_cause.reasoning import (
    FactItem,
    GapItem,
    HypothesisItem,
    ReasonItem,
)
from data_models.root_cause.root_cause_type import RootCauseType
from graphs.nodes import FinalizeRootCauseNode
from graphs.nodes.finalize_root_cause_node import FinalConclusion
from graphs.routing import route_after_gap_identification
from graphs.schemas import GraphContext, GraphState, Input, InspectionAttempt
from llms.contracts import EvidenceResponse


def response(parsed: Any, error: Exception | None = None) -> dict[str, Any]:
    """Build a structured-response envelope with raw capture.

    Args:
        parsed (Any): Parsed output or deliberately invalid value.
        error (Exception | None, optional): Parser failure. Defaults to None.

    Returns:
        dict[str, Any]: Raw message, structured output, and parser error.
    """
    return {
        "parsed": parsed,
        "parsing_error": error,
        "raw": AIMessage(content=json.dumps(parsed, default=str)),
    }


def conclusion(**changes: Any) -> dict[str, Any]:
    """Build a supported conclusion citing existing aliases.

    Args:
        **changes (Any): Fields replacing default output values.

    Returns:
        dict[str, Any]: A complete structured final conclusion.
    """
    return {
        "hypothesis_alias": "H1",
        "description": "The test asserts absence for a required control.",
        "confidence": 0.8,
        "reason": "The established check contradicts the required behavior.",
        "fact_aliases": ["F1", "F2"],
        "reasons": [
            {
                "explanation": (
                    "The control is required but the test asserts absence."
                ),
                "fact_aliases": ["F2"],
                "stance": "supports",
            }
        ],
        **changes,
    }


@pytest.fixture
def state() -> GraphState:
    """Provide established findings, competing explanations, and limitations.

    Returns:
        GraphState: Valid investigation without an eligible continuation.
    """
    evidences = [
        EvidenceItem(
            source=LogSource(
                source_type="log",
                module_run_id="module",
                log_index=index,
            ),
            evidence_type="log_message",
            content=content,
            alias=alias,
        )
        for index, content, alias in (
            (1, "Raw failure message", "E2"),
            (2, "Raw implementation and requirement details", "E7"),
            (3, "Unreferenced raw observation", "E9"),
        )
    ]
    facts = [
        FactItem(
            id="failure",
            statement="The absence assertion failed.",
            evidence_ids=[evidences[0].id],
        ),
        FactItem(
            id="expectation",
            statement="The control is required but the test asserts absence.",
            evidence_ids=[evidences[1].id],
        ),
    ]
    gaps = [
        GapItem(
            id="check",
            question="What does the test check?",
            impact="Identify test behavior.",
            status="resolved",
            rank=None,
            resolving_fact_ids=["expectation"],
        ),
        GapItem(
            id="history",
            question="When was the requirement introduced?",
            impact="Clarify historical context.",
            status="blocked",
            rank=None,
            blocked_reason="Historical records are unavailable.",
        ),
        GapItem(
            id="release",
            question="Which earlier release had that behavior?",
            impact="Identify the affected release range.",
            status="open",
            rank=1,
            depends_on_gap_ids=["history"],
            related_fact_ids=["failure"],
        ),
    ]
    hypotheses = [
        HypothesisItem(
            id="script",
            claim="The test expectation is incorrect.",
            root_cause_type="TEST_SCRIPT_BUG",
            status="favored",
            gap_ids=["check"],
            reasons=[
                ReasonItem(
                    explanation="The check conflicts with required behavior.",
                    fact_ids=["expectation"],
                    stance="supports",
                )
            ],
        ),
        HypothesisItem(
            id="application",
            claim="The application displays an unwanted control.",
            root_cause_type="APPLICATION_BUG",
            status="rejected",
            reasons=[
                ReasonItem(
                    explanation="The control is required.",
                    fact_ids=["expectation"],
                    stance="contradicts",
                )
            ],
        ),
    ]
    result = GraphState(
        input=Input(report_id="report", testcase_id="case"),
        evidences={str(item.id): item for item in evidences},
        facts={item.id: item for item in facts},
        hypotheses={item.id: item for item in hypotheses},
        gaps={item.id: item for item in gaps},
        inspection_attempts=[
            InspectionAttempt(
                id="earlier",
                gap_id="check",
                inspector="code",
                executed=True,
                outcome="success",
                input={
                    "evidence_request": {
                        "target": "repository",
                        "objective": "Inspect the assertion",
                        "preferred_types": [],
                    }
                },
                output=EvidenceResponse(
                    status="success",
                    new_evidence_list=[evidences[0]],
                    response_message="The assertion failed [E1].",
                ),
            )
        ],
    )

    result.evidence_turns = [make_turn(result.inspection_attempts)]
    return result


@pytest.fixture
def runtime() -> Runtime[GraphContext]:
    """Provide finalization budget context without live services.

    Returns:
        Runtime[GraphContext]: A context with remaining allowance.
    """
    return Runtime(
        context=make_graph_context(
            inspector_capabilities=[],
            evidence_turn_budget=10,
        )
    )


@pytest.fixture
def model() -> MagicMock:
    """Provide a model whose structured invocation is fully mocked.

    Returns:
        MagicMock: Injected chat model and mocked structured runnable.
    """
    model = MagicMock(spec=BaseChatModel)
    model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=response(conclusion()),
    )
    return model


@pytest.fixture
def invoke(model) -> AsyncMock:
    """Expose the finalization model invocation.

    Args:
        model (MagicMock): Injected model fixture.

    Returns:
        AsyncMock: Controlled structured-response invocation.
    """
    return model.with_structured_output.return_value.ainvoke


@pytest.mark.parametrize("limit", [-1, True, False, 1.5, "3", None])
def test_invalid_retry_limits_are_rejected(model, limit):
    with pytest.raises(ValueError, match="non-negative integer"):
        FinalizeRootCauseNode(model, max_retries=limit)
    model.with_structured_output.assert_not_called()


def test_constructor_binds_final_conclusion_schema(model):
    FinalizeRootCauseNode(model)
    model.with_structured_output.assert_called_once_with(
        FinalConclusion,
        include_raw=True,
    )


@pytest.mark.anyio
async def test_request_contains_reasoning_history_and_inventory(
    state,
    model,
    invoke,
    runtime,
):
    config = {"tags": ["finalize"]}
    await FinalizeRootCauseNode(model)(state, config, runtime)
    payload = json.loads(invoke.await_args.args[0][1].content)

    assert invoke.await_args.kwargs["config"] is config
    assert payload["facts"][0]["evidence_aliases"] == ["E2"]
    assert len(payload["hypotheses"]) == 2
    assert payload["hypotheses"][1]["status"] == "rejected"
    assert payload["hypotheses"][0]["reasons"][0]["fact_aliases"] == ["F2"]
    assert payload["gaps"][0]["resolving_fact_aliases"] == ["F2"]
    assert payload["gaps"][2]["depends_on_gap_aliases"] == ["G2"]
    prior = payload["inspection_attempts"][0]
    assert prior["response_evidence_aliases"] == {"E1": "E2"}
    assert "new_evidence_list" not in prior["output"]
    assert "existing_evidence_list" not in prior["input"]
    assert payload["stopping_context"]["executed_inspections"] == 1
    assert payload["stopping_context"]["evidence_turn_budget"] == 10
    assert all("content" not in item for item in payload["evidences"])
    assert "resource" not in payload


@pytest.mark.anyio
async def test_supported_report_preserves_existing_facts_and_citations(
    state,
    model,
    runtime,
):
    before = state.model_dump(mode="json")
    update = await FinalizeRootCauseNode(model)(state, {}, runtime)
    result = update["result"]

    assert result.type is RootCauseType.TEST_SCRIPT_BUG
    assert [fact.id for fact in result.facts] == ["failure", "expectation"]
    assert result.facts == list(state.facts.values())
    assert result.facts[0] is not state.facts["failure"]
    assert result.reasons[0].fact_ids == ["expectation"]
    assert [item.alias for item in result.evidence_list] == ["E2", "E7"]
    assert update["stop_reason"] == "conclusion_supported"
    assert update["investigating_gap_id"] is None
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_limitations_use_recorded_gaps_and_dependencies(
    state,
    model,
    runtime,
):
    result = (await FinalizeRootCauseNode(model)(state, {}, runtime))["result"]
    limitations = {item.gap_id: item for item in result.limitations}

    assert set(limitations) == {"history", "release"}
    assert limitations["history"].unresolved_reason == (
        "Historical records are unavailable."
    )
    assert state.gaps["history"].question in (
        limitations["release"].unresolved_reason
    )
    assert limitations["release"].missing_information == (
        state.gaps["release"].question
    )


@pytest.mark.anyio
async def test_unknown_is_a_report_not_a_fabricated_hypothesis(
    state,
    model,
    invoke,
    runtime,
):
    invoke.return_value = response(
        conclusion(
            hypothesis_alias=None,
            confidence=0.5,
            description="The cause cannot be established.",
        )
    )
    update = await FinalizeRootCauseNode(model)(state, {}, runtime)
    assert update["result"].type is RootCauseType.UNKNOWN
    assert update["stop_reason"] == "gaps_blocked"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "reason",
    [
        "budget_reached",
        "gaps_blocked",
        "exhausted",
    ],
)
async def test_operational_stop_is_preserved_with_supported_answer(
    state,
    model,
    runtime,
    reason,
):
    state.stop_reason = reason
    update = await FinalizeRootCauseNode(model)(state, {}, runtime)
    assert update["stop_reason"] == reason
    assert update["result"].type is RootCauseType.TEST_SCRIPT_BUG


@pytest.mark.anyio
async def test_used_budget_still_allows_supported_report(
    state,
    model,
    runtime,
):
    runtime = Runtime(
        context=runtime.context.model_copy(
            update={"evidence_turn_budget": 1},
        )
    )
    update = await FinalizeRootCauseNode(model)(state, {}, runtime)
    assert update["stop_reason"] == "budget_reached"
    assert update["result"].type is RootCauseType.TEST_SCRIPT_BUG


@pytest.mark.anyio
@pytest.mark.parametrize(
    "hypothesis,confidence,expected",
    [
        ("H1", 0.75, RootCauseType.TEST_SCRIPT_BUG),
        (None, 0.74, RootCauseType.UNKNOWN),
    ],
)
async def test_confidence_boundaries_are_accepted(
    state,
    model,
    invoke,
    runtime,
    hypothesis,
    confidence,
    expected,
):
    invoke.return_value = response(
        conclusion(
            hypothesis_alias=hypothesis,
            confidence=confidence,
        )
    )
    result = (await FinalizeRootCauseNode(model)(state, {}, runtime))["result"]
    assert result.type is expected
    assert result.confidence == confidence


@pytest.mark.anyio
async def test_unknown_without_blocked_questions_is_exhausted(
    state,
    model,
    invoke,
    runtime,
):
    state.gaps = {}
    state.inspection_attempts = []
    state.evidence_turns = []
    for hypothesis in state.hypotheses.values():
        hypothesis.gap_ids = []
    invoke.return_value = response(
        conclusion(
            hypothesis_alias=None,
            confidence=0.5,
        )
    )
    update = await FinalizeRootCauseNode(model)(state, {}, runtime)
    assert update["stop_reason"] == "exhausted"
    assert update["result"].limitations == []


@pytest.mark.anyio
async def test_unsearched_devops_coverage_is_in_prompt_and_result(
    state,
    model,
    invoke,
    runtime,
):
    from llms.inspector_capability import InspectorCapability

    runtime = Runtime(
        context=make_graph_context(
            evidence_turn_budget=1,
            inspector_capabilities=[
                InspectorCapability(
                    inspector="azure_dev_ops",
                    available=True,
                    scope="Scoped work items",
                )
            ],
        )
    )
    update = await FinalizeRootCauseNode(model)(state, {}, runtime)
    payload = json.loads(invoke.await_args.args[0][1].content)
    supplied = next(
        item
        for item in payload["inspection_coverage"]
        if item["inspector"] == "azure_dev_ops"
    )
    recorded = next(
        item
        for item in update["result"].inspection_coverage
        if item.inspector == "azure_dev_ops"
    )
    assert supplied == recorded.model_dump(mode="json")
    assert recorded.status == "not_inspected"
    assert "budget" in recorded.explanation


@pytest.mark.anyio
async def test_historical_supported_flag_cannot_force_known_classification(
    state,
    model,
    invoke,
    runtime,
):
    state.stop_reason = "conclusion_supported"
    invoke.return_value = response(
        conclusion(
            hypothesis_alias=None,
            confidence=0.5,
        )
    )
    update = await FinalizeRootCauseNode(model)(state, {}, runtime)
    assert update["result"].type is RootCauseType.UNKNOWN
    assert update["stop_reason"] == "gaps_blocked"


@pytest.mark.anyio
async def test_unknown_hypothesis_category_requires_null_selection(
    state,
    model,
    invoke,
    runtime,
):
    state.hypotheses["script"].root_cause_type = RootCauseType.UNKNOWN
    with pytest.raises(ValueError, match="null hypothesis alias"):
        await FinalizeRootCauseNode(model, max_retries=0)(state, {}, runtime)


@pytest.mark.anyio
async def test_without_facts_confidence_must_be_zero(model, invoke, runtime):
    state = GraphState(input=Input(report_id="report", testcase_id="case"))
    invoke.return_value = response(
        conclusion(
            hypothesis_alias=None,
            confidence=0.2,
            fact_aliases=[],
            reasons=[],
        )
    )
    with pytest.raises(ValueError, match="zero when no facts"):
        await FinalizeRootCauseNode(model, max_retries=0)(state, {}, runtime)


@pytest.mark.anyio
async def test_no_findings_produces_unknown_with_zero_confidence(
    model,
    invoke,
    runtime,
):
    state = GraphState(input=Input(report_id="report", testcase_id="case"))
    invoke.return_value = response(
        conclusion(
            hypothesis_alias=None,
            confidence=0,
            fact_aliases=[],
            reasons=[],
            description="No findings establish the cause.",
        )
    )
    update = await FinalizeRootCauseNode(model)(state, {}, runtime)
    assert update["result"].type is RootCauseType.UNKNOWN
    assert update["result"].facts == []
    assert update["result"].evidence_list == []
    assert update["stop_reason"] == "exhausted"


@pytest.mark.anyio
async def test_pending_evidence_blocks_model_call(
    state,
    model,
    invoke,
    runtime,
):
    state.pending_evidence_ids = [next(iter(state.evidences.values())).id]
    with pytest.raises(ValueError, match="Extract pending evidence"):
        await FinalizeRootCauseNode(model)(state, {}, runtime)
    invoke.assert_not_awaited()


@pytest.mark.anyio
async def test_existing_result_skips_another_model_call(
    state,
    model,
    invoke,
    runtime,
):
    node = FinalizeRootCauseNode(model)
    update = await node(state, {}, runtime)
    finished = GraphState.model_validate({**state.model_dump(), **update})
    invoke.reset_mock()
    assert await node(finished, {}, runtime) == {}
    invoke.assert_not_awaited()


@pytest.mark.anyio
async def test_finalizer_never_calls_router_or_checks_inspection_eligibility(
    state,
    model,
    runtime,
    monkeypatch,
):
    router = MagicMock(
        side_effect=RuntimeError(
            "Router must stay in graph edges",
        )
    )
    monkeypatch.setattr(
        "graphs.routing.route_after_gap_identification", router
    )
    state.gaps["release"].depends_on_gap_ids = []
    state.investigating_gap_id = "release"
    update = await FinalizeRootCauseNode(model)(state, {}, runtime)

    router.assert_not_called()
    assert update["investigating_gap_id"] is None
    assert update["result"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "changes",
    [
        {"hypothesis_alias": "H99"},
        {"hypothesis_alias": "H2"},
        {"hypothesis_alias": " "},
        {"confidence": 0.74},
        {"confidence": True},
        {"confidence": float("nan")},
        {"confidence": 1.1},
        {"hypothesis_alias": None, "confidence": 0.75},
        {"description": " "},
        {"reason": " "},
        {"fact_aliases": []},
        {"fact_aliases": ["F99"]},
        {"fact_aliases": ["F1", "F1"]},
        {"fact_aliases": ["F1"]},
        {"reasons": []},
        {
            "reasons": [
                {
                    "explanation": "Unsupported",
                    "fact_aliases": ["F2"],
                    "stance": "contradicts",
                }
            ]
        },
        {
            "reasons": [
                {
                    "explanation": " ",
                    "fact_aliases": ["F2"],
                    "stance": "supports",
                }
            ]
        },
        {
            "reasons": [
                {
                    "explanation": "Invalid",
                    "fact_aliases": ["F99"],
                    "stance": "supports",
                }
            ]
        },
        {
            "reasons": [
                {
                    "explanation": "Repeated",
                    "fact_aliases": ["F2", "F2"],
                    "stance": "supports",
                }
            ]
        },
        {"type": "APPLICATION_BUG"},
        {"facts": []},
    ],
)
async def test_invalid_final_output_is_atomic(
    state,
    model,
    invoke,
    runtime,
    changes,
):
    before = state.model_dump(mode="json")
    invoke.return_value = response(conclusion(**changes))
    with pytest.raises(ValueError):
        await FinalizeRootCauseNode(model, max_retries=0)(state, {}, runtime)
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_correction_retains_original_context_and_aliases(
    state,
    model,
    invoke,
    runtime,
):
    invalid = response(conclusion(hypothesis_alias="H99"))
    invoke.side_effect = [invalid, response(conclusion())]
    update = await FinalizeRootCauseNode(model, max_retries=1)(
        state,
        {},
        runtime,
    )
    first = invoke.await_args_list[0].args[0]
    second = invoke.await_args_list[1].args[0]
    correction = json.loads(second[2].content)

    assert first[1].content == second[1].content
    assert "Attempt 2 of 2" in second[0].content
    assert correction["available_aliases"]["facts"] == ["F1", "F2"]
    assert correction["previous_response"] == invalid["raw"].model_dump(
        mode="json",
    )
    assert update["result"].type is RootCauseType.TEST_SCRIPT_BUG


@pytest.mark.anyio
async def test_parser_errors_and_invalid_schema_can_be_corrected(
    state,
    model,
    invoke,
    runtime,
):
    invoke.side_effect = [
        response(None, ValueError("Malformed JSON")),
        response({"description": "Incomplete"}),
        response(FinalConclusion.model_validate(conclusion())),
    ]
    update = await FinalizeRootCauseNode(model, max_retries=2)(
        state,
        {},
        runtime,
    )
    assert invoke.await_count == 3
    assert update["result"]


@pytest.mark.anyio
async def test_exhausted_corrections_preserve_findings(
    state,
    model,
    invoke,
    runtime,
):
    before = state.model_dump(mode="json")
    invoke.return_value = response(conclusion(hypothesis_alias="H99"))
    with pytest.raises(ValueError, match="Unknown hypothesis alias"):
        await FinalizeRootCauseNode(model)(state, {}, runtime)
    assert invoke.await_count == 4
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
@pytest.mark.parametrize("failure_type", [RuntimeError, ValueError])
async def test_provider_failures_propagate_without_correction(
    state,
    model,
    invoke,
    runtime,
    failure_type,
):
    failure = failure_type("Provider failed")
    invoke.side_effect = failure
    with pytest.raises(failure_type) as caught:
        await FinalizeRootCauseNode(model)(state, {}, runtime)
    assert caught.value is failure
    invoke.assert_awaited_once()


@pytest.mark.anyio
async def test_budget_limitation_uses_recorded_unanswered_question(
    state,
    model,
    runtime,
):
    state.gaps["release"].depends_on_gap_ids = []
    state.stop_reason = "budget_reached"
    result = (await FinalizeRootCauseNode(model)(state, {}, runtime))["result"]
    limitation = next(
        item for item in result.limitations if item.gap_id == "release"
    )
    assert "budget reached" in limitation.unresolved_reason


@pytest.mark.anyio
async def test_last_inspection_evidence_is_processed_before_finalization(
    state,
    model,
    runtime,
):
    events = []
    item = next(iter(state.evidences.values()))
    state.pending_evidence_ids = [item.id]

    def extract(state: GraphState) -> dict:
        events.append("extract")
        return {"pending_evidence_ids": Overwrite([])}

    def assess(state: GraphState) -> dict:
        events.append("assess")
        return {}

    node = FinalizeRootCauseNode(model)

    async def finalize(state: GraphState, config, runtime):
        events.append("finalize")
        return await node(state, config, runtime)

    def unexpected_inspection(state: GraphState) -> dict:
        raise AssertionError("The last inspection slot has already been used")

    context = runtime.context.model_copy(update={"evidence_turn_budget": 1})
    builder = StateGraph(GraphState, context_schema=GraphContext)
    builder.add_node("extract_facts", extract)
    builder.add_node("identify_gap", assess)
    builder.add_node("find_evidence", unexpected_inspection)
    builder.add_node("finalize_root_cause", finalize)
    builder.add_edge(START, "extract_facts")
    builder.add_edge("extract_facts", "identify_gap")
    builder.add_conditional_edges(
        "identify_gap", route_after_gap_identification
    )
    builder.add_edge("find_evidence", END)
    builder.add_edge("finalize_root_cause", END)
    result = GraphState.model_validate(
        await builder.compile().ainvoke(state, context=context)
    )

    assert events == ["extract", "assess", "finalize"]
    assert result.result.type is RootCauseType.TEST_SCRIPT_BUG
    assert result.stop_reason == "budget_reached"
    assert result.pending_evidence_ids == []
    assert result.facts == state.facts
    assert result.gaps == state.gaps
    assert result.inspection_attempts == state.inspection_attempts
