"""Exercise hypothesis reassessment without external model calls."""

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
from graphs.nodes import UpdateHypothesesNode
from graphs.nodes.update_hypotheses_node import HypothesisUpdateOutput
from graphs.schemas import GraphContext, GraphState, Input


def response(parsed: Any, error: Exception | None = None) -> dict[str, Any]:
    """Build a structured-output envelope.

    Args:
        parsed (Any): Parsed response or deliberately invalid value.
        error (Exception | None, optional): Parser failure. Defaults to None.

    Returns:
        dict[str, Any]: Raw response, parsed output, and parser error.
    """
    return {
        "parsed": parsed,
        "parsing_error": error,
        "raw": AIMessage(content=json.dumps(parsed, default=str)),
    }


def proposal(**changes: Any) -> dict[str, Any]:
    """Build a supported provisional explanation.

    Args:
        **changes (Any): Fields replacing default proposal values.

    Returns:
        dict[str, Any]: Model output using readable fact references.
    """
    return {
        "existing_hypothesis_alias": None,
        "claim": "The validation may run before the page is ready.",
        "root_cause_type": "TEST_SCRIPT_BUG",
        "status": "possible",
        "reasons": [
            {
                "explanation": "The failure is consistent with a premature check.",
                "fact_aliases": ["F1"],
                "stance": "supports",
            }
        ],
        **changes,
    }


@pytest.fixture
def runtime() -> Runtime[GraphContext]:
    """Provide shared invocation settings.

    Returns:
        Runtime[GraphContext]: Runtime with no configured inspectors.
    """
    return Runtime(context=make_graph_context(inspector_capabilities=[]))


@pytest.fixture
def model() -> MagicMock:
    """Provide a fully mocked structured-output model.

    Returns:
        MagicMock: Model with an asynchronous invocation mock.
    """
    model = MagicMock(spec=BaseChatModel)
    model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=response({"hypotheses": []}),
    )
    return model


@pytest.fixture
def invoke(model) -> AsyncMock:
    """Expose the structured invocation mock.

    Args:
        model (MagicMock): Injected model fixture.

    Returns:
        AsyncMock: Invocation controlled by each test.
    """
    return model.with_structured_output.return_value.ainvoke


@pytest.fixture
def state() -> GraphState:
    """Provide facts, linked gaps, dependencies, and an unlinked gap.

    Returns:
        GraphState: Valid reasoning state for reassessment.
    """
    evidence = EvidenceItem(
        source=LogSource(source_type="log", module_run_id="module-1"),
        evidence_type="log_message",
        content="The assertion failed.",
        alias="E1",
    )
    facts = {
        fact_id: FactItem(
            id=fact_id, statement=text, evidence_ids=[evidence.id]
        )
        for fact_id, text in (
            ("stored-fact-a", "The non-existence assertion failed."),
            ("stored-fact-b", "The assertion targets a persistent control."),
        )
    }
    prerequisite = GapItem(
        id="target",
        question="Which item is Self?",
        impact="Identify target",
        status="resolved",
        rank=None,
        resolving_fact_ids=["stored-fact-a"],
    )
    linked = GapItem(
        id="expectation",
        question="Should the item be absent?",
        impact="Distinguish test and application behavior.",
        status="open",
        rank=1,
        related_fact_ids=["stored-fact-b"],
        depends_on_gap_ids=[prerequisite.id],
    )
    unlinked = GapItem(
        id="unlinked",
        question="Was the runtime healthy?",
        impact="Assess an alternative cause.",
        status="blocked",
        rank=None,
        blocked_reason="Runtime diagnostics are unavailable.",
    )
    first = HypothesisItem(
        id="stored-hypothesis-a",
        claim="The absence expectation is obsolete.",
        root_cause_type="TEST_SCRIPT_BUG",
        status="possible",
        reasons=[
            ReasonItem(
                explanation="The failed assertion is consistent with this cause.",
                fact_ids=["stored-fact-a"],
                stance="supports",
            )
        ],
        gap_ids=[linked.id],
    )
    second = HypothesisItem(
        id="stored-hypothesis-b",
        claim="The application adds an unwanted item.",
        root_cause_type="APPLICATION_BUG",
        status="possible",
        reasons=[
            ReasonItem(
                explanation="The persistent control may be unexpected.",
                fact_ids=["stored-fact-b"],
                stance="supports",
            )
        ],
    )
    return GraphState(
        input=Input(report_id="report-1", testcase_run_id="case-1"),
        evidences={str(evidence.id): evidence},
        facts=facts,
        hypotheses={item.id: item for item in (first, second)},
        gaps={item.id: item for item in (prerequisite, linked, unlinked)},
        investigating_gap_id=linked.id,
    )


@pytest.mark.parametrize("limit", [-1, True, False, 1.5, "3", None])
def test_constructor_rejects_invalid_limits(model, limit):
    with pytest.raises(ValueError, match="non-negative integer"):
        UpdateHypothesesNode(model, max_retries=limit)
    model.with_structured_output.assert_not_called()


def test_constructor_binds_output_schema(model):
    UpdateHypothesesNode(model)
    model.with_structured_output.assert_called_once_with(
        HypothesisUpdateOutput,
        include_raw=True,
    )


@pytest.mark.anyio
async def test_no_facts_skips_invocation(model, invoke, runtime):
    state = GraphState(input=Input(report_id="R1", testcase_id="T1"))
    assert (
        await UpdateHypothesesNode(model)(
            state,
            config={},
            runtime=runtime,
        )
        == {}
    )
    invoke.assert_not_awaited()


@pytest.mark.anyio
async def test_invalid_state_fails_before_invocation(
    state, model, invoke, runtime
):
    state.facts.pop("stored-fact-a")
    with pytest.raises(ValidationError, match="unknown IDs"):
        await UpdateHypothesesNode(model)(state, config={}, runtime=runtime)
    invoke.assert_not_awaited()


@pytest.mark.anyio
async def test_context_contains_all_gaps_and_resolved_references(
    state, model, invoke, runtime
):
    config = {"tags": ["hypotheses"]}
    await UpdateHypothesesNode(model)(state, config=config, runtime=runtime)
    payload = json.loads(invoke.await_args.args[0][1].content)

    assert [item["alias"] for item in payload["facts"]] == ["F1", "F2"]
    assert [item["alias"] for item in payload["hypotheses"]] == ["H1", "H2"]
    assert payload["hypotheses"][0]["gap_aliases"] == ["G2"]
    assert payload["hypotheses"][0]["reasons"][0]["fact_aliases"] == ["F1"]
    assert len(payload["gaps"]) == 3
    assert payload["gaps"][0]["resolving_fact_aliases"] == ["F1"]
    assert payload["gaps"][1]["related_fact_aliases"] == ["F2"]
    assert payload["gaps"][1]["depends_on_gap_aliases"] == ["G1"]
    assert payload["gaps"][2]["blocked_reason"] == (
        "Runtime diagnostics are unavailable."
    )
    assert invoke.await_args.kwargs["config"] is config
    assert "stored-fact-a" not in invoke.await_args.args[0][1].content


@pytest.mark.anyio
async def test_new_hypotheses_get_deterministic_code_ids(
    state, model, invoke, runtime
):
    invoke.return_value = response({"hypotheses": [proposal()]})
    node = UpdateHypothesesNode(model)
    before = state.model_dump(mode="json")
    first = await node(state, config={}, runtime=runtime)
    second = await node(state, config={}, runtime=runtime)
    item = next(iter(first["hypotheses"].values()))

    assert first == second
    assert UUID(item.id).version == 5
    assert item.gap_ids == []
    assert item.reasons[0].fact_ids == ["stored-fact-a"]
    assert set(first) == {"hypotheses"}
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_revisions_preserve_identity_and_gap_links(
    state, model, invoke, runtime
):
    invoke.return_value = response(
        {
            "hypotheses": [
                proposal(
                    existing_hypothesis_alias="H1",
                    status="rejected",
                    reasons=[
                        {
                            "explanation": "The later fact contradicts this expectation.",
                            "fact_aliases": ["F2", "F2"],
                            "stance": "contradicts",
                        }
                    ],
                )
            ]
        }
    )
    update = await UpdateHypothesesNode(model)(
        state,
        config={},
        runtime=runtime,
    )
    revised = update["hypotheses"]["stored-hypothesis-a"]

    assert revised.gap_ids == ["expectation"]
    assert len(revised.reasons) == 1
    assert revised.reasons[0].fact_ids == ["stored-fact-b"]
    assert revised.status == "rejected"
    assert "stored-hypothesis-b" not in update["hypotheses"]


@pytest.mark.anyio
async def test_unchanged_hypotheses_are_not_reemitted(
    state, model, invoke, runtime
):
    existing = state.hypotheses["stored-hypothesis-a"]
    invoke.return_value = response(
        {
            "hypotheses": [
                proposal(
                    existing_hypothesis_alias="H1",
                    claim=existing.claim,
                    reasons=[
                        {
                            "explanation": existing.reasons[0].explanation,
                            "fact_aliases": ["F1"],
                            "stance": "supports",
                        }
                    ],
                )
            ]
        }
    )
    assert await UpdateHypothesesNode(model)(
        state,
        config={},
        runtime=runtime,
    ) == {
        "hypotheses": {},
    }


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["possible", "favored", "rejected"])
async def test_every_status_requires_reasons(
    state, model, invoke, status, runtime
):
    invoke.return_value = response(
        {
            "hypotheses": [
                proposal(
                    reasons=[],
                    status=status,
                )
            ]
        }
    )
    with pytest.raises(ValidationError):
        await UpdateHypothesesNode(model, max_retries=0)(
            state,
            config={},
            runtime=runtime,
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "status,stance,valid",
    [
        ("possible", "supports", True),
        ("possible", "contradicts", True),
        ("favored", "supports", True),
        ("favored", "contradicts", False),
        ("rejected", "contradicts", True),
        ("rejected", "supports", False),
    ],
)
async def test_status_requires_the_expected_reason_stance(
    state, model, invoke, status, stance, valid, runtime
):
    invoke.return_value = response(
        {
            "hypotheses": [
                proposal(
                    status=status,
                    reasons=[
                        {
                            "explanation": "The fact affects this cause.",
                            "fact_aliases": ["F1"],
                            "stance": stance,
                        }
                    ],
                )
            ]
        }
    )
    node = UpdateHypothesesNode(model, max_retries=0)
    if valid:
        update = await node(state, config={}, runtime=runtime)
        assert next(iter(update["hypotheses"].values())).status == status
    else:
        with pytest.raises(ValueError, match="requires a"):
            await node(state, config={}, runtime=runtime)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "changes",
    [
        {"claim": " "},
        {"root_cause_type": "UNKNOWN"},
        {"existing_hypothesis_alias": "H99"},
        {"existing_hypothesis_alias": " "},
        {
            "reasons": [
                {
                    "explanation": " ",
                    "fact_aliases": ["F1"],
                    "stance": "supports",
                }
            ]
        },
        {
            "reasons": [
                {
                    "explanation": "Reason",
                    "fact_aliases": ["F99"],
                    "stance": "supports",
                }
            ]
        },
        {
            "reasons": [
                {
                    "explanation": "Reason",
                    "fact_aliases": ["G1"],
                    "stance": "supports",
                }
            ]
        },
        {
            "reasons": [
                {
                    "explanation": "Reason",
                    "fact_aliases": [],
                    "stance": "supports",
                }
            ]
        },
        {"id": "model-generated"},
        {"gap_ids": []},
    ],
)
async def test_invalid_proposals_leave_state_unchanged(
    state, model, invoke, changes, runtime
):
    before = state.model_dump(mode="json")
    invoke.return_value = response({"hypotheses": [proposal(**changes)]})
    with pytest.raises(ValueError):
        await UpdateHypothesesNode(model, max_retries=0)(
            state,
            config={},
            runtime=runtime,
        )
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_correction_preserves_context_and_readable_aliases(
    state, model, invoke, runtime
):
    invalid = response(
        {
            "hypotheses": [
                proposal(
                    existing_hypothesis_alias="H99",
                )
            ]
        }
    )
    invoke.side_effect = [invalid, response({"hypotheses": [proposal()]})]
    update = await UpdateHypothesesNode(model, max_retries=1)(
        state,
        config={},
        runtime=runtime,
    )
    first = invoke.await_args_list[0].args[0]
    second = invoke.await_args_list[1].args[0]
    correction = json.loads(second[2].content)

    assert first[1].content == second[1].content
    assert "Attempt 2 of 2" in second[0].content
    assert correction["available_fact_aliases"] == ["F1", "F2"]
    assert correction["available_hypothesis_aliases"] == ["H1", "H2"]
    assert correction["previous_response"] == invalid["raw"].model_dump(
        mode="json"
    )
    assert len(update["hypotheses"]) == 1


@pytest.mark.anyio
async def test_parser_errors_and_invalid_schemas_can_be_corrected(
    state, model, invoke, runtime
):
    invoke.side_effect = [
        response(None, ValueError("Malformed JSON")),
        response({"hypotheses": [], "gaps": []}),
        response(HypothesisUpdateOutput(hypotheses=[])),
    ]
    update = await UpdateHypothesesNode(model, max_retries=2)(
        state,
        config={},
        runtime=runtime,
    )

    assert update == {"hypotheses": {}}
    assert invoke.await_count == 3


@pytest.mark.anyio
async def test_existing_claim_must_reference_existing_alias(
    state, model, invoke, runtime
):
    existing = state.hypotheses["stored-hypothesis-a"]
    invoke.return_value = response(
        {
            "hypotheses": [
                proposal(
                    claim=existing.claim,
                )
            ]
        }
    )
    with pytest.raises(ValueError, match="Use H1"):
        await UpdateHypothesesNode(model, max_retries=0)(
            state,
            config={},
            runtime=runtime,
        )


@pytest.mark.anyio
async def test_duplicate_proposals_are_deduplicated(
    state, model, invoke, runtime
):
    invoke.return_value = response({"hypotheses": [proposal(), proposal()]})
    update = await UpdateHypothesesNode(model)(
        state,
        config={},
        runtime=runtime,
    )
    assert len(update["hypotheses"]) == 1


@pytest.mark.anyio
async def test_conflicting_proposals_fail_atomically(
    state, model, invoke, runtime
):
    before = state.model_dump(mode="json")
    invoke.return_value = response(
        {
            "hypotheses": [
                proposal(),
                proposal(status="favored"),
            ]
        }
    )
    with pytest.raises(ValueError, match="Conflicting revisions"):
        await UpdateHypothesesNode(model, max_retries=0)(
            state,
            config={},
            runtime=runtime,
        )
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_invalid_later_proposal_does_not_commit_earlier_one(
    state, model, invoke, runtime
):
    before = state.model_dump(mode="json")
    invoke.return_value = response(
        {
            "hypotheses": [
                proposal(),
                proposal(claim=" "),
            ]
        }
    )
    with pytest.raises(ValueError):
        await UpdateHypothesesNode(model, max_retries=0)(
            state,
            config={},
            runtime=runtime,
        )
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_retry_exhaustion_preserves_state(state, model, invoke, runtime):
    before = state.model_dump(mode="json")
    invoke.return_value = response({"hypotheses": [proposal(reasons=[])]})
    with pytest.raises(ValidationError):
        await UpdateHypothesesNode(model)(state, config={}, runtime=runtime)
    assert invoke.await_count == 4
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
@pytest.mark.parametrize("failure_type", [RuntimeError, ValueError])
async def test_provider_failure_propagates_without_correction(
    state, model, invoke, failure_type, runtime
):
    failure = failure_type("Provider failed")
    invoke.side_effect = failure
    with pytest.raises(failure_type) as caught:
        await UpdateHypothesesNode(model)(state, config={}, runtime=runtime)
    assert caught.value is failure
    invoke.assert_awaited_once()


@pytest.mark.anyio
async def test_compiled_graph_merges_only_hypothesis_changes(
    state, model, invoke, runtime
):
    before = state.model_dump(mode="json")
    invoke.return_value = response(
        {
            "hypotheses": [
                proposal(existing_hypothesis_alias="H1", status="favored"),
                proposal(
                    claim="A separate environment condition caused the failure.",
                    root_cause_type="ENVIRONMENT",
                ),
            ]
        }
    )
    builder = StateGraph(GraphState, context_schema=GraphContext)
    builder.add_node("update_hypotheses", UpdateHypothesesNode(model))
    builder.add_edge(START, "update_hypotheses")
    builder.add_edge("update_hypotheses", END)

    result = GraphState.model_validate(
        await builder.compile().ainvoke(state, context=runtime.context)
    )

    assert len(result.hypotheses) == 3
    assert result.hypotheses["stored-hypothesis-a"].status == "favored"
    assert result.hypotheses["stored-hypothesis-a"].gap_ids == ["expectation"]
    assert (
        result.hypotheses["stored-hypothesis-b"]
        == (state.hypotheses["stored-hypothesis-b"])
    )
    for name in GraphState.model_fields:
        if name != "hypotheses":
            assert getattr(result, name) == getattr(state, name)
    assert state.model_dump(mode="json") == before
