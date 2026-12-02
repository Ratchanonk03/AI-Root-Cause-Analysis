"""Exercise fact extraction with mocked models and compiled graphs."""

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest
from inspection_helpers import make_graph_context
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Overwrite
from pydantic import ValidationError

from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.sources.log_source import LogSource
from data_models.root_cause.reasoning import FactItem, GapItem, HypothesisItem
from graphs.nodes import ExtractFactsNode
from graphs.nodes.extract_facts_node import FactExtractionOutput
from graphs.schemas import GraphContext, GraphState, Input


def make_response(
    parsed: Any,
    parsing_error: Exception | None = None,
) -> dict[str, Any]:
    """Provide the envelope returned by structured output with raw capture.

    Args:
        parsed (Any): Parsed model response or deliberately invalid value.
        parsing_error (Exception | None, optional): Parser failure.
            Defaults to None.

    Returns:
        dict[str, Any]: Structured output, raw message, and parsing error.
    """
    return {
        "parsed": parsed,
        "raw": AIMessage(content=json.dumps(parsed, default=str)),
        "parsing_error": parsing_error,
    }


def make_observation(
    statement: str = "The report records a failed assertion.",
    aliases: list[str] | None = None,
) -> dict[str, Any]:
    """Build a model-proposed observation without a fact ID.

    Args:
        statement (str, optional): Proposed observation.
            Defaults to "The report records a failed assertion.".
        aliases (list[str] | None, optional): Evidence citations.
            Defaults to None, which selects E3.

    Returns:
        dict[str, Any]: Statement and alias citations.
    """
    return {
        "statement": statement,
        "evidence_aliases": ["E3"] if aliases is None else aliases,
    }


@pytest.fixture
def runtime() -> Runtime[GraphContext]:
    """Provide shared invocation settings.

    Returns:
        Runtime[GraphContext]: Runtime with no configured inspectors.
    """
    return Runtime(context=make_graph_context(inspector_capabilities=[]))


@pytest.fixture
def state() -> GraphState:
    """Provide pending and archived evidence with stable aliases.

    Returns:
        GraphState: A valid investigation with existing reasoning.
    """
    observations = [
        EvidenceItem(
            source=LogSource(
                source_type="log",
                testcase_run_id="case-1",
                module_run_id="module-1",
                log_index=index,
            ),
            evidence_type="log_message",
            content=content,
            alias=alias,
        )
        for index, alias, content in (
            (13, "E3", "Self should not exist"),
            (14, "E8", "The module failed"),
            (1, "E12", "An earlier module completed"),
        )
    ]
    existing = FactItem(
        id="F-existing",
        statement="An earlier module completed.",
        evidence_ids=[observations[2].id],
    )
    gap = GapItem(
        id="G1",
        question="Which repository item is Self?",
        impact="Identify the exact failing target.",
        rank=1,
        status="open",
        related_fact_ids=[existing.id],
    )
    hypothesis = HypothesisItem(
        id="H1",
        claim="The assertion may be outdated.",
        root_cause_type="TEST_SCRIPT_BUG",
        status="possible",
        gap_ids=[gap.id],
    )
    return GraphState(
        input=Input(report_id="report-1", testcase_run_id="case-1"),
        evidences={str(item.id): item for item in observations},
        pending_evidence_ids=[item.id for item in observations[:2]],
        facts={existing.id: existing},
        gaps={gap.id: gap},
        hypotheses={hypothesis.id: hypothesis},
        investigating_gap_id=gap.id,
    )


@pytest.fixture
def model() -> MagicMock:
    """Provide a model whose structured invocation is fully mocked.

    Returns:
        MagicMock: Model exposing a mocked structured-output runnable.
    """
    model = MagicMock(spec=BaseChatModel)
    model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=make_response({"facts": []}),
    )
    return model


@pytest.fixture
def invoke(model) -> AsyncMock:
    """Expose the structured model's invocation mock.

    Args:
        model (MagicMock): Injected model fixture.

    Returns:
        AsyncMock: Model invocation controlled by each test.
    """
    return model.with_structured_output.return_value.ainvoke


@pytest.mark.parametrize("max_retries", [-1, True, False, 1.5, "3", None])
def test_constructor_rejects_invalid_retry_limits(model, max_retries):
    with pytest.raises(ValueError, match="non-negative integer"):
        ExtractFactsNode(model, max_retries=max_retries)

    model.with_structured_output.assert_not_called()


def test_constructor_binds_the_reviewed_output_schema(model):
    ExtractFactsNode(model)

    model.with_structured_output.assert_called_once_with(
        FactExtractionOutput,
        include_raw=True,
    )


@pytest.mark.anyio
async def test_empty_queue_skips_model_invocation(
    state, model, invoke, runtime
):
    state.pending_evidence_ids = []

    assert (
        await ExtractFactsNode(model)(
            state,
            config={},
            runtime=runtime,
        )
        == {}
    )
    invoke.assert_not_awaited()


@pytest.mark.anyio
async def test_invalid_state_fails_before_model_invocation(
    state, model, invoke, runtime
):
    state.evidences.pop(str(state.pending_evidence_ids[0]))

    with pytest.raises(ValidationError, match="unknown IDs"):
        await ExtractFactsNode(model)(state, config={}, runtime=runtime)

    invoke.assert_not_awaited()


@pytest.mark.anyio
async def test_unregistered_pending_evidence_fails_before_invocation(
    state, model, invoke, runtime
):
    state.evidences[str(state.pending_evidence_ids[0])].alias = None

    with pytest.raises(ValueError, match="no registered alias"):
        await ExtractFactsNode(model)(state, config={}, runtime=runtime)

    invoke.assert_not_awaited()


@pytest.mark.anyio
async def test_request_uses_registered_aliases_and_existing_fact_context(
    state, model, invoke, runtime
):
    config = {
        "tags": ["extract-facts"],
        "configurable": {"thread_id": "run-1"},
    }
    await ExtractFactsNode(model)(state, config=config, runtime=runtime)
    messages = invoke.await_args.args[0]
    payload = json.loads(messages[1].content)

    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert [item["alias"] for item in payload["evidences"]] == ["E3", "E8"]
    assert [item["content"] for item in payload["evidences"]] == [
        "Self should not exist",
        "The module failed",
    ]
    assert all("id" not in item for item in payload["evidences"])
    assert all(
        str(evidence_id) not in messages[1].content
        for evidence_id in state.pending_evidence_ids
    )
    assert payload["existing_facts"] == [
        {"statement": "An earlier module completed."},
    ]
    assert invoke.await_args.kwargs["config"] is config


@pytest.mark.anyio
async def test_valid_extraction_returns_only_additions_without_mutating_state(
    state, model, invoke, runtime
):
    before = state.model_dump(mode="json")
    invoke.return_value = make_response({"facts": [make_observation()]})

    update = await ExtractFactsNode(model)(state, config={}, runtime=runtime)
    fact = next(iter(update["facts"].values()))

    assert set(update) == {"facts", "pending_evidence_ids"}
    assert isinstance(fact, FactItem)
    assert UUID(fact.id).version == 5
    assert fact.evidence_ids == [state.pending_evidence_ids[0]]
    assert "F-existing" not in update["facts"]
    assert isinstance(update["pending_evidence_ids"], Overwrite)
    assert update["pending_evidence_ids"].value == []
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_empty_extraction_successfully_processes_pending_evidence(
    state, model, runtime
):
    update = await ExtractFactsNode(model)(state, config={}, runtime=runtime)

    assert update["facts"] == {}
    assert update["pending_evidence_ids"].value == []
    assert state.pending_evidence_ids


@pytest.mark.anyio
async def test_ids_are_code_generated_and_citation_order_independent(
    state, model, invoke, runtime
):
    invoke.side_effect = [
        make_response(
            {
                "facts": [
                    make_observation(aliases=["E8", "E3", "E8"]),
                ]
            }
        ),
        make_response({"facts": [make_observation(aliases=["E3", "E8"])]}),
    ]
    node = ExtractFactsNode(model)

    first = await node(state, config={}, runtime=runtime)
    second = await node(state, config={}, runtime=runtime)

    assert first["facts"] == second["facts"]
    fact = next(iter(first["facts"].values()))
    assert fact.evidence_ids == sorted(state.pending_evidence_ids, key=str)


@pytest.mark.anyio
async def test_different_statements_or_citations_get_different_ids(
    state, model, invoke, runtime
):
    invoke.return_value = make_response(
        {
            "facts": [
                make_observation("First observation", ["E3"]),
                make_observation("Second observation", ["E3"]),
                make_observation("First observation", ["E8"]),
            ]
        }
    )

    update = await ExtractFactsNode(model)(state, config={}, runtime=runtime)

    assert len(update["facts"]) == 3


@pytest.mark.anyio
async def test_exact_duplicates_within_a_response_are_suppressed(
    state, model, invoke, runtime
):
    invoke.return_value = make_response(
        {
            "facts": [
                make_observation(),
                make_observation(),
            ]
        }
    )

    update = await ExtractFactsNode(model)(state, config={}, runtime=runtime)

    assert len(update["facts"]) == 1


@pytest.mark.anyio
async def test_existing_observation_with_legacy_id_is_not_reemitted(
    state, model, invoke, runtime
):
    old_fact = state.facts["F-existing"]
    state.pending_evidence_ids.extend(old_fact.evidence_ids)
    invoke.return_value = make_response(
        {
            "facts": [
                make_observation(old_fact.statement, ["E12"]),
            ]
        }
    )

    update = await ExtractFactsNode(model)(state, config={}, runtime=runtime)

    assert update["facts"] == {}
    assert state.facts["F-existing"] == old_fact


@pytest.mark.anyio
async def test_unknown_alias_retries_with_feedback_and_unchanged_context(
    state, model, invoke, runtime
):
    invalid = make_response({"facts": [make_observation(aliases=["E99"])]})
    invoke.side_effect = [
        invalid,
        make_response({"facts": [make_observation()]}),
    ]
    node = ExtractFactsNode(model, max_retries=1)

    update = await node(state, config={}, runtime=runtime)
    first_messages = invoke.await_args_list[0].args[0]
    second_messages = invoke.await_args_list[1].args[0]
    correction = json.loads(second_messages[2].content)

    assert invoke.await_count == 2
    assert second_messages[1].content == first_messages[1].content
    assert "Attempt 2 of 2" in second_messages[0].content
    assert "E99" in correction["validation_error"]
    assert correction["available_evidence_aliases"] == ["E3", "E8"]
    assert correction["previous_response"] == invalid["raw"].model_dump(
        mode="json"
    )
    assert len(update["facts"]) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("alias", ["E99", "E12", "", " "])
async def test_unknown_nonpending_and_blank_aliases_are_rejected(
    state, model, invoke, alias, runtime
):
    invoke.return_value = make_response(
        {
            "facts": [
                make_observation(aliases=[alias]),
            ]
        }
    )
    before = state.model_dump(mode="json")

    with pytest.raises(ValueError, match="Unknown evidence aliases"):
        await ExtractFactsNode(model, max_retries=0)(
            state,
            config={},
            runtime=runtime,
        )

    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
@pytest.mark.parametrize(
    "parsed",
    [
        None,
        {"facts": "invalid"},
        {"facts": [{"statement": "", "evidence_aliases": ["E3"]}]},
        {"facts": [{"statement": " ", "evidence_aliases": ["E3"]}]},
        {"facts": [{"statement": "Observed", "evidence_aliases": []}]},
        {"facts": [{"id": "model-id", **make_observation()}]},
        {"facts": [], "hypotheses": []},
    ],
)
async def test_invalid_output_can_be_corrected(
    state, model, invoke, parsed, runtime
):
    invoke.side_effect = [
        make_response(parsed),
        make_response({"facts": []}),
    ]

    update = await ExtractFactsNode(model, max_retries=1)(
        state,
        config={},
        runtime=runtime,
    )

    assert invoke.await_count == 2
    assert update["facts"] == {}


@pytest.mark.anyio
async def test_structured_parser_errors_are_corrected(
    state, model, invoke, runtime
):
    invoke.side_effect = [
        make_response(None, parsing_error=ValueError("Malformed JSON")),
        make_response(FactExtractionOutput(facts=[])),
    ]

    await ExtractFactsNode(model, max_retries=1)(
        state,
        config={},
        runtime=runtime,
    )
    correction = json.loads(invoke.await_args.args[0][2].content)

    assert "Malformed JSON" in correction["validation_error"]


@pytest.mark.anyio
async def test_retry_exhaustion_preserves_the_entire_original_state(
    state, model, invoke, runtime
):
    before = state.model_dump(mode="json")
    invoke.return_value = make_response(
        {
            "facts": [
                make_observation(aliases=["E99"]),
            ]
        }
    )

    with pytest.raises(ValueError, match="Unknown evidence aliases"):
        await ExtractFactsNode(model)(state, config={}, runtime=runtime)

    assert invoke.await_count == 4
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
@pytest.mark.parametrize("exception_type", [RuntimeError, ValueError])
async def test_provider_failures_propagate_without_correction(
    state, model, invoke, exception_type, runtime
):
    failure = exception_type("Provider failed")
    invoke.side_effect = failure
    before = state.model_dump(mode="json")

    with pytest.raises(exception_type, match="Provider failed") as caught:
        await ExtractFactsNode(model)(state, config={}, runtime=runtime)

    assert caught.value is failure
    invoke.assert_awaited_once()
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_batch_failure_does_not_commit_earlier_valid_observations(
    state, model, invoke, runtime
):
    before = state.model_dump(mode="json")
    invoke.return_value = make_response(
        {
            "facts": [
                make_observation(),
                make_observation("Invalid", ["E99"]),
            ]
        }
    )

    with pytest.raises(ValueError, match="Unknown evidence aliases"):
        await ExtractFactsNode(model, max_retries=0)(
            state,
            config={},
            runtime=runtime,
        )

    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_live_resources_are_not_serialized_for_extraction(
    state, model, invoke, runtime
):
    resource = state.resource

    await ExtractFactsNode(model)(state, config={}, runtime=runtime)

    assert "resource" not in json.loads(invoke.await_args.args[0][1].content)
    assert state.resource is resource


@pytest.mark.anyio
async def test_compiled_graph_merges_additions_and_clears_pending_evidence(
    state, model, invoke, runtime
):
    original = state.model_dump(mode="json")
    invoke.return_value = make_response(
        {
            "facts": [
                make_observation(
                    "The later report records a module failure.", ["E8"]
                ),
            ]
        }
    )
    builder = StateGraph(GraphState, context_schema=GraphContext)
    builder.add_node("extract_facts", ExtractFactsNode(model))
    builder.add_edge(START, "extract_facts")
    builder.add_edge("extract_facts", END)

    result = GraphState.model_validate(
        await builder.compile().ainvoke(state, context=runtime.context)
    )

    assert result.pending_evidence_ids == []
    assert result.facts["F-existing"] == state.facts["F-existing"]
    assert len(result.facts) == 2
    for name in (
        "input",
        "resource",
        "evidences",
        "hypotheses",
        "gaps",
        "inspection_attempts",
        "investigating_gap_id",
        "stop_reason",
        "result",
    ):
        assert getattr(result, name) == getattr(state, name)
    assert state.model_dump(mode="json") == original


@pytest.mark.anyio
async def test_contradictory_observations_preserve_existing_facts(
    state, model, invoke, runtime
):
    invoke.return_value = make_response(
        {
            "facts": [
                make_observation(
                    "The later source reports the earlier module failed."
                ),
            ]
        }
    )
    builder = StateGraph(GraphState, context_schema=GraphContext)
    builder.add_node("extract_facts", ExtractFactsNode(model))
    builder.add_edge(START, "extract_facts")
    builder.add_edge("extract_facts", END)

    result = GraphState.model_validate(
        await builder.compile().ainvoke(state, context=runtime.context)
    )

    assert {fact.statement for fact in result.facts.values()} == {
        "An earlier module completed.",
        "The later source reports the earlier module failed.",
    }


@pytest.mark.anyio
async def test_reducer_conflicts_do_not_trigger_model_corrections(
    state, model, invoke, runtime
):
    invoke.return_value = make_response({"facts": [make_observation()]})
    node = ExtractFactsNode(model)
    update = await node(state, config={}, runtime=runtime)
    generated = next(iter(update["facts"].values()))
    conflicting = FactItem(
        id=generated.id,
        statement="A conflicting pre-existing observation.",
        evidence_ids=generated.evidence_ids,
    )
    state.facts[conflicting.id] = conflicting
    invoke.reset_mock()
    builder = StateGraph(GraphState, context_schema=GraphContext)
    builder.add_node("extract_facts", node)
    builder.add_edge(START, "extract_facts")
    builder.add_edge("extract_facts", END)

    with pytest.raises(ValueError, match="Updates are disabled"):
        await builder.compile().ainvoke(state, context=runtime.context)

    invoke.assert_awaited_once()
    assert state.facts[conflicting.id] == conflicting
    assert state.pending_evidence_ids
