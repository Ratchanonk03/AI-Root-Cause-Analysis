"""Exercise the complete configured RCA graph without external services."""

import json
from typing import Any, Self
from unittest.mock import AsyncMock, MagicMock

import pytest
from inspection_helpers import make_graph_context
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import (
    GenericFakeChatModel,
)
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from pydantic import Field

from config import InvestigationConfig, ReasoningRetryOverrides
from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.sources.log_source import LogSource
from data_models.root_cause.root_cause_type import RootCauseType
from graphs.builder import InvestigationDependencies, build_graph
from graphs.schemas import GraphState, Input
from llms.agents.code_inspector.agent import CodeInspectorAgent
from llms.agents.code_inspector.schemas import CodeInspectorContext
from llms.agents.evidence_finder import EvidenceFinderAgent
from llms.contracts import EvidenceResponse


class StructuredModel(BaseChatModel):
    """Return scripted structured envelopes through real node code."""

    responses: list[Any]
    requests: list[Any] = Field(default_factory=list)
    schemas: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        """Identify this test-only structured model."""
        return "scripted-structured-model"

    def _generate(self, messages, **kwargs):
        raise AssertionError("Structured nodes must use their bound runnable")

    def with_structured_output(self, schema, **kwargs):
        self.schemas.append(schema)

        def respond(messages, config: RunnableConfig):
            self.requests.append((list(messages), config))
            parsed = self.responses.pop(0)
            return {
                "parsed": parsed,
                "parsing_error": None,
                "raw": AIMessage(content=json.dumps(parsed)),
            }

        return RunnableLambda(respond)


class ToolModel(GenericFakeChatModel):
    """Bind real inspector tools while supplying scripted tool decisions."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> Self:
        """Return this model for the agent's tool binding.

        Args:
            tools (Any): Inspector tool definitions.
            **kwargs (Any): Tool binding options.

        Returns:
            Self: The scripted investigation model.
        """
        return self


def observation(content: str, alias: str | None = None) -> EvidenceItem:
    """Build report observations with deterministic evidence IDs.

    Args:
        content (str): Exact observation content.
        alias (str | None, optional): Registered citation. Defaults to None.

    Returns:
        EvidenceItem: Source-backed evidence for graph tests.
    """
    return EvidenceItem(
        source=LogSource(source_type="log", module_run_id="module"),
        evidence_type="log_message",
        content=content,
        alias=alias,
    )


def initial_state() -> GraphState:
    """Supply prepared evidence awaiting its first extraction.

    Returns:
        GraphState: Active prepared investigation state.
    """
    item = observation("The absence assertion failed.", alias="E1")
    return GraphState(
        input=Input(report_id="report", testcase_id="case"),
        evidences={str(item.id): item},
        pending_evidence_ids=[item.id],
    )


def hypothesis(revised=False):
    """Supply an explanation before or after causal evidence arrives.

    Args:
        revised (bool, optional): Whether causal evidence was extracted.
            Defaults to False.

    Returns:
        dict: Structured hypothesis update.
    """
    return {
        "hypotheses": [
            {
                "existing_hypothesis_alias": "H1" if revised else None,
                "claim": "The test's absence expectation is incorrect.",
                "root_cause_type": "TEST_SCRIPT_BUG",
                "status": "favored" if revised else "possible",
                "reasons": [
                    {
                        "explanation": "The check conflicts with required behavior.",
                        "fact_aliases": ["F2" if revised else "F1"],
                        "stance": "supports",
                    }
                ],
            }
        ]
    }


def gap(resolved=False):
    """Supply an open question or its fact-supported resolution.

    Args:
        resolved (bool, optional): Whether the question has been answered.
            Defaults to False.

    Returns:
        dict: Structured gap assessment.
    """
    return {
        "gaps": [
            {
                "alias": "G1",
                "question": "What does this assertion check?",
                "impact": "Determine whether the test expectation is correct.",
                "status": "resolved" if resolved else "open",
                "rank": None if resolved else 1,
                "related_fact_aliases": ["F1"],
                "resolving_fact_aliases": ["F2"] if resolved else [],
                "depends_on_gap_aliases": [],
                "hypothesis_aliases": ["H1"],
            }
        ]
    }


def conclusion(known=False):
    """Supply the final model narrative without inventing identifiers.

    Args:
        known (bool, optional): Whether facts establish the cause.
            Defaults to False.

    Returns:
        dict: Finalization response using the latest fact aliases.
    """
    return {
        "hypothesis_alias": "H1" if known else None,
        "description": (
            "The test incorrectly asserts absence for a required control."
            if known
            else "The available facts do not establish a cause."
        ),
        "confidence": 0.85 if known else 0.4,
        "reason": "The conclusion reflects the available causal evidence.",
        "fact_aliases": ["F1", "F2"] if known else ["F1"],
        "reasons": [
            {
                "explanation": (
                    "The facts establish the failure and test behavior."
                ),
                "fact_aliases": ["F2" if known else "F1"],
                "stance": "supports",
            }
        ],
    }


def configuration(
    extract,
    hypotheses,
    gaps,
    final,
    tool_model,
    inspector=None,
):
    """Build nested settings with independently selected node models.

    Args:
        extract (StructuredModel): Fact extraction model.
        hypotheses (StructuredModel): Hypothesis update model.
        gaps (StructuredModel): Gap assessment model.
        final (StructuredModel): Finalization model.
        tool_model (ToolModel): Investigation model.
        inspector (CodeInspectorAgent | None, optional): Reusable inspector.
            Defaults to None.

    Returns:
        tuple: Validated settings and runtime dependencies.
    """
    return (
        InvestigationConfig(
            max_retries=0,
            retry_overrides=ReasoningRetryOverrides(update_hypotheses=1),
        ),
        InvestigationDependencies(
            extract_facts=extract,
            update_hypotheses=hypotheses,
            identify_gap=gaps,
            finalize_root_cause=final,
            find_evidence=EvidenceFinderAgent(
                tool_model,
                code_inspector=inspector,
            ),
        ),
    )


@pytest.mark.anyio
async def test_complete_loop_extracts_last_evidence_before_finalizing():
    extract = StructuredModel(
        responses=[
            {
                "facts": [
                    {
                        "statement": "The absence assertion failed.",
                        "evidence_aliases": ["E1"],
                    }
                ]
            },
            {
                "facts": [
                    {
                        "statement": "The test asserts absence for a required control.",
                        "evidence_aliases": ["E2"],
                    }
                ]
            },
        ]
    )
    hypotheses = StructuredModel(responses=[hypothesis(), hypothesis(True)])
    gaps = StructuredModel(responses=[gap(), gap(True)])
    final = StructuredModel(responses=[conclusion(True)])
    tool_model = ToolModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "inspect-code",
                            "name": "inspect_code",
                            "args": {
                                "evidence_request": {
                                    "target": "repository",
                                    "objective": "Read the assertion and required behavior",
                                    "preferred_types": [],
                                }
                            },
                        }
                    ],
                ),
                AIMessage(content="No follow-up is necessary."),
            ]
        )
    )
    inspector = MagicMock(spec=CodeInspectorAgent)
    inspector.get_capability.side_effect = lambda context: (
        CodeInspectorAgent.get_capability(None, context)
    )
    found = observation("The test asserts absence for a required control.")
    inspector.run_async = AsyncMock(
        return_value=EvidenceResponse(
            status="success",
            new_evidence_list=[found],
        )
    )
    code_context = CodeInspectorContext(
        target_organization="org",
        target_project="project",
        repo_path="repository",
        branch="release",
    )
    config, dependencies = configuration(
        extract,
        hypotheses,
        gaps,
        final,
        tool_model,
        inspector,
    )
    context = make_graph_context(
        finder=dependencies.find_evidence,
        code_inspector=code_context,
        evidence_turn_budget=1,
    )
    graph = build_graph(config, dependencies)
    inspector.run_async.assert_not_awaited()
    seed = initial_state()
    before = seed.model_dump(mode="json")
    result = GraphState.model_validate(
        await graph.ainvoke(
            seed,
            context=context,
            config={"recursion_limit": 100, "tags": ["configured-graph"]},
        )
    )

    assert result.result.type is RootCauseType.TEST_SCRIPT_BUG
    assert result.stop_reason == "budget_reached"
    assert result.investigating_gap_id is None
    assert result.pending_evidence_ids == []
    assert len(result.facts) == 2
    assert len(result.inspection_attempts) == 1
    assert result.inspection_attempts[0].executed is True
    assert result.evidences[str(found.id)].alias == "E2"
    assert next(iter(result.gaps.values())).status == "resolved"
    assert {item.alias for item in result.result.evidence_list} == {"E1", "E2"}
    calls = [len(item.requests) for item in (extract, hypotheses, gaps, final)]
    assert calls == [2, 2, 2, 1]
    assert "configured-graph" in final.requests[0][1]["tags"]
    assert (
        inspector.run_async.await_args.kwargs["context"]
        is context.inspection.code_inspector
    )
    final_payload = json.loads(final.requests[0][0][1].content)
    assert len(final_payload["facts"]) == 2
    assert final_payload["gaps"][0]["status"] == "resolved"
    assert seed.model_dump(mode="json") == before


@pytest.mark.anyio
@pytest.mark.parametrize(
    "budget,questions,expected_stop",
    [
        (5, {"gaps": []}, "exhausted"),
        (0, gap(), "budget_reached"),
    ],
)
async def test_direct_finalization_does_not_invoke_inspectors(
    budget,
    questions,
    expected_stop,
):
    extract = StructuredModel(
        responses=[
            {
                "facts": [
                    {
                        "statement": "The absence assertion failed.",
                        "evidence_aliases": ["E1"],
                    }
                ]
            }
        ]
    )
    hypotheses = StructuredModel(responses=[hypothesis()])
    gaps = StructuredModel(responses=[questions])
    final = StructuredModel(responses=[conclusion()])
    tool_model = ToolModel(messages=iter([]))
    config, dependencies = configuration(
        extract,
        hypotheses,
        gaps,
        final,
        tool_model,
    )
    graph = build_graph(config, dependencies)
    result = GraphState.model_validate(
        await graph.ainvoke(
            initial_state(),
            context=make_graph_context(
                finder=dependencies.find_evidence,
                evidence_turn_budget=budget,
            ),
        )
    )

    assert result.result.type is RootCauseType.UNKNOWN
    assert result.stop_reason == expected_stop
    assert result.inspection_attempts == []
    assert len(final.requests) == 1


@pytest.mark.anyio
async def test_three_turn_budget_reassesses_and_extracts_every_turn():
    """Count complete cycles while preserving newly discovered leads."""
    extract = StructuredModel(
        responses=[
            {
                "facts": [
                    {
                        "statement": f"Observed detail {index}",
                        "evidence_aliases": [f"E{index}"],
                    }
                ]
            }
            for index in range(1, 5)
        ]
    )
    hypotheses = StructuredModel(
        responses=[
            hypothesis(),
            hypothesis(True),
            hypothesis(True),
            hypothesis(True),
        ]
    )
    gaps = StructuredModel(responses=[gap() for _ in range(4)])
    final = StructuredModel(responses=[conclusion()])
    decisions = []
    for index in range(3):
        decisions.extend(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"inspect-{index}",
                            "name": "inspect_code",
                            "args": {
                                "evidence_request": {
                                    "target": "repository",
                                    "objective": (
                                        f"Investigate newly identified detail {index}"
                                    ),
                                    "preferred_types": [],
                                },
                                **(
                                    {
                                        "recheck_reason": "Follow the new observation."
                                    }
                                    if index
                                    else {}
                                ),
                            },
                        }
                    ],
                ),
                AIMessage(content="Reassess the collected findings."),
            ]
        )
    inspector = MagicMock(spec=CodeInspectorAgent)
    inspector.get_capability.side_effect = lambda context: (
        CodeInspectorAgent.get_capability(None, context)
    )
    inspector.run_async = AsyncMock(
        side_effect=[
            EvidenceResponse(
                status="partial",
                new_evidence_list=[observation(f"Lead {index}")],
            )
            for index in range(3)
        ]
    )
    code_context = CodeInspectorContext(
        target_organization="org",
        target_project="project",
        repo_path="repository",
        branch="release",
    )
    config, dependencies = configuration(
        extract,
        hypotheses,
        gaps,
        final,
        ToolModel(messages=iter(decisions)),
        inspector,
    )
    graph = build_graph(config, dependencies)
    result = GraphState.model_validate(
        await graph.ainvoke(
            initial_state(),
            context=make_graph_context(
                finder=dependencies.find_evidence,
                code_inspector=code_context,
                evidence_turn_budget=3,
            ),
        )
    )
    assert len(result.evidence_turns) == 3
    assert inspector.run_async.await_count == 3
    assert len(extract.requests) == len(gaps.requests) == 4
    assert len(result.facts) == 4
    assert result.pending_evidence_ids == []
    assert result.stop_reason == "budget_reached"


def test_builder_creates_fresh_graphs_without_invoking_models():
    models = [StructuredModel(responses=[]) for _ in range(4)]
    settings = configuration(*models, ToolModel(messages=iter([])))
    first = build_graph(*settings)
    second = build_graph(*settings)

    assert first is not second
    assert all(model.requests == [] for model in models)
    assert all(len(model.schemas) == 2 for model in models)
    assert set(first.get_graph().nodes) == {
        "__start__",
        "extract_facts",
        "update_hypotheses",
        "identify_gap",
        "find_evidence",
        "finalize_root_cause",
        "__end__",
    }


@pytest.mark.anyio
async def test_wrong_finder_context_fails_before_reasoning_calls():
    extract = StructuredModel(responses=[])
    hypotheses = StructuredModel(responses=[])
    gaps = StructuredModel(responses=[])
    final = StructuredModel(responses=[])
    config, dependencies = configuration(
        extract,
        hypotheses,
        gaps,
        final,
        ToolModel(messages=iter([])),
    )
    other = EvidenceFinderAgent(ToolModel(messages=iter([])))
    graph = build_graph(config, dependencies)
    with pytest.raises(ValueError, match="another finder"):
        await graph.ainvoke(
            initial_state(),
            context=make_graph_context(finder=other),
        )
    assert not any(
        model.requests for model in (extract, hypotheses, gaps, final)
    )
