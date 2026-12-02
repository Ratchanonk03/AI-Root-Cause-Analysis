"""Validate the graph boundary around evidence investigation."""

from typing import Any, Self
from unittest.mock import AsyncMock, MagicMock

import pytest
from evidence_turn_helpers import make_turn
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import (
    GenericFakeChatModel,
)
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import ValidationError

from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.sources.log_source import LogSource
from data_models.root_cause.reasoning import FactItem, GapItem, HypothesisItem
from graphs.nodes import FindEvidenceNode
from graphs.schemas import GraphContext, GraphState, Input, InspectionAttempt
from llms.agents.code_inspector.agent import CodeInspectorAgent
from llms.agents.code_inspector.schemas import CodeInspectorContext
from llms.agents.evidence_finder import (
    EvidenceFinderAgent,
    EvidenceFinderContext,
    EvidenceFinderOutput,
)
from llms.contracts import EvidenceResponse


def evidence(content: str, alias: str | None = None) -> EvidenceItem:
    """Build deterministic report evidence for node tests.

    Args:
        content (str): Exact observed content.
        alias (str | None, optional): Registered citation. Defaults to None.

    Returns:
        EvidenceItem: Report evidence with a stable identity.
    """
    return EvidenceItem(
        source=LogSource(source_type="log", module_run_id="module-1"),
        evidence_type="log_message",
        content=content,
        alias=alias,
    )


def attempt(**changes: Any) -> InspectionAttempt:
    """Build an executed code inspection with overridable details.

    Args:
        **changes (Any): Fields replacing the default invocation details.

    Returns:
        InspectionAttempt: Validated inspection audit record.
    """
    return InspectionAttempt.model_validate(
        {
            "id": "new-attempt",
            "gap_id": "gap-1",
            "inspector": "code",
            "executed": True,
            "outcome": "success",
            "input": {
                "evidence_request": {
                    "target": "repository",
                    "objective": "Read the assertion implementation",
                    "preferred_types": [],
                }
            },
            "output": EvidenceResponse(status="success"),
            **changes,
        }
    )


def findings() -> EvidenceFinderOutput:
    """Provide a new observation with its actual inspector response.

    Returns:
        EvidenceFinderOutput: One evidence item and its producing attempt.
    """
    item = evidence("The assertion checks that the control is absent.")
    record = attempt(
        output=EvidenceResponse(
            status="success",
            new_evidence_list=[item],
        )
    )
    return EvidenceFinderOutput(
        evidences={str(item.id): item},
        inspection_attempts=[record],
        evidence_turn=make_turn([record], "new-turn"),
    )


@pytest.fixture
def state() -> GraphState:
    """Provide an eligible selected gap and mixed executed history.

    Returns:
        GraphState: Valid graph state without pending evidence.
    """
    item = evidence("The report records a failed assertion.", alias="E4")
    fact = FactItem(
        id="fact-1",
        statement="The assertion failed.",
        evidence_ids=[item.id],
    )
    gap = GapItem(
        id="gap-1",
        question="What does this assertion check?",
        impact="Identify the script expectation.",
        rank=1,
        status="open",
        related_fact_ids=[fact.id],
    )
    other = GapItem(
        id="gap-2",
        question="Was the environment healthy?",
        impact="Assess another explanation.",
        rank=2,
        status="open",
    )
    linked = HypothesisItem(
        id="linked",
        claim="The script may be outdated.",
        root_cause_type="TEST_SCRIPT_BUG",
        status="possible",
        gap_ids=[gap.id],
    )
    unrelated = HypothesisItem(
        id="unrelated",
        claim="The environment may be unhealthy.",
        root_cause_type="ENVIRONMENT",
        status="possible",
        gap_ids=[other.id],
    )
    result = GraphState(
        input=Input(report_id="report", testcase_run_id="run"),
        evidences={str(item.id): item},
        facts={fact.id: fact},
        gaps={item.id: item for item in (gap, other)},
        hypotheses={item.id: item for item in (linked, unrelated)},
        investigating_gap_id=gap.id,
        inspection_attempts=[
            attempt(
                id="executed-error",
                outcome="error",
                output=None,
                error="Earlier search failed.",
            ),
            attempt(
                id="preparation-error",
                executed=False,
                outcome="error",
                output=None,
                error="Earlier preparation failed.",
            ),
        ],
    )

    result.evidence_turns = [make_turn(result.inspection_attempts)]
    return result


@pytest.fixture
def agent() -> EvidenceFinderAgent:
    """Use real capability generation with mocked investigation execution.

    Returns:
        EvidenceFinderAgent: Agent whose run_async is controlled by tests.
    """
    agent = EvidenceFinderAgent(
        MagicMock(spec=BaseChatModel),
        code_inspector=object.__new__(CodeInspectorAgent),
    )
    agent.run_async = AsyncMock(return_value=findings())
    return agent


@pytest.fixture
def runtime(agent) -> Runtime[GraphContext]:
    """Generate consistent capabilities from the actual execution context.

    Args:
        agent (EvidenceFinderAgent): Registered code inspector.

    Returns:
        Runtime[GraphContext]: Context with four slots and one configured tool.
    """
    code_context = CodeInspectorContext(
        target_organization="org",
        target_project="project",
        repo_path="repository",
        branch="release",
    )
    finder_context = EvidenceFinderContext(
        code_inspector=code_context,
        remaining_turns=4,
    )
    return Runtime(
        context=GraphContext(
            inspection=agent.prepare_context(finder_context),
            evidence_turn_budget=4,
        )
    )


@pytest.mark.anyio
@pytest.mark.parametrize("stopped", [False, True])
async def test_no_selection_or_stopped_state_skips_agent(
    state,
    agent,
    runtime,
    stopped,
):
    state.investigating_gap_id = None
    if stopped:
        state.stop_reason = "exhausted"

    assert await FindEvidenceNode(agent)(state, {}, runtime) == {}
    agent.run_async.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("invalid", ["blocked", "dependency", "missing"])
async def test_invalid_selection_fails_before_inspection(
    state,
    agent,
    runtime,
    invalid,
):
    if invalid == "blocked":
        state.gaps["gap-1"].status = "blocked"
        state.gaps["gap-1"].rank = None
        state.gaps["gap-1"].blocked_reason = "Missing scope."
    elif invalid == "dependency":
        state.gaps["gap-1"].depends_on_gap_ids = ["gap-2"]
    else:
        state.investigating_gap_id = "missing"

    with pytest.raises(ValidationError):
        await FindEvidenceNode(agent)(state, {}, runtime)
    agent.run_async.assert_not_awaited()


@pytest.mark.anyio
async def test_pending_evidence_must_be_extracted(state, agent, runtime):
    state.pending_evidence_ids = [next(iter(state.evidences.values())).id]
    with pytest.raises(ValueError, match="Extract pending evidence"):
        await FindEvidenceNode(agent)(state, {}, runtime)
    agent.run_async.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("budget", [0, 1])
async def test_used_or_zero_budget_stops_without_agent(
    state,
    agent,
    runtime,
    budget,
):
    runtime = Runtime(
        context=runtime.context.model_copy(
            update={"evidence_turn_budget": budget},
        )
    )
    before = state.model_dump(mode="json")
    update = await FindEvidenceNode(agent)(state, {}, runtime)

    assert update == {
        "stop_reason": "budget_reached",
        "investigating_gap_id": None,
    }
    assert state.model_dump(mode="json") == before
    agent.run_async.assert_not_awaited()


@pytest.mark.anyio
async def test_prepares_input_and_counts_only_executed_history(
    state,
    agent,
    runtime,
):
    before = state.model_dump(mode="json")
    config = {"tags": ["find-evidence"], "run_name": "test"}
    update = await FindEvidenceNode(agent)(state, config, runtime)
    call = agent.run_async.await_args.kwargs

    assert call["config"] is config
    assert call["context"].remaining_turns == 3
    assert (
        call["context"].code_inspector
        is runtime.context.inspection.code_inspector
    )
    assert call["input"].gap == state.gaps["gap-1"]
    assert set(call["input"].hypotheses) == {"linked"}
    assert call["input"].facts == state.facts
    assert call["input"].evidences == state.evidences
    assert call["input"].inspection_attempts == state.inspection_attempts
    assert set(update) == {
        "azure_dev_ops_audits",
        "evidences",
        "pending_evidence_ids",
        "inspection_attempts",
        "evidence_turns",
    }
    assert len(update["pending_evidence_ids"]) == 1
    assert next(iter(update["evidences"].values())).alias is None
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_last_slot_returns_evidence_before_stopping(
    state,
    agent,
    runtime,
):
    runtime = Runtime(
        context=runtime.context.model_copy(
            update={"evidence_turn_budget": 2},
        )
    )
    update = await FindEvidenceNode(agent)(state, {}, runtime)
    context = agent.run_async.await_args.kwargs["context"]
    assert context.remaining_turns == 1
    assert update["pending_evidence_ids"]
    assert "stop_reason" not in update
    assert "investigating_gap_id" not in update


@pytest.mark.anyio
async def test_no_available_inspector_fails_clearly(state, agent, runtime):
    runtime = Runtime(
        context=GraphContext(
            inspection=agent.prepare_context(
                EvidenceFinderContext(remaining_turns=4),
            ),
            evidence_turn_budget=4,
        ),
    )
    with pytest.raises(ValueError, match="no available inspectors"):
        await FindEvidenceNode(agent)(state, {}, runtime)
    agent.run_async.assert_not_awaited()


@pytest.mark.anyio
async def test_known_evidence_is_not_queued_again(state, agent, runtime):
    known = next(iter(state.evidences.values()))
    agent.run_async.return_value = EvidenceFinderOutput(
        evidences=state.evidences,
        inspection_attempts=[
            attempt(
                output=EvidenceResponse(
                    status="success",
                    new_evidence_list=[known],
                )
            )
        ],
    )
    agent.run_async.return_value.evidence_turn = make_turn(
        agent.run_async.return_value.inspection_attempts,
        "new-turn",
    )
    update = await FindEvidenceNode(agent)(state, {}, runtime)
    assert update["pending_evidence_ids"] == []
    assert update["inspection_attempts"]


@pytest.mark.anyio
async def test_error_attempt_without_evidence_is_retained(
    state,
    agent,
    runtime,
):
    agent.run_async.return_value = EvidenceFinderOutput(
        inspection_attempts=[
            attempt(
                executed=False,
                outcome="error",
                output=None,
                error="Repeated request requires a recheck reason.",
            )
        ],
    )
    agent.run_async.return_value.evidence_turn = make_turn(
        agent.run_async.return_value.inspection_attempts,
        "new-turn",
    )
    update = await FindEvidenceNode(agent)(state, {}, runtime)
    assert update["evidences"] == {}
    assert update["pending_evidence_ids"] == []
    assert update["inspection_attempts"][0].executed is False


@pytest.mark.anyio
@pytest.mark.parametrize(
    "invalid",
    [
        "key",
        "duplicate_attempt",
        "old_attempt",
        "other_gap",
        "other_inspector",
        "unknown_input",
        "unknown_output",
        "unreported_evidence",
        "overspend",
        "empty",
        "known_only",
        "schema",
    ],
)
async def test_invalid_output_is_rejected_without_mutating_state(
    state,
    agent,
    runtime,
    invalid,
):
    output = findings()
    record = output.inspection_attempts[0]
    item = next(iter(output.evidences.values()))
    if invalid == "key":
        output.evidences = {"wrong": item}
    elif invalid == "duplicate_attempt":
        output.inspection_attempts.append(record)
    elif invalid == "old_attempt":
        record.id = "executed-error"
    elif invalid == "other_gap":
        record.gap_id = "gap-2"
    elif invalid == "other_inspector":
        output.inspection_attempts = [
            attempt(
                inspector="report",
                input={
                    "evidence_request": {
                        "target": "module",
                        "objective": "Find details",
                        "preferred_types": [],
                    }
                },
                output=record.output,
            )
        ]
    elif invalid == "unknown_input":
        record.input.existing_evidence_list = [evidence("Unknown input")]
    elif invalid == "unknown_output":
        record.output.new_evidence_list.append(evidence("Unknown output"))
    elif invalid == "unreported_evidence":
        record.output.new_evidence_list = []
    elif invalid == "overspend":
        output.inspection_attempts = [attempt(id=f"new-{i}") for i in range(4)]
        output.evidences = {}
    elif invalid == "empty":
        output = EvidenceFinderOutput()
    elif invalid == "known_only":
        output = EvidenceFinderOutput(evidences=state.evidences)
    elif invalid == "schema":
        output = {"evidences": "invalid"}
    agent.run_async.return_value = output
    before = state.model_dump(mode="json")

    with pytest.raises(ValueError):
        await FindEvidenceNode(agent)(state, {}, runtime)
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_agent_receives_detached_reasoning_snapshot(
    state,
    agent,
    runtime,
):
    before = state.model_dump(mode="json")

    async def mutate(input, **kwargs):
        input.gap.question = "Changed question"
        input.facts["fact-1"].statement = "Changed fact"
        next(iter(input.evidences.values())).content = "Changed evidence"
        return findings()

    agent.run_async.side_effect = mutate
    await FindEvidenceNode(agent)(state, {}, runtime)
    assert state.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_agent_exception_propagates_without_replay(
    state,
    agent,
    runtime,
):
    failure = RuntimeError("Agent failed")
    agent.run_async.side_effect = failure
    with pytest.raises(RuntimeError) as caught:
        await FindEvidenceNode(agent)(state, {}, runtime)
    assert caught.value is failure
    agent.run_async.assert_awaited_once()


@pytest.mark.anyio
async def test_compiled_graph_registers_aliases_and_pending_ids(
    state,
    agent,
    runtime,
):
    before = state.model_dump(mode="json")
    builder = StateGraph(GraphState, context_schema=GraphContext)
    builder.add_node("find_evidence", FindEvidenceNode(agent))
    builder.add_edge(START, "find_evidence")
    builder.add_edge("find_evidence", END)
    result = GraphState.model_validate(
        await builder.compile().ainvoke(state, context=runtime.context)
    )

    new = result.evidences[str(result.pending_evidence_ids[0])]
    assert new.alias == "E5"
    assert len(result.inspection_attempts) == 3
    assert result.inspection_attempts[-1].gap_id == "gap-1"
    assert result.investigating_gap_id == state.investigating_gap_id
    assert result.facts == state.facts
    assert result.hypotheses == state.hypotheses
    assert result.gaps == state.gaps
    assert state.model_dump(mode="json") == before


class ScriptedModel(GenericFakeChatModel):
    """Allow real agent orchestration with scripted native tool calls."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> Self:
        """Return the scripted tool-calling model.

        Args:
            tools (Any): Available inspector tools.
            **kwargs (Any): Tool binding settings.

        Returns:
            Self: This model.
        """
        return self


@pytest.mark.anyio
async def test_compiled_graph_uses_real_agent_and_mocked_inspector(
    state,
    runtime,
):
    inspector = MagicMock(spec=CodeInspectorAgent)
    inspector.get_capability.side_effect = lambda context: (
        CodeInspectorAgent.get_capability(None, context)
    )
    item = evidence("The implementation contains an absence assertion.")
    inspector.run_async = AsyncMock(
        return_value=EvidenceResponse(
            status="success",
            new_evidence_list=[item],
        )
    )
    model = ScriptedModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "inspect-1",
                            "name": "inspect_code",
                            "args": {
                                "evidence_request": {
                                    "target": "repository",
                                    "objective": "Read the current control implementation",
                                    "preferred_types": [],
                                },
                                "recheck_reason": "The new report evidence identifies scope.",
                            },
                        }
                    ],
                ),
                AIMessage(content="No follow-up is necessary."),
            ]
        )
    )
    agent = EvidenceFinderAgent(model, code_inspector=inspector)
    context = GraphContext(
        inspection=agent.prepare_context(
            EvidenceFinderContext(
                code_inspector=runtime.context.inspection.code_inspector,
                remaining_turns=2,
            )
        ),
        evidence_turn_budget=2,
    )
    builder = StateGraph(GraphState, context_schema=GraphContext)
    builder.add_node("find_evidence", FindEvidenceNode(agent))
    builder.add_edge(START, "find_evidence")
    builder.add_edge("find_evidence", END)

    result = GraphState.model_validate(
        await builder.compile().ainvoke(state, context=context)
    )

    inspector.run_async.assert_awaited_once()
    assert result.evidences[str(item.id)].alias == "E5"
    assert result.pending_evidence_ids == [item.id]
    assert result.stop_reason is None
    assert result.inspection_attempts[-1].executed is True
