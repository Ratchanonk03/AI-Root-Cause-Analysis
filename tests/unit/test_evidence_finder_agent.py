"""Exercise real agent orchestration with scripted models and inspectors."""

import asyncio
import json
from typing import Any, Self
from unittest.mock import AsyncMock, MagicMock

import pytest
from azure_dev_ops_helpers import make_context as _make_devops_context
from langchain_core.language_models.fake_chat_models import (
    GenericFakeChatModel,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import NodeCancelledError
from pydantic import Field, ValidationError
from test_inspector_model_call_limit import (
    make_agent as make_bounded_inspector,
)

from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.sources.git_repo_source import GitRepoSource
from data_models.evidence.sources.log_source import LogSource
from data_models.root_cause.reasoning import (
    FactItem,
    GapItem,
    HypothesisItem,
    ReasonItem,
)
from graphs.schemas.inspection_attempt import InspectionAttempt
from llms.agents.azure_dev_ops_inspector.agent import (
    AzureDevOpsInspectorAgent,
)
from llms.agents.code_inspector.agent import CodeInspectorAgent
from llms.agents.code_inspector.schemas import CodeInspectorContext
from llms.agents.evidence_finder import (
    EvidenceFinderAgent,
    EvidenceFinderContext,
    EvidenceFinderInput,
    EvidenceFinderOutput,
)
from llms.agents.image_inspector.agent import ImageInspectorAgent
from llms.agents.image_inspector.schemas import ImageInspectorContext
from llms.agents.report_inspector.agent import ReportInspectorAgent
from llms.agents.report_inspector.schemas import ReportInspectorContext
from llms.contracts import EvidenceResponse, InspectorInput
from parser.models.test_report import TestReport as ReportModel
from resources.report_resources import ReportResources


class ScriptedModel(GenericFakeChatModel):
    """Record requests while exercising the installed create_agent loop."""

    requests: list[Any] = Field(default_factory=list)
    bound_tools: list[Any] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> Self:
        """Record real tool definitions and return the scripted model.

        Args:
            tools (Any): Tools exposed by the agent.
            **kwargs (Any): Tool binding settings.

        Returns:
            Self: This scripted chat model.
        """
        self.bound_tools = list(tools)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.requests.append(list(messages))
        return super()._generate(
            messages,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )


def observation(content: str, *, alias: str | None = None) -> EvidenceItem:
    """Build a source-backed observation with a deterministic identity.

    Args:
        content (str): Exact evidence content.
        alias (str | None, optional): Existing citation. Defaults to None.

    Returns:
        EvidenceItem: Report evidence for a mocked inspection.
    """
    return EvidenceItem(
        source=LogSource(source_type="log", module_run_id="module-1"),
        evidence_type="log_message",
        content=content,
        alias=alias,
    )


def tool_call(name: str, *, objective: str = "Inspect the target", **extra):
    """Build a model-proposed call with the inspector-specific argument shape.

    Args:
        name (str): Inspector name.
        objective (str, optional): Missing information to inspect.
            Defaults to "Inspect the target".
        **extra (Any): Additional tool arguments.

    Returns:
        dict: A native tool call with a unique request identifier.
    """
    arguments = (
        {
            "evidence_request": {
                "target": "repository",
                "objective": objective,
                "preferred_types": [],
            }
        }
        if name == "code"
        else {
            "evidence_request": {
                "target": "module-1",
                "objective": objective,
                "preferred_types": [],
            },
        }
    )
    return {
        "id": f"call-{name}-{objective}",
        "name": f"inspect_{name}",
        "args": {**arguments, **extra},
    }


def model_with(*calls: list[dict]) -> ScriptedModel:
    """Build a scripted conversation followed by a final response.

    Args:
        *calls (list[dict]): Tool batches for successive model turns.

    Returns:
        ScriptedModel: Model exercising actual agent tool execution.
    """
    return ScriptedModel(
        messages=iter(
            [
                *(AIMessage(content="", tool_calls=batch) for batch in calls),
                AIMessage(
                    content="The inspection findings address the question."
                ),
            ]
        )
    )


@pytest.fixture
def investigation() -> EvidenceFinderInput:
    """Provide known facts and two competing hypotheses for one gap.

    Returns:
        EvidenceFinderInput: Valid investigation snapshot.
    """
    evidence = observation(
        "Raw known content stays out of the prompt",
        alias="E8",
    )
    fact = FactItem(
        id="fact-1",
        statement="The absence assertion failed.",
        evidence_ids=[evidence.id],
    )
    gap = GapItem(
        id="gap-1",
        question="What behavior is expected for this control?",
        impact="Distinguish application and script defects.",
        status="open",
        rank=1,
        related_fact_ids=[fact.id],
    )
    first = HypothesisItem(
        id="script",
        claim="The test expectation may be outdated.",
        root_cause_type="TEST_SCRIPT_BUG",
        status="possible",
        gap_ids=[gap.id],
        reasons=[
            ReasonItem(
                explanation="The absence assertion failed.",
                fact_ids=[fact.id],
                stance="supports",
            )
        ],
    )
    second = HypothesisItem(
        id="unrelated",
        claim="A different component may be unavailable.",
        root_cause_type="ENVIRONMENT",
        status="possible",
    )
    return EvidenceFinderInput(
        gap=gap,
        facts={fact.id: fact},
        hypotheses={item.id: item for item in (first, second)},
        evidences={str(evidence.id): evidence},
        inspection_attempts=[],
    )


@pytest.fixture
def contexts() -> dict:
    """Provide the real typed contexts without connecting to external services.

    Returns:
        dict: Execution contexts keyed by inspector name.
    """
    report = ReportModel()
    report.name = "report-1"
    return {
        "report": ReportInspectorContext(
            resource=ReportResources(
                report=report,
            ),
            test_case_name="case",
            test_case_id="case-id",
            test_case_run_id="case-run",
            failure_context={},
        ),
        "image": ImageInspectorContext(
            lookup_path="screenshots",
            report_name="report-1",
            test_case_name="case",
            test_case_id="case-id",
            test_case_run_id="case-run",
            failure_context={},
        ),
        "code": CodeInspectorContext(
            target_organization="org",
            target_project="project",
            repo_path="repository",
            branch="release",
        ),
        "azure_dev_ops": _make_devops_context(
            organization="org",
            project="project",
            area_path="project/app",
            target_version="6.1.x",
        ),
    }


@pytest.fixture
def inspectors() -> dict:
    """Mock execution while using the real get_capability implementations.

    Returns:
        dict: Reusable inspector mocks keyed by name.
    """
    result = {}
    for name, cls in (
        ("report", ReportInspectorAgent),
        ("image", ImageInspectorAgent),
        ("code", CodeInspectorAgent),
        ("azure_dev_ops", AzureDevOpsInspectorAgent),
    ):
        inspector = MagicMock(spec=cls)
        inspector.get_capability.side_effect = lambda context, cls=cls: (
            cls.get_capability(None, context)
        )
        inspector.run_async = AsyncMock(
            return_value=EvidenceResponse(
                status="success",
                new_evidence_list=[observation(name)],
            )
        )
        result[name] = inspector
    return result


def finder(model, inspectors, contexts, *names, budget=4, **settings):
    """Configure a finder and matching contexts for selected inspectors.

    Args:
        model (ScriptedModel): Scripted tool-calling model.
        inspectors (dict): Reusable inspector mocks.
        contexts (dict): Typed execution contexts.
        *names (str): Inspectors to register.
        budget (int, optional): Remaining executions. Defaults to 4.
        **settings (Any): Additional agent constructor settings.

    Returns:
        tuple: Configured agent and its execution context.
    """
    return (
        EvidenceFinderAgent(
            model,
            **{f"{name}_inspector": inspectors[name] for name in names},
            **settings,
        ),
        EvidenceFinderContext(
            **{f"{name}_inspector": contexts[name] for name in names},
            remaining_turns=budget,
        ),
    )


@pytest.mark.parametrize("limit", [0, -1, True, False, 1.5, "6", None])
def test_constructor_rejects_invalid_model_limits(limit):
    with pytest.raises(ValueError, match="positive integer"):
        EvidenceFinderAgent(model_with(), max_model_calls=limit)


@pytest.mark.anyio
async def test_follow_up_shares_six_calls_and_resets_next_turn(
    investigation,
    inspectors,
    contexts,
):
    """Exercise real nested agents with a four-call initial inspection."""
    graph, inspector_model, _ = make_bounded_inspector(
        6,
        finish_after_lookups=3,
    )

    async def inspect(input, context, config):
        result = await graph.ainvoke(
            {
                "messages": [
                    HumanMessage(content=input.evidence_request.objective)
                ],
            },
            config=config,
        )
        return result["structured_response"]

    inspectors["code"].run_async.side_effect = inspect
    inspectors["code"].max_model_calls = 6
    initial = [tool_call("code", objective="Read the assertion")]
    follow_up = [
        tool_call(
            "code",
            objective="Verify the newly identified assertion behavior",
            recheck_reason="The first inspection identified the assertion.",
        )
    ]
    model = model_with(initial, follow_up, initial, follow_up)
    agent, context = finder(model, inspectors, contexts, "code", budget=3)

    for turn in range(2):
        result = await agent.run_async(investigation, context)
        assert len(result.inspection_attempts) == 2
        assert all(item.executed for item in result.inspection_attempts)
        assert len(inspector_model.requests) == 6 * (turn + 1)
        assert len(model.requests) == 2 * (turn + 1)
        first_final = inspector_model.requests[6 * turn + 3][0]
        follow_up_final = inspector_model.requests[6 * turn + 5][0]
        assert first_final == ["lookup", "EvidenceResponse"]
        assert follow_up_final == ["EvidenceResponse"]


@pytest.mark.anyio
async def test_rewording_without_new_evidence_cannot_repeat_search(
    investigation,
    inspectors,
    contexts,
):
    """A reason alone cannot turn an exhausted search into a new lead."""
    inspectors["code"].run_async.return_value = EvidenceResponse(
        status="exhausted",
    )
    model = model_with(
        [tool_call("code")],
        [
            tool_call(
                "code",
                objective="Reword the same investigation",
                recheck_reason="Try another wording.",
            )
        ],
    )
    agent, context = finder(model, inspectors, contexts, "code")
    result = await agent.run_async(investigation, context)
    inspectors["code"].run_async.assert_awaited_once()
    assert [item.executed for item in result.inspection_attempts] == [
        True,
        False,
    ]
    assert "new evidence" in result.inspection_attempts[-1].error


@pytest.mark.anyio
async def test_parallel_inspectors_each_get_six_shared_calls(
    investigation,
    inspectors,
    contexts,
):
    """Give independent inspectors their own allowances within one turn."""
    graph, inspector_model, _ = make_bounded_inspector(
        6,
        finish_after_lookups=3,
    )

    async def inspect(input, context, config):
        objective = (
            input.evidence_request.objective
            if hasattr(input, "objective")
            else input.evidence_request.objective
        )
        result = await graph.ainvoke(
            {
                "messages": [HumanMessage(content=objective)],
            },
            config=config,
        )
        return result["structured_response"]

    for name in ("report", "code"):
        inspectors[name].run_async.side_effect = inspect
        inspectors[name].max_model_calls = 6
    model = model_with(
        [tool_call(name) for name in ("report", "code")],
        [
            tool_call(
                name,
                objective="Follow the newly collected observation",
                recheck_reason="Verify the identified assertion behavior.",
            )
            for name in ("report", "code")
        ],
    )
    agent, context = finder(
        model,
        inspectors,
        contexts,
        "report",
        "code",
        budget=1,
    )
    result = await agent.run_async(investigation, context)
    assert len(inspector_model.requests) == 12
    assert len(result.inspection_attempts) == 4
    assert all(item.executed for item in result.inspection_attempts)
    assert inspectors["report"].run_async.await_count == 2
    assert inspectors["code"].run_async.await_count == 2
    assert len(model.requests) == 2


@pytest.mark.anyio
async def test_context_is_required(investigation):
    with pytest.raises(ValueError, match="Context is required"):
        await EvidenceFinderAgent(model_with()).run_async(investigation)


def test_context_for_unregistered_inspector_is_rejected(contexts):
    agent = EvidenceFinderAgent(model_with())
    context = EvidenceFinderContext(
        code_inspector=contexts["code"],
        remaining_turns=1,
    )
    with pytest.raises(ValueError, match="unregistered code"):
        agent.get_capabilities(context)


def test_missing_inspector_context_reports_unavailable(inspectors):
    agent = EvidenceFinderAgent(
        model_with(),
        code_inspector=inspectors["code"],
    )
    capabilities = agent.get_capabilities(
        EvidenceFinderContext(remaining_turns=2),
    )
    assert len(capabilities) == 1
    assert capabilities[0].available is False


@pytest.mark.anyio
@pytest.mark.parametrize("budget,registered", [(0, True), (2, False)])
async def test_no_executable_work_skips_model(
    investigation,
    inspectors,
    contexts,
    budget,
    registered,
):
    model = model_with()
    names = ("code",) if registered else ()
    agent, context = finder(model, inspectors, contexts, *names, budget=budget)

    assert await agent.run_async(investigation, context) == (
        EvidenceFinderOutput()
    )
    assert model.requests == []


@pytest.mark.anyio
async def test_prompt_and_tool_scope_use_actual_configuration(
    investigation,
    inspectors,
    contexts,
):
    model = model_with([tool_call("code")])
    agent, context = finder(model, inspectors, contexts, "code")
    before = investigation.model_dump(mode="json")
    result = await agent.run_async(investigation, context)
    payload = json.loads(
        next(
            message.content
            for message in model.requests[0]
            if isinstance(message, HumanMessage)
        )
    )

    assert payload["gap"]["alias"] == "G1"
    assert payload["gap"]["question"] == investigation.gap.question
    assert payload["facts"][0]["evidence_aliases"] == ["E8"]
    assert [item["claim"] for item in payload["hypotheses"]] == [
        investigation.hypotheses["script"].claim,
    ]
    assert "content" not in payload["evidences"][0]
    assert "resource" not in payload
    assert payload["remaining_turns"] == 4
    assert "repository: repository" in model.bound_tools[0].description
    assert set(model.bound_tools[0].args) == {
        "evidence_request",
        "recheck_reason",
    }
    attempt = result.inspection_attempts[0]
    assert attempt.inspector == "code"
    assert attempt.gap_id == investigation.gap.id
    assert attempt.executed is True
    assert attempt.input.existing_evidence_list == list(
        investigation.evidences.values(),
    )
    assert (
        inspectors["code"].run_async.await_args.kwargs["context"]
        == (contexts["code"])
    )
    assert investigation.model_dump(mode="json") == before


@pytest.mark.anyio
async def test_follow_up_receives_earlier_evidence(
    investigation,
    inspectors,
    contexts,
):
    model = model_with(
        [tool_call("report")],
        [tool_call("code", objective="Inspect found target")],
    )
    agent, context = finder(model, inspectors, contexts, "report", "code")
    result = await agent.run_async(investigation, context)

    second_input = inspectors["code"].run_async.await_args.kwargs["input"]
    assert {item.content for item in second_input.existing_evidence_list} == {
        "Raw known content stays out of the prompt",
        "report",
    }
    assert any(isinstance(item, ToolMessage) for item in model.requests[1])
    assert [item.inspector for item in result.inspection_attempts] == [
        "report",
        "code",
    ]
    assert {item.content for item in result.evidences.values()} == {
        "report",
        "code",
    }


@pytest.mark.anyio
async def test_independent_inspections_execute_concurrently(
    investigation,
    inspectors,
    contexts,
):
    started = []
    both_started = asyncio.Event()

    async def inspect(**kwargs):
        started.append(kwargs["input"])
        if len(started) == 2:
            both_started.set()
        await both_started.wait()
        return EvidenceResponse(status="partial")

    inspectors["report"].run_async.side_effect = inspect
    inspectors["code"].run_async.side_effect = inspect
    model = model_with([tool_call("report"), tool_call("code")])
    agent, context = finder(
        model,
        inspectors,
        contexts,
        "report",
        "code",
        budget=2,
    )
    result = await asyncio.wait_for(
        agent.run_async(investigation, context),
        timeout=5,
    )

    assert len(started) == 2
    assert len(model.requests) == 2
    assert len(result.inspection_attempts) == 2
    assert all(
        item.outcome == "partial" for item in result.inspection_attempts
    )
    assert all(len(item.existing_evidence_list) == 1 for item in started)


@pytest.mark.anyio
async def test_one_turn_can_dispatch_multiple_independent_inspectors(
    investigation,
    inspectors,
    contexts,
):
    model = model_with(
        [
            tool_call("report"),
            tool_call("image"),
            tool_call("code"),
        ]
    )
    agent, context = finder(
        model,
        inspectors,
        contexts,
        "report",
        "image",
        "code",
        budget=1,
    )
    result = await agent.run_async(investigation, context)

    assert sum(item.run_async.await_count for item in inspectors.values()) == 3
    assert len(result.inspection_attempts) == 3
    assert len(model.requests) == 2

    assert result.evidence_turn.inspection_attempt_ids == [
        item.id for item in result.inspection_attempts
    ]


@pytest.mark.anyio
async def test_repeated_request_is_feedback_and_recheck_can_execute(
    investigation,
    inspectors,
    contexts,
):
    call = tool_call("code")
    model = model_with(
        [call],
        [call],
        [
            tool_call(
                "code",
                recheck_reason="The repository has been updated.",
            )
        ],
    )
    agent, context = finder(
        model, inspectors, contexts, "code", budget=3, max_model_calls=3
    )
    result = await agent.run_async(investigation, context)

    assert inspectors["code"].run_async.await_count == 2
    assert [item.executed for item in result.inspection_attempts] == [
        True,
        False,
        True,
    ]
    assert result.inspection_attempts[1].outcome == "error"
    assert "recheck_reason" in result.inspection_attempts[1].error
    assert result.inspection_attempts[2].recheck_reason == (
        "The repository has been updated."
    )
    assert len(result.evidences) == 1


@pytest.mark.anyio
async def test_request_history_prevents_replay(
    investigation,
    inspectors,
    contexts,
):
    investigation.inspection_attempts = [
        InspectionAttempt(
            id="prior",
            gap_id=investigation.gap.id,
            inspector="code",
            input={
                "evidence_request": {
                    "target": "repository",
                    "objective": "Inspect the target",
                    "preferred_types": [],
                }
            },
            executed=True,
            outcome="exhausted",
            output=EvidenceResponse(status="exhausted"),
        )
    ]
    model = model_with([tool_call("code")])
    agent, context = finder(model, inspectors, contexts, "code")
    result = await agent.run_async(investigation, context)

    inspectors["code"].run_async.assert_not_awaited()
    assert len(result.inspection_attempts) == 1
    assert result.inspection_attempts[0].executed is False


@pytest.mark.anyio
async def test_duplicate_parallel_requests_reserve_one_execution(
    investigation,
    inspectors,
    contexts,
):
    model = model_with(
        [
            tool_call("code"),
            {
                **tool_call("code"),
                "id": "duplicate-call",
            },
        ]
    )
    agent, context = finder(model, inspectors, contexts, "code", budget=2)
    result = await agent.run_async(investigation, context)

    inspectors["code"].run_async.assert_awaited_once()
    assert sum(item.executed for item in result.inspection_attempts) == 1
    assert len(result.inspection_attempts) == 2


@pytest.mark.anyio
async def test_inspector_failure_allows_another_source(
    investigation,
    inspectors,
    contexts,
):
    inspectors["report"].run_async.side_effect = RuntimeError("Report failed")
    model = model_with([tool_call("report")], [tool_call("code")])
    agent, context = finder(model, inspectors, contexts, "report", "code")
    result = await agent.run_async(investigation, context)

    failed, succeeded = result.inspection_attempts
    assert failed.executed is True
    assert failed.outcome == "error"
    assert failed.output is None
    assert "Report failed" in failed.error
    assert succeeded.outcome == "success"


@pytest.mark.anyio
async def test_model_limit_preserves_completed_inspections(
    investigation,
    inspectors,
    contexts,
):
    model = model_with([tool_call("code")])
    agent, context = finder(
        model,
        inspectors,
        contexts,
        "code",
        max_model_calls=1,
    )
    result = await agent.run_async(investigation, context)

    assert len(model.requests) == 1
    assert len(result.evidences) == 1
    assert len(result.inspection_attempts) == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    "invalid",
    [
        {
            "evidence_request": {
                "target": "repository",
                "objective": " ",
                "preferred_types": [],
            }
        },
        {
            "evidence_request": {
                "target": "repository",
                "objective": "Inspect target",
                "preferred_types": [],
            },
            "existing_evidence_list": [],
        },
        {
            "evidence_request": {
                "target": "repository",
                "objective": "Inspect target",
                "preferred_types": [],
            },
            "gap_id": "other-gap",
        },
    ],
)
async def test_invalid_tool_arguments_can_be_corrected(
    investigation,
    inspectors,
    contexts,
    invalid,
):
    invalid_call = {**tool_call("code"), "args": invalid}
    model = model_with([invalid_call], [tool_call("code")])
    agent, context = finder(model, inspectors, contexts, "code")
    result = await agent.run_async(investigation, context)

    inspectors["code"].run_async.assert_awaited_once()
    assert len(result.inspection_attempts) == 1
    feedback = [
        item for item in model.requests[1] if isinstance(item, ToolMessage)
    ]
    assert feedback[0].status == "error"


@pytest.mark.anyio
async def test_new_evidence_is_unaliased_and_repeats_are_not_returned(
    investigation,
    inspectors,
    contexts,
):
    known = next(iter(investigation.evidences.values())).model_copy(
        update={"alias": "E1"},
    )
    new = observation("New evidence", alias="E8")
    inspectors["code"].run_async.return_value = EvidenceResponse(
        status="success",
        new_evidence_list=[known, new, new],
    )
    model = model_with([tool_call("code")])
    agent, context = finder(model, inspectors, contexts, "code")
    result = await agent.run_async(investigation, context)

    assert list(result.evidences) == [str(new.id)]
    assert result.evidences[str(new.id)].alias is None
    recorded = result.inspection_attempts[0].output.new_evidence_list
    assert recorded[0].alias == "E1"
    assert next(iter(investigation.evidences.values())).alias == "E8"


@pytest.mark.anyio
async def test_conflicting_evidence_batch_is_not_partially_collected(
    investigation,
    inspectors,
    contexts,
):
    def code_evidence(branch):
        return EvidenceItem(
            source=GitRepoSource(
                repository_url="https://example.test/repo",
                file_path="a.py",
                commit_sha="abc123",
                branch=branch,
            ),
            evidence_type="file_content",
            content="same code",
        )

    original = code_evidence("release-1")
    conflict = code_evidence("release-2")
    assert original.id == conflict.id
    investigation.evidences[str(original.id)] = original
    inspectors["code"].run_async.return_value = EvidenceResponse(
        status="success",
        new_evidence_list=[observation("new"), conflict],
    )
    model = model_with([tool_call("code")])
    agent, context = finder(model, inspectors, contexts, "code")
    result = await agent.run_async(investigation, context)

    assert result.evidences == {}
    assert result.inspection_attempts[0].outcome == "error"
    assert "conflicts" in result.inspection_attempts[0].error


@pytest.mark.anyio
async def test_devops_candidates_are_in_actual_recorded_request(
    investigation,
    inspectors,
    contexts,
):
    model = model_with([tool_call("azure_dev_ops")])
    agent, context = finder(model, inspectors, contexts, "azure_dev_ops")
    result = await agent.run_async(investigation, context)
    actual = inspectors["azure_dev_ops"].run_async.await_args.kwargs["input"]
    resource = contexts["azure_dev_ops"].resource
    assert "snapshot_id" not in actual.model_dump()
    assert resource.get_context().snapshot_id
    assert result.inspection_attempts[0].input == actual
    assert "in_scope_candidates" not in actual.model_dump()
    resource._mcp.snapshot_work_item_ids.assert_awaited_once()


@pytest.mark.anyio
@pytest.mark.parametrize("reject_evidence", [False, True])
async def test_devops_audit_is_retained_outside_parent_model_context(
    investigation,
    inspectors,
    contexts,
    reject_evidence,
    mocker,
):
    from llms.agents.azure_dev_ops_inspector.review import _WorkItemReview
    from llms.agents.azure_dev_ops_inspector.schema import (
        AzureDevOpsInspectorResult,
    )

    resource = contexts["azure_dev_ops"].resource
    snapshot = await resource.prepare()
    request = InspectorInput(
        evidence_request={
            "target": "mapping",
            "objective": "Check mapping",
            "preferred_types": [],
        },
    )
    audit = _WorkItemReview(
        resource,
        request,
        snapshot,
        await resource.get_page(1),
    ).build_audit()
    inspectors[
        "azure_dev_ops"
    ].run_async.return_value = AzureDevOpsInspectorResult(
        status="partial",
        audit=audit,
    )
    model = model_with([tool_call("azure_dev_ops")])
    agent, context = finder(model, inspectors, contexts, "azure_dev_ops")
    if reject_evidence:
        mocker.patch(
            "llms.agents.evidence_finder.session.InspectionSession._stage_evidence",
            side_effect=ValueError("Invalid observation"),
        )
    output = await agent.run_async(investigation, context)
    assert output.inspection_attempts[0].audit_id == audit.audit_id
    assert output.azure_dev_ops_audits[audit.audit_id] == audit
    shown = str(model.requests)
    assert "Mapping behavior" not in shown
    assert "delivered_pages" not in shown
    assert audit.audit_id in shown
    assert output.inspection_attempts[0].outcome == (
        "error" if reject_evidence else "partial"
    )


@pytest.mark.anyio
async def test_preparation_failure_releases_budget_without_claiming_execution(
    investigation,
    inspectors,
    contexts,
):
    adapter = contexts["azure_dev_ops"].resource._mcp
    adapter.snapshot_work_item_ids.side_effect = RuntimeError(
        "Discovery failed"
    )
    model = model_with([tool_call("azure_dev_ops")], [tool_call("code")])
    agent, context = finder(
        model,
        inspectors,
        contexts,
        "azure_dev_ops",
        "code",
        budget=1,
    )
    result = await agent.run_async(investigation, context)

    inspectors["azure_dev_ops"].run_async.assert_not_awaited()
    assert [item.executed for item in result.inspection_attempts] == [
        False,
        True,
    ]
    assert "Discovery failed" in result.inspection_attempts[0].error
    inspectors["code"].run_async.assert_awaited_once()


@pytest.mark.anyio
async def test_inspector_cannot_mutate_parent_input_or_recorded_request(
    investigation,
    inspectors,
    contexts,
):
    before = investigation.model_dump(mode="json")

    async def mutate(input, **kwargs):
        input.evidence_request.objective = "Mutated objective"
        input.existing_evidence_list[0].content = "Mutated evidence"
        return EvidenceResponse(status="exhausted")

    inspectors["code"].run_async.side_effect = mutate
    model = model_with([tool_call("code")])
    agent, context = finder(model, inspectors, contexts, "code")
    result = await agent.run_async(investigation, context)

    assert investigation.model_dump(mode="json") == before
    assert result.inspection_attempts[0].input.evidence_request.objective == (
        "Inspect the target"
    )


@pytest.mark.anyio
async def test_concurrent_runs_keep_contexts_and_collections_separate(
    investigation,
    inspectors,
    contexts,
):
    started = []
    ready = asyncio.Event()

    async def inspect(input, context, **kwargs):
        started.append(context.branch)
        if len(started) == 2:
            ready.set()
        await ready.wait()
        return EvidenceResponse(
            status="success",
            new_evidence_list=[observation(context.branch)],
        )

    inspectors["code"].run_async.side_effect = inspect
    model = model_with([tool_call("code")], [tool_call("code")])
    agent, first_context = finder(
        model,
        inspectors,
        contexts,
        "code",
        budget=1,
        max_model_calls=1,
    )
    second_context = EvidenceFinderContext(
        code_inspector=contexts["code"].model_copy(update={"branch": "other"}),
        remaining_turns=1,
    )
    second_request = investigation.model_copy(deep=True)
    second_request.gap.id = "other-gap"
    first, second = await asyncio.wait_for(
        asyncio.gather(
            agent.run_async(investigation, first_context),
            agent.run_async(second_request, second_context),
        ),
        timeout=5,
    )

    assert {item.content for item in first.evidences.values()} == {"release"}
    assert {item.content for item in second.evidences.values()} == {"other"}
    assert first.inspection_attempts[0].gap_id == "gap-1"
    assert second.inspection_attempts[0].gap_id == "other-gap"
    assert first.inspection_attempts[0].id != second.inspection_attempts[0].id


@pytest.mark.anyio
async def test_cancelled_inspector_propagates(
    investigation,
    inspectors,
    contexts,
):
    inspectors["code"].run_async.side_effect = asyncio.CancelledError()
    model = model_with([tool_call("code")])
    agent, context = finder(model, inspectors, contexts, "code")
    with pytest.raises(NodeCancelledError) as caught:
        await agent.run_async(investigation, context)
    assert isinstance(caught.value.__cause__, asyncio.CancelledError)


@pytest.mark.anyio
async def test_framework_cancellation_is_not_an_inspection_error(
    investigation,
    inspectors,
    contexts,
):
    inspectors["code"].run_async.side_effect = NodeCancelledError("inspector")
    model = model_with([tool_call("code")])
    agent, context = finder(model, inspectors, contexts, "code")

    with pytest.raises(NodeCancelledError):
        await agent.run_async(investigation, context)


@pytest.mark.anyio
async def test_cancelling_outer_task_cancels_inflight_inspection(
    investigation,
    inspectors,
    contexts,
):
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def inspect(**kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    inspectors["code"].run_async.side_effect = inspect
    model = model_with([tool_call("code")])
    agent, context = finder(model, inspectors, contexts, "code")
    task = asyncio.create_task(agent.run_async(investigation, context))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled.is_set()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.anyio
async def test_invalid_request_loop_stops_at_model_limit(
    investigation,
    inspectors,
    contexts,
):
    invalid = {
        **tool_call("code"),
        "args": {
            "evidence_request": {
                "target": "repository",
                "objective": " ",
                "preferred_types": [],
            }
        },
    }
    model = model_with(*([invalid] for _ in range(6)))
    agent, context = finder(
        model,
        inspectors,
        contexts,
        "code",
        max_model_calls=6,
    )
    result = await agent.run_async(investigation, context)

    assert len(model.requests) == 6
    assert result.evidences == {}
    assert result.inspection_attempts == []
    assert result.evidence_turn.plan.queries == []
    inspectors["code"].run_async.assert_not_awaited()


@pytest.mark.anyio
async def test_inspector_error_does_not_discard_other_parallel_results(
    investigation,
    inspectors,
    contexts,
):
    inspectors["report"].run_async.side_effect = RuntimeError("Report failed")
    model = model_with([tool_call("report"), tool_call("code")])
    agent, context = finder(
        model,
        inspectors,
        contexts,
        "report",
        "code",
        budget=2,
    )
    result = await agent.run_async(investigation, context)

    assert len(result.inspection_attempts) == 2
    assert {item.outcome for item in result.inspection_attempts} == {
        "error",
        "success",
    }
    assert {item.content for item in result.evidences.values()} == {"code"}


@pytest.mark.anyio
async def test_history_maps_local_response_citations_to_registered_aliases(
    investigation,
    inspectors,
    contexts,
):
    evidence = next(iter(investigation.evidences.values()))
    investigation.inspection_attempts = [
        InspectionAttempt(
            id="prior",
            gap_id=investigation.gap.id,
            inspector="code",
            input={
                "evidence_request": {
                    "target": "repository",
                    "objective": "Earlier request",
                    "preferred_types": [],
                }
            },
            executed=True,
            outcome="partial",
            output=EvidenceResponse(
                status="partial",
                new_evidence_list=[evidence],
                response_message="The assertion failed [E1].",
            ),
        )
    ]
    model = model_with()
    agent, context = finder(model, inspectors, contexts, "code")
    await agent.run_async(investigation, context)
    payload = json.loads(model.requests[0][1].content)

    assert payload["inspection_attempts"][0]["response_evidence_aliases"] == {
        "E1": "E8",
    }
    assert (
        "new_evidence_list"
        not in (payload["inspection_attempts"][0]["output"])
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "invalid_response",
    [
        None,
        {"status": "unknown"},
        {"status": "success", "new_evidence_list": "bad"},
    ],
)
async def test_invalid_inspector_response_records_executed_error(
    investigation,
    inspectors,
    contexts,
    invalid_response,
):
    inspectors["code"].run_async.return_value = invalid_response
    model = model_with([tool_call("code")])
    agent, context = finder(model, inspectors, contexts, "code", budget=1)
    result = await agent.run_async(investigation, context)

    assert result.evidences == {}
    assert result.inspection_attempts[0].executed is True
    assert result.inspection_attempts[0].outcome == "error"


@pytest.mark.anyio
async def test_outer_provider_failure_propagates(
    investigation,
    inspectors,
    contexts,
):
    def failing_messages():
        yield AIMessage(content="", tool_calls=[tool_call("code")])
        raise RuntimeError("Outer provider failed")

    model = ScriptedModel(messages=failing_messages())
    agent, context = finder(model, inspectors, contexts, "code")
    with pytest.raises(RuntimeError, match="Outer provider failed"):
        await agent.run_async(investigation, context)
    inspectors["code"].run_async.assert_awaited_once()


@pytest.mark.anyio
async def test_text_alone_cannot_create_evidence(
    investigation,
    inspectors,
    contexts,
):
    model = model_with()
    agent, context = finder(model, inspectors, contexts, "code")
    result = await agent.run_async(investigation, context)
    assert result.evidences == {}
    assert result.inspection_attempts == []
    assert result.evidence_turn.plan.queries == []
    inspectors["code"].run_async.assert_not_awaited()


@pytest.mark.parametrize(
    "change",
    [
        "closed_gap",
        "fact_key",
        "evidence_key",
        "hypothesis_key",
        "unknown_evidence",
        "unknown_fact",
        "duplicate_attempts",
    ],
)
def test_invalid_input_references_are_rejected(investigation, change):
    if change == "closed_gap":
        investigation.gap.status = "blocked"
    elif change == "fact_key":
        investigation.facts["wrong"] = investigation.facts.pop("fact-1")
    elif change == "evidence_key":
        investigation.evidences["wrong"] = next(
            iter(investigation.evidences.values()),
        )
    elif change == "hypothesis_key":
        investigation.hypotheses["wrong"] = investigation.hypotheses.pop(
            "script",
        )
    elif change == "unknown_evidence":
        investigation.evidences = {}
    elif change == "unknown_fact":
        investigation.gap.related_fact_ids = ["unknown"]
    elif change == "duplicate_attempts":
        attempt = InspectionAttempt(
            id="same",
            gap_id="gap-1",
            inspector="code",
            input={
                "evidence_request": {
                    "target": "repository",
                    "objective": "Inspect",
                    "preferred_types": [],
                }
            },
            executed=True,
            outcome="success",
            output=EvidenceResponse(status="success"),
        )
        investigation.inspection_attempts = [attempt, attempt]

    with pytest.raises(ValidationError):
        EvidenceFinderInput.model_validate(investigation)


@pytest.mark.anyio
async def test_prepared_context_is_reused_without_rederiving_capabilities(
    investigation,
    inspectors,
    contexts,
):
    model = model_with([tool_call("code")], [], [tool_call("code")], [])
    agent, raw = finder(model, inspectors, contexts, "code")
    prepared = agent.prepare_context(raw)
    first = await agent.run_async(investigation, prepared)
    second = await agent.run_async(investigation, prepared)
    inspectors["code"].get_capability.assert_called_once()
    assert (
        len(first.inspection_attempts) == len(second.inspection_attempts) == 1
    )
    assert first.inspection_attempts[0].id != second.inspection_attempts[0].id
    assert prepared.remaining_turns == raw.remaining_turns
