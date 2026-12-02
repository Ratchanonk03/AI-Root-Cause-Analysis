"""Validate prepared capability ownership, scope, and graph configuration."""

from unittest.mock import MagicMock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import ValidationError

from graphs.schemas import GraphContext
from llms.agents.code_inspector.agent import CodeInspectorAgent
from llms.agents.code_inspector.schemas import CodeInspectorContext
from llms.agents.evidence_finder import (
    EvidenceFinderAgent,
    EvidenceFinderContext,
)
from llms.agents.image_inspector.agent import ImageInspectorAgent
from llms.agents.image_inspector.schemas import ImageInspectorContext
from llms.agents.report_inspector.agent import ReportInspectorAgent
from llms.agents.report_inspector.schemas import ReportInspectorContext
from llms.inspector_capability import InspectorCapability
from parser.models.test_report import TestReport as ReportModel
from resources.report_resources import ReportResources


@pytest.fixture
def configured():
    """Provide a reusable finder and its unprepared repository scope.

    Returns:
        tuple: Finder, raw context, and capability-producing inspector.
    """
    inspector = MagicMock(spec=CodeInspectorAgent)
    inspector.get_capability.side_effect = lambda context: (
        CodeInspectorAgent.get_capability(None, context)
    )
    finder = EvidenceFinderAgent(
        MagicMock(spec=BaseChatModel),
        code_inspector=inspector,
    )
    raw = EvidenceFinderContext(
        code_inspector=CodeInspectorContext(
            target_organization="org",
            target_project="project",
            repo_path="repository",
            branch="release",
        ),
        remaining_turns=3,
    )
    return finder, raw, inspector


def test_capabilities_are_derived_once_and_shared_by_graph(configured):
    finder, raw, inspector = configured
    prepared = finder.prepare_context(raw)
    graph_context = GraphContext(inspection=prepared)
    assert finder.prepare_context(prepared) is prepared
    assert finder.get_capabilities(prepared) == list(
        graph_context.inspector_capabilities,
    )
    assert (
        "repository: repository"
        in graph_context.inspector_capabilities[0].scope
    )
    inspector.get_capability.assert_called_once_with(prepared.code_inspector)
    with pytest.raises(ValueError, match="Prepare"):
        raw.inspector_capabilities


def test_graph_rejects_unprepared_context(configured):
    _, raw, _ = configured
    with pytest.raises(ValidationError, match="Prepare"):
        GraphContext(inspection=raw)


def test_another_finder_cannot_use_prepared_context(configured):
    finder, raw, _ = configured
    prepared = finder.prepare_context(raw)
    other = EvidenceFinderAgent(MagicMock(spec=BaseChatModel))
    with pytest.raises(ValueError, match="another finder"):
        other.prepare_context(prepared)


def test_changed_scope_requires_fresh_preparation(configured):
    finder, raw, _ = configured
    prepared = finder.prepare_context(raw)
    changed = prepared.model_copy(
        update={
            "code_inspector": prepared.code_inspector.model_copy(
                update={"branch": "other"},
            ),
        }
    )
    with pytest.raises(ValueError, match="scope changed"):
        finder.prepare_context(changed)
    new_context = finder.prepare_context(
        EvidenceFinderContext(
            code_inspector=changed.code_inspector,
            remaining_turns=3,
        )
    )
    assert "branch: other" in new_context.inspector_capabilities[0].scope
    assert "branch: release" in prepared.inspector_capabilities[0].scope


def test_turn_allowance_can_change_without_rederiving_capabilities(configured):
    finder, raw, inspector = configured
    prepared = finder.prepare_context(raw)
    next_turn = prepared.model_copy(update={"remaining_turns": 1})
    assert finder.prepare_context(next_turn) is next_turn
    assert next_turn.inspector_capabilities is prepared.inspector_capabilities
    assert prepared.remaining_turns == 3
    assert inspector.get_capability.call_count == 1


@pytest.mark.parametrize("budget", [0, 1, 10])
def test_nonnegative_graph_budget_is_accepted(configured, budget):
    finder, raw, _ = configured
    assert (
        GraphContext(
            inspection=finder.prepare_context(raw),
            evidence_turn_budget=budget,
        ).evidence_turn_budget
        == budget
    )


@pytest.mark.parametrize("budget", [-1, True, False, 1.5, "10", None])
def test_invalid_graph_budget_is_rejected(configured, budget):
    finder, raw, _ = configured
    with pytest.raises(ValidationError):
        GraphContext(
            inspection=finder.prepare_context(raw),
            evidence_turn_budget=budget,
        )


def test_callers_cannot_supply_an_independent_capability_list(configured):
    finder, raw, _ = configured
    with pytest.raises(ValidationError, match="Extra inputs"):
        GraphContext(
            inspection=finder.prepare_context(raw),
            inspector_capabilities=[],
        )


def test_runtime_configuration_and_capabilities_are_immutable(configured):
    finder, raw, _ = configured
    context = GraphContext(inspection=finder.prepare_context(raw))
    with pytest.raises(ValidationError, match="frozen"):
        context.evidence_turn_budget = 20
    assert isinstance(context.inspector_capabilities, tuple)
    with pytest.raises(ValidationError, match="frozen"):
        context.inspector_capabilities[0].available = False
    assert "inspection" not in context.model_dump()


def test_missing_context_reports_unavailable(configured):
    finder, _, _ = configured
    context = finder.prepare_context(EvidenceFinderContext(remaining_turns=1))
    assert context.inspector_capabilities[0].available is False


def test_context_for_unregistered_inspector_is_rejected(configured):
    _, raw, _ = configured
    finder = EvidenceFinderAgent(MagicMock(spec=BaseChatModel))
    with pytest.raises(ValueError, match="unregistered code"):
        finder.prepare_context(raw)


def test_preparation_copies_values_and_borrows_report_resources():
    resource = ReportResources(report=ReportModel())
    report_context = ReportInspectorContext(
        resource=resource,
        test_case_name="case",
        test_case_id="case",
        test_case_run_id="run",
        failure_context={"values": ["original"]},
    )
    finder = EvidenceFinderAgent(
        MagicMock(spec=BaseChatModel),
        report_inspector=object.__new__(ReportInspectorAgent),
    )
    prepared = finder.prepare_context(
        EvidenceFinderContext(
            report_inspector=report_context,
            remaining_turns=1,
        )
    )
    assert prepared.report_inspector.resource is resource
    assert prepared.report_inspector is not report_context
    report_context.failure_context["values"].append("changed")
    assert prepared.report_inspector.failure_context == {
        "values": ["original"]
    }
    assert prepared.inspector_capabilities[0].available


def test_mutating_prepared_values_is_rejected():
    image_context = ImageInspectorContext(
        lookup_path="screenshots",
        report_name="report",
        test_case_name="case",
        test_case_id="case",
        test_case_run_id="run",
    )
    finder = EvidenceFinderAgent(
        MagicMock(spec=BaseChatModel),
        image_inspector=object.__new__(ImageInspectorAgent),
    )
    prepared = finder.prepare_context(
        EvidenceFinderContext(
            image_inspector=image_context,
            remaining_turns=1,
        )
    )
    image_context.lookup_path = "caller-changed"
    assert prepared.image_inspector.lookup_path == "screenshots"
    prepared.image_inspector.lookup_path = "prepared-changed"
    with pytest.raises(ValueError, match="scope changed"):
        prepared.inspector_capabilities


@pytest.mark.parametrize(
    "changes",
    [
        {"scope": " "},
        {"available": False},
        {"available": False, "unavailable_reason": " "},
        {"available": "true"},
        {"inspector": "unknown"},
        {"unexpected": True},
    ],
)
def test_invalid_capability_is_rejected(changes):
    with pytest.raises(ValidationError):
        InspectorCapability.model_validate(
            {
                "inspector": "code",
                "available": True,
                "scope": "Configured repository",
                **changes,
            }
        )
