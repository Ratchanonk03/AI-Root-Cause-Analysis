"""Validate gap prerequisites and cross-gap investigation constraints."""

from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.sources.log_source import LogSource
from data_models.root_cause.reasoning import FactItem, GapItem
from graphs.schemas import GraphState, Input


def make_gap(gap_id: str, **changes: Any) -> GapItem:
    """Build a gap while preserving normal Pydantic validation.

    Args:
        gap_id (str): Gap identity.
        **changes (Any): Fields replacing the default gap values.

    Returns:
        GapItem: A validated investigation gap.
    """
    values = {
        "id": gap_id,
        "question": f"What answers {gap_id}?",
        "impact": "Distinguish competing causes.",
        "rank": 1,
        "status": "open",
    }
    return GapItem.model_validate({**values, **changes})


@pytest.fixture
def state_values() -> dict[str, Any]:
    """Provide cited facts for prerequisite resolution tests.

    Returns:
        dict[str, Any]: Input, evidence, and an established observation.
    """
    evidence = EvidenceItem(
        source=LogSource(
            source_type="log", testcase_run_id="case-1",
            module_run_id="module-1", log_index=13,
        ),
        evidence_type="log_message", content="Observed repository item",
    )
    fact = FactItem(
        id="F1", statement="The repository item was identified.",
        evidence_ids=[evidence.id],
    )
    return {
        "input": Input(report_id="report-1", testcase_run_id="case-1"),
        "evidences": {str(evidence.id): evidence},
        "facts": {fact.id: fact},
    }


def test_existing_gap_construction_remains_compatible():
    gap = make_gap("G1")

    assert gap.related_fact_ids == []
    assert gap.depends_on_gap_ids == []


def test_new_gap_collections_have_independent_defaults():
    first, second = make_gap("G1"), make_gap("G2")
    first.related_fact_ids.append("F1")
    first.depends_on_gap_ids.append("G3")

    assert second.related_fact_ids == []
    assert second.depends_on_gap_ids == []


@pytest.mark.parametrize(
    "dependencies,error",
    [
        ([""], "blank dependency"),
        ([" \t"], "blank dependency"),
        (["G2", "G2"], "duplicate dependency"),
        (["G1"], "cannot depend on itself"),
    ],
)
def test_gap_rejects_invalid_local_dependencies(dependencies, error):
    with pytest.raises(ValidationError, match=error):
        make_gap("G1", depends_on_gap_ids=dependencies)


def test_gap_leaves_cross_gap_existence_checks_to_graph_state():
    gap = make_gap("G1", depends_on_gap_ids=["not-loaded-yet"])

    assert gap.depends_on_gap_ids == ["not-loaded-yet"]


@pytest.mark.parametrize(
    "field,reference",
    [
        ("related_fact_ids", "missing-fact"),
        ("depends_on_gap_ids", "missing-gap"),
        ("depends_on_gap_ids", " G2"),
    ],
)
def test_state_rejects_unknown_references_without_trimming_ids(
    state_values, field, reference
):
    first = make_gap("G1", **{field: [reference]})
    second = make_gap("G2", rank=2)

    with pytest.raises(ValidationError, match="unknown IDs"):
        GraphState(**state_values, gaps={first.id: first, second.id: second})


def test_related_facts_provide_context_without_resolving_gap(state_values):
    gap = make_gap("G1", related_fact_ids=["F1"])
    state = GraphState(
        **state_values, gaps={gap.id: gap}, investigating_gap_id=gap.id,
    )

    assert state.gaps[gap.id].status == "open"
    assert state.gaps[gap.id].resolving_fact_ids == []


def test_unselected_gaps_can_wait_on_an_unresolved_chain(state_values):
    first = make_gap("G1")
    second = make_gap("G2", rank=2, depends_on_gap_ids=[first.id])
    third = make_gap("G3", rank=3, depends_on_gap_ids=[second.id])
    state = GraphState(
        **state_values, gaps={gap.id: gap for gap in (first, second, third)},
        investigating_gap_id=first.id,
    )

    assert state.gaps[second.id].status == "open"
    assert state.gaps[third.id].status == "open"


@pytest.mark.parametrize("cycle_size", [2, 3, 5])
def test_state_rejects_cycles_even_outside_the_selected_gap(
    state_values, cycle_size
):
    gaps = {}
    for index in range(cycle_size):
        gap_id = f"G{index + 1}"
        dependency_id = f"G{(index + 1) % cycle_size + 1}"
        gaps[gap_id] = make_gap(
            gap_id, rank=index + 1, depends_on_gap_ids=[dependency_id],
        )
    independent = make_gap("independent", rank=cycle_size + 1)
    gaps[independent.id] = independent

    with pytest.raises(ValidationError, match="contain a cycle"):
        GraphState(
            **state_values, gaps=gaps,
            investigating_gap_id=independent.id,
        )


@pytest.mark.parametrize("status", ["open", "blocked"])
def test_selected_gap_requires_resolved_prerequisites(state_values, status):
    prerequisite = make_gap(
        "G1", status=status, rank=1 if status == "open" else None,
        blocked_reason="Code is unavailable" if status == "blocked" else None,
    )
    dependent = make_gap("G2", rank=2, depends_on_gap_ids=[prerequisite.id])

    with pytest.raises(ValidationError, match="unresolved dependencies: G1"):
        GraphState(
            **state_values,
            gaps={gap.id: gap for gap in (prerequisite, dependent)},
            investigating_gap_id=dependent.id,
        )


def test_blocked_prerequisite_does_not_automatically_block_dependent(
    state_values,
):
    prerequisite = make_gap(
        "G1", status="blocked", rank=None, blocked_reason="Code unavailable",
    )
    dependent = make_gap("G2", depends_on_gap_ids=[prerequisite.id])
    state = GraphState(
        **state_values,
        gaps={gap.id: gap for gap in (prerequisite, dependent)},
    )

    assert state.gaps[dependent.id].status == "open"
    assert state.gaps[dependent.id].blocked_reason is None


@pytest.mark.parametrize("all_resolved", [False, True])
def test_selection_requires_all_prerequisites_to_be_resolved(
    state_values, all_resolved
):
    first = make_gap(
        "G1", status="resolved", rank=None, resolving_fact_ids=["F1"],
    )
    second = make_gap(
        "G2", status="resolved" if all_resolved else "open",
        rank=None if all_resolved else 1,
        resolving_fact_ids=["F1"] if all_resolved else [],
    )
    dependent = make_gap(
        "G3", rank=1 if all_resolved else 2,
        depends_on_gap_ids=[first.id, second.id],
    )
    values = {
        **state_values,
        "gaps": {gap.id: gap for gap in (first, second, dependent)},
        "investigating_gap_id": dependent.id,
    }

    if all_resolved:
        state = GraphState.model_validate(values)
        assert state.gaps[dependent.id].status == "open"
        assert state.gaps[dependent.id].resolving_fact_ids == []
    else:
        with pytest.raises(ValidationError, match="unresolved dependencies"):
            GraphState.model_validate(values)


@pytest.mark.parametrize("clear_selection", [False, True])
def test_reopening_prerequisite_requires_clearing_selected_dependent(
    state_values, clear_selection
):
    prerequisite = make_gap(
        "G1", status="resolved", rank=None, resolving_fact_ids=["F1"],
    )
    dependent = make_gap("G2", depends_on_gap_ids=[prerequisite.id])
    initial = GraphState(
        **state_values,
        gaps={gap.id: gap for gap in (prerequisite, dependent)},
        investigating_gap_id=dependent.id,
    )

    def reopen(state: GraphState) -> dict[str, Any]:
        """Reopen a prerequisite and optionally clear the selection.

        Args:
            state (GraphState): State with a selected dependent gap.

        Returns:
            dict[str, Any]: Revised prerequisite and selection updates.
        """
        gap = GapItem.model_validate({
            **state.gaps[prerequisite.id].model_dump(),
            "status": "open", "rank": 1, "resolving_fact_ids": [],
        })
        reranked = GapItem.model_validate({
            **state.gaps[dependent.id].model_dump(), "rank": 2,
        })
        update = {"gaps": {gap.id: gap, reranked.id: reranked}}
        if clear_selection:
            update["investigating_gap_id"] = None
        return update

    def validate_merged(state: GraphState) -> dict[str, Any]:
        """Validate the complete state after reducer application.

        Args:
            state (GraphState): Merged reasoning and selection.

        Returns:
            dict[str, Any]: No additional changes.
        """
        GraphState.model_validate(state)
        return {}

    builder = StateGraph(GraphState)
    builder.add_node("reopen", reopen)
    builder.add_node("validate", validate_merged)
    builder.add_edge(START, "reopen")
    builder.add_edge("reopen", "validate")
    builder.add_edge("validate", END)
    graph = builder.compile()

    if clear_selection:
        result = GraphState.model_validate(graph.invoke(initial))
        assert result.investigating_gap_id is None
        assert result.gaps[prerequisite.id].status == "open"
        assert result.gaps[dependent.id].status == "open"
    else:
        with pytest.raises(ValidationError, match="unresolved dependencies"):
            graph.invoke(initial)
