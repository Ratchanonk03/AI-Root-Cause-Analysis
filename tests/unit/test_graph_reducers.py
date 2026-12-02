"""Exercise reusable collection reducers and their graph integration."""

from copy import deepcopy
from typing import Any
from uuid import UUID, uuid4

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite
from pydantic import BaseModel, ValidationError

from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.sources.log_source import LogSource
from data_models.root_cause.reasoning import FactItem, GapItem, HypothesisItem
from graphs.reducers import make_dict_reducer, make_list_reducer
from graphs.schemas import GraphState, Input, InspectionAttempt
from llms.contracts import EvidenceResponse, InspectorInput


class Record(BaseModel):
    """Provide values whose identity is selected by a callable."""

    name: str
    value: int


@pytest.mark.parametrize("factory", [make_dict_reducer, make_list_reducer])
@pytest.mark.parametrize(
    "arguments",
    [
        {"value_type": 42, "key": lambda item: item},
        {"value_type": Record, "key": "name"},
        {
            "value_type": Record,
            "key": lambda item: item.name,
            "allow_updates": 1,
        },
    ],
)
def test_factory_rejects_invalid_arguments(factory, arguments):
    with pytest.raises(TypeError):
        factory(**arguments)


def test_dict_reducer_validates_additions_and_preserves_existing_entries():
    reduce = make_dict_reducer(Record, key=lambda item: item.name)
    original = Record(name="first", value=1)
    result = reduce(
        {"first": original},
        {"second": {"name": "second", "value": "2"}},
    )

    assert result == {
        "first": original,
        "second": Record(name="second", value=2),
    }


def test_list_reducer_validates_additions_and_deduplicates():
    reduce = make_list_reducer(Record, key=lambda item: item.name)
    first = Record(name="first", value=1)
    result = reduce(
        [first],
        [first, {"name": "second", "value": "2"}, first],
    )

    assert result == [first, Record(name="second", value=2)]


@pytest.mark.parametrize("collection", ["dict", "list"])
def test_reducers_protect_existing_values_by_default(collection):
    first = Record(name="first", value=1)
    changed = Record(name="first", value=2)
    if collection == "dict":
        reduce = make_dict_reducer(Record, key=lambda item: item.name)
        current, incoming = {"first": first}, {"first": changed}
    else:
        reduce = make_list_reducer(Record, key=lambda item: item.name)
        current, incoming = [first], [changed]

    before = deepcopy((current, incoming))

    with pytest.raises(ValueError, match="Updates are disabled"):
        reduce(current, incoming)

    assert (current, incoming) == before


@pytest.mark.parametrize("collection", ["dict", "list"])
def test_reducers_allow_explicit_replacement_without_reordering(collection):
    first = Record(name="first", value=1)
    second = Record(name="second", value=2)
    changed = Record(name="first", value=3)
    if collection == "dict":
        reduce = make_dict_reducer(
            Record,
            key=lambda item: item.name,
            allow_updates=True,
        )
        current, incoming = (
            {"first": first, "second": second},
            {
                "first": changed,
            },
        )
    else:
        reduce = make_list_reducer(
            Record,
            key=lambda item: item.name,
            allow_updates=True,
        )
        current, incoming = [first, second], [changed]

    before = deepcopy((current, incoming))
    result = reduce(current, incoming)
    values = list(result.values()) if collection == "dict" else result

    assert values == [changed, second]
    assert (current, incoming) == before


@pytest.mark.parametrize("collection", ["dict", "list"])
def test_empty_updates_and_repeated_updates_are_idempotent(collection):
    item = Record(name="first", value=1)
    if collection == "dict":
        reduce = make_dict_reducer(Record, key=lambda item: item.name)
        current, empty = {"first": item}, {}
    else:
        reduce = make_list_reducer(Record, key=lambda item: item.name)
        current, empty = [item], []

    assert reduce(current, empty) == current
    assert reduce(current, current) == current
    assert reduce(current, empty) is not current


def test_list_reducer_handles_conflicts_within_an_incoming_batch():
    reduce = make_list_reducer(Record, key=lambda item: item.name)

    with pytest.raises(ValueError, match="Updates are disabled"):
        reduce(
            [],
            [Record(name="same", value=1), Record(name="same", value=2)],
        )


def test_list_reducer_supports_composite_keys():
    reduce = make_list_reducer(
        Record,
        key=lambda item: (item.name, item.value),
    )
    first = Record(name="same", value=1)
    second = Record(name="same", value=2)

    assert reduce([first], [first, second]) == [first, second]


@pytest.mark.parametrize("collection", ["dict", "list"])
def test_both_reducers_support_uuid_values(collection):
    first, second = uuid4(), uuid4()
    if collection == "dict":
        reduce = make_dict_reducer(UUID, key=lambda item: str(item))
        result = reduce({str(first): first}, {str(second): str(second)})
        assert result == {str(first): first, str(second): second}
    else:
        reduce = make_list_reducer(UUID, key=lambda item: item)
        assert reduce([first], [str(first), str(second)]) == [first, second]


@pytest.mark.parametrize("collection", ["dict", "list"])
@pytest.mark.parametrize("side", ["current", "incoming"])
def test_reducers_validate_both_sides(collection, side):
    if collection == "dict":
        reduce = make_dict_reducer(UUID, key=lambda item: str(item))
        invalid, empty = {"invalid": "not-a-uuid"}, {}
    else:
        reduce = make_list_reducer(UUID, key=lambda item: item)
        invalid, empty = ["not-a-uuid"], []
    arguments = (invalid, empty) if side == "current" else (empty, invalid)

    with pytest.raises(ValidationError):
        reduce(*arguments)


@pytest.mark.parametrize("identity", [None, "", " ", 123])
def test_dict_reducer_rejects_invalid_identities(identity):
    reduce = make_dict_reducer(Record, key=lambda item: identity)

    with pytest.raises(ValueError, match="nonblank strings"):
        reduce({}, {"first": Record(name="first", value=1)})


def test_dict_reducer_checks_supplied_dictionary_key():
    reduce = make_dict_reducer(Record, key=lambda item: item.name)

    with pytest.raises(ValueError, match="does not match"):
        reduce({}, {"wrong": Record(name="first", value=1)})


@pytest.mark.parametrize("identity", [None, "", " "])
def test_list_reducer_rejects_missing_or_blank_identities(identity):
    reduce = make_list_reducer(Record, key=lambda item: identity)

    with pytest.raises(ValueError):
        reduce([], [Record(name="first", value=1)])


def test_list_reducer_rejects_unhashable_identities():
    reduce = make_list_reducer(Record, key=lambda item: [item.name])

    with pytest.raises(TypeError, match="unhashable"):
        reduce([], [Record(name="first", value=1)])


@pytest.fixture
def graph_state() -> GraphState:
    """Provide a valid graph state with one open investigation gap.

    Returns:
        GraphState: Initial state for reducer integration tests.
    """
    gap = GapItem(
        id="G1",
        question="Which item is Self?",
        impact="Identify the target",
        rank=1,
        status="open",
    )
    return GraphState(
        input=Input(report_id="report-1", testcase_run_id="case-1"),
        gaps={gap.id: gap},
        investigating_gap_id=gap.id,
    )


def make_evidence(index: int) -> EvidenceItem:
    """Create an observation for an inspector branch.

    Args:
        index (int): Log index distinguishing the source.

    Returns:
        EvidenceItem: A cited report observation.
    """
    return EvidenceItem(
        source=LogSource(
            source_type="log",
            testcase_run_id="case-1",
            module_run_id="module-1",
            log_index=index,
        ),
        evidence_type="log_message",
        content=f"Observation {index}",
    )


def make_inspection(
    evidence: EvidenceItem,
    attempt_id: str,
) -> InspectionAttempt:
    """Record a completed inspection supporting a graph gap.

    Args:
        evidence (EvidenceItem): Observation returned by the inspector.
        attempt_id (str): Unique execution identifier.

    Returns:
        InspectionAttempt: Completed inspection with exact input and output.
    """
    return InspectionAttempt(
        id=attempt_id,
        gap_id="G1",
        inspector="code",
        outcome="success",
        executed=True,
        input=InspectorInput(
            evidence_request={
                "target": "repository",
                "objective": "Identify Self",
                "preferred_types": [],
            }
        ),
        output=EvidenceResponse(
            status="success",
            new_evidence_list=[evidence],
        ),
    )


def test_parallel_graph_updates_accumulate_and_deduplicate(graph_state):
    first, second = make_evidence(1), make_evidence(2)
    attempt = make_inspection(first, "A1")

    def inspect_first(state: GraphState) -> dict[str, Any]:
        """Return first-branch evidence and its completed attempt.

        Args:
            state (GraphState): Investigation before the parallel step.

        Returns:
            dict[str, Any]: Evidence, queue additions, and history.
        """
        return {
            "evidences": {str(first.id): first},
            "pending_evidence_ids": [first.id],
            "inspection_attempts": [attempt],
        }

    def inspect_second(state: GraphState) -> dict[str, Any]:
        """Return additional evidence and an identical history entry.

        Args:
            state (GraphState): Investigation before the parallel step.

        Returns:
            dict[str, Any]: Additional and repeated collection entries.
        """
        return {
            "evidences": {str(item.id): item for item in (first, second)},
            "pending_evidence_ids": [first.id, second.id],
            "inspection_attempts": [attempt, make_inspection(second, "A2")],
        }

    def finish(state: GraphState) -> dict[str, Any]:
        """Validate all branch updates together.

        Args:
            state (GraphState): State after parallel reduction.

        Returns:
            dict[str, Any]: No further changes.
        """
        GraphState.model_validate(state)
        return {}

    builder = StateGraph(GraphState)
    builder.add_node("first", inspect_first)
    builder.add_node("second", inspect_second)
    builder.add_node("finish", finish)
    builder.add_edge(START, "first")
    builder.add_edge(START, "second")
    builder.add_edge(["first", "second"], "finish")
    builder.add_edge("finish", END)

    result = GraphState.model_validate(builder.compile().invoke(graph_state))

    assert set(result.evidences) == {str(first.id), str(second.id)}
    assert set(result.pending_evidence_ids) == {first.id, second.id}
    assert {item.id for item in result.inspection_attempts} == {"A1", "A2"}
    assert len(result.inspection_attempts) == 2


def test_graph_empty_updates_preserve_data_until_explicit_clear(graph_state):
    evidence = make_evidence(1)
    fact = FactItem(id="F1", statement="Observed", evidence_ids=[evidence.id])
    graph_state = GraphState.model_validate(
        {
            **graph_state.model_dump(),
            "evidences": {str(evidence.id): evidence},
            "pending_evidence_ids": [evidence.id],
            "facts": {fact.id: fact},
        }
    )

    def no_additions(state: GraphState) -> dict[str, Any]:
        """Return empty updates for accumulated collections.

        Args:
            state (GraphState): Current investigation.

        Returns:
            dict[str, Any]: Empty merge updates.
        """
        return {
            "facts": {},
            "evidences": {},
            "pending_evidence_ids": [],
            "inspection_attempts": [],
        }

    def clear_pending(state: GraphState) -> dict[str, Any]:
        """Check preservation and explicitly replace the pending queue.

        Args:
            state (GraphState): State after empty updates.

        Returns:
            dict[str, Any]: Explicit pending-queue replacement.
        """
        assert state.pending_evidence_ids == [evidence.id]
        assert state.facts == {fact.id: fact}
        return {"pending_evidence_ids": Overwrite([])}

    builder = StateGraph(GraphState)
    builder.add_node("empty", no_additions)
    builder.add_node("clear", clear_pending)
    builder.add_edge(START, "empty")
    builder.add_edge("empty", "clear")
    builder.add_edge("clear", END)

    result = GraphState.model_validate(builder.compile().invoke(graph_state))

    assert result.pending_evidence_ids == []
    assert result.facts == {fact.id: fact}
    registered = result.evidences[str(evidence.id)]
    assert registered.alias == "E1"
    assert registered.model_dump(exclude={"alias"}) == evidence.model_dump(
        exclude={"alias"}
    )


def test_graph_revises_gaps_and_hypotheses_but_rejects_fact_rewrites(
    graph_state,
):
    evidence = make_evidence(1)
    fact = FactItem(id="F1", statement="Observed", evidence_ids=[evidence.id])
    hypothesis = HypothesisItem(
        id="H1",
        claim="Possible cause",
        root_cause_type="TEST_SCRIPT_BUG",
        status="possible",
    )
    graph_state = GraphState.model_validate(
        {
            **graph_state.model_dump(),
            "evidences": {str(evidence.id): evidence},
            "facts": {fact.id: fact},
            "hypotheses": {hypothesis.id: hypothesis},
        }
    )

    def revise(state: GraphState) -> dict[str, Any]:
        """Return revised reasoning without replacing the fact.

        Args:
            state (GraphState): Current reasoning state.

        Returns:
            dict[str, Any]: Complete replacement items for selected IDs.
        """
        gap = GapItem.model_validate(
            {
                **state.gaps["G1"].model_dump(),
                "status": "resolved",
                "rank": None,
                "resolving_fact_ids": [fact.id],
            }
        )
        revised = HypothesisItem.model_validate(
            {
                **state.hypotheses["H1"].model_dump(),
                "status": "favored",
            }
        )
        return {
            "gaps": {gap.id: gap},
            "hypotheses": {revised.id: revised},
            "investigating_gap_id": None,
        }

    builder = StateGraph(GraphState)
    builder.add_node("revise", revise)
    builder.add_edge(START, "revise")
    builder.add_edge("revise", END)
    result = GraphState.model_validate(builder.compile().invoke(graph_state))

    assert result.gaps["G1"].status == "resolved"
    assert result.hypotheses["H1"].status == "favored"
    assert result.facts["F1"] == fact

    def rewrite_fact(state: GraphState) -> dict[str, Any]:
        """Attempt a forbidden change to an established observation.

        Args:
            state (GraphState): Existing investigation state.

        Returns:
            dict[str, Any]: Conflicting fact under an existing ID.
        """
        changed = FactItem(
            id="F1",
            statement="Changed",
            evidence_ids=[evidence.id],
        )
        return {"facts": {changed.id: changed}}

    builder = StateGraph(GraphState)
    builder.add_node("rewrite", rewrite_fact)
    builder.add_edge(START, "rewrite")
    builder.add_edge("rewrite", END)

    with pytest.raises(ValueError, match="Updates are disabled"):
        builder.compile().invoke(result)
