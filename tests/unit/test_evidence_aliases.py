"""Verify stable report citations during evidence registration."""

from copy import deepcopy
from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.sources.file_source import FileSource
from data_models.evidence.sources.log_source import LogSource
from graphs.reducers import reduce_evidences
from graphs.schemas import GraphState, Input


def make_evidence(
    content: str,
    alias: str | None = None,
) -> EvidenceItem:
    """Create an observation from a shared report source.

    Args:
        content (str): Observation distinguishing the evidence identity.
        alias (str | None, optional): Assigned citation. Defaults to None.

    Returns:
        EvidenceItem: Validated report observation.
    """
    return EvidenceItem(
        source=LogSource(
            source_type="log", testcase_run_id="case-1",
            module_run_id="module-1", log_index=13,
        ),
        evidence_type="log_message", content=content, alias=alias,
    )


@pytest.mark.parametrize("alias", ["", "E0", "E01", "e1", " E1", "[E1]"])
def test_evidence_rejects_invalid_aliases(alias):
    with pytest.raises(ValidationError):
        make_evidence("Observed", alias=alias)


def test_alias_is_optional_and_does_not_change_observation_identity():
    observation = make_evidence("Observed")
    registered = make_evidence("Observed", alias="E1")

    assert observation.alias is None
    assert observation.id == registered.id


def test_reducer_assigns_aliases_without_mutating_input():
    first, second = make_evidence("First"), make_evidence("Second")
    incoming = {str(item.id): item for item in (first, second)}
    snapshot = deepcopy(incoming)

    result = reduce_evidences({}, incoming)

    assert result[str(first.id)].alias == "E1"
    assert result[str(second.id)].alias == "E2"
    assert incoming == snapshot
    assert first.alias is None
    assert result[str(first.id)] is not first


def test_reducer_continues_numbering_and_reuses_registered_aliases():
    first = make_evidence("First")
    registered = reduce_evidences({}, {str(first.id): first})
    second = make_evidence("Second")
    incoming = {str(item.id): item for item in (first, second)}
    snapshot = deepcopy((registered, incoming))

    result = reduce_evidences(registered, incoming)

    assert result[str(first.id)].alias == "E1"
    assert result[str(second.id)].alias == "E2"
    assert (registered, incoming) == snapshot
    assert reduce_evidences(result, incoming) == result
    assert reduce_evidences(result, {}) == result


def test_existing_alias_takes_precedence_over_incoming_alias():
    registered = make_evidence("Observed", alias="E3")
    repeated = make_evidence("Observed", alias="E99")

    result = reduce_evidences(
        {str(registered.id): registered}, {str(repeated.id): repeated},
    )

    assert result[str(registered.id)].alias == "E3"
    assert repeated.alias == "E99"


def test_reducer_reserves_supplied_aliases_before_allocating_missing_ones():
    unregistered = make_evidence("New observation")
    supplied = make_evidence("Restored observation", alias="E7")

    result = reduce_evidences(
        {}, {str(item.id): item for item in (unregistered, supplied)},
    )

    assert result[str(supplied.id)].alias == "E7"
    assert result[str(unregistered.id)].alias == "E8"


def test_reducer_registers_unaliased_seeded_current_evidence():
    observation = make_evidence("Observed")

    result = reduce_evidences({str(observation.id): observation}, {})

    assert result[str(observation.id)].alias == "E1"
    assert observation.alias is None


@pytest.mark.parametrize("split_across_updates", [False, True])
def test_reducer_rejects_alias_collisions(split_across_updates):
    first = make_evidence("First", alias="E1")
    second = make_evidence("Second", alias="E1")
    current = {str(first.id): first} if split_across_updates else {}
    incoming = {str(second.id): second}
    if not split_across_updates:
        incoming[str(first.id)] = first

    with pytest.raises(ValueError, match="already assigned"):
        reduce_evidences(current, incoming)


def test_alias_normalization_does_not_allow_observation_updates():
    first = EvidenceItem(
        source=FileSource(
            source_type="file", file_path="image.png", is_available=False,
        ),
        evidence_type="metadata", content="File reference", alias="E1",
    )
    changed = EvidenceItem(
        source=FileSource(
            source_type="file", file_path="image.png", is_available=True,
        ),
        evidence_type="metadata", content="File reference", alias="E99",
    )
    assert first.id == changed.id

    with pytest.raises(ValueError, match="Updates are disabled"):
        reduce_evidences({str(first.id): first}, {str(changed.id): changed})


def test_reducer_checks_evidence_dictionary_keys():
    observation = make_evidence("Observed")

    with pytest.raises(ValueError, match="does not match"):
        reduce_evidences({}, {"wrong-key": observation})


def test_serialized_evidence_preserves_aliases_and_registration():
    original = make_evidence("Observed", alias="E9")
    restored = EvidenceItem.model_validate_json(original.model_dump_json())

    result = reduce_evidences({}, {str(restored.id): restored.model_dump()})

    assert result[str(original.id)] == original
    assert result[str(original.id)].alias == "E9"


def test_direct_state_validation_rejects_duplicate_registered_aliases():
    first = make_evidence("First", alias="E1")
    second = make_evidence("Second", alias="E1")

    with pytest.raises(ValidationError, match="Duplicate evidence alias"):
        GraphState(
            input=Input(report_id="report-1", testcase_run_id="case-1"),
            evidences={str(item.id): item for item in (first, second)},
        )


def test_direct_state_construction_allows_evidence_before_registration():
    observation = make_evidence("Observed")
    state = GraphState(
        input=Input(report_id="report-1", testcase_run_id="case-1"),
        evidences={str(observation.id): observation},
    )

    assert state.evidences[str(observation.id)].alias is None


def test_compiled_graph_registers_seed_and_parallel_additions():
    seed = make_evidence("Seed")
    first, second = make_evidence("First"), make_evidence("Second")

    def add_first(state: GraphState) -> dict[str, Any]:
        """Add one observation after verifying seed registration.

        Args:
            state (GraphState): State after initial reducer application.

        Returns:
            dict[str, Any]: New evidence and an identical seed observation.
        """
        assert state.evidences[str(seed.id)].alias == "E1"
        return {"evidences": {str(item.id): item for item in (seed, first)}}

    def add_second(state: GraphState) -> dict[str, Any]:
        """Add another observation in a parallel branch.

        Args:
            state (GraphState): State before the parallel update.

        Returns:
            dict[str, Any]: A new observation.
        """
        return {"evidences": {str(second.id): second}}

    def validate_merged(state: GraphState) -> dict[str, Any]:
        """Check alias uniqueness after both branches merge.

        Args:
            state (GraphState): Merged investigation state.

        Returns:
            dict[str, Any]: No additional changes.
        """
        GraphState.model_validate(state)
        return {}

    builder = StateGraph(GraphState)
    builder.add_node("first", add_first)
    builder.add_node("second", add_second)
    builder.add_node("validate", validate_merged)
    builder.add_edge(START, "first")
    builder.add_edge(START, "second")
    builder.add_edge(["first", "second"], "validate")
    builder.add_edge("validate", END)
    initial = GraphState(
        input=Input(report_id="report-1", testcase_run_id="case-1"),
        evidences={str(seed.id): seed},
    )

    result = GraphState.model_validate(builder.compile().invoke(initial))

    assert result.evidences[str(seed.id)].alias == "E1"
    assert {item.alias for item in result.evidences.values()} == {
        "E1", "E2", "E3",
    }
    assert all(item.alias is None for item in (seed, first, second))


def test_fresh_graph_invocation_preserves_restored_sparse_aliases():
    first = make_evidence("First", alias="E4")
    second = make_evidence("Second", alias="E9")

    def keep_state(state: GraphState) -> dict[str, Any]:
        """Accept the restored state without adding observations.

        Args:
            state (GraphState): Restored investigation state.

        Returns:
            dict[str, Any]: No additional changes.
        """
        return {}

    builder = StateGraph(GraphState)
    builder.add_node("keep", keep_state)
    builder.add_edge(START, "keep")
    builder.add_edge("keep", END)
    state = GraphState(
        input=Input(report_id="report-1", testcase_run_id="case-1"),
        evidences={str(item.id): item for item in (first, second)},
    )
    restored = GraphState.model_validate_json(state.model_dump_json())

    result = GraphState.model_validate(builder.compile().invoke(restored))

    assert result.evidences[str(first.id)].alias == "E4"
    assert result.evidences[str(second.id)].alias == "E9"
