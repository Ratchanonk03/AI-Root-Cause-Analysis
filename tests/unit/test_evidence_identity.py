"""Check deterministic identities for individual evidence observations."""

import pytest

from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.sources.log_source import LogSource


@pytest.fixture
def observation() -> EvidenceItem:
    """Provide a cited report observation.

    Returns:
        EvidenceItem: A log message with a stable source identity.
    """
    return EvidenceItem(
        source=LogSource(
            source_type="log", testcase_run_id="case-1",
            module_run_id="module-1", log_index=13,
        ),
        evidence_type="log_message",
        content="Self should not exist",
    )


def test_identical_observations_have_identical_ids(observation):
    duplicate = EvidenceItem.model_validate(observation.model_dump())

    assert observation.id == duplicate.id


@pytest.mark.parametrize(
    "changes",
    [
        {"content": "A product row is visible"},
        {"evidence_type": "metadata"},
        {"source": LogSource(
            source_type="log", testcase_run_id="case-1",
            module_run_id="module-1", log_index=14,
        )},
    ],
)
def test_each_identity_component_distinguishes_observations(
    observation, changes
):
    revised = EvidenceItem.model_validate({
        **observation.model_dump(), **changes,
    })

    assert observation.id != revised.id


def test_content_identity_preserves_none_empty_whitespace_and_unicode(
    observation,
):
    contents = [None, "", " ", "text", "text ", "ข้อความ"]
    identities = {
        EvidenceItem.model_validate({
            **observation.model_dump(), "content": content,
        }).id
        for content in contents
    }

    assert len(identities) == len(contents)


def test_identity_survives_json_round_trip(observation):
    restored = EvidenceItem.model_validate_json(observation.model_dump_json())

    assert restored.id == observation.id
    assert restored.content == observation.content


def test_identity_does_not_depend_on_input_mapping_order(observation):
    values = observation.model_dump()
    reversed_values = dict(reversed(list(values.items())))

    assert EvidenceItem.model_validate(values).id == (
        EvidenceItem.model_validate(reversed_values).id
    )
