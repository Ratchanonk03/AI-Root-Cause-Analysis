"""Validate nested graph construction settings before creating nodes."""

import pytest
from langchain_core.language_models.fake_chat_models import (
    GenericFakeChatModel,
)
from pydantic import ValidationError

from config import InvestigationConfig, ReasoningRetryOverrides
from graphs.builder import InvestigationDependencies
from llms.agents.evidence_finder import EvidenceFinderAgent
from llms.agents.image_inspector.agent import ImageInspectorAgent


@pytest.fixture
def settings() -> dict:
    """Supply valid nested settings using actual model instances.

    Returns:
        dict: Required settings for every graph node.
    """
    model = GenericFakeChatModel(messages=iter([]))
    values = {
        name: model
        for name in (
            "extract_facts",
            "update_hypotheses",
            "identify_gap",
            "find_evidence",
            "finalize_root_cause",
        )
    }
    values["find_evidence"] = EvidenceFinderAgent(model)
    return values


def test_nested_dictionary_validates_and_preserves_model_instances(settings):
    config = InvestigationDependencies.model_validate(settings)
    for name in settings:
        assert getattr(config, name) is settings[name]
    assert isinstance(config.find_evidence, EvidenceFinderAgent)


@pytest.mark.parametrize(
    "name",
    [
        "extract_facts",
        "update_hypotheses",
        "identify_gap",
        "find_evidence",
        "finalize_root_cause",
    ],
)
def test_every_node_configuration_is_required(settings, name):
    settings.pop(name)
    with pytest.raises(ValidationError, match="Field required"):
        InvestigationDependencies.model_validate(settings)


@pytest.mark.parametrize("invalid", [-1, True, False, 1.5, "1", None])
def test_invalid_structured_retry_limit_is_rejected(settings, invalid):
    with pytest.raises(ValidationError):
        InvestigationConfig(max_retries=invalid)


@pytest.mark.parametrize("invalid", [0, -1, True, False, 1.5, "6", None])
def test_invalid_evidence_model_limit_is_rejected(settings, invalid):
    with pytest.raises(ValidationError):
        InvestigationConfig(max_model_calls=invalid)


@pytest.mark.parametrize("location", ["graph", "reasoning", "evidence"])
def test_unknown_configuration_keys_are_rejected(settings, location):
    with pytest.raises(ValidationError, match="Extra inputs"):
        if location == "graph":
            InvestigationDependencies(
                **settings, hypothesis=settings["update_hypotheses"]
            )
        elif location == "reasoning":
            ReasoningRetryOverrides(retry=1)
        else:
            InvestigationConfig(evidence_budget=10)


def test_retired_inspector_fields_are_rejected(settings):
    settings["code_inspector"] = object.__new__(
        ImageInspectorAgent,
    )
    with pytest.raises(ValidationError):
        InvestigationDependencies.model_validate(settings)


def test_model_instance_is_required(settings):
    settings["identify_gap"] = "model-name"
    with pytest.raises(ValidationError):
        InvestigationDependencies.model_validate(settings)
