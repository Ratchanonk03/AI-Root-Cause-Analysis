"""Validate references in the final root-cause report."""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from data_models.evidence.evidence_item import EvidenceItem
from data_models.root_cause.root_cause_item import RootCauseItem


@pytest.fixture
def report_values():
    """Build a report whose facts cite its included evidence.

    Returns:
        dict: Values for a valid final root-cause result.
    """
    evidence = EvidenceItem.model_validate({
        "source": {"source_type": "log", "module_run_id": "module-1"},
        "evidence_type": "log_message",
        "content": "Self should not exist",
    })
    return {
        "type": "UNKNOWN",
        "description": "The failing repository item is unidentified.",
        "reason": "The report names only Self.",
        "facts": [{
            "id": "F1",
            "statement": "A non-existence assertion failed.",
            "evidence_ids": [str(evidence.id)],
        }],
        "reasons": [],
        "limitations": [{
            "gap_id": "G1",
            "missing_information": "The exact repository item",
            "unresolved_reason": "Code inspection was unavailable.",
            "impact": "The cause cannot be classified.",
        }],
        "evidence_list": [evidence],
    }


def test_final_report_accepts_traceable_reasoning(report_values):
    result = RootCauseItem.model_validate(report_values)

    assert result.facts[0].evidence_ids == [result.evidence_list[0].id]
    assert result.limitations[0].gap_id == "G1"


@pytest.mark.parametrize("field", ["facts", "reasons", "limitations"])
def test_final_report_requires_structured_lists(report_values, field):
    report_values.pop(field)

    with pytest.raises(ValidationError, match=field):
        RootCauseItem.model_validate(report_values)


def test_final_report_rejects_fact_citing_missing_evidence(report_values):
    report_values["facts"][0]["evidence_ids"] = [str(uuid4())]

    with pytest.raises(ValidationError, match="cites missing evidence"):
        RootCauseItem.model_validate(report_values)


def test_final_report_rejects_reason_citing_missing_fact(report_values):
    report_values["reasons"] = [{
        "explanation": "The assertion is outdated.",
        "fact_ids": ["F2"],
        "stance": "supports",
    }]

    with pytest.raises(ValidationError, match="cites a missing fact"):
        RootCauseItem.model_validate(report_values)
