"""Verify exact failure windows and their graph evidence."""

import json
from copy import deepcopy

import pytest

from graphs.report_evidence import build_initial_report_evidence
from llms.agents.report_inspector.context import (
    build_report_failure_context,
)


def test_failure_view_preserves_outline_exact_values_and_references(
    navigation_report,
):
    """Summarize all modules while keeping exact failure observations.

    Args:
        navigation_report (ReportModel): Parsed report fixture.
    """
    testcase = navigation_report.testcases[0]
    original = deepcopy(testcase.to_dict())
    result = build_report_failure_context(testcase)
    assert result["data"] == {"batch": "B1"}
    assert [module["result"] for module in result["module_summary"]] == [
        "SUCCESS",
        "FAILED",
    ]
    assert result["total_failure_count"] == 2
    failure = result["failure_details"][0]
    assert failure["focus_log_index"] == 40
    assert failure["source"]["module_run_id"] == "validation-run"
    assert failure["logs"][1]["message"] == "Expected Set 4, actual Set 1"
    assert failure["logs"][1]["image"] == "failure.jpg"
    assert testcase.to_dict() == original


def test_truncation_and_overlapping_windows_are_explicit(navigation_report):
    """Bound details without duplicating evidence from overlapping windows.

    Args:
        navigation_report (ReportModel): Parsed report fixture.
    """
    testcase = navigation_report.testcases[0]
    result = build_report_failure_context(testcase, max_failures=1)
    assert result["total_failure_count"] == 2
    assert result["omitted_failure_count"] == 1
    evidence = build_initial_report_evidence(navigation_report, testcase)
    logs = [item for item in evidence if item.evidence_type == "log_message"]
    assert [item.source.log_index for item in logs] == [30, 40, 50]
    assert len({item.id for item in evidence}) == len(evidence)
    metadata = json.loads(evidence[0].content)
    assert metadata["testcase"]["module_summary"][0]["name"] == "UpdateTestDetail"
    assert "logs" not in metadata["testcase"]["failure_details"][0]


def test_missing_levels_and_failure_messages_are_not_invented(
    navigation_report,
):
    """Retain failed modules even when no explicit error log exists.

    Args:
        navigation_report (ReportModel): Parsed report fixture.
    """
    testcase = navigation_report.testcases[0]
    for log in testcase.modules[1].logs:
        log.level = None
    result = build_report_failure_context(testcase)
    assert result["failure_details"] == []
    assert result["module_summary"][1]["result"] == "FAILED"
    assert result["module_summary"][1]["log_count"] == 3


@pytest.mark.parametrize(
    "bounds", [{"before": 6}, {"after": -1}, {"max_failures": True}]
)
def test_invalid_context_bounds(navigation_report, bounds):
    """Reject invalid context bounds.

    Args:
        navigation_report (ReportModel): Parsed report fixture.
        bounds (dict): Invalid context bounds.
    """
    with pytest.raises(ValueError):
        build_report_failure_context(navigation_report.testcases[0], **bounds)
