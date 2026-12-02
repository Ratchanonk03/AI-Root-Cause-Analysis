"""Keep unsearched, unsuccessful, and unavailable sources distinct."""

import pytest

from graphs.inspection_coverage import build_inspection_coverage
from graphs.schemas.inspection_attempt import InspectionAttempt
from llms.contracts import EvidenceResponse
from llms.inspector_capability import InspectorCapability


def test_unsearched_work_items_are_not_reported_as_no_matches():
    capabilities = [
        InspectorCapability(inspector=name, available=True, scope="Test scope")
        for name in ("report", "azure_dev_ops")
    ]
    attempt = InspectionAttempt(
        id="report-1",
        gap_id="gap-1",
        inspector="report",
        executed=True,
        input={
            "evidence_request": {
                "target": "module",
                "objective": "Inspect failure",
                "preferred_types": [],
            }
        },
        outcome="exhausted",
        output=EvidenceResponse(status="exhausted"),
    )
    coverage = {
        item.inspector: item
        for item in build_inspection_coverage(
            capabilities,
            [attempt],
            stop_reason="budget_reached",
        )
    }
    assert coverage["report"].status == "completed"
    assert coverage["report"].last_outcome == "exhausted"
    assert coverage["azure_dev_ops"].status == "not_inspected"
    assert coverage["azure_dev_ops"].executed_count == 0
    assert "was not inspected" in coverage["azure_dev_ops"].explanation
    assert "budget" in coverage["azure_dev_ops"].explanation
    assert coverage["code"].status == "unavailable"


@pytest.mark.parametrize("executed", [False, True])
def test_preparation_and_execution_failures_remain_visible(executed):
    attempt = InspectionAttempt(
        id="failed",
        gap_id="gap-1",
        inspector="code",
        executed=executed,
        input={
            "evidence_request": {
                "target": "repository",
                "objective": "Inspect assertion",
                "preferred_types": [],
            }
        },
        outcome="error",
        error="Service request failed.",
    )
    coverage = build_inspection_coverage(
        [], [attempt], stop_reason="exhausted"
    )
    code = next(item for item in coverage if item.inspector == "code")
    assert code.status == "failed"
    assert code.executed_count == int(executed)
    assert code.explanation == "Service request failed."


def test_blocked_follow_up_does_not_hide_completed_inspection():
    first = InspectionAttempt(
        id="first",
        gap_id="gap-1",
        inspector="code",
        executed=True,
        input={
            "evidence_request": {
                "target": "repository",
                "objective": "Read assertion",
                "preferred_types": [],
            }
        },
        outcome="partial",
        output=EvidenceResponse(status="partial"),
    )
    blocked = InspectionAttempt(
        id="blocked",
        gap_id="gap-1",
        inspector="code",
        executed=False,
        input={
            "evidence_request": {
                "target": "repository",
                "objective": "Read assertion again",
                "preferred_types": [],
            }
        },
        outcome="error",
        error="No new evidence justifies this follow-up.",
    )
    coverage = build_inspection_coverage(
        [],
        [first, blocked],
        stop_reason="exhausted",
    )
    code = next(item for item in coverage if item.inspector == "code")
    assert code.status == "completed"
    assert code.last_outcome == "error"
    assert code.executed_count == 1
    assert "earlier inspection completed" in code.explanation
