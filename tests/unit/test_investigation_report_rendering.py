"""Verify report relationships, provenance, and missing-data presentation."""

from copy import deepcopy

import pytest
from bs4 import BeautifulSoup

from reporting import render_investigation_report
from reporting.adapters import adapt_json_record


def _case():
    fact = {
        "id": "F1",
        "statement": "Recorded fact",
        "evidence_ids": ["global-evidence"],
    }
    hypothesis = {
        "id": "H1",
        "claim": "Model claim",
        "status": "favored",
        "root_cause_type": "TEST_SCRIPT_BUG",
        "gap_ids": ["G1"],
        "reasons": [
            {
                "explanation": "Supports claim",
                "stance": "supports",
                "fact_ids": ["F1"],
            },
            {
                "explanation": "Opposes claim",
                "stance": "contradicts",
                "fact_ids": ["F1"],
            },
        ],
    }
    attempt = {
        "id": "attempt-1",
        "gap_id": "G1",
        "inspector": "report",
        "executed": True,
        "outcome": "partial",
        "input": {
            "evidence_request": {
                "target": "Failure logs",
                "objective": "Find selector",
            }
        },
        "output": {
            "status": "partial",
            "response_message": "See E1.\nExact wording.",
            "limitations": ["Selector not identified."],
            "new_evidence_list": [
                {
                    "id": "local-evidence",
                    "content": "Local observation",
                    "source": {"url": "https://example.com/item"},
                }
            ],
        },
    }
    state = {
        "input": {"testcase_name": "Example"},
        "hypotheses": {
            "H1": hypothesis,
            "H2": {**hypothesis, "id": "H2", "status": "possible"},
        },
        "facts": {"F1": fact},
        "evidences": {
            "global-evidence": {
                "id": "global-evidence",
                "alias": "E1",
                "content": "Global observation",
                "source": {"file_path": "report.json"},
            }
        },
        "gaps": {
            "G1": {
                "id": "G1",
                "question": "Which selector?",
                "status": "open",
                "related_fact_ids": ["F1"],
            }
        },
        "inspection_attempts": [attempt],
        "stop_reason": "budget_reached",
        "result": {
            "type": "TEST_SCRIPT_BUG",
            "confidence": 0.78,
            "description": "Recorded diagnosis",
        },
    }
    case = adapt_json_record(state, 1)
    case.metadata["budget_feedback"] = {
        "attempt-1": {"inspector_model_calls_remaining": 0}
    }
    return case


def _soup(cases):
    return BeautifulSoup(render_investigation_report(cases), "html.parser")


def test_report_nests_reasons_facts_evidence_and_gap_inspections():
    soup = _soup([_case()])
    hypothesis = next(
        item
        for item in soup.select("details")
        if item.summary.get_text().startswith("H1 —")
    )
    assert hypothesis.has_attr("open")
    assert "Supporting reasons" in hypothesis.get_text()
    assert "Opposing reasons" in hypothesis.get_text()
    assert "Supports claim" in hypothesis.get_text()
    assert "Opposes claim" in hypothesis.get_text()
    assert "Recorded fact" in hypothesis.get_text()
    assert "Global observation" in hypothesis.get_text()
    assert "Which selector?" in hypothesis.get_text()
    assert "Selector not identified." in hypothesis.get_text()
    assert "See E1.\nExact wording." in hypothesis.get_text()


def test_shared_items_and_multiple_cases_have_unique_working_anchors():
    case = _case()
    soup = _soup([case, deepcopy(case)])
    ids = [item["id"] for item in soup.select("[id]")]
    assert len(ids) == len(set(ids))
    assert all(link["href"][1:] in ids for link in soup.select('a[href^="#"]'))


def test_local_and_global_evidence_remain_distinct():
    soup = _soup([_case()])
    local = next(
        item
        for item in soup.select("details")
        if item.summary.get_text() == "E1 · invocation-local evidence"
    )
    assert "Local observation" in local.get_text()
    assert "Global observation" not in local.get_text()
    assert "Global observation" in soup.get_text()


def test_compact_inspector_counts_executed_invocations_and_mixed_outcomes():
    case = _case()
    case.state["inspection_attempts"].extend(
        [
            {
                "id": "failed",
                "inspector": "report",
                "gap_id": "G1",
                "executed": True,
                "outcome": "error",
                "error": "Network failure",
            },
            {
                "id": "blocked",
                "inspector": "report",
                "gap_id": "G1",
                "executed": False,
                "outcome": "error",
                "error": (
                    "Inspector model-call budget exhausted for this turn."
                ),
            },
        ]
    )
    soup = _soup([case])
    row = next(
        row
        for row in soup.select("tr")
        if row.find("a") and row.find("a").get_text() == "Report"
    )
    assert [cell.get_text() for cell in row.select("td")][1:] == [
        "2",
        "Failure logs; Not recorded",
        "Mixed",
        "True",
    ]
    assert "Network failure" in soup.get_text()


def test_missing_history_is_not_zero_invocations():
    case = adapt_json_record(
        {"root_cause": {"type": "UNKNOWN", "description": "No detail"}}, 1
    )
    soup = _soup([case])
    row = next(
        row
        for row in soup.select("tr")
        if row.find("a") and row.find("a").get_text() == "Report"
    )
    assert row.select("td")[1].get_text() == "Not recorded"
    assert "Not included in input." in soup.get_text()
    assert "No hypotheses recorded." not in soup.get_text()


def test_fact_labels_follow_investigation_order_not_diagnosis_subset():
    case = _case()
    case.state["facts"] = {
        "first-uuid": {
            "id": "first-uuid",
            "statement": "First observed fact",
            "evidence_ids": [],
        },
        "second-uuid": {
            "id": "second-uuid",
            "statement": "Second observed fact",
            "evidence_ids": [],
        },
    }
    case.diagnosis["facts"] = [case.state["facts"]["second-uuid"]]
    for hypothesis in case.state["hypotheses"].values():
        hypothesis["reasons"][0]["fact_ids"] = ["first-uuid"]
        hypothesis["reasons"][1]["fact_ids"] = ["second-uuid"]
    soup = _soup([case])
    summaries = [item.get_text() for item in soup.select("summary")]
    assert "F1 — First observed fact" in summaries
    assert "F2 — Second observed fact" in summaries


def test_null_inspection_history_does_not_claim_zero_invocations():
    case = _case()
    case.state["inspection_attempts"] = None
    soup = _soup([case])
    row = next(
        row
        for row in soup.select("tr")
        if row.find("a") and row.find("a").get_text() == "Report"
    )
    assert row.select("td")[1].get_text() == "Not recorded"


@pytest.mark.parametrize(
    "remaining,expected", [(0, "True"), (2, "False"), (None, "Not recorded")]
)
def test_compact_budget_preserves_unknown_status(remaining, expected):
    case = _case()
    case.metadata["budget_feedback"] = {
        "attempt-1": {"inspector_model_calls_remaining": remaining}
    }
    soup = _soup([case])
    row = next(
        row
        for row in soup.select("tr")
        if row.find("a") and row.find("a").get_text() == "Report"
    )
    assert row.select("td")[-1].get_text() == expected


def test_budget_stop_preserves_open_gaps_and_marks_incomplete_investigation():
    soup = _soup([_case()])
    assert (
        "Investigation incomplete — evidence budget reached."
        in soup.get_text()
    )
    assert "Which selector? · open" in soup.get_text()
    assert "78%" in soup.get_text()


def test_unassigned_gaps_are_visible_without_hypothesis_history():
    case = _case()
    del case.state["hypotheses"]
    soup = _soup([case])
    assert "Unassigned questions" in soup.get_text()
    assert "Which selector?" in soup.get_text()


def test_text_is_escaped_and_non_http_sources_are_not_links():
    case = _case()
    case.state["hypotheses"]["H1"]["claim"] = '<script>alert("x")</script>'
    case.state["evidences"]["global-evidence"]["source"] = {
        "url": "javascript:alert(1)",
        "malformed": "http://[",
    }
    soup = _soup([case])
    assert len(soup.find_all("script")) == 1
    assert '<script>alert("x")</script>' in soup.get_text()
    assert not soup.select('a[href^="javascript:"]')


def test_evaluation_is_separate_and_collapsed():
    case = _case()
    case.evaluation = {
        "assessments": [
            {
                "assessment_name": "root_cause_type",
                "expectation": {"value": "EVOLUTION"},
            }
        ]
    }
    soup = _soup([case])
    comparison = next(
        item
        for item in soup.select("details")
        if item.summary.get_text() == "Evaluation comparison"
    )
    assert not comparison.has_attr("open")
    assert "EVOLUTION" in comparison.get_text()
    assert "TEST_SCRIPT_BUG" in comparison.get_text()
