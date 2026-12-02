"""Verify saved-output compatibility and read-only trace retrieval."""

import json
import os
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from reporting import load_databricks_cases, load_json_cases
from reporting.adapters import adapt_json_record, budget_reached

RUN_ID = "a" * 32
HOST = "https://example.azuredatabricks.net"


def _state():
    return {
        "input": {"testcase_name": "Example", "testcase_run_id": "case-run"},
        "hypotheses": {
            "H1": {
                "id": "H1",
                "claim": "Incorrect selector",
                "status": "possible",
                "root_cause_type": "TEST_SCRIPT_BUG",
                "gap_ids": ["G1"],
                "reasons": [
                    {
                        "explanation": "Selector mismatch",
                        "stance": "supports",
                        "fact_ids": ["F1"],
                    }
                ],
            },
        },
        "facts": {
            "F1": {
                "id": "F1",
                "statement": "Element differs",
                "evidence_ids": ["E1"],
            }
        },
        "evidences": {
            "E1": {"id": "E1", "content": "Recorded log", "source": {}}
        },
        "gaps": {
            "G1": {"id": "G1", "question": "Which selector?", "status": "open"}
        },
        "inspection_attempts": [],
        "result": None,
        "stop_reason": "budget_reached",
    }


def _trace(trace_id="trace-1", payload=None):
    state = _state() if payload is None else payload
    graph = SimpleNamespace(span_id="graph", parent_id="root", outputs=state)
    feedback = {
        "attempt": {"id": "attempt-1"},
        "inspector_model_calls_remaining": 0,
    }
    tool = SimpleNamespace(
        span_id="tool",
        parent_id="graph",
        outputs={"messages": [{"kwargs": {"content": json.dumps(feedback)}}]},
    )
    return SimpleNamespace(
        info=SimpleNamespace(
            trace_id=trace_id,
            tags={"module": "graph", "dataset_record_id": trace_id},
            assessments=[],
        ),
        data=SimpleNamespace(
            spans=[graph, tool],
            response=None,
            request=json.dumps(
                {"target_testcase": {"name": "Example", "duration_ms": "1200"}}
            ),
        ),
    )


class _Page(list):
    def __init__(self, traces, token=None):
        super().__init__(traces)
        self.token = token


def _client(monkeypatch):
    client = MagicMock()
    client.get_run.return_value.info = SimpleNamespace(
        experiment_id="123",
        run_name="Existing run",
    )
    monkeypatch.setattr("mlflow.MlflowClient", lambda **kwargs: client)
    return client


@pytest.mark.parametrize("shape", ["state", "diagnosis", "wrapper"])
def test_load_json_preserves_supported_payloads(tmp_path, shape):
    diagnosis = {
        "type": "UNKNOWN",
        "description": "Uncertain",
        "facts": [],
        "reasons": [],
        "evidence_list": [],
    }
    payload = {
        "state": _state(),
        "diagnosis": diagnosis,
        "wrapper": {"root_cause": diagnosis},
    }[shape]
    source = tmp_path / "output.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    case = load_json_cases(source)[0]
    assert case.error is None
    assert (case.state is not None) == (shape == "state")
    assert (case.diagnosis is not None) == (shape != "state")


def test_json_list_keeps_good_entries_and_reports_bad_entries(tmp_path):
    source = tmp_path / "output.json"
    source.write_text(json.dumps([_state(), 7, {"unsupported": True}]))
    cases = load_json_cases(source)
    assert cases[0].error is None
    assert all(case.error for case in cases[1:])


@pytest.mark.parametrize("document", ["{", "null", "42"])
def test_invalid_json_document_fails(tmp_path, document):
    source = tmp_path / "output.json"
    source.write_text(document)
    with pytest.raises(ValueError):
        load_json_cases(source)


def test_adaptation_preserves_missing_history_and_does_not_mutate_input():
    record = _state()
    del record["inspection_attempts"]
    before = deepcopy(record)
    case = adapt_json_record(record, 1)
    assert "inspection_attempts" not in case.state
    assert record == before


def test_missing_references_are_warnings_not_fabricated_items():
    record = _state()
    record["evidences"] = {}
    case = adapt_json_record(record, 1)
    assert any("missing item E1" in warning for warning in case.warnings)
    assert case.state["evidences"] == {}


def test_malformed_nested_inspection_is_a_case_error():
    record = _state()
    record["inspection_attempts"] = [{"input": "invalid"}]
    assert adapt_json_record(record, 1).error


def test_unrecognized_reason_stance_is_not_silently_discarded():
    record = _state()
    record["hypotheses"]["H1"]["reasons"][0]["stance"] = "unclear"
    assert "supports/contradicts" in adapt_json_record(record, 1).error


@pytest.mark.parametrize(
    "attempt,feedback,expected",
    [
        ({"outcome": "exhausted"}, None, None),
        ({}, {"inspector_model_calls_remaining": 0}, True),
        ({}, {"inspector_model_calls_remaining": 1}, False),
        ({}, {"inspector_model_calls_remaining": False}, None),
        (
            {"error": "Inspector model-call budget exhausted for this turn."},
            None,
            True,
        ),
        (
            {"output": {"limitations": ["budget might be relevant"]}},
            None,
            None,
        ),
    ],
)
def test_budget_requires_explicit_information(attempt, feedback, expected):
    assert budget_reached(attempt, feedback) is expected


def test_databricks_pages_traces_and_keeps_individual_errors(monkeypatch):
    client = _client(monkeypatch)
    first, second = _trace("trace-1"), _trace("trace-2")
    scorer = _trace("scorer")
    scorer.info.tags = {"module": "scorer"}
    client.search_traces.side_effect = [
        _Page([first, scorer], "next"),
        _Page([second]),
    ]
    client.get_trace.side_effect = [
        first,
        RuntimeError("Missing trace payload"),
    ]
    monkeypatch.setenv("DATABRICKS_HOST", "https://previous.example")
    cases = load_databricks_cases(
        f"{HOST}/ml/experiments/123/evaluation-runs/{RUN_ID}/details"
    )
    assert len(cases) == 2
    assert cases[0].error is None
    assert "Missing trace payload" in cases[1].error
    assert cases[0].metadata["duration_ms"] == "1200"
    assert (
        cases[0].metadata["budget_feedback"]["attempt-1"][
            "inspector_model_calls_remaining"
        ]
        == 0
    )
    assert (
        client.search_traces.call_args_list[1].kwargs["page_token"] == "next"
    )
    assert os.environ["DATABRICKS_HOST"] == "https://previous.example"


def test_databricks_restores_unset_host_after_run_failure(monkeypatch):
    client = _client(monkeypatch)
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)
    client.get_run.side_effect = RuntimeError("Unauthorized")
    with pytest.raises(RuntimeError, match="Unauthorized"):
        load_databricks_cases(RUN_ID, host=HOST)
    assert "DATABRICKS_HOST" not in os.environ


def test_databricks_rejects_conflicting_host(monkeypatch):
    client = _client(monkeypatch)
    with pytest.raises(ValueError, match="conflicts"):
        load_databricks_cases(
            f"{HOST}/runs/{RUN_ID}", host="https://different.example"
        )
    client.get_run.assert_not_called()


def test_databricks_without_traces_produces_error_entry(monkeypatch):
    client = _client(monkeypatch)
    client.search_traces.return_value = _Page([])
    assert (
        "No investigation traces"
        in load_databricks_cases(RUN_ID, host=HOST)[0].error
    )
