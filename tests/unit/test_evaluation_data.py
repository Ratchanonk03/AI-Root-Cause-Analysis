from copy import deepcopy

import pytest

from evals.utils import data_util


def record(record_id="record-1", status="audited"):
    return {
        "dataset_record_id": record_id,
        "tags": {
            "status": status,
            "report_name": "report",
            "report_run_id": "report-id",
            "root_cause_type": " test script bug ",
            "difficulty": " medium ",
            "app_name": "SampleApp",
        },
        "inputs": {"target_testcase": {"run_id": "case-id"}},
        "expectations": {
            "root_cause_type": " test script bug ",
            "root_cause_description": "Incorrect expected value.",
        },
    }


def test_selection_preserves_expectations_without_leaking_to_inputs():
    source = [record(), record("record-2"), record("pending", "pending")]
    original = deepcopy(source)
    data = data_util.prepare_evaluation_data(source, ["record-2"])
    assert len(data) == 1
    assert data[0]["inputs"]["dataset_record_id"] == "record-2"
    assert "root_cause_type" not in data[0]["inputs"]
    assert data[0]["expectations"]["root_cause_type"] == "TEST_SCRIPT_BUG"
    assert source == original


def test_allow_pending_selects_pending_and_audited_rows():
    source = [
        record("audited"),
        record("pending", "PENDING"),
        record("rejected", "REJECTED"),
    ]

    data = data_util.prepare_evaluation_data(source, allow_pending=True)

    assert {row["inputs"]["dataset_record_id"] for row in data} == {
        "audited",
        "pending",
    }


def test_allow_pending_still_validates_labels():
    source = record(status="PENDING")
    source["tags"]["difficulty"] = "# one of {EASY, MEDIUM, HARD} #"

    with pytest.raises(ValueError, match="Invalid difficulty"):
        data_util.prepare_evaluation_data([source], allow_pending=True)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("root_cause_type", "ENVIRONMENT", "Conflicting root-cause types"),
        (
            "difficulty",
            "# one of {EASY, MEDIUM, HARD, EDGE_CASE} #",
            "Invalid difficulty",
        ),
    ],
)
def test_audited_record_requires_consistent_completed_tags(
    field, value, error
):
    source = record()
    source["tags"][field] = value

    with pytest.raises(ValueError, match=error):
        data_util.prepare_evaluation_data([source])


@pytest.mark.parametrize(
    "records, ids",
    [
        ([], None),
        ([record(), record()], None),
        ([record()], ["missing"]),
        ([record(status="pending")], ["record-1"]),
    ],
)
def test_invalid_selection_fails(records, ids):
    with pytest.raises(ValueError):
        data_util.prepare_evaluation_data(records, ids)
