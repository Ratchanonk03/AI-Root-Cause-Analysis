from copy import deepcopy

import pytest

from evals.utils import trace_util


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


def test_trace_tags_include_only_requested_source_fields():
    source = record()
    source["inputs"]["target_testcase"]["name"] = "case"
    source["tags"].update(report_type="ranorex", rank="bronze")
    original = deepcopy(source)
    assert trace_util.build_trace_tags(
        source, dataset_name="catalog.schema.dataset", dataset_id="dataset-id"
    ) == {
        "dataset_name": "catalog.schema.dataset",
        "dataset_id": "dataset-id",
        "dataset_record_id": "record-1",
        "testcase_name": "case",
        "testcase_run_id": "case-id",
        "report_name": "report",
        "report_id": "report-id",
        "dataset_tag.report_type": "ranorex",
        "dataset_tag.app_name": "SampleApp",
        "expected_root_cause_type": "TEST_SCRIPT_BUG",
        "difficulty": "MEDIUM",
    }
    assert source == original


@pytest.mark.parametrize("missing", [None, "", "   "])
def test_trace_tags_use_na_for_missing_null_and_blank_values(missing):
    source = {
        "tags": {"report_type": missing, "difficulty": missing},
        "expectations": {"root_cause_type": missing},
    }
    assert set(
        trace_util.build_trace_tags(
            source, dataset_name=missing, dataset_id=missing
        ).values()
    ) == {"N/A"}
    assert set(
        trace_util.build_trace_tags(
            {}, dataset_name=None, dataset_id=None
        ).values()
    ) == {"N/A"}
