from types import SimpleNamespace

import pandas as pd
import pytest

from evals.utils import checkpoint_util, data_util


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


def test_checkpoint_reuses_completed_rows_and_invalidates_changed_inputs(
    mocker, tmp_path
):
    evaluate = mocker.patch.object(
        checkpoint_util.mlflow.genai,
        "evaluate",
        return_value=SimpleNamespace(
            result_df=pd.DataFrame([{"outputs": {"root_cause": "saved"}}]),
            run_id="saved-run",
        ),
    )
    data = data_util.prepare_evaluation_data([record()])
    checkpoint_util.evaluate_checkpointed(
        data, None, [], tmp_path, 2, "model-a"
    )
    checkpoint_util.evaluate_checkpointed(
        data, None, [], tmp_path, 2, "model-a"
    )
    assert evaluate.call_count == 1
    assert len(list(tmp_path.glob("*.json"))) == 1
    checkpoint_util.evaluate_checkpointed(
        data, None, [], tmp_path, 2, "model-b"
    )
    assert evaluate.call_count == 2


def test_checkpoint_retries_failed_rows(mocker, tmp_path):
    evaluate = mocker.patch.object(
        checkpoint_util.mlflow.genai,
        "evaluate",
        return_value=SimpleNamespace(
            result_df=pd.DataFrame([{"error": "prediction failed"}]),
            run_id="failed-run",
        ),
    )
    data = data_util.prepare_evaluation_data([record()])
    with pytest.raises(RuntimeError, match="Evaluation failed"):
        checkpoint_util.evaluate_checkpointed(
            data, None, [], tmp_path, 1, "scope"
        )
    assert not list(tmp_path.glob("*.json"))
    evaluate.return_value = SimpleNamespace(
        result_df=pd.DataFrame([{"error": None}]), run_id="ok"
    )
    checkpoint_util.evaluate_checkpointed(data, None, [], tmp_path, 1, "scope")
    assert evaluate.call_count == 2
