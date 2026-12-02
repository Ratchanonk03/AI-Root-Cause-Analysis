"""Build trace tags for evaluation records."""

from typing import Any


def tag_value(value: Any) -> str:
    """Represent missing or blank trace tag values consistently.

    Args:
        value (Any): Source value to normalize.

    Returns:
        str: Trimmed value or N/A when missing or blank.
    """
    return "N/A" if value is None else str(value).strip() or "N/A"


def build_trace_tags(
    record: dict[str, Any], *, dataset_name: str, dataset_id: str
) -> dict[str, str]:
    """Extract source identifiers and evaluation labels.

    Args:
        record (dict[str, Any]): Source dataset record.
        dataset_name (str): Dataset name recorded on the trace.
        dataset_id (str): Dataset identifier recorded on the trace.

    Returns:
        dict[str, str]: Normalized trace tags.
    """
    inputs = record.get("inputs") or {}
    testcase = inputs.get("target_testcase") or {}
    tags = record.get("tags") or {}
    expected = record.get("expectations") or {}
    values = {
        "dataset_name": dataset_name,
        "dataset_id": dataset_id,
        "dataset_record_id": record.get("dataset_record_id"),
        "testcase_name": testcase.get("name"),
        "testcase_run_id": testcase.get("run_id"),
        "report_name": tags.get("report_name"),
        "report_id": tags.get("report_run_id"),
        "dataset_tag.report_type": tags.get("report_type"),
        "dataset_tag.app_name": tags.get("app_name"),
        "expected_root_cause_type": expected.get("root_cause_type"),
        "difficulty": tags.get("difficulty"),
    }
    result = {key: tag_value(value) for key, value in values.items()}
    for key in ("expected_root_cause_type", "difficulty"):
        if result[key] != "N/A":
            result[key] = "_".join(result[key].upper().split())
    return result
