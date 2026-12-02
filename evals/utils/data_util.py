"""Select and validate evaluation records."""

from copy import deepcopy
from typing import Any

from data_models.root_cause.root_cause_type import RootCauseType


def prepare_evaluation_data(
    records: list[dict[str, Any]],
    record_ids: list[str] | None = None,
    *,
    allow_pending: bool = False,
) -> list[dict[str, Any]]:
    """Select eligible rows without exposing expectations to the agent.

    Args:
        records (list[dict[str, Any]]): Dataset records to select from.
        record_ids (list[str] | None, optional): IDs to select.
            Defaults to None.
        allow_pending (bool, optional): Include pending rows.
            Defaults to False.

    Returns:
        list[dict[str, Any]]: Validated evaluation inputs and expectations.

    Raises:
        ValueError: Records are invalid or no eligible records are selected.
    """
    requested = set(record_ids or [])
    allowed_statuses = {"audited", "pending"} if allow_pending else {"audited"}
    status_description = "audited or pending" if allow_pending else "audited"
    seen = set()
    data = []
    for original in records:
        record_id = str(original["dataset_record_id"])
        if record_id in seen:
            raise ValueError(f"Duplicate dataset record ID: {record_id}")
        seen.add(record_id)
        if requested and record_id not in requested:
            continue
        tags = original["tags"]
        if str(tags.get("status", "")).strip().lower() not in allowed_statuses:
            continue
        record = deepcopy(original)
        expected = record["expectations"]
        expected["root_cause_type"] = "_".join(
            expected["root_cause_type"].strip().upper().split()
        )
        tags = record["tags"]
        tags["root_cause_type"] = "_".join(
            tags["root_cause_type"].strip().upper().split()
        )
        tags["difficulty"] = "_".join(
            tags["difficulty"].strip().upper().split()
        )
        RootCauseType(expected["root_cause_type"])
        if tags["root_cause_type"] != expected["root_cause_type"]:
            raise ValueError(f"Conflicting root-cause types: {record_id}")
        if tags["difficulty"] not in {"EASY", "MEDIUM", "HARD", "EDGE_CASE"}:
            raise ValueError(f"Invalid difficulty: {record_id}")
        description = expected["root_cause_description"].strip()
        if not description or description.startswith("#"):
            raise ValueError(
                f"Missing expected root-cause description: {record_id}"
            )
        data.append(
            {
                "inputs": {
                    "target_testcase": record["inputs"]["target_testcase"],
                    "dataset_record_id": record_id,
                    "report_name": tags["report_name"],
                    "report_id": str(tags["report_run_id"]),
                },
                "expectations": record["expectations"],
            }
        )
    selected = {row["inputs"]["dataset_record_id"] for row in data}
    if missing := requested - selected:
        raise ValueError(
            f"Requested records are missing or not {status_description}: "
            f"{sorted(missing)}"
        )
    if not data:
        raise ValueError(
            f"No {status_description} records selected for evaluation"
        )
    return data
