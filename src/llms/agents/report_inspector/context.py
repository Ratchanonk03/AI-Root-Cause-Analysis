"""Build the inspector's focused, source-backed failure view."""

from typing import Any

from parser.models.enums import LogLevel
from parser.models.test_case import TestCase


def build_report_failure_context(
    testcase: TestCase,
    *,
    before: int = 2,
    after: int = 1,
    max_failures: int = 10,
) -> dict[str, Any]:
    """Describe the test case and bounded windows around exact failures.

    Args:
        testcase (TestCase): Target test case with all its modules.
        before (int, optional): Preceding logs, from 0 to 5. Defaults to 2.
        after (int, optional): Following logs, from 0 to 5. Defaults to 1.
        max_failures (int, optional): Maximum detailed failures.
            Defaults to 10.
    Returns:
        dict[str, Any]: Identity, inputs, module outline, and failure windows.
    Raises:
        ValueError: A context bound is invalid.
    """
    for name, value, minimum, maximum in (
        ("before", before, 0, 5),
        ("after", after, 0, 5),
        ("max_failures", max_failures, 1, None),
    ):
        if (
            type(value) is not int
            or value < minimum
            or (maximum is not None and value > maximum)
        ):
            raise ValueError(f"Invalid {name} bound.")

    outline = []
    details = []
    total = 0
    for module_position, module in enumerate(testcase.modules):
        failures = [
            position
            for position, log in enumerate(module.logs)
            if isinstance(log.level, LogLevel)
            and log.level in (LogLevel.FAILURE, LogLevel.ERROR)
        ]
        total += len(failures)
        outline.append(
            {
                "position": module_position,
                "name": module.name,
                "id": module.id,
                "run_id": module.run_id,
                "result": module.result.value if module.result else None,
                "log_count": len(module.logs),
                "failure_count": len(failures),
            }
        )
        for position in failures:
            if len(details) >= max_failures:
                break
            details.append(
                {
                    "module_name": module.name,
                    "module_run_id": module.run_id,
                    "module_id": module.id,
                    "module_data": module.data,
                    "focus_log_index": module.logs[position].index,
                    "focus_position": position,
                    "source": {
                        "source_type": "log",
                        "testcase_run_id": testcase.run_id,
                        "module_run_id": module.run_id,
                        "log_index": module.logs[position].index,
                    },
                    "logs": [
                        log.to_dict()
                        for log in module.logs[
                            max(0, position - before) : position + after + 1
                        ]
                    ],
                }
            )
    return {
        "name": testcase.name,
        "id": testcase.id,
        "run_id": testcase.run_id,
        "result": testcase.result.value if testcase.result else None,
        "duration_ms": testcase.duration_ms,
        "data": testcase.data,
        "module_summary": outline,
        "failure_details": details,
        "total_failure_count": total,
        "omitted_failure_count": total - len(details),
    }
