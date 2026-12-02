"""Collect screenshot references from parsed testcase logs."""

from parser.models.enums import LogLevel, Result
from parser.models.test_case import TestCase

from .schemas import ReportImageReference


def get_testcase_image_references(
    testcase: TestCase,
) -> list[ReportImageReference]:
    """Collect screenshots, prioritizing failed modules and failure logs.

    Args:
        testcase (TestCase): Selected parsed testcase.

    Returns:
        list[ReportImageReference]: References with their log identifiers.

    Raises:
        ValueError: A referenced log has invalid required identifiers.
    """
    references = []

    for module in testcase.modules:
        for log in module.logs:
            if not log.image or not log.image.strip():
                continue

            reference = ReportImageReference(
                file_path=log.image,
                module_run_id=module.run_id,
                module_name=module.name or "",
                log_index=log.index,
                log_level=log.level.name if log.level else None,
            )
            priority = (
                module.result != Result.FAILED,
                (
                    log.level is None
                    or log.level not in (LogLevel.FAILURE, LogLevel.ERROR)
                ),
            )
            references.append((priority, reference))

    references.sort(key=lambda item: item[0])
    return [reference for _, reference in references]
