"""Register focused initial context as source-backed graph evidence."""

import json

from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.sources.log_source import LogSource
from llms.agents.report_inspector.context import (
    build_report_failure_context,
)
from parser.models.test_case import TestCase
from parser.models.test_report import TestReport


def build_initial_report_evidence(
    report: TestReport, testcase: TestCase
) -> list[EvidenceItem]:
    """Create metadata and deduplicated logs from focused failure windows.

    Args:
        report (TestReport): Parsed report owning the target.
        testcase (TestCase): Target test case.
    Returns:
        list[EvidenceItem]: Context metadata and exact logs with individual
            source references.
    """
    context = build_report_failure_context(testcase)
    details = context.pop("failure_details")
    context["failure_details"] = [
        {key: value for key, value in detail.items() if key != "logs"}
        for detail in details
    ]
    items = [
        EvidenceItem(
            source=LogSource(
                source_type="log",
                report_name=report.name,
                testcase_run_id=testcase.run_id,
            ),
            evidence_type="metadata",
            content=json.dumps(
                {
                    "report": {
                        "id": report.id,
                        "name": report.name,
                        "rx_version": report.rx_version,
                        "os_version": report.os_version,
                        "timestamp_iso": report.timestamp_iso,
                    },
                    "testcase": context,
                },
                ensure_ascii=False,
            ),
        )
    ]
    for detail in details:
        for log in detail["logs"]:
            items.append(
                EvidenceItem(
                    source=LogSource(
                        source_type="log",
                        report_name=report.name,
                        testcase_run_id=testcase.run_id,
                        module_run_id=detail["module_run_id"],
                        log_index=log["index"],
                    ),
                    evidence_type="log_message",
                    content=json.dumps(log, ensure_ascii=False, sort_keys=True),
                )
            )
    return list({item.id: item for item in items}.values())
