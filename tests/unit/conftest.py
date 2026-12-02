"""Small structured reports for navigation tests."""

import pytest

from parser.models.test_case import TestCase as CaseModel
from parser.models.test_report import TestReport as ReportModel
from resources.report_resources import ReportResources


@pytest.fixture
def navigation_report():
    """Provide a failure preceded by a successful update.

    Returns:
        ReportModel: Two test cases with source identifiers and exact logs.
    """
    report = ReportModel()
    report.id = "report-id"
    report.name = "Report"
    report.testcases = [
        CaseModel.from_dict(
            {
                "id": "case-id",
                "run_id": "case-run",
                "name": "Case",
                "result": "FAILED",
                "data": {"batch": "B1"},
                "modules": [
                    {
                        "id": "update-id",
                        "run_id": "update-run",
                        "name": "UpdateTestDetail",
                        "result": "SUCCESS",
                        "data": {"setSelectSet": "4"},
                        "logs": [
                            {
                                "index": 10,
                                "level": "INFO",
                                "message": "Selecting Set 4",
                            },
                            {
                                "index": 20,
                                "level": "SUCCESS",
                                "message": "Save clicked",
                            },
                        ],
                    },
                    {
                        "id": "validation-id",
                        "run_id": "validation-run",
                        "name": "ValidateHomePage",
                        "result": "FAILED",
                        "logs": [
                            {
                                "index": 30,
                                "level": "INFO",
                                "message": "Read home row",
                            },
                            {
                                "index": 40,
                                "level": "FAILURE",
                                "message": "Expected Set 4, actual Set 1",
                                "image": "failure.jpg",
                                "meta": {"codeline": "42"},
                            },
                            {
                                "index": 50,
                                "level": "ERROR",
                                "message": "Validation failed",
                            },
                        ],
                    },
                ],
            }
        ),
        CaseModel.from_dict(
            {
                "id": "other-id",
                "run_id": "other-run",
                "name": "Other",
                "result": "SUCCESS",
                "modules": [
                    {
                        "id": "other-module-id",
                        "run_id": "other-module-run",
                        "name": "Other module",
                        "result": "SUCCESS",
                        "logs": [
                            {
                                "index": 0,
                                "level": "INFO",
                                "message": "Only other case evidence",
                            }
                        ],
                    }
                ],
            }
        ),
    ]
    return report


@pytest.fixture
def report_resources(navigation_report):
    """Provide direct report access without embeddings or a database.

    Args:
        navigation_report (ReportModel): Parsed report fixture.
    Returns:
        ReportResources: Bound report resource.
    """
    return ReportResources(report=navigation_report)
