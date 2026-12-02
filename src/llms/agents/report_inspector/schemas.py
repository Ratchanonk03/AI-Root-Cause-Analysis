from typing import Any

from pydantic import BaseModel

from resources.report_resources import ReportResources


class ReportInspectorContext(BaseModel):
    """Report access, target identifiers, and focused failure context."""

    resource: ReportResources
    test_case_name: str
    test_case_id: str
    test_case_run_id: str
    failure_context: dict[str, Any]
