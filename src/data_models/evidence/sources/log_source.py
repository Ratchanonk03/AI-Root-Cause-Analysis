import json
from typing import Literal, Optional
from uuid import UUID, uuid5

from pydantic import BaseModel, Field

from namespace import RCA_NAMESPACE


class LogSource(BaseModel):
    source_type: Literal["log"] = Field(
        description="Type of the source from which this evidence item was extracted.",
        frozen=True,
    )

    report_name: Optional[str] = Field(  # NEED FIX TO REPORT RUN ID
        description="Name of the test report which this evidence item was extracted from, if applicable.",
        default=None,
    )

    testcase_run_id: Optional[str] = Field(
        description="ID of the test case run which this evidence item was extracted from, if applicable.",
        default=None,
    )

    module_run_id: Optional[str] = Field(
        description="ID of the test module run which this evidence item was extracted from, if applicable.",
        default=None,
    )

    log_index: Optional[int] = Field(
        description="Index of the test log which this evidence item was extracted from, if applicable.",
        default=None,
    )

    def create_id(self) -> UUID:
        identity = {
            "source_type": self.source_type,
            "report_name": self.report_name,
            "testcase_run_id": self.testcase_run_id,
            "module_run_id": self.module_run_id,
            "log_index": self.log_index,
        }

        canonical = json.dumps(
            identity,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

        return uuid5(RCA_NAMESPACE, canonical)
