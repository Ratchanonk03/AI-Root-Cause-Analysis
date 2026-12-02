from pathlib import Path

from .enums import ErrorType
from .base import BaseTestModel


class ReasonEvidence:
    def __init__(self, reasons: list[str], evidences: list[str]):
        self.reasons = reasons
        self.evidences = evidences

    def to_dict(self):
        return {"reasons": self.reasons, "evidences": self.evidences}

    @classmethod
    def from_dict(cls, data):
        if data is None:
            return cls([], [])

        return cls(data.get("reasons", []), data.get("evidences", []))


class TestError(BaseTestModel):
    def __init__(self):
        self.type = "test-error"
        self.id = None
        self.source = {
            "report_name": None,
            "test_case_run_id": None,
            "module_run_id": None,
            "log_index": None,
        }
        self.message = None
        self.error_image = None
        self.summary = None
        self.metadata = None  # Additional metadata related to the error

        # Classification
        self.error_type = ErrorType.NONE
        self.error_type_reason_evidences: ReasonEvidence | None = None

        # RCA
        self.root_cause_type = None
        self.root_cause_type_reason_evidences: ReasonEvidence | None = None

        self.root_cause = None
        self.root_cause_reason_evidences: ReasonEvidence | None = None

        # AI / reviewer recommendation
        self.suggestion = None
        self.suggestion_reason_evidences: ReasonEvidence | None = None

        # Human-applied fix
        self.solution = None
        self.solution_reason_evidences: ReasonEvidence | None = None

        # Result after solution
        self.outcome = None

    # ============================== PUBLIC METHOD =================================
    @classmethod
    def from_xml(
        cls,
        id,
        report_name=None,
        test_case_run_id=None,
        module_run_id=None,
        log_index=None,
        message="",
        error_image="",
        metadata=None,
    ):
        testerror = cls()

        testerror.id = id
        testerror.source = {
            "report_name": report_name,
            "test_case_run_id": test_case_run_id,
            "module_run_id": module_run_id,
            "log_index": log_index,
        }
        testerror.message = message
        testerror.error_image = error_image
        testerror.metadata = metadata

        return testerror

    @classmethod
    def from_dict(cls, data):
        testerror = cls()

        testerror.type = data.get("type", "test-error")
        testerror.id = data.get("id")
        testerror.source = data.get("source", {})
        testerror.message = data.get("message")
        testerror.summary = data.get("summary")
        testerror.error_image = data.get("error_image")
        testerror.metadata = data.get("metadata")

        testerror.error_type = (
            ErrorType.from_string(data.get("error_type", "NONE"))
            if data.get("error_type")
            else None
        )
        testerror.error_type_reason_evidences = ReasonEvidence.from_dict(
            data.get("error_type_reason_evidences", {})
        )
        testerror.root_cause_type = data.get("root_cause_type")
        testerror.root_cause_type_reason_evidences = ReasonEvidence.from_dict(
            data.get("root_cause_type_reason_evidences", {})
        )
        testerror.root_cause = data.get("root_cause")
        testerror.root_cause_reason_evidences = ReasonEvidence.from_dict(
            data.get("root_cause_reason_evidences", {})
        )
        testerror.suggestion = data.get("suggestion")
        testerror.suggestion_reason_evidences = ReasonEvidence.from_dict(
            data.get("suggestion_reason_evidences", {})
        )
        testerror.solution = data.get("solution")
        testerror.solution_reason_evidences = ReasonEvidence.from_dict(
            data.get("solution_reason_evidences", {})
        )
        testerror.outcome = data.get("outcome")

        return testerror

    def set_error_type(self, value):
        if isinstance(value, ErrorType):
            self.error_type = value
        else:
            self.error_type = ErrorType.from_string(value)

    def set_root_cause_type(self, value):
        self.root_cause_type = value

    def set_root_cause(self, value):
        self.root_cause = value

    def set_solution(self, value):
        self.solution = value

    def to_dict(self):
        return {
            "type": self.type,
            "id": self.id,
            "source": self.source,
            "message": self.message,
            "error_image": self.error_image,
            "summary": self.summary,
            "metadata": self.metadata,
            "error_type": self.error_type.to_string() if self.error_type else None,
            "error_type_reason_evidences": (
                self.error_type_reason_evidences.to_dict()
                if self.error_type_reason_evidences
                else None
            ),
            "root_cause_type": self.root_cause_type,
            "root_cause_type_reason_evidences": (
                self.root_cause_type_reason_evidences.to_dict()
                if self.root_cause_type_reason_evidences
                else None
            ),
            "root_cause": self.root_cause,
            "root_cause_reason_evidences": (
                self.root_cause_reason_evidences.to_dict()
                if self.root_cause_reason_evidences
                else None
            ),
            "suggestion": self.suggestion,
            "suggestion_reason_evidences": (
                self.suggestion_reason_evidences.to_dict()
                if self.suggestion_reason_evidences
                else None
            ),
            "solution": self.solution,
            "solution_reason_evidences": (
                self.solution_reason_evidences.to_dict()
                if self.solution_reason_evidences
                else None
            ),
            "outcome": self.outcome,
        }
