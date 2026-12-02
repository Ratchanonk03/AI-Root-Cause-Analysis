from enum import Enum
from typing import Literal, Sequence


class Result(Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    IGNORED = "IGNORED"
    BLOCKED = "BLOCKED"

    @classmethod
    def from_string(cls, value: str):
        return cls(value.upper())

    @classmethod
    def make_allow_results(
        cls, allow_results: Sequence[str] | Sequence["Result"] | "Result" | str
    ):

        if isinstance(allow_results, str):
            if allow_results == "all":
                return [
                    Result.SUCCESS,
                    Result.FAILED,
                    Result.IGNORED,
                    Result.BLOCKED,
                ]

            try:
                allow_results = Result.from_string(allow_results)
            except ValueError:
                raise ValueError(
                    f"Got unknown test result: {allow_results}, expected: 'success', 'failed', 'ignored', 'blocked', 'all'"
                )

            return [allow_results]

        if isinstance(allow_results, Result):
            return [allow_results]

        if isinstance(allow_results, list):
            out = []
            for result in allow_results:
                result = cls.make_allow_results(result)
                out.extend(result)

            return out

        raise ValueError(
            f"Got unknown test result: {allow_results}, expected: 'success', 'failed', 'ignored', 'blocked', 'all'"
        )


class LogLevel(Enum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"

    def __gt__(self, other):
        return self.severity > other.severity

    def __ge__(self, other):
        return self.severity >= other.severity

    def __lt__(self, other):
        return self.severity < other.severity

    def __le__(self, other):
        return self.severity <= other.severity

    def __eq__(self, other):
        return self.severity == other.severity

    def __ne__(self, other):
        return self.severity != other.severity

    @property
    def severity(self):
        return {
            "SUCCESS": 0,
            "INFO": 1,
            "WARN": 2,
            "FAILURE": 3,
            "ERROR": 3,
        }[self.value]

    @classmethod
    def from_string(cls, value: str):
        return cls(value.upper())

    @classmethod
    def handle_log_level(
        cls, log_level: Literal["all", "success", "info", "warn", "error"] | "LogLevel"
    ):
        if isinstance(log_level, LogLevel):
            return log_level
        else:
            try:
                if log_level == "all":
                    return LogLevel.SUCCESS
                return LogLevel.from_string(log_level)
            except:
                raise ValueError(
                    f"Got unexpected log_level:{log_level}, only support ['all', 'success', 'info', 'warn', 'error']"
                )


class ErrorType(str, Enum):
    ELEMENT_NOT_FOUND = "ELEMENT_NOT_FOUND"
    ELEMENT_STATE_ERROR = "ELEMENT_STATE_ERROR"
    REPOSITORY_ITEM_ERROR = "REPOSITORY_ITEM_ERROR"

    TIMEOUT = "TIMEOUT"
    VALIDATION_MISMATCH = "VALIDATION_MISMATCH"
    INTERACTION_FAILED = "INTERACTION_FAILED"

    APP_CRASH = "APP_CRASH"
    TEST_SCRIPT_ERROR = "TEST_SCRIPT_ERROR"

    ENVIRONMENT_ERROR = "ENVIRONMENT_ERROR"
    DATA_CONFIG_ERROR = "DATA_CONFIG_ERROR"

    CASCADED_FAILURE = "CASCADED_FAILURE"
    UNKNOWN = "UNKNOWN"
    UNSPECIFIED = "UNSPECIFIED"
    NONE = "NONE"

    def to_string(self):
        return self.value

    @classmethod
    def from_string(cls, value: str):
        try:
            return cls(value.upper())
        except ValueError:
            return cls.UNSPECIFIED

    @classmethod
    def get_description_for(cls, error_type: "ErrorType") -> str:
        return {
            cls.ELEMENT_NOT_FOUND: "Ranorex cannot find the UI element.",
            cls.ELEMENT_STATE_ERROR: "Element exists but is not visible, not enabled, hidden, blocked, or not ready.",
            cls.REPOSITORY_ITEM_ERROR: "Repository item or repository path is wrong, stale, deleted, or cannot be resolved.",
            cls.TIMEOUT: "A wait, search, validation, or action exceeded the allowed timeout.",
            cls.VALIDATION_MISMATCH: "Expected value, text, image, state, or result does not match the actual result.",
            cls.INTERACTION_FAILED: "Ranorex found the element, but click, type, select, drag, or another interaction failed.",
            cls.APP_CRASH: "The application under test crashed, closed unexpectedly, froze, or stopped responding.",
            cls.TEST_SCRIPT_ERROR: "The test code has a bug, such as a null reference, bad cast, bad logic, or custom code exception.",
            cls.ENVIRONMENT_ERROR: "Machine, browser, service, database, file permission, deployment, runner, or infrastructure problem.",
            cls.DATA_CONFIG_ERROR: "Wrong test data, missing config, bad credentials, bad parameter, or wrong environment variable.",
            cls.CASCADED_FAILURE: "A failure caused by an earlier failed step, not by the current step itself.",
            cls.UNKNOWN: "Not enough evidence to classify the error confidently.",
            cls.UNSPECIFIED: "There is enough evidence to understand the failure, but it does not fit any existing ErrorType category.",
            cls.NONE: "No classification has been assigned yet.",
        }[error_type]

    @property
    def description(self) -> str:
        return self.__class__.get_description_for(self)
