from enum import Enum


class RootCauseType(str, Enum):
    TEST_SCRIPT_BUG = "TEST_SCRIPT_BUG"
    EVOLUTION = "EVOLUTION"
    ENVIRONMENT = "ENVIRONMENT"
    APPLICATION_BUG = "APPLICATION_BUG"
    UNSPECIFIED = "UNSPECIFIED"
    UNKNOWN = "UNKNOWN"

    @property
    def description(self) -> str:
        descriptions = {
            RootCauseType.TEST_SCRIPT_BUG: "The root cause is a bug in the test script or test code.",
            RootCauseType.EVOLUTION: (
                "The application intentionally changed and the existing "
                "automated test no longer matches its behavior."
            ),
            RootCauseType.ENVIRONMENT: (
                "The root cause is an issue with the test environment, "
                "infrastructure, configuration, or an external dependency."
            ),
            RootCauseType.APPLICATION_BUG: "The application under test behaved incorrectly.",
            RootCauseType.UNSPECIFIED: "The root cause is known but does not fit another category.",
            RootCauseType.UNKNOWN: "There is not enough evidence to determine the root cause.",
        }

        return descriptions[self]
