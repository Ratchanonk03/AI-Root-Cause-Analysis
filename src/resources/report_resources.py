"""Read parsed reports through bounded operations and LangChain tools."""

import json
from typing import Any, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict

from parser.models.test_module import TestModule
from parser.models.test_report import TestReport


def _valid_integer(
    value: Any, minimum: int, maximum: int | None = None
) -> bool:
    """Check an integer bound without accepting booleans.

    Args:
        value (Any): Value to check.
        minimum (int): Inclusive lower bound.
        maximum (int | None, optional): Inclusive upper bound.
            Defaults to None.
    Returns:
        bool: Whether the value satisfies the bounds.
    """
    return (
        type(value) is int
        and value >= minimum
        and (maximum is None or value <= maximum)
    )


def _page(
    items: list[dict], offset: int, limit: int, key: str
) -> dict[str, Any]:
    """Return a bounded page with an explicit continuation position.

    Args:
        items (list[dict]): Ordered entries.
        offset (int): Starting list position.
        limit (int): Maximum entries to return.
        key (str): Response field containing the entries.
    Returns:
        dict[str, Any]: Page or invalid-request feedback.
    """
    if not _valid_integer(offset, 0) or not _valid_integer(limit, 1, 100):
        return {
            "status": "invalid_request",
            "reason": "offset must be non-negative; limit must be 1-100.",
        }
    stop = min(offset + limit, len(items))
    return {
        "status": "success",
        "offset": offset,
        "limit": limit,
        "total": len(items),
        "next_offset": stop if stop < len(items) else None,
        key: items[offset:stop],
    }


def _module_summary(module: TestModule, position: int) -> dict[str, Any]:
    """Describe a module without loading its logs into a response.

    Args:
        module (TestModule): Parsed module.
        position (int): Position in the test case.
    Returns:
        dict[str, Any]: Module identity, result, and log count.
    """
    return {
        "position": position,
        "name": module.name,
        "id": module.id,
        "run_id": module.run_id,
        "result": module.result.value if module.result else None,
        "log_count": len(module.logs),
    }


class ReportResources(BaseModel):
    """Provide direct access to the whole parsed report."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    report: TestReport

    def list_testcases(
        self, *, offset: int = 0, limit: int = 20
    ) -> dict[str, Any]:
        """List test cases in report order without their module contents.

        Args:
            offset (int, optional): Starting position. Defaults to 0.
            limit (int, optional): Page size, from 1 to 100. Defaults to 20.
        Returns:
            dict[str, Any]: Identities, results, counts, and pagination.
        """
        items = [
            {
                "position": position,
                "name": testcase.name,
                "id": testcase.id,
                "run_id": testcase.run_id,
                "result": testcase.result.value if testcase.result else None,
                "module_count": len(testcase.modules),
            }
            for position, testcase in enumerate(self.report.testcases)
        ]
        return _page(items, offset, limit, "testcases")

    def list_modules(
        self,
        testcase_run_id: str,
        *,
        offset: int = 0,
        limit: int = 20,
    ) -> dict[str, Any]:
        """List ordered modules for a test-case execution.

        Args:
            testcase_run_id (str): Exact test-case execution identifier.
            offset (int, optional): Starting position. Defaults to 0.
            limit (int, optional): Page size, from 1 to 100. Defaults to 20.
        Returns:
            dict[str, Any]: Module references, results, counts, and pagination.
        """
        testcase = self.report.get_testcase_by_run_id(testcase_run_id)
        if testcase is None:
            return {
                "status": "not_found",
                "reason": "Test case run not found.",
            }
        result = _page(
            [
                _module_summary(module, i)
                for i, module in enumerate(testcase.modules)
            ],
            offset,
            limit,
            "modules",
        )
        return {**result, "testcase_run_id": testcase_run_id}

    def _log_entry(
        self, testcase_run_id: str, module: TestModule, position: int
    ) -> dict[str, Any]:
        """Attach exact provenance to one original log.

        Args:
            testcase_run_id (str): Owning test-case execution.
            module (TestModule): Owning module.
            position (int): Position in the module's log list.
        Returns:
            dict[str, Any]: Source references, position, and original log.
        """
        log = module.logs[position]
        return {
            "source": {
                "source_type": "log",
                "report_name": self.report.name,
                "testcase_run_id": testcase_run_id,
                "module_run_id": module.run_id,
                "log_index": log.index,
            },
            "position": position,
            "log": log.to_dict(),
        }

    def get_module(
        self,
        testcase_run_id: str,
        module_run_id: str,
        *,
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Read module inputs and a bounded range of its exact logs.

        Args:
            testcase_run_id (str): Exact test-case execution identifier.
            module_run_id (str): Exact module execution identifier.
            offset (int, optional): Starting log position, not log index.
                Defaults to 0.
            limit (int, optional): Page size, from 1 to 100. Defaults to 50.
        Returns:
            dict[str, Any]: Module metadata, source-backed logs, and
                pagination.
        """
        if not _valid_integer(offset, 0) or not _valid_integer(limit, 1, 100):
            return {
                "status": "invalid_request",
                "reason": "offset must be non-negative; limit must be 1-100.",
            }
        testcase = self.report.get_testcase_by_run_id(testcase_run_id)
        module = (
            testcase.get_module_by_run_id(module_run_id) if testcase else None
        )
        if module is None:
            return {
                "status": "not_found",
                "reason": "Test case or module not found.",
            }
        stop = min(offset + limit, len(module.logs))
        return {
            "status": "success",
            "testcase_run_id": testcase_run_id,
            "module": {
                **_module_summary(module, testcase.modules.index(module)),
                "data": module.data,
                "duration_ms": module.duration_ms,
            },
            "offset": offset,
            "limit": limit,
            "total": len(module.logs),
            "next_offset": stop if stop < len(module.logs) else None,
            "logs": [
                self._log_entry(testcase_run_id, module, i)
                for i in range(offset, stop)
            ],
        }

    def search(
        self, query: str, k: int, *, testcase_run_id: str | None = None
    ) -> list[dict]:
        """Find a literal substring in log data and relevant metadata.

        Args:
            query (str): Nonblank text, matched case-insensitively.
            k (int): Maximum matches, from 1 to 10.
            testcase_run_id (str | None, optional): Restrict to this execution.
                Defaults to None, which searches the whole report.
        Returns:
            list[dict]: First matching logs in report order, with provenance.
        Raises:
            ValueError: Query, limit, or test-case identifier is invalid.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be nonblank text.")
        if not _valid_integer(k, 1, 10):
            raise ValueError("k must be an integer from 1 to 10.")
        testcases = self.report.testcases
        if testcase_run_id is not None:
            testcase = self.report.get_testcase_by_run_id(testcase_run_id)
            if testcase is None:
                raise ValueError("Test case run not found.")
            testcases = [testcase]
        needle = query.strip().casefold()
        matches = []
        for testcase in testcases:
            for module in testcase.modules:
                module_text = json.dumps(
                    {
                        "testcase": testcase.name,
                        "module": module.name,
                        "inputs": module.data,
                    },
                    ensure_ascii=False,
                    default=str,
                ).casefold()
                for position, log in enumerate(module.logs):
                    log_text = json.dumps(
                        log.to_dict(), ensure_ascii=False, default=str
                    ).casefold()
                    if needle in f"{module_text} {log_text}":
                        matches.append(
                            self._log_entry(testcase.run_id, module, position)
                        )
                        if len(matches) == k:
                            return matches
        return matches

    def get_log_context(
        self,
        testcase_run_id: str,
        module_run_id: str,
        log_index: int,
        *,
        before: int = 2,
        after: int = 1,
    ) -> dict[str, Any]:
        """Read an exact log and its neighboring actions.

        Args:
            testcase_run_id (str): Test-case execution identifier.
            module_run_id (str): Module execution identifier.
            log_index (int): Original log index, not its list position.
            before (int, optional): Preceding logs, from 0 to 5. Defaults to 2.
            after (int, optional): Following logs, from 0 to 5. Defaults to 1.
        Returns:
            dict[str, Any]: Original logs and source references, or feedback.
        """
        if not _valid_integer(before, 0, 5) or not _valid_integer(after, 0, 5):
            return {
                "status": "invalid_request",
                "reason": "Window must be 0-5.",
            }
        testcase = self.report.get_testcase_by_run_id(testcase_run_id)
        module = (
            testcase.get_module_by_run_id(module_run_id) if testcase else None
        )
        if module is None:
            return {
                "status": "not_found",
                "reason": "Test case or module not found.",
            }
        position = next(
            (i for i, log in enumerate(module.logs) if log.index == log_index),
            None,
        )
        if position is None:
            return {"status": "not_found", "reason": "Log index not found."}
        return {
            "status": "success",
            "report_name": self.report.name,
            "testcase_run_id": testcase_run_id,
            "module_run_id": module_run_id,
            "module_name": module.name,
            "focus_log_index": log_index,
            "logs": [
                log.to_dict()
                for log in module.logs[
                    max(0, position - before) : position + after + 1
                ]
            ],
        }

    def get_tools(self, *, testcase_run_id: str) -> list[StructuredTool]:
        """Create tools bound to this report and a default search scope.

        Args:
            testcase_run_id (str): Default test-case execution for searches.
        Returns:
            list[StructuredTool]: Navigation, exact lookup, and text-search
                tools.
        Raises:
            ValueError: The target test case is absent.
        """
        if self.report.get_testcase_by_run_id(testcase_run_id) is None:
            raise ValueError("Target test case is absent from the report.")

        def search_log(
            query: str,
            k: int,
            scope: Literal["testcase", "report"] = "testcase",
        ) -> list[dict]:
            """Find literal text in parsed logs and metadata.

            Args:
                query (str): Case-insensitive literal substring to find.
                k (int): Maximum matching logs, from 1 to 10.
                scope (Literal["testcase", "report"], optional): Search scope.
                    Defaults to "testcase".
            Returns:
                list[dict]: Bounded source-backed matches or request feedback.
            """
            if scope not in ("testcase", "report"):
                return [
                    {"status": "invalid_request", "reason": "Invalid scope."}
                ]
            try:
                return self.search(
                    query,
                    k,
                    testcase_run_id=testcase_run_id
                    if scope == "testcase"
                    else None,
                )
            except ValueError as exc:
                return [{"status": "invalid_request", "reason": str(exc)}]

        return [
            StructuredTool.from_function(
                self.list_testcases, name="list_report_testcases"
            ),
            StructuredTool.from_function(
                self.list_modules, name="list_report_modules"
            ),
            StructuredTool.from_function(
                self.get_module, name="get_report_module"
            ),
            StructuredTool.from_function(self.get_log_context, name="get_log"),
            StructuredTool.from_function(search_log),
        ]
