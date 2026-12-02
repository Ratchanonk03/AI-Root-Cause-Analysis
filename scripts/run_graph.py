"""Run root-cause investigations from a Ranorex XML report."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:
    from config import InvestigationConfig
    from data_models.root_cause.root_cause_item import RootCauseItem

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_ENVIRONMENT_VARIABLES = (
    "AZURE_API_KEY",
    "AZURE_API_BASE",
    "AZURE_API_VERSION",
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _TestCaseResult:
    """Associate a test-case execution with its diagnosis or error."""

    testcase_name: str
    testcase_run_id: str
    result: RootCauseItem | None = None
    error: str | None = None


async def _run_failed_testcases(
    report_path: Path,
    *,
    settings: InvestigationConfig,
    max_concurrency: int,
) -> list[_TestCaseResult]:
    """Investigate failed test cases with bounded concurrency.

    Args:
        report_path (Path): XML report containing the test cases.
        settings (InvestigationConfig): Settings for each investigation.
        max_concurrency (int): Maximum simultaneous investigations.
    Returns:
        list[_TestCaseResult]: Outcomes in report order.
    Raises:
        OSError: The report cannot be read.
        ValueError: The report or concurrency limit is invalid.
    """
    from graphs.runner import TestCaseSelector, execute_investigation
    from parser.models.enums import Result
    from parser.models.test_case import TestCase
    from parser.report_loader import load_report

    if max_concurrency < 1:
        raise ValueError("max_concurrency must be greater than zero.")

    resolved_path, report = load_report(report_path)
    failed_testcases = report.get_testcases(Result.FAILED)
    name_counts = Counter(case.name for case in report.testcases)
    run_id_counts = Counter(case.run_id for case in report.testcases)
    semaphore = asyncio.Semaphore(max_concurrency)

    async def investigate(testcase: TestCase) -> _TestCaseResult:
        """Run one investigation and retain any execution error.

        Args:
            testcase (TestCase): Failed test-case execution.
        Returns:
            _TestCaseResult: Diagnosis or error for this execution.
        """
        async with semaphore:
            try:
                if not testcase.get_modules(Result.FAILED):
                    raise ValueError(
                        "The failed test case contains no failed modules."
                    )

                if (
                    testcase.run_id
                    and testcase.run_id.strip()
                    and run_id_counts[testcase.run_id] == 1
                ):
                    selector = TestCaseSelector(run_id=testcase.run_id)
                elif (
                    testcase.name
                    and testcase.name.strip()
                    and name_counts[testcase.name] == 1
                ):
                    selector = TestCaseSelector(name=testcase.name)
                else:
                    raise ValueError(
                        "The test case has no unique execution ID or name."
                    )

                state = await execute_investigation(
                    resolved_path,
                    selector,
                    settings=settings,
                )
                if state.result is None:
                    raise RuntimeError("The graph returned no diagnosis.")

                return _TestCaseResult(
                    testcase_name=testcase.name,
                    testcase_run_id=testcase.run_id,
                    result=state.result,
                )
            except Exception as exc:
                logger.exception(
                    "Investigation failed for test case %r (run ID %r).",
                    testcase.name,
                    testcase.run_id,
                )
                return _TestCaseResult(
                    testcase_name=testcase.name,
                    testcase_run_id=testcase.run_id,
                    error=f"{type(exc).__name__}: {exc}",
                )

    return list(
        await asyncio.gather(
            *(investigate(testcase) for testcase in failed_testcases)
        )
    )


def main(argv: list[str] | None = None) -> int:
    """Print one diagnosis or batch outcomes for all failed test cases.

    Args:
        argv (list[str] | None, optional): Command arguments. Defaults to
            None, which uses the process arguments.
    Returns:
        int: Zero on success, one on execution failure, or 130 when
            interrupted.
    Raises:
        SystemExit: Argument parsing fails or help is requested.
    """
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--report-xml",
        type=Path,
        required=True,
        help="Path to a Ranorex XML report, usually a .rxlog.data file.",
    )
    parser.add_argument(
        "--testcase",
        help=(
            "Exact, case-sensitive test-case name. "
            "Omit or pass an empty string to investigate all failed cases."
        ),
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=3,
        help=(
            "Maximum simultaneous investigations in batch mode. "
            "Default: 3; minimum: 1."
        ),
    )
    parser.add_argument(
        "--context-key",
        help="Optional application context from agent_contexts.yaml.",
    )
    budget_options = (
        (
            "--evidence-turn-budget",
            3,
            0,
            "Maximum evidence-gathering turns.",
        ),
        (
            "--max-model-calls",
            2,
            1,
            "Evidence-finder model calls per evidence turn.",
        ),
        (
            "--inspector-max-model-calls",
            6,
            1,
            "Model calls per inspector per evidence turn, shared "
            "across initial and follow-up invocations.",
        ),
        (
            "--max-retries",
            3,
            0,
            "Additional correction attempts per reasoning-node invocation.",
        ),
        (
            "--recursion-limit",
            100,
            1,
            "Maximum outer graph execution steps.",
        ),
    )
    for flag, default, minimum, description in budget_options:
        parser.add_argument(
            flag,
            type=int,
            default=default,
            help=f"{description} Default: {default}; minimum: {minimum}.",
        )

    args = parser.parse_args(argv)

    if args.max_concurrency < 1:
        parser.error("--max-concurrency must be greater than or equal to 1.")

    for flag, _, minimum, _ in budget_options:
        name = flag.removeprefix("--").replace("-", "_")
        if getattr(args, name) < minimum:
            parser.error(f"{flag} must be greater than or equal to {minimum}.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
        stream=sys.stderr,
    )
    load_dotenv(PROJECT_ROOT / ".env")

    try:
        missing = [
            name
            for name in REQUIRED_ENVIRONMENT_VARIABLES
            if not os.environ.get(name, "").strip()
        ]
        if missing:
            raise ValueError(
                "Missing environment variables: " + ", ".join(missing)
            )

        if not args.report_xml.name.lower().endswith(
            (".xml", ".rxlog", ".rxlog.data")
        ):
            raise ValueError(
                "Expected an XML report: .xml, .rxlog, or .rxlog.data."
            )

        outcomes: list[_TestCaseResult] | None = None

        with redirect_stdout(sys.stderr):
            from config import (
                ApplicationConfig,
                InvestigationConfig,
                configure_tracing_from_env,
            )
            from graphs.runner import (
                TestCaseSelector,
                execute_investigation,
            )

            if configure_tracing_from_env():
                logger.info("MLflow tracing enabled.")

            settings = InvestigationConfig(
                application=(
                    ApplicationConfig.from_yaml(
                        PROJECT_ROOT / "configs" / "agent_contexts.yaml",
                        context_key=args.context_key,
                        project_root=PROJECT_ROOT,
                    )
                    if args.context_key is not None
                    else None
                ),
                evidence_turn_budget=args.evidence_turn_budget,
                max_model_calls=args.max_model_calls,
                inspector_max_model_calls=args.inspector_max_model_calls,
                max_retries=args.max_retries,
                recursion_limit=args.recursion_limit,
            )

            if args.testcase:
                state = asyncio.run(
                    execute_investigation(
                        args.report_xml,
                        TestCaseSelector(name=args.testcase),
                        settings=settings,
                    )
                )
            else:
                outcomes = asyncio.run(
                    _run_failed_testcases(
                        args.report_xml,
                        settings=settings,
                        max_concurrency=args.max_concurrency,
                    )
                )

        if outcomes is not None:
            print(
                json.dumps(
                    [
                        {
                            "testcase_name": outcome.testcase_name,
                            "testcase_run_id": outcome.testcase_run_id,
                            "result": (
                                outcome.result.model_dump(mode="json")
                                if outcome.result is not None
                                else None
                            ),
                            "error": outcome.error,
                        }
                        for outcome in outcomes
                    ],
                    indent=2,
                )
            )
            return int(any(outcome.error is not None for outcome in outcomes))

        if state.result is None:
            raise RuntimeError("The graph returned no diagnosis.")

        print(state.result.model_dump_json(indent=2))
        return 0
    except KeyboardInterrupt:
        logger.error("Investigation interrupted.")
        return 130
    except Exception:
        logger.exception("Root-cause investigation failed.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
