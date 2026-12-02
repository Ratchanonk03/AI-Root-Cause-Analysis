"""Evaluate audited records with the root-cause investigation graph."""

# Load environment before importing model-backed evaluation modules.
# ruff: noqa: E402

import argparse
import logging
import os
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

try:
    import mlflow
    import mlflow.genai
except ImportError as exc:
    raise ImportError(
        "Graph evaluation requires Databricks support: "
        "pip install -e .[databricks]"
    ) from exc

from config import (
    ApplicationConfig,
    DatasetConfig,
    InvestigationConfig,
    configure_tracing,
    require_databricks,
)
from evals.datasets.mlflow_dataset_repository import MLflowDatasetRepository
from evals.scorers import (
    RootCauseContract,
    RootCauseDetailCorrectness,
    RootCauseTypeCorrectness,
)
from evals.utils import (
    checkpoint_util,
    data_util,
    measuring_util,
    trace_util,
)
from graphs.runner import (
    ExecutionMilestone,
    MissingDiagnosisError,
    TestCaseSelector,
    _build_initial_state,
    execute_investigation,
)
from graphs.schemas import GraphState
from llms.base_model import get_base_model
from parser.models.test_case import TestCase
from parser.models.test_report import TestReport

logger = logging.getLogger(__name__)
DEFAULT_EXPERIMENT = "/Shared/ai_rca_project/graph/graph_integration_tests"


def positive_int(value: str) -> int:
    """Parse a positive integer.

    Args:
        value (str): Command-line argument.

    Returns:
        int: Parsed positive integer.

    Raises:
        ValueError: The value cannot be parsed as an integer.
        argparse.ArgumentTypeError: The integer is below one.
    """
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_initial_state(
    report_path: Path,
    report: TestReport,
    testcase: TestCase,
    *,
    lookup_path: Path,
) -> GraphState:
    """Prepare source-backed evidence for a failed test case.

    Args:
        report_path (Path): Verified local report path.
        report (TestReport): Parsed report containing the test case.
        testcase (TestCase): Verified failed test case.
        lookup_path (Path): Directory containing report resources.

    Returns:
        GraphState: Initial resources and evidence awaiting extraction.

    Raises:
        ValueError: The test case is not failed or has no failed modules.
    """
    return _build_initial_state(
        report_path,
        report,
        testcase,
        lookup_path=lookup_path,
    )


@mlflow.trace(name="graph_prediction")
async def run_prediction(
    target_testcase: dict[str, Any],
    dataset_record_id: str,
    report_name: str,
    report_id: str,
    *,
    application: ApplicationConfig,
    lookup_path: Path,
    trace_tags_by_record_id: dict[str, dict[str, str]],
    include_code_inspector: bool = True,
    evidence_turn_budget: int = 3,
    max_retries: int = 3,
    max_model_calls: int = 2,
    recursion_limit: int = 100,
    inspector_max_model_calls: int = 6,
) -> dict[str, Any]:
    """Evaluate one record with an independent investigation graph.

    Args:
        target_testcase (dict[str, Any]): Dataset test case selectors.
        dataset_record_id (str): Source dataset record ID.
        report_name (str): Name of the report to load.
        report_id (str): Report execution ID.
        application (ApplicationConfig): Immutable application snapshot.
        lookup_path (Path): Report lookup directory.
        trace_tags_by_record_id (dict[str, dict[str, str]]): Trace labels.
        include_code_inspector (bool, optional): Enable code inspection.
            Defaults to True.
        evidence_turn_budget (int, optional): Total evidence turns per case.
            Defaults to 3.
        max_retries (int, optional): Structured node correction retries.
            Defaults to 3.
        max_model_calls (int, optional): Main-agent calls per evidence turn,
            including follow-up queries. Defaults to 2.
        recursion_limit (int, optional): Maximum graph supersteps.
            Defaults to 100.
        inspector_max_model_calls (int, optional): Maximum model calls
            per inspector per evidence turn, including final responses.
            Defaults to 6.

    Returns:
        dict[str, Any]: JSON-compatible root cause for existing scorers.

    Raises:
        ValueError: The report, target, context, or graph state is invalid.
        RuntimeError: The graph completes without a diagnosis.
    """
    tags = dict(trace_tags_by_record_id[dataset_record_id])
    tags.update(
        {
            "module": "graph",
            "mlflow.traceName": (f"{tags['testcase_name']} — {dataset_record_id}"),
            "evidence_turn_budget": str(evidence_turn_budget),
            "budget_unit": "evidence_turn",
            "inspector_budget_scope": "inspector_per_evidence_turn",
            "max_retries": str(max_retries),
            "max_model_calls": str(max_model_calls),
            "inspector_max_model_calls": str(inspector_max_model_calls),
            "recursion_limit": str(recursion_limit),
            "include_code_inspector": str(include_code_inspector).lower(),
        }
    )
    mlflow.update_current_trace(tags=tags)

    setup_started_at = perf_counter()
    phase_started_at = setup_started_at

    settings = InvestigationConfig(
        application=application,
        evidence_turn_budget=evidence_turn_budget,
        max_model_calls=max_model_calls,
        inspector_max_model_calls=inspector_max_model_calls,
        max_retries=max_retries,
        recursion_limit=recursion_limit,
        code_inspection=("enabled" if include_code_inspector else "disabled"),
    )

    def record_setup_milestone(
        milestone: ExecutionMilestone,
    ) -> None:
        """Record completed setup work in the evaluation trace.

        Args:
            milestone (ExecutionMilestone): Completed setup milestone.
        """
        nonlocal phase_started_at

        timing_names = {
            "report_ready": "setup.report_load",
            "testcase_ready": "setup.target_validation",
            "context_ready": "setup.context_load",
            "mcp_ready": "setup.mcp_startup",
            "graph_ready": "setup.graph_build",
        }
        phase_started_at = measuring_util.record_timing(
            timing_names[milestone],
            phase_started_at,
        )
        if milestone == "graph_ready":
            measuring_util.record_timing("setup.total", setup_started_at)
            logger.info(
                "Graph prediction started: %s",
                dataset_record_id,
            )

    try:
        final_state = await execute_investigation(
            lookup_path,
            TestCaseSelector(run_id=target_testcase["run_id"]),
            settings=settings,
            report_name=report_name,
            report_id=report_id,
            metadata={"dataset_record_id": dataset_record_id},
            on_milestone=record_setup_milestone,
        )
    except MissingDiagnosisError as exc:
        raise RuntimeError(
            f"Graph returned no diagnosis for record {dataset_record_id}"
        ) from exc
    except ValueError as exc:
        exc.add_note(f"Dataset record ID: {dataset_record_id}")
        raise

    logger.info(
        "Graph prediction completed: %s (%s)",
        dataset_record_id,
        final_state.result.type.value,
    )
    return {
        "root_cause": final_state.result.model_dump(mode="json"),
    }


def _normalize_optional_arguments(argv: list[str]) -> list[str]:
    """Remove empty optional overrides before argument parsing.

    Args:
        argv (list[str]): Command-line arguments without the executable name.

    Returns:
        list[str]: Arguments with empty optional overrides removed.
    """
    optional_options = {
        "--evidence-turn-budget",
        "--index",
        "--checkpoint-dir",
        "--dataset",
        "--lookup-path",
        "--experiment",
        "--run-name",
        "--record-id",
    }
    normalized = []
    index = 0

    while index < len(argv):
        argument = argv[index]
        if (
            argument in optional_options
            and index + 1 < len(argv)
            and argv[index + 1] == ""
        ):
            index += 2
            continue

        if argument.endswith("=") and argument[:-1] in optional_options:
            index += 1
            continue

        normalized.append(argument)
        index += 1

    return normalized


def main(argv: list[str] | None = None) -> None:
    """Run graph evaluation using the configured MLflow dataset.

    Args:
        argv (list[str] | None, optional): Command-line arguments.
            Defaults to None.

    Raises:
        RuntimeError: An MLflow run is already active or results are missing.
        ValueError: Dataset selection or configuration is invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--context-key",
        "-k",
        dest="context_key",
        required=True,
        help="Key in agent_contexts.yaml and the dataset index.",
    )
    parser.add_argument(
        "--evidence-turn-budget",
        type=int,
        default=3,
        help="Evidence-gathering turns. Default: 3; minimum: 0.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help=(
            "Additional correction attempts per reasoning step. "
            "Default: 3; minimum: 0."
        ),
    )
    parser.add_argument(
        "--max-model-calls",
        type=positive_int,
        default=2,
        help="Evidence-finder model calls per evidence turn. Default: 2.",
    )
    parser.add_argument(
        "--inspector-max-model-calls",
        type=positive_int,
        default=6,
        help=(
            "Maximum model calls per inspector per evidence turn, "
            "shared across initial and follow-up invocations. Default: 6."
        ),
    )
    parser.add_argument(
        "--recursion-limit",
        type=positive_int,
        default=100,
        help="Maximum graph steps. Default: 100.",
    )
    parser.add_argument(
        "--index",
        "-I",
        dest="config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dataset_index.yaml",
        help="Dataset index YAML. Default: configs/dataset_index.yaml.",
    )
    parser.add_argument(
        "--max-concurrency",
        dest="workers",
        type=positive_int,
        default=3,
        help="Concurrent evaluations. Default: 3.",
    )
    parser.add_argument(
        "--code-inspector",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable the code inspector; needs repository fields in the "
            "context. Default: off."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Save completed record evaluations here; reuse them on restart. "
        "Use a new directory after changing agent/scorer code or reports.",
    )
    parser.add_argument(
        "--timeout",
        type=positive_int,
        default=1200,
        help="Timeout in seconds per async prediction",
    )
    parser.add_argument(
        "--record-id",
        action="append",
        dest="record_ids",
        help=(
            "Evaluate only these records: repeat the option or separate "
            "IDs with commas. Default: all eligible records."
        ),
    )
    parser.add_argument(
        "--dataset",
        "-d",
        dest="dataset_name",
        help="Override the dataset from the index.",
    )
    parser.add_argument(
        "--lookup-path",
        type=Path,
        help="Override the report directory from the context.",
    )
    parser.add_argument(
        "--experiment",
        "-e",
        dest="experiment_path",
        help="Override the MLflow experiment from the index.",
    )
    parser.add_argument(
        "--allow-pending",
        action="store_true",
        help="Also evaluate PENDING records.",
    )
    parser.add_argument(
        "--run-name",
        help="MLflow run name; not with --checkpoint-dir.",
    )
    arguments = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(_normalize_optional_arguments(arguments))
    if args.record_ids is not None:
        args.record_ids = [
            record_id.strip()
            for value in args.record_ids
            for record_id in value.split(",")
            if record_id.strip()
        ] or None
    if args.checkpoint_dir and args.run_name:
        parser.error("--run-name cannot be used with --checkpoint-dir")
    turn_budget = args.evidence_turn_budget
    if turn_budget < 0:
        parser.error("--evidence-turn-budget must be non-negative")
    if args.max_retries < 0:
        parser.error("--max-retries must be non-negative")
    graph_options = {
        "include_code_inspector": args.code_inspector,
        "evidence_turn_budget": turn_budget,
        "max_retries": args.max_retries,
        "max_model_calls": args.max_model_calls,
        "inspector_max_model_calls": args.inspector_max_model_calls,
        "recursion_limit": args.recursion_limit,
    }
    settings = DatasetConfig.from_yaml(
        args.config,
        context_key=args.context_key,
        project_root=PROJECT_ROOT,
    )
    args.dataset_name = args.dataset_name or (
        settings.dataset_name
        if settings
        else os.getenv("DATABRICKS_DATASET_TABLE_NAME")
    )
    args.experiment_path = args.experiment_path or (
        settings.experiment_path if settings else DEFAULT_EXPERIMENT
    )
    application = ApplicationConfig.from_yaml(
        PROJECT_ROOT / "configs" / "agent_contexts.yaml",
        context_key=args.context_key,
        project_root=PROJECT_ROOT,
    )
    args.lookup_path = application.resolve_report_lookup_path(
        project_root=PROJECT_ROOT,
        override=args.lookup_path,
        environment_path=os.getenv("LOOKUP_TEST_PATH"),
    )
    InvestigationConfig(
        application=application,
        code_inspection="enabled" if args.code_inspector else "disabled",
    )
    if not args.dataset_name:
        parser.error("Set DATABRICKS_DATASET_TABLE_NAME or pass --dataset")
    if not args.lookup_path.is_dir():
        parser.error(f"Report lookup directory does not exist: {args.lookup_path}")
    if mlflow.active_run() is not None:
        raise RuntimeError("End the active MLflow run before starting this evaluation")

    os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = str(
        1 if args.checkpoint_dir else args.workers
    )
    os.environ["MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS"] = str(args.workers)
    os.environ["MLFLOW_GENAI_EVAL_ASYNC_TIMEOUT"] = str(args.timeout)
    require_databricks("Graph evaluation")
    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment(args.experiment_path)
    configure_tracing()
    dataset = MLflowDatasetRepository().get_dataset(dataset_name=args.dataset_name)
    records = dataset.to_df().to_dict(orient="records")
    data = data_util.prepare_evaluation_data(
        records, args.record_ids, allow_pending=args.allow_pending
    )
    selected_ids = {row["inputs"]["dataset_record_id"] for row in data}
    trace_tags_by_record_id = {
        str(record["dataset_record_id"]): trace_util.build_trace_tags(
            record, dataset_name=dataset.name, dataset_id=dataset.dataset_id
        )
        for record in records
        if str(record["dataset_record_id"]) in selected_ids
    }
    predict_fn = partial(
        run_prediction,
        application=application,
        lookup_path=args.lookup_path,
        trace_tags_by_record_id=trace_tags_by_record_id,
        **graph_options,
    )
    judge_model = get_base_model(format="litellm")
    scorers = [
        RootCauseContract(),
        RootCauseTypeCorrectness(),
        RootCauseDetailCorrectness(model=judge_model),
    ]
    if args.checkpoint_dir:
        print(
            f"Evaluating {len(data)} records with {args.workers} workers. "
            f"Checkpoints: {args.checkpoint_dir.resolve()}",
            flush=True,
        )
        checkpoint_util.evaluate_checkpointed(
            data,
            predict_fn,
            scorers,
            args.checkpoint_dir,
            args.workers,
            {
                "evaluator": "graph",
                "budget_unit": "evidence_turn",
                "inspector_budget_scope": "inspector_per_evidence_turn",
                "dataset": args.dataset_name,
                "dataset_id": dataset.dataset_id,
                "context_key": application.context_key,
                "application": application.model_dump(mode="json"),
                "model": judge_model,
                "lookup_path": str(args.lookup_path.resolve()),
                "experiment": args.experiment_path,
                "timeout": args.timeout,
                **graph_options,
                "investigation": InvestigationConfig(
                    application=application,
                    **{
                        key: value
                        for key, value in graph_options.items()
                        if key != "include_code_inspector"
                    },
                    code_inspection=(
                        "enabled"
                        if graph_options["include_code_inspector"]
                        else "disabled"
                    ),
                ).model_dump(mode="json"),
            },
        )
        print(
            "Evaluation complete. Results and MLflow run IDs "
            "are in the checkpoint directory.",
            flush=True,
        )
        return
    with mlflow.start_run(
        run_name=(args.run_name or f"graph_evaluation_{datetime.now():%Y%m%d_%H%M%S}"),
        tags={
            "module": "graph",
            "evaluation_kind": "root_cause_type",
            "dataset_id": dataset.dataset_id,
            "prediction_workers": str(args.workers),
        },
    ) as run:
        mlflow.log_params(
            {
                **graph_options,
                "budget_unit": "evidence_turn",
                "inspector_budget_scope": "inspector_per_evidence_turn",
            }
        )
        print(
            f"Evaluating {len(data)} records with "
            f"{args.workers} MLflow workers. "
            f"Run ID: {run.info.run_id}",
            flush=True,
        )
        result = mlflow.genai.evaluate(
            predict_fn=predict_fn,
            data=data,
            scorers=scorers,
        )
        if result.result_df is None or len(result.result_df) != len(data):
            raise RuntimeError(
                "MLflow did not return one evaluation row per selected record"
            )
        print(f"Evaluation complete. Run ID: {result.run_id}", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
