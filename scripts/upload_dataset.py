"""Upload local records to a Databricks MLflow evaluation dataset."""

import argparse
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

try:
    import mlflow
    from mlflow.genai.datasets import EvaluationDataset
except ImportError as exc:
    raise ImportError(
        "Dataset upload requires Databricks support: "
        "pip install -e .[databricks]"
    ) from exc

from config import DatasetConfig, require_databricks
from evals.datasets.mlflow_dataset_repository import MLflowDatasetRepository

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_dataset_records(records_path: Path) -> list[dict[str, Any]]:
    """Load and validate local evaluation records.

    Args:
        records_path (Path): JSON file containing dataset records.

    Returns:
        list[dict[str, Any]]: Validated records.

    Raises:
        ValueError: The file is invalid or contains duplicate test case runs.
    """
    try:
        records = json.loads(records_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Cannot load dataset records: {records_path}"
        ) from error
    if not isinstance(records, list) or not records:
        raise ValueError("Dataset records must be a nonempty JSON list.")

    identities: set[tuple[str, str]] = set()
    for index, record in enumerate(records):
        try:
            testcase = record["inputs"]["target_testcase"]
            tags = record["tags"]
            expectations = record["expectations"]
            identity = (tags["report_run_id"], tags["test_case_run_id"])
            if testcase["run_id"] != tags["test_case_run_id"]:
                raise ValueError("Test case run IDs do not match.")
            if tags["root_cause_type"] != expectations["root_cause_type"]:
                raise ValueError("Root cause labels do not match.")
            if identity in identities:
                raise ValueError("Duplicate report and test case run IDs.")
            identities.add(identity)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid dataset record {index + 1}: {error}"
            ) from error

    return records


def select_dataset_records(
    records: list[dict[str, Any]],
    *,
    name: str | None = None,
    testcase_id: str | None = None,
) -> list[dict[str, Any]]:
    """Select all records or exactly one matching test case.

    Args:
        records (list[dict[str, Any]]): Validated dataset records.
        name (str | None, optional): Exact test-case name. Defaults to None.
        testcase_id (str | None, optional): Exact test-case ID.
            Defaults to None.

    Returns:
        list[dict[str, Any]]: All records or one matching record.

    Raises:
        ValueError: Filters conflict, are blank, or do not match exactly
            one record.
    """
    if name is not None and testcase_id is not None:
        raise ValueError("Use either --name or --id, not both.")

    if name is None and testcase_id is None:
        return records

    field = "name" if name is not None else "id"
    value = name if name is not None else testcase_id
    if value is None or not value.strip():
        raise ValueError(f"Test-case {field} must not be blank.")

    matches = [
        record
        for record in records
        if record["inputs"]["target_testcase"].get(field) == value
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one record for test-case {field}={value!r}; "
            f"found {len(matches)}."
        )

    return matches


def upload_dataset_records(
    records: list[dict[str, Any]],
    dataset_name: str,
    experiment_path: str | None = None,
    *,
    create: bool = False,
) -> EvaluationDataset:
    """Merge records into a Databricks MLflow evaluation dataset.

    Args:
        records (list[dict[str, Any]]): Validated records to upload.
        dataset_name (str): Unity Catalog dataset name.
        experiment_path (str | None, optional): Existing MLflow
            experiment path.
            Defaults to None.
        create (bool, optional): Create the dataset first. Defaults to False.

    Returns:
        EvaluationDataset: Dataset after merging records.

    Raises:
        ValueError: Creation lacks an existing experiment.
    """
    mlflow.set_tracking_uri("databricks")
    repository = MLflowDatasetRepository()

    if create:
        if not experiment_path:
            raise ValueError("--experiment is required with --create")
        experiment = mlflow.get_experiment_by_name(experiment_path)
        if experiment is None:
            raise ValueError(f"Experiment does not exist: {experiment_path}")
        dataset = repository.create_dataset(
            dataset_name=dataset_name,
            experiment_id=experiment.experiment_id,
        )
    else:
        dataset = repository.get_dataset(dataset_name=dataset_name)

    return dataset.merge_records(records=records)


def _add_args(parser: argparse.ArgumentParser) -> None:
    """Add upload command line arguments.

    Args:
        parser (argparse.ArgumentParser): Parser to configure.
    """
    parser.add_argument(
        "--records",
        "-r",
        type=Path,
        help="Dataset-records JSON file. Default: from the index entry.",
    )
    parser.add_argument(
        "--dataset",
        "-d",
        help="Unity Catalog dataset name. Default: from the index entry.",
    )
    parser.add_argument(
        "--experiment",
        "-e",
        help="Existing MLflow experiment; required with --create.",
    )
    parser.add_argument(
        "--index",
        "-I",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dataset_index.yaml",
        help="YAML file containing upload defaults.",
    )
    parser.add_argument("--key", "-k", help="Section key in the YAML index.")
    parser.add_argument(
        "--create",
        "-c",
        action="store_true",
        help="Create the dataset first; needs an existing experiment.",
    )

    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--name",
        "-n",
        help="Upload exactly one record matching this test-case name.",
    )
    selection.add_argument(
        "--id",
        dest="testcase_id",
        help="Upload exactly one record matching this test-case UUID.",
    )


def main(argv: list[str] | None = None) -> int:
    """Upload records selected by command line arguments.

    Args:
        argv (list[str] | None, optional): Command arguments. Defaults to None.

    Returns:
        int: Zero after a successful upload.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
    )
    _add_args(parser)
    args = parser.parse_args(argv)

    settings = (
        DatasetConfig.from_yaml(
            args.index,
            context_key=args.key,
            project_root=PROJECT_ROOT,
        )
        if args.key is not None
        else None
    )
    records_path = args.records or (
        settings.records_path if settings else None
    )
    dataset_name = args.dataset or (
        settings.dataset_name if settings else None
    )
    experiment_path = args.experiment or (
        settings.experiment_path if settings else None
    )

    if records_path is None:
        parser.error("--records is required without --key")
    if not dataset_name or not dataset_name.strip():
        parser.error("--dataset is required without --key")
    if args.create and (not experiment_path or not experiment_path.strip()):
        parser.error("--experiment is required with --create")

    records = load_dataset_records(records_path)
    try:
        records = select_dataset_records(
            records,
            name=args.name,
            testcase_id=args.testcase_id,
        )
    except ValueError as error:
        parser.error(str(error))

    load_dotenv(PROJECT_ROOT / ".env")
    require_databricks("Dataset upload")
    dataset = upload_dataset_records(
        records,
        dataset_name,
        experiment_path if args.create else None,
        create=args.create,
    )
    print(f"Merged {len(records)} records into {dataset.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
