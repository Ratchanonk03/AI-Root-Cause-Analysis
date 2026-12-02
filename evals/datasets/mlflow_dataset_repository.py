import os
from pathlib import Path

from typing import Any, Literal

import pandas as pd
import mlflow.genai
from mlflow.genai.datasets import EvaluationDataset

from parser.models.test_case import TestCase
from parser.models.test_report import TestReport


class MLflowDatasetRepository:
    def __init__(
        self,
        catalog_name: str | None = None,
        schema_name: str | None = None,
    ):
        """Configure dataset names; MLflow handles Databricks authentication."""
        self.catalog_name = catalog_name or os.getenv("DATABRICKS_CATALOG_NAME")
        self.schema_name = schema_name or os.getenv("DATABRICKS_SCHEMA_NAME")

    def _resolve_dataset_name(
        self,
        dataset_name: str,
        *,
        catalog_name: str | None = None,
        schema_name: str | None = None,
    ) -> str:
        """Preserve qualified names and resolve short names using namespace defaults."""
        if _is_databricks_path(dataset_name):
            return dataset_name
        catalog_name = catalog_name or self.catalog_name
        schema_name = schema_name or self.schema_name
        if not all((catalog_name, schema_name)):
            raise ValueError(
                "Catalog name and schema name must be provided "
                "either as arguments or instance attributes for a short dataset name."
            )
        return f"{catalog_name}.{schema_name}.{dataset_name}"

    # def attach_dataset_to_experiment(
    #     self, dataset: EvaluationDataset | str, experiment_ids: list[str] | str
    # ) -> EvaluationDataset:
    #     """
    #     **NOT IMPLEMENTED**

    #     Attach dataset to an experiment.

    #     Args:
    #         dataset (EvaluationDataset | str): The dataset to attach to the experiment. Can be an EvaluationDataset object or the name of the dataset.
    #         experiment_ids (list[str] | str): The ID(s) of the experiment(s) to attach the dataset to.

    #     Returns:
    #         mlflow.genai.datasets.EvaluationDataset: Updated dataset object after attaching to the experiment

    #     Note:
    #         If the dataset is provided as a string (dataset name), it will be retrieved using the `get_dataset` under the hood.
    #         To avoid fetching overhead, it is recommended to pass the dataset object directly if already available.

    #     """
    #     raise NotImplementedError(
    #         "Databricks does not currently support adding an existing "
    #         "evaluation dataset to additional experiments."
    #     )

    #     if isinstance(dataset, str):
    #         dataset = self.get_dataset(dataset_name=dataset)

    #     if isinstance(experiment_ids, str):
    #         experiment_ids = [experiment_ids]

    #     return mlflow.genai.datasets.add_dataset_to_experiments(
    #         dataset_id=dataset.dataset_id, experiment_ids=experiment_ids
    #     )

    # def detach_dataset_from_experiment(
    #     self, dataset: EvaluationDataset | str, experiment_ids: list[str] | str
    # ) -> EvaluationDataset:
    #     """
    #     **NOT IMPLEMENTED**

    #     Detach dataset from an experiment.

    #     Args:
    #         dataset (EvaluationDataset | str): The dataset to detach from the experiment. Can be an EvaluationDataset object or the name of the dataset.
    #         experiment_ids (list[str] | str): The ID(s) of the experiment(s) to detach the dataset from.

    #     Returns:
    #         EvaluationDataset: The updated dataset object after detaching from the experiment.

    #     Note:
    #         If the dataset is provided as a string (dataset name), it will be retrieved using the `get_dataset` under the hood.
    #         To avoid fetching overhead, it is recommended to pass the dataset object directly if already available.
    #     """
    #     raise NotImplementedError(
    #         "Databricks does not currently support adding an existing "
    #         "evaluation dataset to additional experiments."
    #     )

    #     if isinstance(dataset, str):
    #         dataset = self.get_dataset(dataset_name=dataset)

    #     if isinstance(experiment_ids, str):
    #         experiment_ids = [experiment_ids]

    #     return mlflow.genai.datasets.remove_dataset_from_experiments(
    #         dataset_id=dataset.dataset_id, experiment_ids=experiment_ids
    #     )

    def create_dataset(
        self,
        dataset_name: str,
        experiment_id: str,
    ) -> EvaluationDataset:
        """
        Create a dataset using a qualified name or the configured catalog and schema.
        The dataset will be associated with the provided experiment(s).

        Args:
            dataset_name (str): The name of the dataset to be created.
            experiment_id (str): The ID of the experiment to associate with the dataset.

        Returns:
            EvaluationDataset: The created dataset object.

        Note:
            Currently, Databricks does only support associating an evaluation dataset with one experiment.
        """

        dataset_name = self._resolve_dataset_name(dataset_name)

        return mlflow.genai.create_dataset(
            name=dataset_name, experiment_id=experiment_id
        )

    def delete_dataset(self, dataset: EvaluationDataset | str) -> None:
        """Delete a dataset from Databricks.

        Args:
            dataset (EvaluationDataset | str): The dataset to delete. Can be an EvaluationDataset object, the name of the dataset or the UC path in format `catalog.schema.dataset`.
        """

        dataset_name = dataset.name if isinstance(dataset, EvaluationDataset) else dataset
        dataset_name = self._resolve_dataset_name(dataset_name)

        mlflow.genai.delete_dataset(name=dataset_name)

    # def search_datasets(
    #     self,
    #     *,
    #     dataset_name: str | None = None,
    #     dataset_name_pattern: str | None = None,
    #     experiment_ids: str | None = None,
    #     tags: dict[str, str] | None = None,
    #     created_by: str | None = None,
    #     max_results: int | None = 10,
    #     order_by: list[tuple[str, Literal["ASC", "DESC"]]] | None = None,
    # ) -> list[EvaluationDataset]:
    #     """
    #     **NOT IMPLEMENTED**

    #     Search for MLflow evaluation datasets using various filters.

    #     Args:
    #         dataset_name (str | None, optional): The name of the dataset to filter by. Defaults to None.
    #         dataset_name_pattern (str | None, optional): A pattern to match against the dataset name. Defaults to None.
    #         experiment_ids (list[str] | str | None, optional): The ID(s) of the experiment(s) to filter by. Defaults to None.
    #         tags (dict[str, str] | None, optional): A dictionary of tags to filter by. Defaults to None.
    #         created_by (str | None, optional): The user who created the dataset. Defaults to None.
    #         max_results (int | None, optional): The maximum number of results to return. Defaults to 10.
    #         order_by (list[tuple[str, Literal["ASC", "DESC"]]] | None, optional): A list of tuples specifying the field and order to sort by. Defaults to None.

    #     Raises:
    #         ValueError: If both dataset_name and dataset_name_pattern are provided.

    #     Returns:
    #         list[EvaluationDataset]: A list of matching evaluation datasets.

    #     Note:
    #         Calling `search_datasets()` without any parameters will return ALL datasets in your tracking server.
    #     """
    #     raise NotImplementedError(
    #         "Databricks does not currently support adding an existing "
    #         "evaluation dataset to additional experiments."
    #     )

    #     if dataset_name and dataset_name_pattern:
    #         raise ValueError(
    #             "Pass either dataset_name or dataset_name_pattern, not both."
    #         )

    #     order_by_strings = (
    #         [f"{field} {direction}" for field, direction in order_by]
    #         if order_by
    #         else None
    #     )

    #     filters: list[str] = []

    #     if dataset_name:
    #         filters.append(f"name = '{dataset_name}'")

    #     if dataset_name_pattern:
    #         filters.append(f"name LIKE '{dataset_name_pattern}'")

    #     if tags:
    #         filters.extend(f"tags.{key} = '{value}'" for key, value in tags.items())

    #     if created_by:
    #         filters.append(f"created_by = '{created_by}'")

    #     filter_string = " AND ".join(filters) or None

    #     return mlflow.genai.search_datasets(
    #         experiment_ids=experiment_ids,
    #         filter_string=filter_string,
    #         max_results=max_results,
    #         order_by=order_by_strings,
    #     )

    def get_dataset(
        self,
        *,
        catalog_name: str | None = None,
        schema_name: str | None = None,
        dataset_name: str,
    ) -> mlflow.genai.datasets.EvaluationDataset:
        """
        Retrieves a dataset from Databricks.

        Args:
            catalog_name (str | None): The name of the catalog. Default is None, in which case the instance's catalog_name is used.
            schema_name (str | None): The name of the schema. Default is None, in which case the instance's schema_name is used.
            dataset_name (str): The name of the dataset.

        Raises:
            ValueError: If a short name is used without catalog/schema arguments or defaults.

        Returns:
            EvaluationDataset: The retrieved dataset.

        """
        dataset_name = self._resolve_dataset_name(
            dataset_name, catalog_name=catalog_name, schema_name=schema_name,
        )

        return mlflow.genai.get_dataset(name=dataset_name)

    def duplicate_dataset_to_experiment(
        self,
        source_dataset: str,
        target_experiment_id: str,
        target_dataset_name: str | None = None,
    ) -> mlflow.genai.datasets.EvaluationDataset:
        """
        Duplicate an existing dataset to a new dataset associated with a different experiment.

        Args:
            source_dataset (str): The name of the source dataset to duplicate.
            target_experiment_id (str): The ID of the experiment to associate with the new dataset.
            target_dataset_name (str): The name of the new dataset to create. Default is None, in which case the new dataset will be named as the source dataset with a "_duplicated" suffix.

        Returns:
            EvaluationDataset: The newly created duplicated dataset.
        """
        source_dataset_obj = self.get_dataset(dataset_name=source_dataset)

        if target_dataset_name is None:
            target_dataset_name = source_dataset_obj.name.split(".")[-1] + "_duplicated"

        duplicated_dataset = self.create_dataset(
            dataset_name=target_dataset_name,
            experiment_id=target_experiment_id,
        )

        duplicated_dataset = duplicated_dataset.merge_records(
            records=source_dataset_obj.to_df()
        )

        return duplicated_dataset

    def make_data_record_placeholder(  # pyright: ignore[reportRedeclaration]
        self,
        report: TestReport,
        test_case_id: str,
        report_path: str,
    ) -> dict[str, Any]:
        """Create an MLflow dataset record placeholder for human validation."""
        test_case = report.get_testcase_by_id(test_case_id)

        if test_case is None:
            raise ValueError(
                f"Test case with ID '{test_case_id}' was not found "
                f"in report '{report.name}'."
            )

        return self._build_data_record_placeholder(
            report=report,
            test_case=test_case,
            report_path=report_path,
        )

    def _build_data_record_placeholder(
        self,
        report: TestReport,
        test_case: TestCase,
        report_path: str,
    ) -> dict[str, Any]:
        report_run_id = str(report.id)
        test_case_id = str(test_case.id)
        test_case_run_id = str(test_case.run_id)

        return {
            "inputs": {
                "test_case_id": test_case_id,
                "test_case_run_id": test_case_run_id,
                "test_case_name": test_case.name,
                "report_name": report.name,
                "report_run_id": report_run_id,
                "report_path": report_path,
            },
            "expectations": {
                "root_cause_type": (
                    "# one of {TEST_SCRIPT_BUG, EVOLUTION, ENVIRONMENT, "
                    "APPLICATION_BUG, UNSPECIFIED, UNKNOWN} #"
                ),
                "root_cause_description": (
                    "# Provide a detailed description of the root cause here #"
                ),
                "evidence_list": [
                    {
                        "evidence_type": (
                            "# one of {log_message, stacktrace, metadata, file, "
                            "code_snippet, file_content, image_observation, other} #"
                        ),
                        "evidence_description": (
                            "# Provide a detailed description of the evidence here #"
                        ),
                    }
                ],
            },
            "tags": {
                "status": "PENDING",
                "difficulty": "# one of {EASY, MEDIUM, HARD, EDGE_CASE} #",
                "report_type": "RANOREX",
                "report_run_id": report_run_id,
                "report_name": report.name,
                "test_case_id": test_case_id,
                "test_case_run_id": test_case_run_id,
                "test_case_name": test_case.name,
            },
            "source": {
                "document": {
                    "doc_uri": report_path,
                }
            },
        }


def _is_databricks_path(path: str) -> bool:
    """Check if the given path is a Databricks path."""
    parts = path.split(".")

    if len(parts) < 3:
        return False

    return True
