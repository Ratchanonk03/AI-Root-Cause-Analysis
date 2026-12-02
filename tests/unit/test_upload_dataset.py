import json
from types import SimpleNamespace

import pytest
from config_test_helpers import patch_dataset

from scripts import upload_dataset


@pytest.fixture(autouse=True)
def databricks_available(mocker):
    """Skip the real Databricks setup check in mocked upload tests.

    Args:
        mocker (Any): Pytest mock fixture.
    Returns:
        MagicMock: Patched setup check.
    """
    return mocker.patch.object(upload_dataset, "require_databricks")


def test_missing_databricks_setup_stops_before_upload(
    mocker, databricks_available
):
    databricks_available.side_effect = RuntimeError("requires Databricks")
    mocker.patch.object(
        upload_dataset,
        "load_dataset_records",
        return_value=[{"inputs": {"target_testcase": {"run_id": "run"}}}],
    )
    upload = mocker.patch.object(upload_dataset, "upload_dataset_records")
    mocker.patch.object(upload_dataset, "load_dotenv")

    with pytest.raises(RuntimeError, match="requires Databricks"):
        upload_dataset.main(
            ["--records", "records.json", "--dataset", "catalog.schema.x"]
        )

    databricks_available.assert_called_once_with("Dataset upload")
    upload.assert_not_called()


def test_load_config_resolves_project_relative_records_path(tmp_path):
    config_path = tmp_path / "dataset_index.yaml"
    config_path.write_text(
        "sample_app:\n"
        "  reports_path: ranorex_logs/SampleApp/reports\n"
        "  records_path: ranorex_logs/SampleApp/dataset_records.json\n"
        "  dataset_name: catalog.schema.sample_app\n"
        "  experiment_path: /Shared/sample_app\n",
        encoding="utf-8",
    )

    settings = upload_dataset.DatasetConfig.from_yaml(
        config_path,
        context_key="sample_app",
        project_root=upload_dataset.PROJECT_ROOT,
    )

    assert settings.records_path == (
        upload_dataset.PROJECT_ROOT / "ranorex_logs/SampleApp/dataset_records.json"
    )
    assert settings.dataset_name == "catalog.schema.sample_app"
    assert settings.experiment_path == "/Shared/sample_app"
    assert settings.reports_path == (
        upload_dataset.PROJECT_ROOT / "ranorex_logs/SampleApp/reports"
    )


def test_load_config_rejects_missing_section_field(tmp_path):
    config_path = tmp_path / "dataset_index.yaml"
    config_path.write_text(
        "sample_app:\n  records_path: records.json\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Invalid upload config section"):
        upload_dataset.DatasetConfig.from_yaml(
            config_path,
            context_key="sample_app",
            project_root=upload_dataset.PROJECT_ROOT,
        )


@pytest.mark.parametrize("content", ["", "- sample_app", "sample_app: ["])
def test_load_config_rejects_invalid_yaml(tmp_path, content):
    config_path = tmp_path / "dataset_index.yaml"
    config_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="Cannot load config"):
        upload_dataset.DatasetConfig.from_yaml(
            config_path,
            context_key="sample_app",
            project_root=upload_dataset.PROJECT_ROOT,
        )


def test_load_records_rejects_duplicate_case_run_before_upload(tmp_path):
    record = {
        "inputs": {"target_testcase": {"run_id": "case-run"}},
        "expectations": {"root_cause_type": "EVOLUTION"},
        "tags": {
            "report_run_id": "report-run",
            "test_case_run_id": "case-run",
            "root_cause_type": "EVOLUTION",
        },
    }
    records_path = tmp_path / "records.json"
    records_path.write_text(json.dumps([record, record]), encoding="utf-8")

    with pytest.raises(
        ValueError, match="Duplicate report and test case run IDs"
    ):
        upload_dataset.load_dataset_records(records_path)


def test_create_dataset_uses_existing_experiment_and_merges(mocker):
    repository = mocker.patch.object(
        upload_dataset, "MLflowDatasetRepository"
    ).return_value
    repository.create_dataset.return_value.merge_records.return_value = (
        mocker.sentinel.dataset
    )
    mocker.patch.object(upload_dataset.mlflow, "set_tracking_uri")
    get_experiment = mocker.patch.object(
        upload_dataset.mlflow,
        "get_experiment_by_name",
        return_value=SimpleNamespace(experiment_id="experiment-id"),
    )
    records = [{"inputs": {"target_testcase": {"run_id": "run"}}}]

    result = upload_dataset.upload_dataset_records(
        records,
        "catalog.schema.sample_app",
        "/Shared/sample_app",
        create=True,
    )

    assert result is mocker.sentinel.dataset
    get_experiment.assert_called_once_with("/Shared/sample_app")
    repository.create_dataset.assert_called_once_with(
        dataset_name="catalog.schema.sample_app",
        experiment_id="experiment-id",
    )
    repository.create_dataset.return_value.merge_records.assert_called_once_with(
        records=records
    )


def test_existing_dataset_merges_without_experiment_lookup(mocker):
    repository = mocker.patch.object(
        upload_dataset, "MLflowDatasetRepository"
    ).return_value
    get_experiment = mocker.patch.object(
        upload_dataset.mlflow, "get_experiment_by_name"
    )
    mocker.patch.object(upload_dataset.mlflow, "set_tracking_uri")
    records = [{"inputs": {"target_testcase": {"run_id": "run"}}}]

    upload_dataset.upload_dataset_records(records, "catalog.schema.sample_app")

    repository.get_dataset.assert_called_once_with(
        dataset_name="catalog.schema.sample_app"
    )
    repository.get_dataset.return_value.merge_records.assert_called_once_with(
        records=records
    )
    get_experiment.assert_not_called()


@pytest.mark.parametrize("selector", ["--key", "-k"])
def test_command_line_values_override_config(mocker, tmp_path, selector):
    config_path = tmp_path / "dataset_index.yaml"
    config_path.write_text(
        "sample_app:\n"
        "  records_path: records.json\n"
        "  dataset_name: catalog.schema.from_config\n"
        "  experiment_path: /Shared/from_config\n",
        encoding="utf-8",
    )
    records_path = tmp_path / "override.json"
    records = [mocker.sentinel.record]
    load_records = mocker.patch.object(
        upload_dataset, "load_dataset_records", return_value=records
    )
    upload = mocker.patch.object(
        upload_dataset,
        "upload_dataset_records",
        return_value=SimpleNamespace(name="catalog.schema.override"),
    )
    mocker.patch.object(upload_dataset, "load_dotenv")

    result = upload_dataset.main(
        [
            selector,
            "sample_app",
            "--index",
            str(config_path),
            "--records",
            str(records_path),
            "--dataset",
            "catalog.schema.override",
            "--experiment",
            "/Shared/override",
            "--create",
        ]
    )

    assert result == 0
    assert (
        upload_dataset.DatasetConfig.from_yaml(
            config_path,
            context_key="sample_app",
            project_root=upload_dataset.PROJECT_ROOT,
        ).reports_path
        is None
    )
    load_records.assert_called_once_with(records_path)
    upload.assert_called_once_with(
        records,
        "catalog.schema.override",
        "/Shared/override",
        create=True,
    )


@pytest.mark.parametrize("create", [False, True])
def test_manual_arguments_skip_config(mocker, tmp_path, create):
    load_config = patch_dataset(mocker, upload_dataset)
    records = [mocker.sentinel.record]
    records_path = tmp_path / "records.json"
    load_records = mocker.patch.object(
        upload_dataset, "load_dataset_records", return_value=records
    )
    upload = mocker.patch.object(
        upload_dataset,
        "upload_dataset_records",
        return_value=SimpleNamespace(name="catalog.schema.manual"),
    )
    mocker.patch.object(upload_dataset, "load_dotenv")
    args = [
        "--records",
        str(records_path),
        "--dataset",
        "catalog.schema.manual",
        "--index",
        str(tmp_path / "missing.yaml"),
    ]
    if create:
        args.extend(["--create", "--experiment", "/Shared/manual"])

    assert upload_dataset.main(args) == 0

    load_config.assert_not_called()
    load_records.assert_called_once_with(records_path)
    upload.assert_called_once_with(
        records,
        "catalog.schema.manual",
        "/Shared/manual" if create else None,
        create=create,
    )


@pytest.mark.parametrize("create", [False, True])
def test_index_uses_config_defaults(mocker, tmp_path, create):
    settings = upload_dataset.DatasetConfig(
        records_path=tmp_path / "records.json",
        dataset_name="catalog.schema.indexed",
        experiment_path="/Shared/indexed",
    )
    config_path = tmp_path / "index.yaml"
    load_config = patch_dataset(mocker, upload_dataset, return_value=settings)
    records = [mocker.sentinel.record]
    load_records = mocker.patch.object(
        upload_dataset, "load_dataset_records", return_value=records
    )
    upload = mocker.patch.object(
        upload_dataset,
        "upload_dataset_records",
        return_value=SimpleNamespace(name=settings.dataset_name),
    )
    mocker.patch.object(upload_dataset, "load_dotenv")
    args = ["--key", "webapp", "--index", str(config_path)]
    if create:
        args.append("--create")

    assert upload_dataset.main(args) == 0

    load_config.assert_called_once_with(
        config_path,
        context_key="webapp",
        project_root=upload_dataset.PROJECT_ROOT,
    )
    load_records.assert_called_once_with(settings.records_path)
    upload.assert_called_once_with(
        records,
        settings.dataset_name,
        settings.experiment_path if create else None,
        create=create,
    )


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "--records is required"),
        (["--records", "records.json"], "--dataset is required"),
        (
            ["--records", "records.json", "--dataset", " "],
            "--dataset is required",
        ),
        (
            ["--records", "records.json", "--dataset", "c.s.d", "--create"],
            "--experiment is required",
        ),
        (
            [
                "--records",
                "records.json",
                "--dataset",
                "c.s.d",
                "--create",
                "--experiment",
                " ",
            ],
            "--experiment is required",
        ),
    ],
)
def test_missing_upload_arguments_fail_before_io(
    mocker, capsys, args, message
):
    load_config = patch_dataset(mocker, upload_dataset)
    load_records = mocker.patch.object(upload_dataset, "load_dataset_records")
    upload = mocker.patch.object(upload_dataset, "upload_dataset_records")

    with pytest.raises(SystemExit) as error:
        upload_dataset.main(args)

    assert error.value.code == 2
    assert message in capsys.readouterr().err
    load_config.assert_not_called()
    load_records.assert_not_called()
    upload.assert_not_called()


@pytest.fixture
def selectable_records():
    return [
        {
            "inputs": {
                "target_testcase": {
                    "name": "First Case",
                    "id": "first-id",
                    "run_id": "first-run",
                }
            }
        },
        {
            "inputs": {
                "target_testcase": {
                    "name": "Second Case",
                    "id": "second-id",
                    "run_id": "second-run",
                }
            }
        },
    ]


def test_selection_without_filter_preserves_records(selectable_records):
    assert (
        upload_dataset.select_dataset_records(selectable_records)
        is selectable_records
    )


@pytest.mark.parametrize(
    "filters",
    [{"name": "First Case"}, {"testcase_id": "first-id"}],
)
def test_selection_returns_exact_match_without_mutating_input(
    selectable_records, filters
):
    original = json.dumps(selectable_records)

    result = upload_dataset.select_dataset_records(
        selectable_records, **filters
    )

    assert result == [selectable_records[0]]
    assert json.dumps(selectable_records) == original


@pytest.mark.parametrize(
    ("filters", "message"),
    [
        ({"name": "First Case", "testcase_id": "first-id"}, "not both"),
        ({"name": ""}, "must not be blank"),
        ({"testcase_id": " "}, "must not be blank"),
        ({"name": "first case"}, "found 0"),
        ({"testcase_id": "first-run"}, "found 0"),
    ],
)
def test_selection_rejects_invalid_or_unmatched_filters(
    selectable_records, filters, message
):
    with pytest.raises(ValueError, match=message):
        upload_dataset.select_dataset_records(selectable_records, **filters)


@pytest.mark.parametrize(
    "filters",
    [{"name": "First Case"}, {"testcase_id": "first-id"}],
)
def test_selection_rejects_ambiguous_matches(selectable_records, filters):
    repeated = json.loads(json.dumps(selectable_records[0]))
    repeated["inputs"]["target_testcase"]["run_id"] = "another-run"

    with pytest.raises(ValueError, match="found 2"):
        upload_dataset.select_dataset_records(
            [*selectable_records, repeated], **filters
        )


@pytest.mark.parametrize(
    ("flag", "value"),
    [("--name", "First Case"), ("-n", "First Case"), ("--id", "first-id")],
)
@pytest.mark.parametrize("indexed", [False, True])
def test_command_uploads_only_selected_record(
    mocker, tmp_path, selectable_records, flag, value, indexed
):
    records_path = tmp_path / "records.json"
    mocker.patch.object(
        upload_dataset,
        "load_dataset_records",
        return_value=selectable_records,
    )
    mocker.patch.object(upload_dataset, "load_dotenv")
    upload = mocker.patch.object(
        upload_dataset,
        "upload_dataset_records",
        return_value=SimpleNamespace(name="catalog.schema.selected"),
    )
    args = [flag, value]
    if indexed:
        patch_dataset(
            mocker,
            upload_dataset,
            return_value=upload_dataset.DatasetConfig(
                records_path=records_path,
                dataset_name="catalog.schema.selected",
                experiment_path="/Shared/selected",
            ),
        )
        args.extend(["-k", "webapp"])
    else:
        args.extend(["-r", str(records_path), "-d", "catalog.schema.selected"])

    assert upload_dataset.main(args) == 0

    upload.assert_called_once_with(
        [selectable_records[0]],
        "catalog.schema.selected",
        None,
        create=False,
    )


@pytest.mark.parametrize("value", ["", "missing", "First Case"])
def test_failed_selection_stops_before_dataset_creation(
    mocker, capsys, selectable_records, value
):
    records = [*selectable_records, selectable_records[0]]
    mocker.patch.object(
        upload_dataset, "load_dataset_records", return_value=records
    )
    upload = mocker.patch.object(upload_dataset, "upload_dataset_records")
    load_environment = mocker.patch.object(upload_dataset, "load_dotenv")

    with pytest.raises(SystemExit) as error:
        upload_dataset.main(
            [
                "--records",
                "records.json",
                "--dataset",
                "c.s.d",
                "--create",
                "--experiment",
                "/Shared/test",
                "--name",
                value,
            ]
        )

    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err
    upload.assert_not_called()
    load_environment.assert_not_called()


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--app", "webapp"],
        ["--config", "index.yaml"],
        ["--record", "records.json"],
        ["--experiment-path", "/Shared/test"],
        ["--name", "First Case", "--id", "first-id"],
    ],
)
def test_rejected_options_stop_before_io(mocker, extra_args):
    load_config = patch_dataset(mocker, upload_dataset)
    load_records = mocker.patch.object(upload_dataset, "load_dataset_records")
    upload = mocker.patch.object(upload_dataset, "upload_dataset_records")

    with pytest.raises(SystemExit) as error:
        upload_dataset.main(
            ["--records", "records.json", "--dataset", "c.s.d", *extra_args]
        )

    assert error.value.code == 2
    load_config.assert_not_called()
    load_records.assert_not_called()
    upload.assert_not_called()
