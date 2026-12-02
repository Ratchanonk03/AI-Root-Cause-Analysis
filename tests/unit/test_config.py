"""Verify configuration loading and its runtime seams without providers."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from config import (
    ApplicationConfig,
    InvestigationConfig,
    ReasoningRetryOverrides,
)


@pytest.fixture
def application_file(tmp_path):
    path = tmp_path / "applications.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "Selected": {
                    "app_name": "Selected application",
                    "organization": "org",
                    "project": "project",
                    "area_path": "project/app",
                    "target_version": "2.4.1.x",
                    "lookup_path": "reports",
                    "target_organization": "org",
                    "target_project": "source",
                    "repo_path": "repository",
                    "branch": "main",
                },
                "Unrelated": {
                    "unknown": "invalid settings must not block selection"
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def load(path):
    return ApplicationConfig.from_yaml(
        path,
        context_key=" SELECTED ",
        project_root=path.parent,
    )


def test_application_identity_scope_and_nested_immutability(application_file):
    application = load(application_file)
    assert application.app_name == "Selected application"
    assert application.context_key == "selected"
    assert "app_name" not in application.work_items.model_dump()
    assert application.lookup_path == application_file.parent / "reports"
    for value, field, change in (
        (application, "app_name", "Other"),
        (application.work_items, "target_version", "2.0.x"),
        (application.repository, "branch", "other"),
    ):
        with pytest.raises(ValidationError, match="frozen"):
            setattr(value, field, change)


@pytest.mark.parametrize(
    "source", ["explicit", "configured", "environment", "default"]
)
def test_report_lookup_precedence(application_file, tmp_path, source):
    application = load(application_file)
    paths = {
        key: tmp_path / key
        for key in (
            "explicit",
            "reports",
            "environment",
            "ranorex_logs",
        )
    }
    for path in paths.values():
        path.mkdir()
    if source in {"environment", "default"}:
        application = application.model_copy(update={"lookup_path": None})
    result = application.resolve_report_lookup_path(
        project_root=tmp_path,
        override=paths["explicit"] if source == "explicit" else None,
        environment_path=(
            str(paths["environment"]) if source != "default" else None
        ),
    )
    expected = {"configured": "reports", "default": "ranorex_logs"}.get(
        source, source
    )
    assert result == paths[expected]


def test_lookup_existence_is_checked_only_when_used(application_file):
    application = load(application_file)
    with pytest.raises(ValueError, match="does not exist"):
        application.resolve_report_lookup_path(
            project_root=application_file.parent
        )


@pytest.mark.parametrize(
    "change",
    ["unknown", "blank", "partial", "organization", "release", "ambiguous"],
)
def test_invalid_selected_application_fails(application_file, change):
    settings = yaml.safe_load(application_file.read_text(encoding="utf-8"))
    section = settings["Selected"]
    if change == "unknown":
        section["unrecognized"] = True
    elif change == "blank":
        section["app_name"] = " "
    elif change == "partial":
        section.pop("branch")
    elif change == "organization":
        section["target_organization"] = "other"
    elif change == "release":
        section.pop("target_version")
    else:
        settings["selected"] = section
    application_file.write_text(yaml.safe_dump(settings), encoding="utf-8")
    with pytest.raises(ValueError):
        load(application_file)


def test_configuration_snapshot_does_not_reread_yaml(application_file):
    application = load(application_file)
    application_file.write_text("Selected: invalid", encoding="utf-8")
    assert application.work_items.target_version == "2.4.1.x"
    with pytest.raises(ValueError):
        load(application_file)


def test_retry_override_preserves_zero_and_common_default():
    config = InvestigationConfig(
        max_retries=4,
        retry_overrides=ReasoningRetryOverrides(finalize_root_cause=0),
    )
    assert config.retries_for("extract_facts") == 4
    assert config.retries_for("finalize_root_cause") == 0
    with pytest.raises(ValueError, match="Unknown reasoning node"):
        config.retries_for("not-a-node")


@pytest.mark.parametrize("value", [-1, True, "1", 1.5])
def test_retry_overrides_reject_invalid_values(value):
    with pytest.raises(ValidationError):
        ReasoningRetryOverrides(extract_facts=value)


def test_importing_config_needs_no_credentials_or_runtime_integrations():
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in {"AZURE_API_KEY", "AZURE_API_BASE", "AZURE_API_VERSION"}
    }
    environment["PYTHONPATH"] = str(
        Path(__file__).resolve().parents[2] / "src"
    )
    script = (
        "import sys; import config; "
        "assert config.InvestigationConfig().application is None; "
        "assert 'llms.base_model' not in sys.modules; "
        "assert 'mlflow' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
