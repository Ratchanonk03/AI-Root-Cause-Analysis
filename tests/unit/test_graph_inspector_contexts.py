"""Validate graph configuration independently of vector resources."""

import pytest
import yaml

from config import ApplicationConfig


def load_application(path, *, context_key):
    return ApplicationConfig.from_yaml(
        path, context_key=context_key, project_root=path.parent
    )


@pytest.fixture
def settings():
    """Provide complete application and repository settings.

    Returns:
        dict: Valid inspector configuration.
    """
    return {
        "app_name": "App",
        "organization": "org",
        "project": "project",
        "area_path": "project/app",
        "target_version": "1.0",
        "target_organization": "org",
        "target_project": "repo-project",
        "repo_path": "repo",
        "branch": "main",
        "lookup_path": "reports",
    }


def test_loader_preserves_application_scope(tmp_path, settings):
    """Match keys case-insensitively and preserve inspector values.

    Args:
        tmp_path (Path): Temporary configuration directory.
        settings (dict): Valid inspector settings.
    """
    path = tmp_path / "contexts.yaml"
    path.write_text(yaml.safe_dump({"App": settings}), encoding="utf-8")
    application = load_application(path, context_key=" app ")
    devops, code = application.work_items, application.repository
    assert application.app_name == "App"
    assert devops.target_version == "1.0"
    assert code.repo_path == "repo"


@pytest.mark.parametrize(
    "invalid",
    ["unknown", "blank_app", "missing_area", "organization", "partial_code"],
)
def test_loader_rejects_invalid_settings(tmp_path, settings, invalid):
    """Retain configuration validation after removing index construction.

    Args:
        tmp_path (Path): Temporary configuration directory.
        settings (dict): Valid inspector settings.
        invalid (str): Configuration defect to introduce.
    """
    if invalid == "unknown":
        settings["unsupported"] = True
    elif invalid == "blank_app":
        settings["app_name"] = " "
    elif invalid == "missing_area":
        settings.pop("area_path")
    elif invalid == "organization":
        settings["target_organization"] = "different"
    else:
        settings.pop("branch")
    path = tmp_path / "contexts.yaml"
    path.write_text(yaml.safe_dump({"App": settings}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_application(path, context_key="App")


@pytest.mark.parametrize("key", ["missing", " "])
def test_loader_rejects_invalid_application_key(tmp_path, settings, key):
    """Reject missing and empty application selectors.

    Args:
        tmp_path (Path): Temporary configuration directory.
        settings (dict): Valid inspector settings.
        key (str): Invalid application key.
    """
    path = tmp_path / "contexts.yaml"
    path.write_text(yaml.safe_dump({"App": settings}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_application(path, context_key=key)
