import pytest
import yaml

from utils.load import load_yaml


def test_load_yaml_preserves_flat_fields(tmp_path):
    path = tmp_path / "contexts.yaml"
    path.write_text(
        "WebApp:\n  app_name: WebApp\n  project: SampleProject\n",
        encoding="utf-8",
    )

    assert load_yaml(path) == {
        "WebApp": {"app_name": "WebApp", "project": "SampleProject"}
    }


@pytest.mark.parametrize("content", ["", "- WebApp", "1: value"])
def test_load_yaml_rejects_invalid_document_structure(tmp_path, content):
    path = tmp_path / "contexts.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        load_yaml(path)


def test_load_yaml_reports_invalid_syntax(tmp_path):
    path = tmp_path / "contexts.yaml"
    path.write_text("WebApp: [", encoding="utf-8")

    with pytest.raises(yaml.YAMLError):
        load_yaml(path)


def test_load_yaml_reports_missing_file(tmp_path):
    with pytest.raises(OSError):
        load_yaml(tmp_path / "missing.yaml")
