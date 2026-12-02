"""Verify the opt-in tracing switch fails fast at startup."""

import builtins

import pytest

import config

TRACING_VARIABLES = (
    config.TRACING_ENV,
    *config.REQUIRED_TRACING_VARIABLES,
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Isolate tests from tracing settings loaded from a developer .env.

    Args:
        monkeypatch (Any): Pytest environment fixture.
    """
    for name in TRACING_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def enabled(monkeypatch):
    """Enable tracing toward a local MLflow server.

    Args:
        monkeypatch (Any): Pytest environment fixture.
    """
    monkeypatch.setenv(config.TRACING_ENV, "true")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "ai-rca")


@pytest.fixture
def mlflow_stub(mocker):
    """Replace MLflow side effects with mocks.

    Args:
        mocker (Any): Pytest mock fixture.
    Returns:
        tuple: Mocked set_experiment and configure_tracing.
    """
    mlflow = pytest.importorskip("mlflow")
    set_experiment = mocker.patch.object(mlflow, "set_experiment")
    configure = mocker.patch.object(config, "configure_tracing")
    return set_experiment, configure


@pytest.mark.parametrize("value", [None, "", "false", "0", "no", "FALSE"])
def test_disabled_values_skip_tracing(monkeypatch, mocker, value):
    if value is not None:
        monkeypatch.setenv(config.TRACING_ENV, value)
    configure = mocker.patch.object(config, "configure_tracing")

    assert config.configure_tracing_from_env() is False
    configure.assert_not_called()


@pytest.mark.parametrize("value", ["true", "1", "yes", " TRUE "])
def test_enabled_values_configure_tracing(monkeypatch, enabled, mlflow_stub, value):
    set_experiment, configure = mlflow_stub
    monkeypatch.setenv(config.TRACING_ENV, value)

    assert config.configure_tracing_from_env() is True
    set_experiment.assert_called_once_with("ai-rca")
    configure.assert_called_once_with()


def test_unknown_value_is_rejected(monkeypatch):
    monkeypatch.setenv(config.TRACING_ENV, "ture")

    with pytest.raises(ValueError, match="must be true or false"):
        config.configure_tracing_from_env()


@pytest.mark.parametrize("missing", config.REQUIRED_TRACING_VARIABLES)
def test_missing_variable_is_named(monkeypatch, enabled, missing):
    monkeypatch.delenv(missing)

    with pytest.raises(ValueError, match=missing):
        config.configure_tracing_from_env()


def test_missing_mlflow_gives_install_hint(monkeypatch, enabled):
    real_import = builtins.__import__

    def block_mlflow(name, *args, **kwargs):
        if name == "mlflow" or name.startswith("mlflow."):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_mlflow)

    with pytest.raises(RuntimeError, match=r"pip install -e \.\[tracing\]"):
        config.configure_tracing_from_env()


def test_unreachable_experiment_fails_fast(enabled, mlflow_stub):
    set_experiment, configure = mlflow_stub
    set_experiment.side_effect = Exception("401 Unauthorized")

    with pytest.raises(RuntimeError, match="Cannot open MLflow experiment"):
        config.configure_tracing_from_env()
    configure.assert_not_called()


def test_databricks_uri_requires_databricks_auth(
    monkeypatch, enabled, mlflow_stub, mocker
):
    set_experiment, _ = mlflow_stub
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "databricks")
    require = mocker.patch.object(
        config,
        "require_databricks",
        side_effect=RuntimeError("auth"),
    )

    with pytest.raises(RuntimeError, match="auth"):
        config.configure_tracing_from_env()
    require.assert_called_once_with("Databricks tracing")
    set_experiment.assert_not_called()


def test_require_databricks_reports_missing_credentials(mocker):
    sdk_core = pytest.importorskip("databricks.sdk.core")
    mocker.patch.object(sdk_core, "Config", side_effect=ValueError("no auth"))

    with pytest.raises(RuntimeError, match="DATABRICKS_CLIENT_ID"):
        config.require_databricks("Graph evaluation")


def test_require_databricks_reports_missing_packages(monkeypatch):
    real_import = builtins.__import__

    def block_databricks(name, *args, **kwargs):
        if name == "databricks" or name.startswith("databricks."):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_databricks)

    with pytest.raises(RuntimeError, match=r"pip install -e \.\[databricks\]"):
        config.require_databricks("Dataset upload")
