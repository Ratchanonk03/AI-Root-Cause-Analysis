"""Immutable configuration values and explicit application setup."""

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from utils.load import load_yaml

NonBlankString = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]
CodeInspectionMode = Literal["automatic", "enabled", "disabled"]
ReasoningNode = Literal[
    "extract_facts",
    "update_hypotheses",
    "identify_gap",
    "finalize_root_cause",
]
DEFAULT_EVIDENCE_TURN_BUDGET = 3
TRACING_ENV = "AI_RCA_ENABLE_TRACING"
REQUIRED_TRACING_VARIABLES = ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_NAME")
_TRUE_VALUES = frozenset({"true", "1", "yes"})
_FALSE_VALUES = frozenset({"", "false", "0", "no"})


class _FrozenConfig(BaseModel):
    """Reject unknown settings and mutation after validation."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


def _version_prefix(requested_version: str) -> str | None:
    """Validate an exact version or a trailing numeric version family.

    Args:
        requested_version (str): Exact version or trailing-x family.
    Returns:
        str | None: Family prefix, or None for an exact version.
    Raises:
        ValueError: The version pattern is invalid.
    """
    requested = requested_version.strip()
    if not requested:
        raise ValueError("target_version must not be blank.")
    family = re.fullmatch(r"(\d+(?:\.\d+)*)\.[xX]", requested)
    if family is not None:
        return family.group(1) + "."
    if (
        "*" in requested
        or "?" in requested
        or re.search(r"(^|\.)[xX]($|\.)", requested)
    ):
        raise ValueError(
            "Only a trailing numeric version-family x is supported."
        )
    return None


class WorkItemConfig(_FrozenConfig):
    """Configure the mandatory scope of work-item reads."""

    organization: NonBlankString
    project: NonBlankString
    area_path: NonBlankString
    target_version: NonBlankString | None = None
    iteration_path: NonBlankString | None = None
    version_field: NonBlankString = "Custom.TargetVersion"

    @model_validator(mode="after")
    def validate_release(self) -> Self:
        """Validate release filters and the version-field reference.

        Returns:
            Self: Validated work-item settings.
        Raises:
            ValueError: Release settings are missing or invalid.
        """
        if self.target_version is None and self.iteration_path is None:
            raise ValueError(
                "Provide target_version, iteration_path, or both."
            )
        if self.target_version is not None:
            _version_prefix(self.target_version)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", self.version_field):
            raise ValueError("Invalid version-field reference name.")
        return self


class RepositoryConfig(_FrozenConfig):
    """Configure the repository and revision used for code inspection."""

    target_organization: NonBlankString
    target_project: NonBlankString
    repo_path: NonBlankString
    branch: NonBlankString
    commit_hash: NonBlankString | None = None


def _configured_path(value: object, project_root: Path) -> Path | None:
    """Validate an optional project-relative path.

    Args:
        value (object): YAML path value.
        project_root (Path): Base for relative paths.
    Returns:
        Path | None: Absolute path, or None when absent.
    Raises:
        ValueError: The supplied value is blank or not a string.
    """
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Configured path must be a nonblank string.")
    path = Path(value)
    return (path if path.is_absolute() else project_root / path).resolve()


class ApplicationConfig(_FrozenConfig):
    """Hold one validated application selection without runtime objects."""

    context_key: NonBlankString
    app_name: NonBlankString
    work_items: WorkItemConfig
    repository: RepositoryConfig | None = None
    lookup_path: Path | None = None

    @model_validator(mode="after")
    def validate_organizations(self) -> Self:
        """Require repository and work-item organization agreement.

        Returns:
            Self: Validated application configuration.
        Raises:
            ValueError: Organizations differ.
        """
        if (
            self.repository is not None
            and self.repository.target_organization
            != self.work_items.organization
        ):
            raise ValueError(
                "Repository organization differs from work items."
            )
        return self

    @classmethod
    def from_yaml(
        cls,
        path: Path,
        *,
        context_key: str,
        project_root: Path,
    ) -> Self:
        """Read and validate one selected flat YAML application.

        Args:
            path (Path): Application YAML file.
            context_key (str): Case-insensitive application selector.
            project_root (Path): Base for configured relative paths.
        Returns:
            Self: Immutable application snapshot.
        Raises:
            OSError: The file cannot be read.
            yaml.YAMLError: YAML is malformed.
            ValueError: Selection or selected settings are invalid.
        """
        if not context_key.strip():
            raise ValueError("context_key must not be blank.")
        applications = load_yaml(path)
        matches = [
            (key, settings)
            for key, settings in applications.items()
            if key.strip().casefold() == context_key.strip().casefold()
        ]
        if len(matches) != 1 or not isinstance(matches[0][1], dict):
            raise ValueError(
                "Expected exactly one application configuration for "
                f"{context_key!r}."
            )
        key, settings = matches[0]
        work_item_fields = set(WorkItemConfig.model_fields)
        repository_fields = set(RepositoryConfig.model_fields)
        unknown = set(settings) - (
            work_item_fields | repository_fields | {"app_name", "lookup_path"}
        )
        if unknown:
            raise ValueError(
                f"Unknown context settings: {', '.join(sorted(unknown))}"
            )
        repository = {
            name: value
            for name, value in settings.items()
            if name in repository_fields
        }
        return cls(
            context_key=key.strip().casefold(),
            app_name=settings.get("app_name"),
            work_items=WorkItemConfig.model_validate(
                {
                    name: value
                    for name, value in settings.items()
                    if name in work_item_fields
                }
            ),
            repository=(
                RepositoryConfig.model_validate(repository)
                if repository
                else None
            ),
            lookup_path=_configured_path(
                settings.get("lookup_path"),
                project_root,
            ),
        )

    def resolve_report_lookup_path(
        self,
        *,
        project_root: Path,
        override: Path | None = None,
        environment_path: str | None = None,
    ) -> Path:
        """Resolve report discovery precedence and require a directory.

        Args:
            project_root (Path): Base for the default report directory.
            override (Path | None, optional): Explicit lookup directory.
                Defaults to None.
            environment_path (str | None, optional): Environment fallback.
                Defaults to None.
        Returns:
            Path: Absolute existing report-search directory.
        Raises:
            ValueError: The selected directory does not exist.
        """
        if override is not None:
            candidate = override
        elif self.lookup_path is not None:
            candidate = self.lookup_path
        elif environment_path is not None:
            candidate = Path(environment_path)
        else:
            candidate = project_root / "ranorex_logs"
        resolved = candidate.resolve()
        if not resolved.is_dir():
            raise ValueError(
                f"Report lookup directory does not exist: {resolved}"
            )
        return resolved


class ReasoningRetryOverrides(_FrozenConfig):
    """Override individual reasoning-node retry allowances."""

    extract_facts: int | None = Field(default=None, ge=0)
    update_hypotheses: int | None = Field(default=None, ge=0)
    identify_gap: int | None = Field(default=None, ge=0)
    finalize_root_cause: int | None = Field(default=None, ge=0)


class InvestigationConfig(_FrozenConfig):
    """Configure one investigation without creating its dependencies."""

    application: ApplicationConfig | None = None
    evidence_turn_budget: int = Field(
        default=DEFAULT_EVIDENCE_TURN_BUDGET,
        ge=0,
    )
    max_model_calls: int = Field(default=2, ge=1)
    inspector_max_model_calls: int = Field(default=6, ge=1)
    max_retries: int = Field(default=3, ge=0)
    retry_overrides: ReasoningRetryOverrides = Field(
        default_factory=ReasoningRetryOverrides,
    )
    recursion_limit: int = Field(default=100, ge=1)
    code_inspection: CodeInspectionMode = "automatic"

    @model_validator(mode="after")
    def validate_code_inspection(self) -> Self:
        """Require repository settings when code inspection is mandatory.

        Returns:
            Self: Validated investigation settings.
        Raises:
            ValueError: Required repository settings are absent.
        """
        if self.code_inspection == "enabled" and (
            self.application is None or self.application.repository is None
        ):
            raise ValueError(
                "Code inspection is enabled, "
                "but code context fields are missing."
            )
        return self

    def retries_for(self, node: ReasoningNode) -> int:
        """Resolve an explicit node override or the common retry limit.

        Args:
            node (ReasoningNode): Reasoning node name.
        Returns:
            int: Additional correction attempts.
        Raises:
            ValueError: The node name is unknown.
        """
        if node not in ReasoningRetryOverrides.model_fields:
            raise ValueError(f"Unknown reasoning node: {node}")
        override = getattr(self.retry_overrides, node)
        return self.max_retries if override is None else override


class DatasetConfig(_FrozenConfig):
    """Hold dataset upload and evaluation locations."""

    records_path: Path
    dataset_name: NonBlankString
    experiment_path: NonBlankString
    reports_path: Path | None = None

    @classmethod
    def from_yaml(
        cls,
        path: Path,
        *,
        context_key: str,
        project_root: Path,
    ) -> Self:
        """Load dataset defaults using the existing exact-key selection.

        Args:
            path (Path): Dataset index YAML file.
            context_key (str): Exact dataset application key.
            project_root (Path): Base for configured relative paths.
        Returns:
            Self: Validated dataset configuration.
        Raises:
            ValueError: The file or selected dataset section is invalid.
        """
        try:
            sections = load_yaml(path)
        except (OSError, yaml.YAMLError, ValueError) as exc:
            raise ValueError(f"Cannot load config: {path}") from exc
        settings = sections.get(context_key)
        required = ("records_path", "dataset_name", "experiment_path")
        if not isinstance(settings, dict) or any(
            not isinstance(settings.get(key), str) or not settings[key].strip()
            for key in required
        ):
            raise ValueError(f"Invalid upload config section: {context_key}")
        try:
            return cls(
                records_path=_configured_path(
                    settings["records_path"],
                    project_root,
                ),
                dataset_name=settings["dataset_name"],
                experiment_path=settings["experiment_path"],
                reports_path=_configured_path(
                    settings.get("reports_path"),
                    project_root,
                ),
            )
        except ValueError as exc:
            raise ValueError(
                f"Invalid upload config section: {context_key}"
            ) from exc


@lru_cache(maxsize=1)
def configure_tracing() -> None:
    """Configure automatic LangChain tracing once per process."""
    import mlflow.langchain as mlflow_langchain
    import mlflow.openai as mlflow_openai

    mlflow_openai.autolog(disable=True)
    mlflow_langchain.autolog(log_traces=True, run_tracer_inline=False)


def tracing_enabled() -> bool:
    """Read the tracing switch from the environment.

    Returns:
        bool: True when AI_RCA_ENABLE_TRACING opts in.
    Raises:
        ValueError: The switch holds an unrecognized value.
    """
    value = os.getenv(TRACING_ENV, "").strip().casefold()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ValueError(f"{TRACING_ENV} must be true or false, got {value!r}.")


def require_databricks(feature: str) -> None:
    """Fail with setup guidance when Databricks support is unavailable.

    Args:
        feature (str): Feature name shown in the error message.
    Raises:
        RuntimeError: Packages are missing or no credentials resolve.
    """
    try:
        import mlflow  # noqa: F401
        from databricks.sdk.core import Config
    except ImportError as exc:
        raise RuntimeError(
            f"{feature} requires Databricks support: "
            "pip install -e .[databricks]"
        ) from exc
    try:
        Config()
    except ValueError as exc:
        raise RuntimeError(
            f"{feature} requires Databricks authentication: set "
            "DATABRICKS_HOST and either DATABRICKS_TOKEN or "
            "DATABRICKS_CLIENT_ID and DATABRICKS_CLIENT_SECRET."
        ) from exc


def configure_tracing_from_env() -> bool:
    """Enable MLflow tracing when AI_RCA_ENABLE_TRACING opts in.

    Fails fast at startup: the switch, required variables, packages,
    credentials, and the experiment are checked before any work runs.

    Returns:
        bool: True when tracing was enabled.
    Raises:
        ValueError: The switch is invalid or required variables are unset.
        RuntimeError: MLflow, Databricks, or the experiment is unavailable.
    """
    if not tracing_enabled():
        return False
    missing = [
        name
        for name in REQUIRED_TRACING_VARIABLES
        if not os.getenv(name, "").strip()
    ]
    if missing:
        raise ValueError(f"{TRACING_ENV}=true requires: {', '.join(missing)}.")
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError(
            f"{TRACING_ENV}=true requires MLflow: pip install -e .[tracing] "
            "(or .[databricks] for Databricks tracing)."
        ) from exc
    tracking_uri = os.environ["MLFLOW_TRACKING_URI"].strip()
    if tracking_uri.startswith("databricks"):
        require_databricks("Databricks tracing")
    experiment = os.environ["MLFLOW_EXPERIMENT_NAME"].strip()
    try:
        mlflow.set_experiment(experiment)
    except Exception as exc:  # MLflow raises several backend-specific types.
        raise RuntimeError(
            f"Cannot open MLflow experiment {experiment!r} "
            f"at {tracking_uri!r}: {exc}"
        ) from exc
    configure_tracing()
    return True
