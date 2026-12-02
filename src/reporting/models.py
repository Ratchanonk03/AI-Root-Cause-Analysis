"""Data shared by analysis report loaders and rendering."""

from dataclasses import dataclass
from typing import Any


@dataclass
class AnalysisReportCase:
    """Hold recorded analysis and loading information for one report case."""

    case_id: str
    metadata: dict[str, Any]
    state: dict[str, Any] | None
    diagnosis: dict[str, Any] | None
    evaluation: dict[str, Any] | None
    warnings: list[str]
    error: str | None
