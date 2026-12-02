"""Build source coverage from actual inspection records."""

from data_models.root_cause.inspection_coverage import InspectionCoverage
from graphs.schemas.inspection_attempt import InspectionAttempt
from llms.inspector_capability import InspectorCapability, InspectorName


def build_inspection_coverage(
    capabilities: list[InspectorCapability],
    attempts: list[InspectionAttempt],
    *,
    stop_reason: str | None,
) -> list[InspectionCoverage]:
    """Describe searches independently of whether they answered a question.

    Args:
        capabilities (list[InspectorCapability]): Configured source access.
        attempts (list[InspectionAttempt]): Actual inspection audit records.
        stop_reason (str | None): Operational reason investigation ended.
    Returns:
        list[InspectionCoverage]: One coverage entry per inspector type.
    """
    configured = {item.inspector: item for item in capabilities}
    names: tuple[InspectorName, ...] = (
        "report", "image", "code", "azure_dev_ops",
    )
    coverage = []
    for name in names:
        history = [item for item in attempts if item.inspector == name]
        capability = configured.get(name)
        last = history[-1] if history else None
        count = sum(item.executed for item in history)
        if last is not None:
            completed = any(item.output is not None for item in history)
            if completed:
                status = "completed"
                explanation = (
                    f"Inspection returned {last.outcome}; this does not "
                    "establish that every question was answered."
                    if last.output is not None
                    else "An earlier inspection completed. The latest "
                    f"request did not complete: {last.error}"
                )
            else:
                status = "failed"
                explanation = last.error or "Inspection did not complete."
        elif capability is None or not capability.available:
            status = "unavailable"
            explanation = (
                capability.unavailable_reason if capability is not None
                else "Inspector is not registered."
            ) or "Inspector is unavailable."
        else:
            status = "not_inspected"
            explanation = (
                "This source was not inspected before the evidence-turn "
                "budget was reached."
                if stop_reason == "budget_reached"
                else "This source was not inspected during the investigation."
            )
        coverage.append(InspectionCoverage(
            inspector=name, status=status, executed_count=count,
            last_outcome=last.outcome if last is not None else None,
            explanation=explanation,
        ))
    return coverage
