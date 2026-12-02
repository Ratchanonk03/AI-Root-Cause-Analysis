"""Public contracts for a gap-focused evidence investigation."""

import json
from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from data_models.evidence.evidence_item import EvidenceItem
from data_models.root_cause.evidence_turn import EvidenceTurn
from data_models.root_cause.reasoning import (
    FactItem,
    GapItem,
    HypothesisItem,
)
from graphs.schemas.inspection_attempt import InspectionAttempt
from llms.agents.azure_dev_ops_inspector.schema import (
    AzureDevOpsInspectorContext,
    WorkItemInspectionAudit,
)
from llms.agents.code_inspector.schemas import CodeInspectorContext
from llms.agents.image_inspector.schemas import ImageInspectorContext
from llms.agents.report_inspector.schemas import ReportInspectorContext
from llms.inspector_capability import InspectorCapability


class EvidenceFinderInput(BaseModel):
    """Supply the selected question and existing investigation findings."""

    model_config = ConfigDict(
        extra="forbid",
        revalidate_instances="always",
    )

    gap: GapItem
    facts: dict[str, FactItem]
    hypotheses: dict[str, HypothesisItem]
    evidences: dict[str, EvidenceItem]
    inspection_attempts: list[InspectionAttempt]
    evidence_turns: list[EvidenceTurn] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        """Check the target and references in supplied findings.

        Returns:
            Self: The validated investigation input.

        Raises:
            ValueError: A target, identity, or reference is invalid.
        """
        if self.gap.status != "open":
            raise ValueError("The selected gap must be open.")
        if not self.gap.question.strip() or not self.gap.impact.strip():
            raise ValueError(
                "The selected gap requires a question and impact."
            )

        for label, items in (
            ("Evidence", self.evidences),
            ("Fact", self.facts),
            ("Hypothesis", self.hypotheses),
        ):
            for key, item in items.items():
                if not key.strip() or key != str(item.id):
                    raise ValueError(f"{label} key must match its item ID.")

        evidence_ids = {item.id for item in self.evidences.values()}
        aliases = [
            item.alias
            for item in self.evidences.values()
            if item.alias is not None
        ]
        if len(aliases) != len(set(aliases)):
            raise ValueError("Evidence aliases must be unique.")

        for fact in self.facts.values():
            if not fact.statement.strip():
                raise ValueError("Fact statements must not be blank.")
            if not set(fact.evidence_ids) <= evidence_ids:
                raise ValueError("Facts reference unknown evidence.")

        fact_ids = self.facts.keys()
        if not set(self.gap.related_fact_ids) <= fact_ids:
            raise ValueError("The gap references unknown related facts.")
        if not set(self.gap.resolving_fact_ids) <= fact_ids:
            raise ValueError("The gap references unknown resolving facts.")
        for hypothesis in self.hypotheses.values():
            for reason in hypothesis.reasons:
                if not set(reason.fact_ids) <= fact_ids:
                    raise ValueError("Hypotheses reference unknown facts.")

        attempt_ids = [attempt.id for attempt in self.inspection_attempts]
        if len(attempt_ids) != len(set(attempt_ids)):
            raise ValueError("Inspection attempt IDs must be unique.")
        for attempt in self.inspection_attempts:
            if attempt.output is not None and not all(
                item.id in evidence_ids
                for item in attempt.output.new_evidence_list
            ):
                raise ValueError(
                    "Inspection history references unknown evidence."
                )
        return self


class EvidenceFinderContext(BaseModel):
    """Supply inspector configuration and the remaining allowance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    report_inspector: ReportInspectorContext | None = None
    image_inspector: ImageInspectorContext | None = None
    code_inspector: CodeInspectorContext | None = None
    azure_dev_ops_inspector: AzureDevOpsInspectorContext | None = None
    remaining_turns: int = Field(ge=0, strict=True)

    _INSPECTOR_FIELDS: ClassVar[tuple[str, ...]] = (
        "report_inspector",
        "image_inspector",
        "code_inspector",
        "azure_dev_ops_inspector",
    )
    _capabilities: tuple[InspectorCapability, ...] | None = PrivateAttr(
        default=None,
    )
    _prepared_for: object | None = PrivateAttr(default=None)
    _scope_key: str | None = PrivateAttr(default=None)

    @property
    def inspector_capabilities(self) -> tuple[InspectorCapability, ...]:
        """Return the prepared capability snapshot.

        Returns:
            tuple[InspectorCapability, ...]: Configured inspection access.
        Raises:
            ValueError: Preparation is missing or the scope changed.
        """
        if self._capabilities is None:
            raise ValueError("Prepare the inspection context first.")
        if self._scope_key != self._configuration_key():
            raise ValueError(
                "Inspection scope changed; prepare a new context."
            )
        return self._capabilities

    def _configuration_key(self) -> str:
        """Describe scope values without serializing borrowed resources.

        Returns:
            str: Comparable context values and resource identities.
        """
        configuration = {}
        for name in self._INSPECTOR_FIELDS:
            context = getattr(self, name)
            if context is None:
                configuration[name] = None
                continue
            resource = getattr(context, "resource", None)
            values = {
                "context": context.model_dump(
                    mode="json",
                    exclude={"resource"},
                ),
                "resource_id": id(resource) if resource is not None else None,
            }
            if resource is not None and hasattr(resource, "scope"):
                values["resource_scope"] = resource.scope.model_dump(
                    mode="json"
                )
            if resource is not None and hasattr(resource, "report"):
                values["report"] = {
                    "id": resource.report.id,
                    "name": resource.report.name,
                }
            configuration[name] = values
        return json.dumps(configuration, sort_keys=True, ensure_ascii=False)


class EvidenceFinderOutput(BaseModel):
    """Return evidence and actual inspection attempts from one run."""

    model_config = ConfigDict(extra="forbid")

    evidences: dict[str, EvidenceItem] = Field(default_factory=dict)
    inspection_attempts: list[InspectionAttempt] = Field(default_factory=list)
    azure_dev_ops_audits: dict[str, WorkItemInspectionAudit] = Field(
        default_factory=dict,
    )
    evidence_turn: EvidenceTurn | None = None
