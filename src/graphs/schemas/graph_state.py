"""Shared state for the root-cause investigation graph."""

from collections.abc import Collection
from graphlib import CycleError, TopologicalSorter
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from data_models.evidence.evidence_item import EvidenceItem
from data_models.root_cause.evidence_turn import EvidenceTurn
from data_models.root_cause.reasoning import (
    FactItem,
    GapItem,
    HypothesisItem,
)
from data_models.root_cause.root_cause_item import RootCauseItem
from graphs.reducers import (
    make_dict_reducer,
    make_list_reducer,
    reduce_evidences,
)
from llms.agents.azure_dev_ops_inspector.schema import WorkItemInspectionAudit
from resources.graph_resources import Resource

from .input import Input
from .inspection_attempt import InspectionAttempt

StopReason = Literal[
    "conclusion_supported",
    "gaps_blocked",
    "exhausted",
    "budget_reached",
]


def _require_references(
    references: Collection[str] | Collection[UUID],
    available: Collection[str] | Collection[UUID],
    owner: str,
) -> None:
    """Check that referenced items exist.

    Args:
        references (Collection[str] | Collection[UUID]): Referenced IDs.
        available (Collection[str] | Collection[UUID]): Available IDs.
        owner (str): Description of the referencing item.

    Raises:
        ValueError: An item references an unknown ID.
    """
    missing = set(references) - set(available)
    if missing:
        missing_ids = ", ".join(sorted(str(item) for item in missing))
        raise ValueError(f"{owner} references unknown IDs: {missing_ids}")


class GraphState(BaseModel):
    """Hold the progress and result of one investigation."""

    model_config = ConfigDict(
        extra="forbid",
        revalidate_instances="always",
    )

    input: Input
    resource: Resource = Field(default_factory=Resource)

    evidences: Annotated[
        dict[str, EvidenceItem],
        reduce_evidences,
    ] = Field(default_factory=dict)
    pending_evidence_ids: Annotated[
        list[UUID],
        make_list_reducer(
            UUID,
            key=lambda item: item,
        ),
    ] = Field(default_factory=list)

    facts: Annotated[
        dict[str, FactItem],
        make_dict_reducer(
            FactItem,
            key=lambda item: item.id,
        ),
    ] = Field(default_factory=dict)
    hypotheses: Annotated[
        dict[str, HypothesisItem],
        make_dict_reducer(
            HypothesisItem,
            key=lambda item: item.id,
            allow_updates=True,
        ),
    ] = Field(default_factory=dict)
    gaps: Annotated[
        dict[str, GapItem],
        make_dict_reducer(
            GapItem,
            key=lambda item: item.id,
            allow_updates=True,
        ),
    ] = Field(default_factory=dict)

    inspection_attempts: Annotated[
        list[InspectionAttempt],
        make_list_reducer(
            InspectionAttempt,
            key=lambda item: item.id,
        ),
    ] = Field(default_factory=list)
    azure_dev_ops_audits: Annotated[
        dict[str, WorkItemInspectionAudit],
        make_dict_reducer(
            WorkItemInspectionAudit, key=lambda item: item.audit_id
        ),
    ] = Field(default_factory=dict)
    investigating_gap_id: str | None = None
    evidence_turns: Annotated[
        list[EvidenceTurn],
        make_list_reducer(EvidenceTurn, key=lambda item: item.id),
    ] = Field(default_factory=list)
    stop_reason: StopReason | None = None
    result: RootCauseItem | None = None

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        """Check identities and references across the state.

        Returns:
            Self: The validated graph state.

        Raises:
            ValueError: An identity, citation, or selection is invalid.
        """
        evidence_ids = {item.id for item in self.evidences.values()}

        seen_aliases: set[str] = set()

        for evidence_key, evidence in self.evidences.items():
            if evidence_key != str(evidence.id):
                raise ValueError(
                    "Evidence dictionary key must match its evidence ID."
                )

            if evidence.alias is not None:
                if evidence.alias in seen_aliases:
                    raise ValueError(
                        f"Duplicate evidence alias: {evidence.alias}"
                    )
                seen_aliases.add(evidence.alias)

        _require_references(
            self.pending_evidence_ids,
            evidence_ids,
            "Pending evidence",
        )

        collections = (
            ("Fact", self.facts),
            ("Hypothesis", self.hypotheses),
            ("Gap", self.gaps),
        )
        for label, items in collections:
            for key, item in items.items():
                if not key.strip() or key != item.id:
                    raise ValueError(
                        f"{label} dictionary key must match its item ID."
                    )

        for fact in self.facts.values():
            if not fact.statement.strip():
                raise ValueError(f"Fact {fact.id} requires a statement.")
            _require_references(
                fact.evidence_ids,
                evidence_ids,
                f"Fact {fact.id}",
            )

        for hypothesis in self.hypotheses.values():
            _require_references(
                hypothesis.gap_ids,
                self.gaps.keys(),
                f"Hypothesis {hypothesis.id}",
            )
            for reason in hypothesis.reasons:
                _require_references(
                    reason.fact_ids,
                    self.facts.keys(),
                    f"Hypothesis {hypothesis.id}",
                )

        for gap in self.gaps.values():
            _require_references(
                gap.related_fact_ids,
                self.facts.keys(),
                f"Related facts for gap {gap.id}",
            )
            _require_references(
                gap.depends_on_gap_ids,
                self.gaps.keys(),
                f"Dependencies for gap {gap.id}",
            )
            _require_references(
                gap.resolving_fact_ids,
                self.facts.keys(),
                f"Gap {gap.id}",
            )
            if gap.status == "resolved" and not gap.resolving_fact_ids:
                raise ValueError(
                    f"Resolved gap {gap.id} requires resolving facts."
                )
            if gap.status == "blocked":
                reason = gap.blocked_reason
                if not reason or not reason.strip():
                    raise ValueError(
                        f"Blocked gap {gap.id} requires a reason."
                    )

        dependencies = {
            gap.id: gap.depends_on_gap_ids for gap in self.gaps.values()
        }

        try:
            TopologicalSorter(dependencies).prepare()
        except CycleError as exc:
            cycle = " -> ".join(exc.args[1])
            raise ValueError(
                f"Gap dependencies contain a cycle: {cycle}"
            ) from exc

        attempt_ids = set()

        for attempt in self.inspection_attempts:
            if attempt.id in attempt_ids:
                raise ValueError(
                    f"Duplicate inspection attempt ID: {attempt.id}"
                )
            attempt_ids.add(attempt.id)

            _require_references(
                [attempt.gap_id],
                self.gaps.keys(),
                f"Inspection attempt {attempt.id}",
            )

            if attempt.output is not None:
                output_evidence_ids = [
                    item.id for item in attempt.output.new_evidence_list
                ]
                _require_references(
                    output_evidence_ids,
                    evidence_ids,
                    f"Inspection attempt {attempt.id}",
                )

        turns = set()
        assigned_attempts = set()
        attempts_by_id = {item.id: item for item in self.inspection_attempts}
        for turn in self.evidence_turns:
            if turn.id in turns:
                raise ValueError("Evidence turn IDs must be unique.")
            turns.add(turn.id)
            _require_references([turn.gap_id], self.gaps, "Evidence turn")
            _require_references(
                turn.inspection_attempt_ids,
                attempts_by_id,
                "Evidence turn",
            )
            for query, attempt_id in zip(
                turn.plan.queries,
                turn.inspection_attempt_ids,
                strict=True,
            ):
                attempt = attempts_by_id[attempt_id]
                if attempt_id in assigned_attempts:
                    raise ValueError("An attempt cannot belong to two turns.")
                assigned_attempts.add(attempt_id)
                if (
                    attempt.gap_id != turn.gap_id
                    or attempt.inspector != query.inspector
                ):
                    raise ValueError("Turn queries must match their attempts.")
        if self.evidence_turns and assigned_attempts != set(attempts_by_id):
            raise ValueError(
                "Inspection history requires complete evidence-turn history; "
                "legacy state cannot resume under a turn budget."
            )

        if self.investigating_gap_id is not None:
            gap = self.gaps.get(self.investigating_gap_id)
            if gap is None or gap.status != "open":
                raise ValueError(
                    "The investigating gap must exist and be open."
                )
            unresolved_dependencies = [
                dependency_id
                for dependency_id in gap.depends_on_gap_ids
                if self.gaps[dependency_id].status != "resolved"
            ]

            if unresolved_dependencies:
                dependency_ids = ", ".join(unresolved_dependencies)
                raise ValueError(
                    f"Investigating gap {gap.id} has unresolved dependencies: "
                    f"{dependency_ids}"
                )

            if self.stop_reason is not None:
                raise ValueError(
                    "A stopped investigation cannot select a gap."
                )

        if self.result is not None and self.stop_reason is None:
            raise ValueError("A final result requires a stop reason.")

        return self
