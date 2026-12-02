"""Find evidence for the selected gap through the investigation agent."""

from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime

from graphs.investigation_policy import require_turn_history
from graphs.schemas.graph_context import GraphContext
from graphs.schemas.graph_state import GraphState
from llms.agents.evidence_finder import (
    EvidenceFinderAgent,
    EvidenceFinderInput,
    EvidenceFinderOutput,
)


class FindEvidenceNode:
    """Connect evidence investigation to the main graph state."""

    def __init__(self, agent: EvidenceFinderAgent) -> None:
        """Configure the reusable evidence investigation agent.

        Args:
            agent (EvidenceFinderAgent): Agent owning inspector instances.
        """
        self._agent = agent

    async def __call__(
        self,
        state: GraphState,
        config: RunnableConfig,
        runtime: Runtime[GraphContext],
    ) -> dict[str, Any]:
        """Investigate the selected gap and return collected updates.

        Args:
            state (GraphState): Current investigation findings and selection.
            config (RunnableConfig): Agent invocation configuration.
            runtime (Runtime[GraphContext]): Inspector contexts and budget.

        Returns:
            dict[str, Any]: Evidence and attempt additions, a budget stop,
                or an empty update when no investigation is selected.

        Raises:
            ValueError: State, configuration, or returned findings are invalid.
            Exception: The evidence investigation agent fails.
        """
        state = GraphState.model_validate(state)

        if state.stop_reason is not None or state.investigating_gap_id is None:
            return {}

        if state.pending_evidence_ids:
            raise ValueError(
                "Extract pending evidence before finding more evidence."
            )

        context = GraphContext.model_validate(runtime.context)
        require_turn_history(state)
        used = len(state.evidence_turns)
        remaining = max(0, context.evidence_turn_budget - used)

        if remaining == 0:
            return {
                "stop_reason": "budget_reached",
                "investigating_gap_id": None,
            }

        agent_context = context.inspection.model_copy(
            update={"remaining_turns": remaining},
        )
        capabilities = context.inspector_capabilities

        available = {item.inspector for item in capabilities if item.available}
        if not available:
            raise ValueError(
                "The selected investigation has no available inspectors."
            )

        gap = state.gaps[state.investigating_gap_id]
        request = EvidenceFinderInput(
            gap=gap,
            facts=state.facts,
            hypotheses={
                item.id: item
                for item in state.hypotheses.values()
                if gap.id in item.gap_ids
            },
            evidences=state.evidences,
            inspection_attempts=state.inspection_attempts,
            evidence_turns=state.evidence_turns,
        ).model_copy(deep=True)

        result = await self._agent.run_async(
            input=request,
            context=agent_context,
            config=config,
        )

        if isinstance(result, EvidenceFinderOutput):
            result = result.model_dump(mode="python")
        output = EvidenceFinderOutput.model_validate(result)

        self._validate_output(
            state,
            output,
            remaining,
            available,
        )

        new_ids = [
            item.id
            for key, item in output.evidences.items()
            if key not in state.evidences
        ]

        return {
            "evidences": output.evidences,
            "pending_evidence_ids": new_ids,
            "inspection_attempts": output.inspection_attempts,
            "azure_dev_ops_audits": output.azure_dev_ops_audits,
            "evidence_turns": [output.evidence_turn],
        }

    @staticmethod
    def _validate_output(
        state: GraphState,
        output: EvidenceFinderOutput,
        remaining: int,
        available: set[str],
    ) -> None:
        """Validate returned identities, provenance, and allowance usage.

        Args:
            state (GraphState): Existing findings and selected gap.
            output (EvidenceFinderOutput): Returned evidence and attempts.
            remaining (int): Remaining evidence turns.
            available (set[str]): Inspectors available for this invocation.

        Raises:
            ValueError: Returned findings violate the investigation contract.
        """
        for key, evidence in output.evidences.items():
            if key != str(evidence.id):
                raise ValueError(
                    "Evidence dictionary keys must match evidence IDs."
                )

        previous_attempt_ids = {
            attempt.id for attempt in state.inspection_attempts
        }
        returned_attempt_ids: set[str] = set()
        known_evidence_ids = state.evidences.keys() | output.evidences.keys()
        reported_evidence_ids: set[str] = set()

        for attempt in output.inspection_attempts:
            if (
                attempt.id in previous_attempt_ids
                or attempt.id in returned_attempt_ids
            ):
                raise ValueError(
                    "Returned inspection attempt IDs must be new and unique."
                )
            returned_attempt_ids.add(attempt.id)

            if attempt.gap_id != state.investigating_gap_id:
                raise ValueError(
                    "Inspection attempts must target the selected gap."
                )
            if attempt.inspector not in available:
                raise ValueError(
                    "Inspection attempt uses an unavailable inspector."
                )

            input_ids = {
                str(item.id) for item in attempt.input.existing_evidence_list
            }
            if not input_ids <= known_evidence_ids:
                raise ValueError(
                    "Inspection input references unknown evidence."
                )

            if attempt.output is not None:
                evidence_ids = {
                    str(item.id) for item in attempt.output.new_evidence_list
                }
                if not evidence_ids <= known_evidence_ids:
                    raise ValueError(
                        "Inspection output references unknown evidence."
                    )
                reported_evidence_ids.update(evidence_ids)

        turn = output.evidence_turn
        if turn is None or remaining < 1:
            raise ValueError(
                "One evidence turn must fit the remaining budget."
            )
        if turn.id in {item.id for item in state.evidence_turns}:
            raise ValueError("Returned evidence turn ID must be new.")
        if turn.gap_id != state.investigating_gap_id:
            raise ValueError("Evidence turn must target the selected gap.")
        if turn.inspection_attempt_ids != [
            item.id for item in output.inspection_attempts
        ]:
            raise ValueError("Evidence turn must list its actual attempts.")
        for query, attempt in zip(
            turn.plan.queries,
            output.inspection_attempts,
            strict=True,
        ):
            if query.inspector != attempt.inspector:
                raise ValueError("Evidence turn queries must match attempts.")

        new_ids = output.evidences.keys() - state.evidences.keys()
        if not new_ids <= reported_evidence_ids:
            raise ValueError(
                "New evidence must appear in recorded inspector output."
            )
