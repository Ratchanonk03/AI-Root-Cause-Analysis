"""Construct the complete root-cause investigation graph."""

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, ConfigDict

from config import InvestigationConfig
from graphs.nodes import (
    ExtractFactsNode,
    FinalizeRootCauseNode,
    FindEvidenceNode,
    IdentifyGapNode,
    UpdateHypothesesNode,
)
from graphs.routing import route_after_gap_identification
from graphs.schemas import GraphContext, GraphState
from llms.agents.evidence_finder import EvidenceFinderAgent


class InvestigationDependencies(BaseModel):
    """Hold created models and inspectors used to construct a graph."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
    extract_facts: BaseChatModel
    update_hypotheses: BaseChatModel
    identify_gap: BaseChatModel
    find_evidence: EvidenceFinderAgent
    finalize_root_cause: BaseChatModel


def build_graph(
    config: InvestigationConfig,
    dependencies: InvestigationDependencies,
) -> CompiledStateGraph:
    """Construct and compile the investigation flow from per-node settings.

    Args:
        config (InvestigationConfig): Validated execution settings.
        dependencies (InvestigationDependencies): Created models and
            inspectors.

    Returns:
        CompiledStateGraph: An asynchronous RCA workflow using GraphContext.

    Raises:
        ValueError: Graph configuration or node construction is invalid.
    """
    config = InvestigationConfig.model_validate(config)
    dependencies = InvestigationDependencies.model_validate(dependencies)
    evidence_agent = dependencies.find_evidence
    if evidence_agent.max_model_calls != config.max_model_calls:
        raise ValueError(
            "Finder model-call limit must match graph configuration."
        )
    extract_facts_node = ExtractFactsNode(
        dependencies.extract_facts,
        max_retries=config.retries_for("extract_facts"),
    )

    async def extract_facts(
        state: GraphState,
        config: RunnableConfig,
        runtime: Runtime[GraphContext],
    ) -> dict[str, Any]:
        """Validate finder ownership before extracting facts.

        Args:
            state (GraphState): Current investigation state.
            config (RunnableConfig): Invocation settings.
            runtime (Runtime[GraphContext]): Prepared runtime configuration.
        Returns:
            dict[str, Any]: Fact extraction updates.
        Raises:
            ValueError: The prepared context belongs to another finder.
        """
        context = GraphContext.model_validate(runtime.context)
        evidence_agent.prepare_context(context.inspection)
        return await extract_facts_node(state, config, runtime)

    builder = StateGraph(GraphState, context_schema=GraphContext)
    builder.add_node("extract_facts", extract_facts)
    builder.add_node(
        "update_hypotheses",
        UpdateHypothesesNode(
            dependencies.update_hypotheses,
            max_retries=config.retries_for("update_hypotheses"),
        ),
    )
    builder.add_node(
        "identify_gap",
        IdentifyGapNode(
            dependencies.identify_gap,
            max_retries=config.retries_for("identify_gap"),
        ),
    )
    builder.add_node("find_evidence", FindEvidenceNode(evidence_agent))
    builder.add_node(
        "finalize_root_cause",
        FinalizeRootCauseNode(
            dependencies.finalize_root_cause,
            max_retries=config.retries_for("finalize_root_cause"),
        ),
    )

    builder.add_edge(START, "extract_facts")
    builder.add_edge("extract_facts", "update_hypotheses")
    builder.add_edge("update_hypotheses", "identify_gap")
    builder.add_conditional_edges(
        "identify_gap", route_after_gap_identification
    )
    builder.add_edge("find_evidence", "extract_facts")
    builder.add_edge("finalize_root_cause", END)
    return builder.compile()
