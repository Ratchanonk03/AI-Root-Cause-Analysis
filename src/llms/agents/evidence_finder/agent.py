"""Investigate selected gaps through reusable inspector agents."""

import json
from copy import deepcopy
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from llms.agents.azure_dev_ops_inspector.agent import (
    AzureDevOpsInspectorAgent,
)
from llms.agents.base_agent import BaseAgent
from llms.agents.code_inspector.agent import CodeInspectorAgent
from llms.agents.image_inspector.agent import ImageInspectorAgent
from llms.agents.report_inspector.agent import ReportInspectorAgent
from llms.inspector_capability import InspectorCapability, InspectorName

from .middleware import InvestigationControlMiddleware
from .prompt import EVIDENCE_FINDER_PROMPT
from .schemas import (
    EvidenceFinderContext,
    EvidenceFinderInput,
    EvidenceFinderOutput,
)
from .session import InspectionSession
from .tools import make_inspector_tool


class EvidenceFinderAgent(
    BaseAgent[
        EvidenceFinderInput,
        EvidenceFinderOutput,
        EvidenceFinderContext,
        RunnableConfig,
    ]
):
    """Find evidence for a selected gap without changing graph reasoning."""

    def __init__(
        self,
        model: BaseChatModel,
        *,
        report_inspector: ReportInspectorAgent | None = None,
        image_inspector: ImageInspectorAgent | None = None,
        code_inspector: CodeInspectorAgent | None = None,
        azure_dev_ops_inspector: AzureDevOpsInspectorAgent | None = None,
        max_model_calls: int = 2,
    ) -> None:
        """Configure reusable inspectors and a per-invocation model limit.

        Args:
            model (BaseChatModel): Tool-calling investigation model.
            report_inspector (ReportInspectorAgent | None, optional):
                Registered report inspector. Defaults to None.
            image_inspector (ImageInspectorAgent | None, optional):
                Registered image inspector. Defaults to None.
            code_inspector (CodeInspectorAgent | None, optional):
                Registered code inspector. Defaults to None.
            azure_dev_ops_inspector (AzureDevOpsInspectorAgent | None,
                optional): Registered DevOps inspector. Defaults to None.
            max_model_calls (int, optional): Maximum model turns per run.
                Defaults to 2.

        Raises:
            ValueError: The model limit is not a positive integer.
        """
        if (
            isinstance(max_model_calls, bool)
            or not isinstance(max_model_calls, int)
            or max_model_calls < 1
        ):
            raise ValueError("max_model_calls must be a positive integer.")
        self._inspectors: dict[InspectorName, Any] = {
            name: inspector
            for name, inspector in (
                ("report", report_inspector),
                ("image", image_inspector),
                ("code", code_inspector),
                ("azure_dev_ops", azure_dev_ops_inspector),
            )
            if inspector is not None
        }
        self.max_model_calls = max_model_calls
        self._context_owner = object()
        super().__init__(
            name="evidence_finder_agent",
            prompt=EVIDENCE_FINDER_PROMPT,
            model=model,
        )

    def get_capabilities(
        self,
        context: EvidenceFinderContext,
    ) -> list[InspectorCapability]:
        """Derive configured scopes from the actual registered inspectors.

        Args:
            context (EvidenceFinderContext): Inspector execution configuration.

        Returns:
            list[InspectorCapability]: Registered inspector capabilities.

        Raises:
            ValueError: Configuration or inspector identity is inconsistent.
        """
        context = EvidenceFinderContext.model_validate(context)
        if context._prepared_for is not None:
            self._validate_prepared_context(context)
            return list(context.inspector_capabilities)

        for name in ("report", "image", "code", "azure_dev_ops"):
            configured = getattr(context, f"{name}_inspector")
            if configured is not None and name not in self._inspectors:
                raise ValueError(
                    f"Context supplied for unregistered {name} inspector."
                )

        capabilities = []
        for name, inspector in self._inspectors.items():
            configured = getattr(context, f"{name}_inspector")
            capability = InspectorCapability.model_validate(
                inspector.get_capability(configured),
            )
            if capability.inspector != name:
                raise ValueError(
                    "Inspector capability identity is inconsistent."
                )
            capabilities.append(capability)
        return capabilities

    def prepare_context(
        self,
        context: EvidenceFinderContext,
    ) -> EvidenceFinderContext:
        """Validate investigation scope and prepare its capabilities.

        Args:
            context (EvidenceFinderContext): Inspector contexts and allowance.
        Returns:
            EvidenceFinderContext: Context prepared for this finder.
        Raises:
            ValueError: Configuration, ownership, or prepared scope is invalid.
        """
        context = EvidenceFinderContext.model_validate(context)
        if context._prepared_for is not None:
            self._validate_prepared_context(context)
            return context
        prepared = self._copy_inspector_contexts(context)
        prepared._capabilities = tuple(self.get_capabilities(prepared))
        prepared._prepared_for = self._context_owner
        prepared._scope_key = prepared._configuration_key()
        return prepared

    @staticmethod
    def _copy_inspector_contexts(
        context: EvidenceFinderContext,
    ) -> EvidenceFinderContext:
        """Copy context values while borrowing the original resources.

        Args:
            context (EvidenceFinderContext): Unprepared execution contexts.
        Returns:
            EvidenceFinderContext: Independent validated context values.
        """
        values = {"remaining_turns": context.remaining_turns}
        for name in context._INSPECTOR_FIELDS:
            configured = getattr(context, name)
            if configured is None:
                values[name] = None
                continue
            resource = getattr(configured, "resource", None)
            memo = {} if resource is None else {id(resource): resource}
            copied = deepcopy(dict(configured), memo)
            values[name] = type(configured).model_validate(copied)
        return EvidenceFinderContext.model_validate(values)

    def _validate_prepared_context(
        self,
        context: EvidenceFinderContext,
    ) -> None:
        """Check snapshot ownership, scope, and invocation allowance.

        Args:
            context (EvidenceFinderContext): Prepared execution settings.
        Raises:
            ValueError: The finder, scope, or allowance does not match.
        """
        if context._prepared_for is not self._context_owner:
            raise ValueError("Inspection context belongs to another finder.")
        context.inspector_capabilities
        if (
            type(context.remaining_turns) is not int
            or context.remaining_turns < 0
        ):
            raise ValueError("remaining_turns must be a non-negative integer.")

    async def run_async(
        self,
        input: EvidenceFinderInput,
        context: EvidenceFinderContext | None = None,
        config: RunnableConfig | None = None,
    ) -> EvidenceFinderOutput:
        """Investigate one selected gap using registered inspectors.

        Args:
            input (EvidenceFinderInput): Gap and existing findings.
            context (EvidenceFinderContext | None, optional): Inspector
                configuration and allowance. Defaults to None.
            config (RunnableConfig | None, optional): Invocation settings.
                Defaults to None.

        Returns:
            EvidenceFinderOutput: Collected evidence and inspection attempts.

        Raises:
            ValueError: Input, context, or registration is invalid.
            Exception: The outer model invocation fails.
        """
        input = EvidenceFinderInput.model_validate(input)
        if context is None:
            raise ValueError("EvidenceFinderContext is required.")

        context = EvidenceFinderContext.model_validate(context)
        context = self.prepare_context(context)
        capabilities = context.inspector_capabilities
        session = InspectionSession(input, context, self._inspectors)
        tools = [
            make_inspector_tool(capability, session)
            for capability in capabilities
            if capability.available
        ]
        if context.remaining_turns == 0 or not tools:
            return EvidenceFinderOutput()

        graph = create_agent(
            name=self.name,
            model=self.model,
            tools=tools,
            system_prompt=self.prompt,
            context_schema=EvidenceFinderContext,
            middleware=[
                ModelCallLimitMiddleware(
                    run_limit=self.max_model_calls,
                    exit_behavior="end",
                ),
                InvestigationControlMiddleware(session),
            ],
        )
        invocation_config = dict(config or {})
        invocation_config.setdefault(
            "recursion_limit",
            8 * self.max_model_calls + 8,
        )
        await graph.ainvoke(
            {"messages": [self._build_message(input, context)]},
            context=context,
            config=invocation_config,
        )
        return session.build_output()

    def _build_message(
        self,
        input: EvidenceFinderInput,
        context: EvidenceFinderContext,
    ) -> HumanMessage:
        """Describe the gap and findings without serializing live resources.

        Args:
            input (EvidenceFinderInput): Selected question and known findings.
            context (EvidenceFinderContext): Remaining inspection allowance.

        Returns:
            HumanMessage: Readable aliases, evidence inventory, and history.
        """
        facts = {
            item_id: f"F{index}"
            for index, item_id in enumerate(input.facts, start=1)
        }
        evidence_aliases = {
            item.id: item.alias or str(item.id)
            for item in input.evidences.values()
        }
        linked = [
            item
            for item in input.hypotheses.values()
            if input.gap.id in item.gap_ids
        ]
        payload = {
            "gap": {
                "alias": "G1",
                "question": input.gap.question,
                "impact": input.gap.impact,
                "related_fact_aliases": [
                    facts[item_id] for item_id in input.gap.related_fact_ids
                ],
            },
            "facts": [
                {
                    "alias": facts[item.id],
                    "statement": item.statement,
                    "evidence_aliases": [
                        evidence_aliases[key] for key in item.evidence_ids
                    ],
                }
                for item in input.facts.values()
            ],
            "hypotheses": [
                {
                    "alias": f"H{index}",
                    "claim": item.claim,
                    "status": item.status,
                    "root_cause_type": item.root_cause_type.value,
                    "reasons": [
                        {
                            "explanation": reason.explanation,
                            "stance": reason.stance,
                            "fact_aliases": [
                                facts[key] for key in reason.fact_ids
                            ],
                        }
                        for reason in item.reasons
                    ],
                }
                for index, item in enumerate(linked, start=1)
            ],
            "evidences": [
                {
                    "alias": evidence_aliases[item.id],
                    "evidence_type": item.evidence_type,
                    "source": item.source.model_dump(mode="json"),
                }
                for item in input.evidences.values()
            ],
            "inspection_attempts": [
                {
                    **attempt.model_dump(
                        mode="json",
                        exclude={
                            "id": True,
                            "gap_id": True,
                            "input": {"existing_evidence_list"},
                            "output": {"new_evidence_list"},
                        },
                    ),
                    "alias": f"A{index}",
                    "gap": (
                        "G1"
                        if attempt.gap_id == input.gap.id
                        else attempt.gap_id
                    ),
                    "response_evidence_aliases": (
                        {
                            f"E{position}": evidence_aliases[item.id]
                            for position, item in enumerate(
                                attempt.output.new_evidence_list,
                                start=1,
                            )
                        }
                        if attempt.output is not None
                        else {}
                    ),
                }
                for index, attempt in enumerate(
                    input.inspection_attempts,
                    start=1,
                )
            ],
            "remaining_turns": context.remaining_turns,
            "max_model_calls_this_turn": self.max_model_calls,
        }
        return HumanMessage(content=json.dumps(payload, ensure_ascii=False))
