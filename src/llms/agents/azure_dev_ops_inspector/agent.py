"""Inspect a strict work-item scope through paged factual resources."""

import json

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.middleware.model_call_limit import (
    ModelCallLimitExceededError,
)
from langchain.agents.middleware.types import InputAgentState
from langchain.agents.structured_output import StructuredOutputValidationError
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from llms.agents.base_agent import BaseAgent
from llms.base_model import get_base_model
from llms.contracts import EvidenceResponse, InspectorInput
from llms.inspector_capability import InspectorCapability
from llms.middlewares import (
    ToolArgsNotIdenticalMiddleware,
    ToolArgsValidateMiddleware,
    ToolOutputMaxMiddleware,
)
from llms.middlewares.inspector_model_call_limit import (
    _active_inspector_budget,
    _InspectorModelCallLimitMiddleware,
)
from resources.azure_dev_ops.resource import AzureDevOpsResources

from .middleware import (
    _AzureDevOpsContextMiddleware,
    _ContextBudgetExceeded,
)
from .prompts.main import AZURE_DEV_OPS_INSPECTOR_PROMPT
from .review import _WorkItemReview
from .schema import (
    AzureDevOpsInspectorContext,
    AzureDevOpsInspectorResult,
    _AzureDevOpsInspectorOutput,
)

MAX_TOOL_CALLS = 20


class AzureDevOpsInspectorAgent(
    BaseAgent[
        InspectorInput,
        AzureDevOpsInspectorResult,
        AzureDevOpsInspectorContext,
        RunnableConfig,
    ]
):
    """Own work-item relevance review while borrowing factual resources."""

    def __init__(
        self,
        *,
        max_model_calls: int = 6,
        max_input_tokens: int = 32_000,
    ) -> None:
        """Configure reusable model settings without sharing review state.

        Args:
            max_model_calls (int, optional): Model calls per inspection,
                including final output. Defaults to 6.
            max_input_tokens (int, optional): Estimated input ceiling.
                Defaults to 32000.
        Raises:
            ValueError: A budget is not a positive integer.
        """
        _InspectorModelCallLimitMiddleware(max_model_calls)
        if type(max_input_tokens) is not int or max_input_tokens < 1:
            raise ValueError("max_input_tokens must be a positive integer.")
        self.max_model_calls = max_model_calls
        self.max_input_tokens = max_input_tokens
        super().__init__(
            name="azure_dev_ops_inspector_agent",
            prompt=AZURE_DEV_OPS_INSPECTOR_PROMPT,
            model=get_base_model(),
        )

    def get_capability(
        self,
        context: AzureDevOpsInspectorContext | None = None,
    ) -> InspectorCapability:
        """Describe only the scope and operations the resource supports.

        Args:
            context (AzureDevOpsInspectorContext | None, optional):
                Resource context. Defaults to None.
        Returns:
            InspectorCapability: Strict work-item inspection capability.
        """
        if context is None:
            return InspectorCapability(
                inspector="azure_dev_ops",
                available=False,
                scope="Inspect Azure DevOps work items in a strict release scope.",
                unavailable_reason="Azure DevOps context is not configured.",
            )
        context = AzureDevOpsInspectorContext.model_validate(context)
        scope = context.resource.scope
        description = (
            f"Inspect Azure DevOps work items. Organization: {scope.organization}; "
            f"project: {scope.project}; work-item area: {scope.area_path}."
        )
        if scope.target_version is not None:
            description += (
                f" Target version: {scope.target_version}; "
                f"version field: {scope.version_field}."
            )
        if scope.iteration_path is not None:
            description += f" Iteration: {scope.iteration_path}."
        description += " Every configured release filter must match."
        return InspectorCapability(
            inspector="azure_dev_ops",
            available=True,
            scope=description,
        )

    @staticmethod
    def make_context(
        resource: AzureDevOpsResources,
    ) -> AzureDevOpsInspectorContext:
        """Reference an existing factual resource.

        Args:
            resource (AzureDevOpsResources): Investigation-owned resource.
        Returns:
            AzureDevOpsInspectorContext: Resource reference without copied scope.
        """
        return AzureDevOpsInspectorContext(resource=resource)

    async def run_async(
        self,
        input: InspectorInput,
        context: AzureDevOpsInspectorContext | None = None,
        config: RunnableConfig | None = None,
    ) -> AzureDevOpsInspectorResult:
        """Review scoped pages with independent state and retained audit data.

        Args:
            input (InspectorInput): Request and existing evidence.
            context (AzureDevOpsInspectorContext): Investigation resource.
            config (RunnableConfig | None, optional): Invocation settings.
                Defaults to None.
        Returns:
            AzureDevOpsInspectorResult: Evidence response and separate audit.
        Raises:
            ValueError: The request, resource, or structured output is invalid.
            Exception: A provider or resource operation fails.
        """
        if context is None:
            raise ValueError("AzureDevOpsInspectorContext is required.")
        input = InspectorInput.model_validate(input)
        context = AzureDevOpsInspectorContext.model_validate(context)
        resource = context.resource
        snapshot = await resource.prepare(config=config)
        page = (
            await resource.get_page(1, config=config)
            if snapshot.work_item_ids
            else None
        )
        review = _WorkItemReview(resource, input, snapshot, page)
        if page is None:
            return AzureDevOpsInspectorResult(
                status="exhausted",
                new_evidence_list=[],
                response_message="No candidate work items were available in scope.",
                limitations=review.limitations(),
                audit=review.build_audit(),
            )
        graph = self._build_graph(review)
        try:
            result = await graph.ainvoke(
                self._prepare_input(input),
                context=context,
                config=config,
            )
        except (
            _ContextBudgetExceeded,
            ModelCallLimitExceededError,
            StructuredOutputValidationError,
        ) as exc:
            if isinstance(exc, StructuredOutputValidationError):
                budget = _active_inspector_budget.get()
                if review.model_calls < self.max_model_calls and (
                    budget is None or budget.remaining > 0
                ):
                    raise
            review.stop_limitations.append(str(exc))
            return AzureDevOpsInspectorResult(
                status="partial",
                new_evidence_list=[],
                response_message=(
                    "Inspection stopped before final evidence synthesis. "
                    "Retrieved records remain in the audit."
                ),
                limitations=review.limitations(),
                audit=review.build_audit(),
            )
        structured = result.get("structured_response")
        if structured is None:
            raise ValueError(
                "Azure DevOps inspector returned no structured response."
            )
        output = _AzureDevOpsInspectorOutput.model_validate(structured)
        if output.page_assessment is not None:
            review.record_assessment(output.page_assessment)
        response = EvidenceResponse.model_validate(
            output.model_dump(exclude={"page_assessment"})
        )
        self._validate_sources(response, review)
        if "messages" in result:
            review.messages = [
                message.model_dump(mode="json")
                for message in result["messages"]
            ]
        limitations = list(
            dict.fromkeys(
                [
                    *response.limitations,
                    *review.limitations(),
                ]
            )
        )
        return AzureDevOpsInspectorResult(
            **response.model_dump(exclude={"limitations"}),
            limitations=limitations,
            audit=review.build_audit(),
        )

    def _build_graph(self, review: _WorkItemReview):
        """Build review-local tools and middleware around the reusable model.

        Args:
            review (_WorkItemReview): Current invocation review.
        Returns:
            CompiledStateGraph: Isolated inspector graph.
        """
        model_name = getattr(self.model, "model_name", None)
        middleware = [
            _AzureDevOpsContextMiddleware(
                review,
                model_name=model_name,
                max_input_tokens=self.max_input_tokens,
            ),
            _InspectorModelCallLimitMiddleware(self.max_model_calls),
            ToolArgsValidateMiddleware(),
            ToolArgsNotIdenticalMiddleware(),
            ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS),
            ToolOutputMaxMiddleware(
                model_name,
                max_tokens=30_000,
                exception_mode="return",
            ),
        ]
        requirements = [
            item.as_prompt()
            for item in middleware
            if callable(getattr(item, "as_prompt", None))
        ]
        prompt = self.prompt + "\n\n" + "\n\n".join(requirements)
        return create_agent(
            name=self.name,
            model=self.model,
            tools=review.get_tools(),
            system_prompt=prompt,
            response_format=_AzureDevOpsInspectorOutput,
            context_schema=AzureDevOpsInspectorContext,
            middleware=middleware,
        )

    @staticmethod
    def _prepare_input(input: InspectorInput) -> InputAgentState:
        """Serialize the request without duplicating resource scope or pages.

        Args:
            input (InspectorInput): Prepared inspection request.
        Returns:
            InputAgentState: Request and supporting Azure DevOps evidence.
        """
        payload = {
            "evidence_request": input.evidence_request.model_dump(mode="json"),
            "existing_azure_dev_ops_evidence_list": [
                item.model_dump(mode="json")
                for item in input.existing_evidence_list
                if "azure_dev_ops" in item.evidence_type
            ],
        }
        return InputAgentState(
            messages=[
                HumanMessage(
                    content=json.dumps(payload, ensure_ascii=False),
                )
            ]
        )

    @staticmethod
    def _validate_sources(
        response: EvidenceResponse,
        review: _WorkItemReview,
    ) -> None:
        """Require evidence sources to identify successfully retrieved fields.

        Args:
            response (EvidenceResponse): Proposed evidence.
            review (_WorkItemReview): Actual read results.
        Raises:
            ValueError: Evidence cites an unverified field, revision, or scope.
        """
        records = {
            (item["id"], item["revision"]): item
            for result in review.detail_results
            for item in result["items"]
        }
        scope = review.resource.scope
        for evidence in response.new_evidence_list:
            source = evidence.source
            record = records.get(
                (
                    getattr(source, "work_item_id", None),
                    getattr(source, "revision", None),
                )
            )
            if (
                getattr(source, "source_type", None)
                != "azure_dev_ops_work_item_field"
                or record is None
                or source.organization_name.casefold()
                != scope.organization.casefold()
                or source.project_name.casefold() != scope.project.casefold()
                or source.field_name not in record["fields"]
            ):
                raise ValueError(
                    "Evidence must cite a retrieved in-scope work-item field."
                )
