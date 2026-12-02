import json
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.middleware.types import InputAgentState
from langchain.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from llms.agents.base_agent import BaseAgent
from llms.agents.report_inspector.context import (
    build_report_failure_context,
)
from llms.agents.report_inspector.prompts.main import (
    MAX_SEARCH_ATTEMPTS,
    REPORT_INSPECTOR_PROMPT,
)
from llms.agents.report_inspector.schemas import ReportInspectorContext
from llms.base_model import get_base_model
from llms.contracts import EvidenceResponse, InspectorInput
from llms.inspector_capability import InspectorCapability
from llms.middlewares import (
    ToolArgsMaxMiddleware,
    ToolArgsMinMiddleware,
    ToolArgsNotIdenticalMiddleware,
    ToolArgsValidateMiddleware,
    ToolOutputMaxMiddleware,
)
from llms.middlewares.inspector_model_call_limit import (
    _InspectorModelCallLimitMiddleware,
)
from resources.report_resources import ReportResources


class ReportInspectorAgent(
    BaseAgent[
        InspectorInput,
        EvidenceResponse,
        ReportInspectorContext,
        RunnableConfig,
    ]
):
    """Inspect parsed Ranorex reports for requested evidence."""

    def __init__(self, *, max_model_calls: int = 6) -> None:
        """Configure the inspector's model-call allowance.

        Args:
            max_model_calls (int, optional): Maximum model calls per
                invocation, including the final response. Defaults to 6.

        Raises:
            ValueError: The allowance is not a positive integer.
        """
        _InspectorModelCallLimitMiddleware(max_model_calls)
        self.max_model_calls = max_model_calls
        model = get_base_model()
        model_name = model.model_name

        if not model_name:
            raise ValueError(
                "The base model must have a model_name attribute for "
                "the ReportInspectorAgent."
            )

        super().__init__(
            name="report_inspector_agent",
            prompt=REPORT_INSPECTOR_PROMPT,
            model=model,
        )

    def _build_graph(
        self, context: ReportInspectorContext
    ) -> CompiledStateGraph:
        """Build an invocation-local graph using this report's tools.

        Args:
            context (ReportInspectorContext): Target report and failure view.
        Returns:
            CompiledStateGraph: Isolated tools and middleware using the model.
        """
        tools = context.resource.get_tools(
            testcase_run_id=context.test_case_run_id,
        )
        middlewares = [
            _InspectorModelCallLimitMiddleware(self.max_model_calls),
            ToolCallLimitMiddleware(
                tool_name="search_log",
                run_limit=MAX_SEARCH_ATTEMPTS,
                exit_behavior="continue",
            ),
            ToolCallLimitMiddleware(
                tool_name="get_log",
                run_limit=2,
                exit_behavior="continue",
            ),
            ToolArgsNotIdenticalMiddleware(),
            ToolArgsValidateMiddleware(),
            ToolArgsMinMiddleware(k=1, before=0, after=0, offset=0, limit=1),
            ToolArgsMaxMiddleware(k=10, before=5, after=5, limit=100),
            ToolOutputMaxMiddleware(
                self.model.model_name,
                max_tokens=30_000,
                exception_mode="return",
            ),
        ]
        requirements = [
            middleware.as_prompt()
            for middleware in middlewares
            if callable(getattr(middleware, "as_prompt", None))
        ]
        requirements.append(
            f"Call search_log at most {MAX_SEARCH_ATTEMPTS} times per run. "
            "Call get_log at most 2 times per run. Return collected evidence "
            "and limitations when a tool or model-call budget is exhausted."
        )
        return create_agent(
            name=self.name,
            model=self.model,
            tools=tools,
            system_prompt="\n\n".join([self.prompt, *requirements]),
            response_format=EvidenceResponse,
            context_schema=ReportInspectorContext,
            middleware=middlewares,
        )

    def get_capability(
        self,
        context: ReportInspectorContext | None = None,
    ) -> InspectorCapability:
        """Describe report inspection for the supplied context.

        Args:
            context (ReportInspectorContext | None, optional): Configured
                report and testcase. Defaults to None.

        Returns:
            InspectorCapability: Purpose and configured report scope.

        Raises:
            ValueError: A supplied context is invalid.
        """
        if context is None:
            return InspectorCapability(
                inspector="report",
                available=False,
                scope="Inspect parsed report logs and failure details.",
                unavailable_reason=(
                    "Report inspection context is not configured."
                ),
            )

        context = ReportInspectorContext.model_validate(context)
        report = context.resource.report
        return InspectorCapability(
            inspector="report",
            available=True,
            scope=(
                "Inspect parsed report logs and failure details. "
                f"Report: {report.name}; report ID: {report.id}; "
                f"testcase: {context.test_case_name}; "
                f"testcase ID: {context.test_case_id}; "
                f"execution: {context.test_case_run_id}."
            ),
        )

    def run_sync(
        self,
        input: InspectorInput,
        context: ReportInspectorContext | None = None,
        config: RunnableConfig | None = None,
    ) -> EvidenceResponse:
        """Inspect the report synchronously."""
        input = InspectorInput.model_validate(input)
        if context is None:
            raise ValueError("ReportInspectorContext is required")

        graph = self._build_graph(context)
        result = graph.invoke(
            self._prepare_input(input, context), context=context, config=config
        )
        return self._parse_response(result)

    async def run_async(
        self,
        input: InspectorInput,
        context: ReportInspectorContext | None = None,
        config: RunnableConfig | None = None,
    ) -> EvidenceResponse:
        """Inspect the report asynchronously."""
        input = InspectorInput.model_validate(input)
        if context is None:
            raise ValueError("ReportInspectorContext is required")

        graph = self._build_graph(context)
        result = await graph.ainvoke(
            self._prepare_input(input, context), context=context, config=config
        )
        return self._parse_response(result)

    @staticmethod
    def make_context(
        resource: ReportResources,
        test_case_name: str,
        test_case_id: str,
        test_case_run_id: str,
    ) -> ReportInspectorContext:
        """Create target context and its focused failure view.

        Args:
            resource (ReportResources): Parsed report and access methods.
            test_case_name (str): Target test-case name.
            test_case_id (str): Target test-case identifier.
            test_case_run_id (str): Target execution identifier.
        Returns:
            ReportInspectorContext: Resource, target, and failure context.
        Raises:
            ValueError: The target is absent or its identifiers conflict.
        """
        testcase = resource.report.get_testcase_by_run_id(test_case_run_id)
        if testcase is None:
            raise ValueError("Target test case is absent from the report.")
        if testcase.name != test_case_name or testcase.id != test_case_id:
            raise ValueError(
                "Target identifiers differ from the parsed report."
            )
        return ReportInspectorContext(
            resource=resource,
            test_case_name=test_case_name,
            test_case_id=test_case_id,
            test_case_run_id=test_case_run_id,
            failure_context=build_report_failure_context(testcase),
        )

    @staticmethod
    def _prepare_input(
        input: InspectorInput,
        context: ReportInspectorContext,
    ) -> InputAgentState:
        request = {
            "evidence_request": input.evidence_request.model_dump(mode="json"),
            "target_testcase": {
                "name": context.test_case_name,
                "id": context.test_case_id,
                "run_id": context.test_case_run_id,
            },
            "failure_context": context.failure_context,
            "existing_evidence_list": [
                evidence.model_dump(mode="json")
                for evidence in input.existing_evidence_list
            ],
        }
        return InputAgentState(
            messages=[
                HumanMessage(
                    content=json.dumps(request, indent=2, ensure_ascii=False)
                )
            ]
        )

    @staticmethod
    def _parse_response(result: dict[str, Any]) -> EvidenceResponse:
        structured_response = result.get("structured_response")
        if structured_response is None:
            raise ValueError(
                "Report inspector did not return a structured response"
            )
        if isinstance(structured_response, EvidenceResponse):
            return structured_response
        return EvidenceResponse.model_validate(structured_response)
