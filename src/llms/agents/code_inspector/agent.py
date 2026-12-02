import asyncio
import json
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.agents.middleware.types import InputAgentState
from langchain.agents.structured_output import ProviderStrategy
from langchain.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from llms.agents.base_agent import BaseAgent
from llms.agents.code_inspector.prompts.main import CODE_INSPECTOR_PROMPT
from llms.agents.code_inspector.schemas import CodeInspectorContext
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
from resources.azure_dev_ops.mcp import AzureDevOpsMCP
from utils.adapter import AzureAdapter

from .tools import CodeSearchWrapper

MAX_TOOL_CALLS = 20


class CodeInspectorAgent(
    BaseAgent[
        InspectorInput,
        EvidenceResponse,
        CodeInspectorContext,
        RunnableConfig,
    ]
):
    """Run the code inspector through the shared agent interface."""

    def __init__(
        self,
        *,
        azure_dev_ops_mcp: AzureDevOpsMCP,
        max_model_calls: int = 6,
    ) -> None:
        """Initialize the inspector with a borrowed MCP adapter.

        Args:
            azure_dev_ops_mcp (AzureDevOpsMCP): Adapter owned by the caller.
            max_model_calls (int, optional): Maximum model calls per
                invocation, including the final response. Defaults to 6.

        Raises:
            ValueError: The allowance is not a positive integer.
        """
        self._model_call_limit = _InspectorModelCallLimitMiddleware(
            max_model_calls
        )
        self.max_model_calls = max_model_calls
        self.azure_dev_ops_mcp = azure_dev_ops_mcp
        super().__init__(
            name="code_inspector_agent",
            prompt=CODE_INSPECTOR_PROMPT,
            model=get_base_model(),
        )
        self.compiled_graph: CompiledStateGraph[Any, Any, Any, Any] | None = (
            None
        )
        self._initialization_lock = asyncio.Lock()

    def get_capability(
        self,
        context: CodeInspectorContext | None = None,
    ) -> InspectorCapability:
        """Describe code inspection for the supplied context.

        Args:
            context (CodeInspectorContext | None, optional): Configured
                repository and revision. Defaults to None.

        Returns:
            InspectorCapability: Purpose and configured repository scope.

        Raises:
            ValueError: A supplied context is invalid.
        """
        if context is None:
            return InspectorCapability(
                inspector="code",
                available=False,
                scope="Search and inspect repository code.",
                unavailable_reason=(
                    "Code inspection context is not configured."
                ),
            )

        context = CodeInspectorContext.model_validate(context)
        scope = (
            "Search and inspect repository code. "
            f"Organization: {context.target_organization}; "
            f"project: {context.target_project}; "
            f"repository: {context.repo_path}; "
            f"branch: {context.branch}."
        )
        if context.commit_hash is not None:
            scope += f" Commit: {context.commit_hash}."

        return InspectorCapability(
            inspector="code",
            available=True,
            scope=scope,
        )

    async def run_async(
        self,
        input: InspectorInput,
        context: CodeInspectorContext | None = None,
        config: RunnableConfig | None = None,
    ) -> EvidenceResponse:
        input = InspectorInput.model_validate(input)
        prepared_input = self._prepare_input(input, context)
        graph = await self._get_graph()
        result = await graph.ainvoke(
            prepared_input,
            config=config,
            context=context,
        )

        return self._parse_response(result)

    async def _get_graph(self) -> CompiledStateGraph[Any, Any, Any, Any]:
        """Return the existing graph or initialize it once.

        Returns:
            CompiledStateGraph: The initialized agent graph.
        """
        if self.compiled_graph is None:
            async with self._initialization_lock:
                if self.compiled_graph is None:
                    self.compiled_graph = await self._build_graph()

        return self.compiled_graph

    async def _build_graph(self) -> CompiledStateGraph[Any, Any, Any, Any]:
        base_model = self.model
        adapter = AzureAdapter()

        model_name = base_model.model_name
        if not isinstance(model_name, str) or not model_name:
            raise ValueError(
                "Code inspector requires a model name for tokenization."
            )

        min_args = ToolArgsMinMiddleware(top=1)
        max_args = ToolArgsMaxMiddleware(top=20)
        output_max = ToolOutputMaxMiddleware(
            model_name, max_tokens=30_000, exception_mode="return"
        )

        self.middlewares: list[AgentMiddleware[Any, Any, Any]] = [
            self._model_call_limit,
            ToolArgsValidateMiddleware(),
            ToolArgsNotIdenticalMiddleware(),
            ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS),
            min_args,
            max_args,
            output_max,
        ]

        tools = await self.azure_dev_ops_mcp.list_tools(
            toolsets=["core", "search", "repositories"],
            read_only=True,
        )

        requirements = [
            middleware.as_prompt()
            for middleware in self.middlewares
            if callable(getattr(middleware, "as_prompt", None))
        ]
        requirements.append(
            f"Use at most {MAX_TOOL_CALLS} tool calls per run. "
            "Prioritize the evidence needed to answer the request within this budget."
        )
        self.prompt = (
            CODE_INSPECTOR_PROMPT
            + "\n\n## Tool requirements\n\n"
            + "\n\n".join(requirements)
        )
        search_adapter = CodeSearchWrapper()
        self.tools = [
            search_adapter(tool) if tool.name == "search_code" else tool
            for tool in tools
            if tool.name == "search_code"
            or tool.name.startswith(("core_", "repo_"))
        ]
        graph = create_agent(
            name=self.name,
            model=base_model,
            tools=self.tools,
            system_prompt=self.prompt,
            response_format=ProviderStrategy(
                adapter.adapt_schema(EvidenceResponse),
                strict=True,
            ),
            middleware=self.middlewares,
        )
        return graph

    @staticmethod
    def _prepare_input(
        input: InspectorInput,
        context: CodeInspectorContext | None = None,
    ) -> InputAgentState:
        """Serialize the request and relevant existing evidence."""
        evidence_request = input.evidence_request.model_dump(mode="json")
        existing_evidence_list = input.existing_evidence_list
        existing_code_evidence_list = []
        for evidence in existing_evidence_list:
            if (
                evidence.source.source_type == "git_repo"
                or "azure_dev_ops" in evidence.evidence_type
            ):
                existing_code_evidence_list.append(
                    evidence.model_dump(mode="json")
                )

        request = {
            "evidence_request": evidence_request,
            "existing_list": existing_code_evidence_list,
        }
        if context is not None:
            request["repository_scope"] = context.model_dump(mode="json")

        messages: list[Any] = [
            HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": json.dumps(
                            request, indent=2, ensure_ascii=False
                        ),
                    }
                ]
            )
        ]

        input_state = InputAgentState(messages=messages)
        return input_state

    @staticmethod
    def _parse_response(result: dict[str, Any]) -> EvidenceResponse:
        """Validate the structured response returned by the graph."""
        structured_response = result.get("structured_response")
        if structured_response is None:
            raise ValueError(
                "Code inspector did not return a structured response"
            )

        if isinstance(structured_response, EvidenceResponse):
            return structured_response

        return EvidenceResponse.model_validate(structured_response)
