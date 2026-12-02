import json
from pathlib import PureWindowsPath
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware.types import InputAgentState
from langchain.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from llms.agents.base_agent import BaseAgent
from llms.agents.image_inspector.message_order import (
    _ImageToolMessageOrderMiddleware,
)
from llms.agents.image_inspector.prompt import IMAGE_INSPECTOR_PROMPT
from llms.agents.image_inspector.schemas import (
    ImageInspectorContext,
    ReportImageReference,
)
from llms.agents.image_inspector.tools.find_images import (
    SUPPORTED_IMAGE_SUFFIXES,
    find_images,
)
from llms.agents.image_inspector.tools.load_image import load_image
from llms.base_model import get_base_model
from llms.contracts import EvidenceResponse, InspectorInput
from llms.inspector_capability import InspectorCapability
from llms.middlewares import (
    ToolArgsNotIdenticalMiddleware,
    ToolArgsValidateMiddleware,
    ToolOutputMaxMiddleware,
)
from llms.middlewares.inspector_model_call_limit import (
    _InspectorModelCallLimitMiddleware,
)


class ImageInspectorAgent(
    BaseAgent[
        InspectorInput, EvidenceResponse, ImageInspectorContext, RunnableConfig
    ]
):
    """Inspect Ranorex images for evidence relevant to a request."""

    def __init__(self, *, max_model_calls: int = 6) -> None:
        """Configure the inspector's model-call allowance.

        Args:
            max_model_calls (int, optional): Maximum model calls per
                invocation, including the final response. Defaults to 6.

        Raises:
            ValueError: The allowance is not a positive integer.
        """
        model_call_limit = _InspectorModelCallLimitMiddleware(max_model_calls)
        self.max_model_calls = max_model_calls
        super().__init__(
            name="image_inspector_agent",
            prompt=IMAGE_INSPECTOR_PROMPT,
            model=get_base_model(),
            tools=[find_images, load_image],
        )
        model_name = self.model.model_name
        if not isinstance(model_name, str) or not model_name:
            raise ValueError(
                "Image inspector requires a model name for tokenization."
            )
        self.middlewares = [
            model_call_limit,
            _ImageToolMessageOrderMiddleware(),
            ToolArgsValidateMiddleware(),
            ToolArgsNotIdenticalMiddleware(),
            ToolOutputMaxMiddleware(
                model_name, max_tokens=30_000, exception_mode="return"
            ),
        ]
        requirements = [
            middleware.as_prompt()
            for middleware in self.middlewares
            if callable(getattr(middleware, "as_prompt", None))
        ]
        self.prompt += "\n\n## Tool requirements\n\n" + "\n\n".join(
            requirements
        )
        self.compiled_graph = create_agent(
            name=self.name,
            model=self.model,
            tools=self.tools,
            system_prompt=self.prompt,
            response_format=EvidenceResponse,
            context_schema=ImageInspectorContext,
            middleware=self.middlewares,
        )

    def get_capability(
        self,
        context: ImageInspectorContext | None = None,
    ) -> InspectorCapability:
        """Describe image inspection for the supplied context.

        Args:
            context (ImageInspectorContext | None, optional): Configured
                image lookup scope and testcase. Defaults to None.

        Returns:
            InspectorCapability: Purpose and configured image scope.

        Raises:
            ValueError: A supplied context is invalid.
        """
        if context is None:
            return InspectorCapability(
                inspector="image",
                available=False,
                scope="Find and inspect report screenshots.",
                unavailable_reason=(
                    "Image inspection context is not configured."
                ),
            )

        context = ImageInspectorContext.model_validate(context)
        return InspectorCapability(
            inspector="image",
            available=True,
            scope=(
                "Find and inspect report screenshots. "
                f"Lookup directory: {context.lookup_path}; "
                f"report: {context.report_name}; "
                f"testcase: {context.test_case_name}; "
                f"testcase ID: {context.test_case_id}; "
                f"execution: {context.test_case_run_id}."
            ),
        )

    def run_sync(
        self,
        input: InspectorInput,
        context: ImageInspectorContext | None = None,
        config: RunnableConfig | None = None,
    ) -> EvidenceResponse:
        """Inspect an image synchronously."""
        input = InspectorInput.model_validate(input)
        if context is None:
            raise ValueError("ImageInspectorContext is required")

        prepared_input = self._prepare_input(input, context)
        result = self.compiled_graph.invoke(
            prepared_input, context=context, config=config
        )

        return self._parse_response(result)

    async def run_async(
        self,
        input: InspectorInput,
        context: ImageInspectorContext | None = None,
        config: RunnableConfig | None = None,
    ) -> EvidenceResponse:
        """Inspect an image asynchronously."""
        input = InspectorInput.model_validate(input)
        if context is None:
            raise ValueError("ImageInspectorContext is required")

        prepared_input = self._prepare_input(input, context)
        result = await self.compiled_graph.ainvoke(
            prepared_input, context=context, config=config
        )

        return self._parse_response(result)

    @staticmethod
    def make_context(
        lookup_path: str,
        report_name: str,
        test_case_name: str,
        test_case_id: str,
        test_case_run_id: str,
        *,
        image_references: list[ReportImageReference] | None = None,
    ) -> ImageInspectorContext:
        """Create context for an image inspection.

        Args:
            lookup_path (str): Directory containing report resources.
            report_name (str): Selected report name.
            test_case_name (str): Selected testcase name.
            test_case_id (str): Selected testcase identifier.
            test_case_run_id (str): Selected testcase execution identifier.
            image_references (list[ReportImageReference] | None, optional):
                Screenshot references from that testcase. Defaults to None.

        Returns:
            ImageInspectorContext: Scoped image inspection context.
        """
        return ImageInspectorContext(
            lookup_path=lookup_path,
            report_name=report_name,
            test_case_name=test_case_name,
            test_case_id=test_case_id,
            test_case_run_id=test_case_run_id,
            image_references=list(image_references or []),
        )

    @staticmethod
    def _prepare_input(
        input: InspectorInput,
        context: ImageInspectorContext,
    ) -> InputAgentState:
        request = {
            "evidence_request": input.evidence_request.model_dump(mode="json"),
            "lookup_path": context.lookup_path,
            "report_name": context.report_name,
            "image_references": [
                reference.model_dump(mode="json")
                for reference in context.image_references
            ],
            "target_testcase": {
                "name": context.test_case_name,
                "id": context.test_case_id,
                "run_id": context.test_case_run_id,
            },
            "existing_image_evidence_list": [
                evidence.model_dump(mode="json")
                for evidence in input.existing_evidence_list
                if (
                    "image" in evidence.evidence_type
                    or (
                        evidence.source.source_type == "file"
                        and PureWindowsPath(
                            evidence.source.file_path
                        ).suffix.lower()
                        in SUPPORTED_IMAGE_SUFFIXES
                    )
                )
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
                "Image inspector did not return a structured response"
            )
        if isinstance(structured_response, EvidenceResponse):
            return structured_response
        return EvidenceResponse.model_validate(structured_response)
