"""Collect actual inspection results within one evidence-finder invocation."""

import asyncio
import json
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.errors import NodeCancelledError

from data_models.evidence.evidence_item import EvidenceItem
from data_models.root_cause.evidence_turn import (
    EvidencePlan,
    EvidenceTurn,
    InspectorQuery,
)
from graphs.schemas.inspection_attempt import (
    InspectionAttempt,
)
from llms.agents.azure_dev_ops_inspector.schema import (
    AzureDevOpsInspectorResult,
)
from llms.contracts import EvidenceResponse, InspectorInput
from llms.inspector_capability import InspectorName
from llms.middlewares.inspector_model_call_limit import (
    _active_inspector_budget,
    _InspectorCallBudget,
)

from .schemas import (
    EvidenceFinderContext,
    EvidenceFinderInput,
    EvidenceFinderOutput,
)


class InspectionSession:
    """Share per-inspector turn budgets and collect isolated results."""

    def __init__(
        self,
        input: EvidenceFinderInput,
        context: EvidenceFinderContext,
        inspectors: Mapping[InspectorName, Any],
    ) -> None:
        """Initialize invocation-local bookkeeping.

        Args:
            input (EvidenceFinderInput): Existing findings and selected gap.
            context (EvidenceFinderContext): Execution scope and allowance.
            inspectors (Mapping[InspectorName, Any]): Registered inspectors.
        """
        self._input = input
        self._context = context
        self._inspectors = inspectors
        self._lock = asyncio.Lock()
        self._budgets = {
            name: _InspectorCallBudget(
                getattr(inspector, "max_model_calls", 6),
            )
            for name, inspector in inspectors.items()
        }
        self._inspector_locks = {name: asyncio.Lock() for name in inspectors}
        self._sequence = 0
        self._evidences: dict[str, EvidenceItem] = {}
        self._attempts: dict[int, InspectionAttempt] = {}
        self._azure_dev_ops_audits = {}
        self._requests = {
            self._request_key(attempt.inspector, attempt.input)
            for attempt in input.inspection_attempts
        }

    @property
    def has_allowance(self) -> bool:
        """Check whether a configured inspector has calls left this turn.

        Returns:
            bool: Whether any available inspector has unspent model calls.
        """
        return any(
            budget.remaining > 0
            and getattr(self._context, f"{name}_inspector") is not None
            for name, budget in self._budgets.items()
        )

    @staticmethod
    def _request_key(name: InspectorName, request: InspectorInput) -> str:
        """Identify a request without supplied evidence or candidates.

        Args:
            name (InspectorName): Selected inspector.
            request (InspectorInput): Actual inspection request.

        Returns:
            str: Canonical inspector and request identity.
        """
        return json.dumps(
            {
                "inspector": name,
                "input": request.model_dump(
                    mode="json",
                    exclude={
                        "existing_evidence_list",
                    },
                ),
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

    def _make_request(
        self,
        name: InspectorName,
        arguments: dict[str, Any],
    ) -> InspectorInput:
        """Supply execution scope and a snapshot of all known evidence.

        Args:
            name (InspectorName): Selected inspector.
            arguments (dict[str, Any]): Model-supplied request arguments.

        Returns:
            InspectorInput: Request matching the selected inspector.
        """
        values = {
            key: value
            for key, value in arguments.items()
            if key != "recheck_reason"
        }
        known = {**self._input.evidences, **self._evidences}
        values["existing_evidence_list"] = [
            item.model_copy(deep=True) for item in known.values()
        ]
        return InspectorInput.model_validate(values)

    async def inspect(
        self,
        name: InspectorName,
        arguments: dict[str, Any],
        config: RunnableConfig,
    ) -> str:
        """Serialize one inspector's requests and share its turn allowance.

        Args:
            name (InspectorName): Inspector to invoke.
            arguments (dict[str, Any]): Inspection query and recheck reason.
            config (RunnableConfig): Invocation settings.
        Returns:
            str: Findings and the inspector's remaining model calls.
        """
        async with self._inspector_locks[name]:
            budget = self._budgets[name]
            token = _active_inspector_budget.set(budget)
            try:
                feedback = await self._inspect(name, arguments, config)
                return json.dumps(
                    {
                        **json.loads(feedback),
                        "inspector_model_calls_remaining": budget.remaining,
                    },
                    ensure_ascii=False,
                )
            finally:
                _active_inspector_budget.reset(token)

    async def _inspect(
        self,
        name: InspectorName,
        arguments: dict[str, Any],
        config: RunnableConfig,
    ) -> str:
        """Reserve allowance, run an inspection, and record its outcome.

        Args:
            name (InspectorName): Registered inspector to invoke.
            arguments (dict[str, Any]): Validated inspection arguments.
            config (RunnableConfig): Invocation tracing and callbacks.

        Returns:
            str: Actual inspection findings or validation feedback.

        Raises:
            asyncio.CancelledError: The investigation is cancelled.
        """
        async with self._lock:
            request = self._make_request(name, arguments)
            key = self._request_key(name, request)
            reason = arguments.get("recheck_reason")
            sequence = self._sequence
            self._sequence += 1
            history = [
                attempt
                for attempt in [
                    *self._input.inspection_attempts,
                    *self._attempts.values(),
                ]
                if attempt.gap_id == self._input.gap.id
                and attempt.inspector == name
                and attempt.executed
            ]
            previous = history[-1] if history else None
            new_leads = previous is None or bool(
                {item.id for item in request.existing_evidence_list}
                - {item.id for item in previous.input.existing_evidence_list}
            )
            error = None
            if self._budgets[name].remaining == 0:
                error = "Inspector model-call budget exhausted for this turn."
            elif key in self._requests and not reason:
                error = "Repeated requests require a concrete recheck_reason."
            elif previous is not None and (not new_leads or not reason):
                error = (
                    "A follow-up requires new evidence since the previous "
                    "request and a concrete recheck_reason; rewording alone "
                    "does not justify another search."
                )
            if error is not None:
                attempt = self._make_attempt(
                    name,
                    request,
                    False,
                    reason,
                    error=error,
                )
                self._attempts[sequence] = attempt
                return self._format_attempt(attempt)
            self._requests.add(key)

        executed = False
        audit = None
        try:
            request = await self._prepare_request(name, request, config)
            inspector_context = getattr(self._context, f"{name}_inspector")
            executed = True
            response = await self._inspectors[name].run_async(
                input=request.model_copy(deep=True),
                context=inspector_context,
                config=config,
            )
            audit = (
                response.audit
                if isinstance(response, AzureDevOpsInspectorResult)
                else None
            )
            if isinstance(response, EvidenceResponse):
                response = response.model_dump(mode="python")
            response = EvidenceResponse.model_validate(response)
            async with self._lock:
                if audit is not None:
                    self._azure_dev_ops_audits[audit.audit_id] = audit
                staged = self._stage_evidence(response)
                attempt = self._make_attempt(
                    name,
                    request,
                    True,
                    reason,
                    response=response,
                    audit_id=audit.audit_id if audit is not None else None,
                )
                self._evidences.update(staged)
                self._attempts[sequence] = attempt
        except (asyncio.CancelledError, NodeCancelledError):
            raise
        except Exception as exc:
            attempt = self._make_attempt(
                name,
                request,
                executed,
                reason,
                error=f"{type(exc).__name__}: {exc}",
                audit_id=audit.audit_id if audit is not None else None,
            )
            async with self._lock:
                self._attempts[sequence] = attempt
        return self._format_attempt(attempt)

    async def _prepare_request(
        self,
        name: InspectorName,
        request: InspectorInput,
        config: RunnableConfig,
    ) -> InspectorInput:
        """Prepare factual resources before recording inspector execution.

        Args:
            name (InspectorName): Selected inspector.
            request (InspectorInput): Request before resource preparation.
            config (RunnableConfig): Invocation settings.
        Returns:
            InspectorInput: Request after resource preparation.
        """
        if name != "azure_dev_ops":
            return request
        resource = self._context.azure_dev_ops_inspector.resource
        await resource.prepare(config=config)
        return request

    def _stage_evidence(
        self,
        response: EvidenceResponse,
    ) -> dict[str, EvidenceItem]:
        """Validate a complete response batch before adding observations.

        Args:
            response (EvidenceResponse): Validated inspector response.

        Returns:
            dict[str, EvidenceItem]: Newly discovered, unaliased observations.

        Raises:
            ValueError: An observation conflicts with an existing identity.
        """
        staged: dict[str, EvidenceItem] = {}
        for item in response.new_evidence_list:
            key = str(item.id)
            existing = (
                staged.get(key)
                or self._evidences.get(key)
                or self._input.evidences.get(key)
            )
            if existing is not None:
                if existing.model_dump(exclude={"alias"}) != item.model_dump(
                    exclude={"alias"},
                ):
                    raise ValueError("Evidence conflicts with an existing ID.")
                continue
            staged[key] = item.model_copy(update={"alias": None}, deep=True)
        return staged

    def _make_attempt(
        self,
        name: InspectorName,
        request: InspectorInput,
        executed: bool,
        reason: str | None,
        *,
        response: EvidenceResponse | None = None,
        error: str | None = None,
        audit_id: str | None = None,
    ) -> InspectionAttempt:
        """Record an actual request and its successful or failed outcome.

        Args:
            name (InspectorName): Selected inspector.
            request (InspectorInput): Actual prepared inspection input.
            executed (bool): Whether inspector invocation began.
            reason (str | None): Explanation for a deliberate recheck.
            response (EvidenceResponse | None, optional): Inspector result.
                Defaults to None.
            error (str | None, optional): Failure explanation.
                Defaults to None.
            audit_id (str | None, optional): Separate full-audit reference.
                Defaults to None.

        Returns:
            InspectionAttempt: Validated invocation audit record.
        """
        return InspectionAttempt(
            id=str(uuid4()),
            gap_id=self._input.gap.id,
            inspector=name,
            outcome=response.status if response is not None else "error",
            executed=executed,
            input=request,
            output=response,
            error=error,
            recheck_reason=reason,
            audit_id=audit_id,
        )

    @staticmethod
    def _format_attempt(attempt: InspectionAttempt) -> str:
        """Describe actual findings without repeating supplied evidence.

        Args:
            attempt (InspectionAttempt): Completed inspection audit record.

        Returns:
            str: Tool feedback with response-local citation guidance.
        """
        return json.dumps(
            {
                "attempt": attempt.model_dump(
                    mode="json",
                    exclude={
                        "input": {"existing_evidence_list"},
                    },
                ),
                "citation_scope": (
                    "E1, E2, etc. in the response message refer to entries "
                    "in this response's new_evidence_list in list order."
                ),
            },
            ensure_ascii=False,
        )

    def build_output(self) -> EvidenceFinderOutput:
        """Return detached observations and attempts from this invocation.

        Returns:
            EvidenceFinderOutput: Collected findings in request-start order.
        """
        attempts = [self._attempts[key] for key in sorted(self._attempts)]
        queries = [
            InspectorQuery(
                inspector=attempt.inspector,
                **attempt.input.evidence_request.model_dump(),
            )
            for attempt in attempts
        ]
        return EvidenceFinderOutput(
            evidences=self._evidences,
            inspection_attempts=attempts,
            azure_dev_ops_audits=self._azure_dev_ops_audits,
            evidence_turn=EvidenceTurn(
                id=str(uuid4()),
                gap_id=self._input.gap.id,
                plan=EvidencePlan(gap_id=self._input.gap.id, queries=queries),
                inspection_attempt_ids=[item.id for item in attempts],
            ),
        ).model_copy(deep=True)
