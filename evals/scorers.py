import json
from typing import Any

from mlflow.genai.judges import is_correct
from mlflow.genai.scorers import Correctness, RelevanceToQuery, Scorer
from mlflow.entities import Feedback, SpanStatusCode, SpanType, Trace

from data_models.root_cause.root_cause_item import RootCauseItem
from data_models.root_cause.root_cause_type import RootCauseType
from llms.contracts import EvidenceResponse


def _get_response_message(outputs: Any) -> str:
    if isinstance(outputs, EvidenceResponse):
        message = outputs.response_message
    elif isinstance(outputs, dict):
        message = outputs.get("response_message")
    else:
        return ""

    return message.strip() if isinstance(message, str) else ""


class ResponseCorrectness(Scorer):
    """Judge correctness using only response_message."""

    name: str = "response_correctness"
    model: str

    def __call__(
        self,
        *,
        inputs: Any = None,
        outputs: Any = None,
        expectations: dict[str, Any] | None = None,
        trace: Trace | None = None,
        session: list[Trace] | None = None,
    ) -> Feedback:
        if session is not None:
            raise NotImplementedError("Session scoring is not supported.")

        if outputs is None and trace is not None:
            raise NotImplementedError(
                "Trace-only scoring is not supported; provide response outputs."
            )

        message = _get_response_message(outputs)
        if not message:
            return Feedback(
                name=self.name,
                value="no",
                rationale="response_message is missing or empty.",
            )

        return Correctness(name=self.name, model=self.model)(
            inputs=inputs,
            outputs=message,
            expectations=expectations,
        )


class ResponseRelevancy(Scorer):
    """Judge relevance using only response_message."""

    name: str = "response_relevancy"
    model: str

    def __call__(
        self,
        *,
        inputs: Any = None,
        outputs: Any = None,
        expectations: dict[str, Any] | None = None,
        trace: Trace | None = None,
        session: list[Trace] | None = None,
    ) -> Feedback:
        if session is not None:
            raise NotImplementedError("Session scoring is not supported.")

        if outputs is None and trace is not None:
            raise NotImplementedError(
                "Trace-only scoring is not supported; provide response outputs."
            )

        message = _get_response_message(outputs)
        if not message:
            return Feedback(
                name=self.name,
                value="no",
                rationale="response_message is missing or empty.",
            )

        return RelevanceToQuery(name=self.name, model=self.model)(
            inputs=inputs,
            outputs=message,
        )


def _get_root_cause(outputs: Any) -> RootCauseItem | None:
    """Accept direct model/JSON results and the integration prediction wrapper."""
    if isinstance(outputs, dict):
        outputs = outputs.get("root_cause", outputs)
    if isinstance(outputs, RootCauseItem):
        return outputs
    if not isinstance(outputs, dict) or "type" not in outputs:
        return None
    try:
        return RootCauseItem.model_validate(outputs)
    except ValueError:
        return None


def _check_output_scoring_mode(
    outputs: Any, trace: Trace | None, session: list[Trace] | None
) -> None:
    if session is not None:
        raise NotImplementedError("Session scoring is not supported.")
    if outputs is None and trace is not None:
        raise NotImplementedError(
            "Trace-only scoring is not supported; provide response outputs."
        )


class RootCauseContract(Scorer):
    """Validate a structured diagnosis with description, reasoning, and evidence."""

    name: str = "root_cause_contract"

    def __call__(
        self,
        *,
        inputs: Any = None,
        outputs: Any = None,
        expectations: dict[str, Any] | None = None,
        trace: Trace | None = None,
        session: list[Trace] | None = None,
    ) -> Feedback:
        _check_output_scoring_mode(outputs, trace, session)
        result = _get_root_cause(outputs)
        valid = result is not None and bool(
            result.description.strip()
            and result.reason.strip()
            and result.evidence_list
            and result.facts
        )
        if valid:
            if result.type is RootCauseType.UNKNOWN:
                valid = bool(result.limitations)
            else:
                valid = any(
                    item.stance == "supports" for item in result.reasons
                )
        return Feedback(
            name=self.name,
            value=valid,
            rationale=(
                "Valid root cause with description, structured reasoning, "
                "and evidence."
                if valid
                else "Missing or invalid root cause, description, "
                "structured reasoning, limitations, or evidence."
            ),
        )


class RootCauseTypeCorrectness(Scorer):
    """Compare the diagnosis category with the audited expected category."""

    name: str = "type_correctness"

    def __call__(
        self,
        *,
        inputs: Any = None,
        outputs: Any = None,
        expectations: dict[str, Any] | None = None,
        trace: Trace | None = None,
        session: list[Trace] | None = None,
    ) -> Feedback:
        _check_output_scoring_mode(outputs, trace, session)
        result = _get_root_cause(outputs)
        expected = expectations or {}
        expected_type = expected.get("root_cause_type")
        if result is None or not expected_type:
            return Feedback(
                name=self.name,
                value=False,
                rationale="Missing or invalid root cause, or missing expected root-cause type.",
            )
        matches = expected_type == result.type
        return Feedback(
            name=self.name,
            value=matches,
            rationale=f"Expected type[{expected_type}]; actual type[{result.type.value}].",
        )


class RootCauseDetailCorrectness(Scorer):
    """Judge the diagnosis against the audited root-cause description."""

    name: str = "detail_correctness"
    model: str

    def __call__(
        self,
        *,
        inputs: Any = None,
        outputs: Any = None,
        expectations: dict[str, Any] | None = None,
        trace: Trace | None = None,
        session: list[Trace] | None = None,
    ) -> Feedback:
        _check_output_scoring_mode(outputs, trace, session)
        result = _get_root_cause(outputs)
        expected = expectations or {}
        description = expected.get("root_cause_description")
        if (
            result is None
            or not isinstance(description, str)
            or not description.strip()
            or not isinstance(inputs, dict)
            or "target_testcase" not in inputs
        ):
            return Feedback(
                name=self.name,
                value=False,
                rationale="Missing or invalid root cause, target test case, or expected description.",
            )
        feedback = is_correct(
            model=self.model,
            name=self.name,
            request=json.dumps(
                {
                    "task": "Identify the root cause of this failed test case.",
                    "target_testcase": inputs["target_testcase"],
                },
                default=str,
            ),
            response=json.dumps(result.model_dump(mode="json")),
            expected_facts=[f"Root cause description: {description}"],
        )
        feedback.name = self.name
        return feedback


def _get_inspector_response(outputs: Any) -> EvidenceResponse | None:
    """Read the inspector's Command/ToolMessage contract from persisted span output."""
    if isinstance(outputs, str):
        try:
            outputs = json.loads(outputs)
        except ValueError:
            return None
    if not isinstance(outputs, dict) or not isinstance(outputs.get("update"), dict):
        return None
    messages = outputs["update"].get("messages")
    if not isinstance(messages, list):
        return None
    for message in messages:
        if not isinstance(message, dict) or message.get("type") != "tool":
            continue
        if message.get("status") == "error":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        start = content.find("{")
        if start < 0:
            continue
        try:
            return EvidenceResponse.model_validate_json(content[start:])
        except ValueError:
            continue
    return None


class SubagentExecution(Scorer):
    """Verify completed inspector execution directly from MLflow tool spans."""

    name: str = "subagent_execution"
    required_inspector: str

    def __call__(
        self,
        *,
        inputs: Any = None,
        outputs: Any = None,
        expectations: dict[str, Any] | None = None,
        trace: Trace | None = None,
        session: list[Trace] | None = None,
    ) -> Feedback:
        if session is not None:
            raise NotImplementedError("Session scoring is not supported.")
        if trace is None:
            return Feedback(
                name=self.name, value=False, rationale="Missing execution trace."
            )
        spans = trace.search_spans(span_type=SpanType.TOOL, name=self.required_inspector)
        completed = []
        errors = []
        for span in spans:
            if span.end_time_ns is None or span.status.status_code != SpanStatusCode.OK:
                errors.append(f"{span.span_id}: inspector did not complete successfully")
                continue
            response = _get_inspector_response(span.outputs)
            if response is None:
                errors.append(f"{span.span_id}: missing or invalid EvidenceResponse")
                continue
            completed.append(response.status)
        return Feedback(
            name=self.name,
            value=bool(completed) and not errors,
            rationale=(
                f"Required {self.required_inspector}; completed statuses={completed}; errors={errors}"
            ),
        )
