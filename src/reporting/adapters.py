"""Interpret saved analysis without importing model-backed graph modules."""

import json
from copy import deepcopy
from typing import Any

from reporting.models import AnalysisReportCase

STATE_COLLECTIONS = ("hypotheses", "facts", "evidences", "gaps")
BUDGET_ERRORS = {
    "Inspector model-call budget exhausted.",
    "Inspector model-call budget exhausted for this turn.",
}


def decode_object(value: Any) -> Any:
    """Decode a JSON string while leaving other recorded values intact.

    Args:
        value (Any): Recorded value.
    Returns:
        Any: Decoded JSON, or the original value if it is not valid JSON.
    """
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def collection(value: Any) -> dict[str, dict[str, Any]]:
    """Index a validated collection by its recorded identity.

    Args:
        value (Any): Dictionary or list of recorded objects.
    Returns:
        dict[str, dict[str, Any]]: Objects indexed by ID or dictionary key.
    """
    if isinstance(value, dict):
        return {
            str(item.get("id", key)): item
            for key, item in value.items()
            if isinstance(item, dict)
        }
    if isinstance(value, list):
        return {
            str(item["id"]): item
            for item in value
            if isinstance(item, dict) and item.get("id") is not None
        }
    return {}


def error_case(
    case_id: str,
    error: str,
    metadata: dict[str, Any] | None = None,
) -> AnalysisReportCase:
    """Keep an unreadable case visible in the report.

    Args:
        case_id (str): Identifier of the unreadable case.
        error (str): Loading failure explanation.
        metadata (dict[str, Any] | None, optional): Known identifiers.
            Defaults to None.
    Returns:
        AnalysisReportCase: An error entry.
    """
    return AnalysisReportCase(
        case_id, metadata or {}, None, None, None, [], error
    )


def adapt_json_record(record: Any, position: int) -> AnalysisReportCase:
    """Interpret one full state, diagnosis, or evaluation output.

    Args:
        record (Any): One JSON list entry or top-level object.
        position (int): One-based input position.
    Returns:
        AnalysisReportCase: Interpreted case or a loading error.
    """
    fallback = f"case-{position}"
    if not isinstance(record, dict):
        return error_case(fallback, "Expected a case object.")
    record = deepcopy(record)
    metadata = _metadata(record)
    case_id = str(
        record.get("case_id")
        or record.get("dataset_record_id")
        or metadata.get("dataset_record_id")
        or metadata.get("testcase_run_id")
        or metadata.get("testcase_id")
        or fallback
    )
    try:
        state, diagnosis = _extract_payload(record)
        warnings = _validate_payload(state, diagnosis)
    except ValueError as error:
        return error_case(case_id, str(error), metadata)
    evaluation = _evaluation(record)
    return AnalysisReportCase(
        case_id,
        metadata,
        state,
        diagnosis,
        evaluation,
        warnings,
        None,
    )


def _metadata(record: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for key in ("metadata", "tags", "input"):
        if isinstance(record.get(key), dict):
            result.update(record[key])
    inputs = record.get("inputs")
    if isinstance(inputs, dict):
        result.update(
            {k: v for k, v in inputs.items() if k != "target_testcase"}
        )
        testcase = inputs.get("target_testcase")
        if isinstance(testcase, dict):
            for source, target in (
                ("name", "testcase_name"),
                ("run_id", "testcase_run_id"),
                ("id", "testcase_id"),
                ("duration_ms", "duration_ms"),
                ("result", "test_result"),
            ):
                if source in testcase:
                    result[target] = testcase[source]
    return result


def _extract_payload(
    record: dict[str, Any],
) -> tuple[dict | None, dict | None]:
    is_state = any(key in record for key in ("hypotheses", "gaps", "result"))
    if is_state:
        diagnosis = record.get("result")
        if diagnosis is not None and not isinstance(diagnosis, dict):
            raise ValueError("The recorded result must be an object or null.")
        return record, diagnosis
    if "root_cause" in record:
        diagnosis = record["root_cause"]
    elif isinstance(record.get("outputs"), dict):
        return _extract_payload(record["outputs"])
    elif "type" in record and any(
        key in record for key in ("description", "facts", "reason")
    ):
        diagnosis = record
    else:
        raise ValueError(
            "No recognized investigation state or diagnosis found."
        )
    if not isinstance(diagnosis, dict):
        raise ValueError("The recorded diagnosis must be an object.")
    return None, diagnosis


def _validate_payload(state: dict | None, diagnosis: dict | None) -> list[str]:
    warnings = []
    if state is None:
        warnings.append(
            "Hypotheses and detailed inspection history not included in input."
        )
    else:
        for name in STATE_COLLECTIONS:
            if name in state:
                _validate_collection(state[name], name)
        attempts = state.get("inspection_attempts")
        if attempts is not None and (
            not isinstance(attempts, list)
            or any(not isinstance(item, dict) for item in attempts)
        ):
            raise ValueError("inspection_attempts must be a list of objects.")
        for attempt in attempts or []:
            request = attempt.get("input", {})
            if not isinstance(request, dict) or not isinstance(
                request.get("evidence_request", {}), dict
            ):
                raise ValueError(
                    "Inspection input must contain an object request."
                )
            output = attempt.get("output")
            if output is not None and not isinstance(output, dict):
                raise ValueError(
                    "Inspection output must be an object or null."
                )
        _validate_references(state, warnings)
    if diagnosis is not None:
        for name in ("facts", "evidence_list"):
            if name in diagnosis:
                _validate_collection(diagnosis[name], name)
        _validate_reasons(diagnosis.get("reasons"), "Conclusion reasons")
        coverage = diagnosis.get("inspection_coverage")
        if coverage is not None and (
            not isinstance(coverage, list)
            or any(not isinstance(item, dict) for item in coverage)
        ):
            raise ValueError("inspection_coverage must be a list of objects.")
        _validate_references(
            {
                "facts": diagnosis.get("facts"),
                "evidences": diagnosis.get("evidence_list"),
                "reasons": diagnosis.get("reasons"),
            },
            warnings,
        )
    return list(dict.fromkeys(warnings))


def _validate_collection(value: Any, name: str) -> None:
    if not isinstance(value, (dict, list)):
        raise ValueError(f"{name} must be a dictionary or list of objects.")
    items = value.values() if isinstance(value, dict) else value
    ids = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"{name} contains a non-object entry.")
        if isinstance(value, list) and item.get("id") is None:
            raise ValueError(f"{name} contains an entry without an ID.")
        if item.get("id") is not None:
            ids.append(str(item["id"]))
        for key in (
            "evidence_ids",
            "gap_ids",
            "resolving_fact_ids",
            "related_fact_ids",
            "depends_on_gap_ids",
        ):
            if key in item and not isinstance(item[key], list):
                raise ValueError(f"{name}.{key} must be a list.")
        if "reasons" in item:
            _validate_reasons(item["reasons"], f"{name} reasons")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name} contains duplicate IDs.")


def _validate_reasons(reasons: Any, name: str) -> None:
    if reasons is None:
        return
    if not isinstance(reasons, list) or any(
        not isinstance(item, dict)
        or not isinstance(item.get("fact_ids", []), list)
        or item.get("stance") not in ("supports", "contradicts")
        for item in reasons
    ):
        raise ValueError(
            f"{name} must contain supports/contradicts reasons "
            "with fact ID lists."
        )


def _validate_references(state: dict, warnings: list[str]) -> None:
    facts = collection(state.get("facts"))
    evidence = collection(state.get("evidences"))
    gaps = collection(state.get("gaps"))
    hypotheses = collection(state.get("hypotheses"))
    for fact_id, fact in facts.items():
        _check_ids(
            fact.get("evidence_ids", []), evidence, f"Fact {fact_id}", warnings
        )
    for hypothesis_id, hypothesis in hypotheses.items():
        _check_ids(
            hypothesis.get("gap_ids", []),
            gaps,
            f"Hypothesis {hypothesis_id}",
            warnings,
        )
        for reason in hypothesis.get("reasons") or []:
            _check_ids(
                reason.get("fact_ids", []),
                facts,
                f"Hypothesis {hypothesis_id}",
                warnings,
            )
    for reason in state.get("reasons") or []:
        _check_ids(
            reason.get("fact_ids", []), facts, "Conclusion reason", warnings
        )
    for gap_id, gap in gaps.items():
        for key, available in (
            ("related_fact_ids", facts),
            ("resolving_fact_ids", facts),
            ("depends_on_gap_ids", gaps),
        ):
            _check_ids(gap.get(key, []), available, f"Gap {gap_id}", warnings)


def _check_ids(
    ids: list, available: dict, owner: str, warnings: list[str]
) -> None:
    for item_id in ids:
        if str(item_id) not in available:
            warnings.append(f"{owner} references missing item {item_id}.")


def _evaluation(record: dict[str, Any]) -> dict[str, Any] | None:
    if isinstance(record.get("evaluation"), dict):
        return record["evaluation"]
    result = {
        key: record[key]
        for key in ("expectations", "assessments", "scores")
        if key in record
    }
    return result or None


def adapt_trace(trace: Any, metadata: dict[str, Any]) -> AnalysisReportCase:
    """Extract one case from an MLflow trace without combining node deltas.

    Args:
        trace (Any): Retrieved MLflow trace.
        metadata (dict[str, Any]): Run and trace identifiers.
    Returns:
        AnalysisReportCase: Interpreted investigation or an error entry.
    """
    spans = trace.data.spans
    by_id = {span.span_id: span for span in spans}

    def depth(span: Any) -> int:
        visited = set()
        while span.parent_id in by_id and span.parent_id not in visited:
            visited.add(span.parent_id)
            span = by_id[span.parent_id]
        return len(visited)

    states = [
        span
        for span in spans
        if isinstance(decode_object(span.outputs), dict)
        and "input" in decode_object(span.outputs)
        and any(
            key in decode_object(span.outputs)
            for key in ("hypotheses", "gaps", "result")
        )
    ]
    if states:
        shallowest = min(depth(span) for span in states)
        candidates = [span for span in states if depth(span) == shallowest]
        if len(candidates) != 1:
            return error_case(
                metadata["trace_id"],
                "Ambiguous investigation outputs in trace.",
                metadata,
            )
        payload = decode_object(candidates[0].outputs)
    else:
        payload = decode_object(trace.data.response)
    case = adapt_json_record(payload, position=1)
    source_metadata = _metadata({"inputs": decode_object(trace.data.request)})
    case.metadata = {**source_metadata, **case.metadata, **metadata}
    case.case_id = str(
        metadata.get("dataset_record_id") or metadata["trace_id"]
    )
    case.metadata["budget_feedback"] = _extract_budget_feedback(spans)
    assessments = [item.to_dictionary() for item in trace.info.assessments]
    if not assessments:
        assessments = [
            decoded
            for key, value in trace.info.tags.items()
            if key.startswith("mlflow.assessment.")
            and isinstance(decoded := decode_object(value), dict)
        ]
    if assessments:
        case.evaluation = {"assessments": assessments}
    return case


def _extract_budget_feedback(spans: list[Any]) -> dict[str, dict[str, Any]]:
    result = {}

    def visit(value: Any) -> None:
        value = decode_object(value)
        if isinstance(value, dict):
            attempt = value.get("attempt")
            if isinstance(attempt, dict) and attempt.get("id") is not None:
                if "inspector_model_calls_remaining" in value:
                    result[str(attempt["id"])] = value
            for key in ("messages", "output", "content", "kwargs", "data"):
                if key in value:
                    visit(value[key])
        elif isinstance(value, list):
            for item in value:
                visit(item)

    for span in spans:
        visit(span.outputs)
    return result


def budget_reached(
    attempt: dict[str, Any],
    feedback: dict[str, Any] | None,
) -> bool | None:
    """Resolve budget exhaustion from explicit invocation information.

    Args:
        attempt (dict[str, Any]): Recorded inspection attempt.
        feedback (dict[str, Any] | None): Feedback for this attempt ID.
    Returns:
        bool | None: True, False, or None when not established.
    """
    if isinstance(feedback, dict):
        remaining = feedback.get("inspector_model_calls_remaining")
        if type(remaining) is int and remaining >= 0:
            return remaining == 0
    if attempt.get("error") in BUDGET_ERRORS:
        return True
    return None
