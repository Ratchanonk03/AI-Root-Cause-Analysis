"""Read saved JSON and existing Databricks evaluation traces."""

import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlsplit

from reporting.adapters import adapt_json_record, adapt_trace, error_case
from reporting.models import AnalysisReportCase

RUN_ID_PATTERN = re.compile(r"^[0-9a-fA-F]{32}$")


class _RunReference(NamedTuple):
    host: str
    run_id: str


def load_json_cases(input_path: Path) -> list[AnalysisReportCase]:
    """Load one or more recorded analyses from JSON.

    Args:
        input_path (Path): JSON file containing an object or list.
    Returns:
        list[AnalysisReportCase]: Loaded cases and per-case errors.
    Raises:
        OSError: The input file cannot be read.
        ValueError: JSON syntax or the top-level structure is invalid.
    """
    with input_path.open(encoding="utf-8-sig") as input_file:
        payload = json.load(input_file)
    if isinstance(payload, dict):
        records = [payload]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("Expected a JSON object or list.")
    return [
        adapt_json_record(record, position=index + 1)
        for index, record in enumerate(records)
    ]


def load_databricks_cases(
    run_reference: str,
    *,
    host: str | None = None,
) -> list[AnalysisReportCase]:
    """Load recorded analyses from a Databricks evaluation run.

    Args:
        run_reference (str): Evaluation-run URL or MLflow run ID.
        host (str | None, optional): Databricks host override.
            Defaults to None.
    Returns:
        list[AnalysisReportCase]: Loaded cases and per-trace errors.
    Raises:
        ValueError: The reference or host is invalid.
        MlflowException: Authentication, run retrieval, or trace search fails.
    """
    from mlflow import MlflowClient

    reference = _resolve_run_reference(run_reference, host=host)
    cases = []
    with _databricks_host(reference.host):
        client = MlflowClient(tracking_uri="databricks")
        run = client.get_run(reference.run_id)
        for summary in _iter_run_traces(
            client,
            experiment_id=run.info.experiment_id,
            run_id=reference.run_id,
        ):
            cases.append(_load_trace_case(client, summary, reference, run))
    if not cases:
        cases.append(
            error_case(
                reference.run_id,
                "No investigation traces found for this run.",
                {"run_id": reference.run_id, "host": reference.host},
            )
        )
    return cases


def _resolve_run_reference(
    value: str,
    *,
    host: str | None,
) -> _RunReference:
    value = value.strip()
    if "://" in value:
        parsed = urlsplit(value)
        url_host = _validate_host(f"{parsed.scheme}://{parsed.netloc}")
        match = re.search(
            r"/(?:evaluation-runs|runs)/([0-9a-fA-F]{32})(?:/|$)", parsed.path
        )
        if match is None:
            raise ValueError(
                "The URL does not contain a valid evaluation run ID."
            )
        if host is not None and _validate_host(host) != url_host:
            raise ValueError("The URL host conflicts with --host.")
        return _RunReference(url_host, match[1])
    if not RUN_ID_PATTERN.fullmatch(value):
        raise ValueError(
            "Expected a Databricks run URL or a 32-character run ID."
        )
    resolved_host = host or os.getenv("DATABRICKS_HOST")
    if not resolved_host:
        from databricks.sdk.core import Config

        resolved_host = Config().host
    if not resolved_host:
        raise ValueError("Pass --host or configure DATABRICKS_HOST.")
    return _RunReference(_validate_host(resolved_host), value)


def _validate_host(value: str) -> str:
    parsed = urlsplit(value.strip())
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("The Databricks host must be an HTTPS origin.")
    return f"https://{parsed.netloc.lower()}"


@contextmanager
def _databricks_host(host: str) -> Iterator[None]:
    previous = os.environ.get("DATABRICKS_HOST")
    os.environ["DATABRICKS_HOST"] = host
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("DATABRICKS_HOST", None)
        else:
            os.environ["DATABRICKS_HOST"] = previous


def _iter_run_traces(
    client: Any,
    *,
    experiment_id: str,
    run_id: str,
) -> Iterator[Any]:
    token = None
    while True:
        page = client.search_traces(
            experiment_ids=[experiment_id],
            run_id=run_id,
            include_spans=False,
            max_results=100,
            page_token=token,
            order_by=["timestamp_ms ASC"],
        )
        for trace in page:
            tags = trace.info.tags
            if (
                tags.get("module") == "graph"
                or tags.get("dataset_record_id")
                or tags.get("testcase_run_id")
            ):
                yield trace
        next_token = page.token
        if not next_token:
            break
        if next_token == token:
            raise ValueError(
                "Databricks returned a repeated trace page token."
            )
        token = next_token


def _load_trace_case(
    client: Any,
    summary: Any,
    reference: _RunReference,
    run: Any,
) -> AnalysisReportCase:
    trace_id = summary.info.trace_id
    metadata = {
        **summary.info.tags,
        "trace_id": trace_id,
        "run_id": reference.run_id,
        "run_name": run.info.run_name,
        "experiment_id": run.info.experiment_id,
        "host": reference.host,
        "run_url": (
            f"{reference.host}/ml/experiments/{run.info.experiment_id}"
            f"/evaluation-runs/{reference.run_id}/details"
        ),
    }
    try:
        trace = client.get_trace(trace_id)
        return adapt_trace(trace, metadata)
    except Exception as error:
        return error_case(
            str(metadata.get("dataset_record_id") or trace_id),
            f"Could not load trace {trace_id}: {error}",
            metadata,
        )
