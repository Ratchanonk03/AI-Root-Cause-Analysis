"""Checkpoint completed evaluation rows."""

import hashlib
import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from uuid import uuid4

import mlflow.genai
from mlflow.genai.scorers import Scorer

logger = logging.getLogger(__name__)


def evaluate_checkpointed(
    data: list[dict[str, Any]],
    predict_fn: Callable[..., Any] | None,
    scorers: list[Scorer],
    checkpoint_dir: Path,
    workers: int,
    scope: Any,
) -> None:
    """Save completed row evaluations; failed rows remain pending.

    Args:
        data (list[dict[str, Any]]): Evaluation rows.
        predict_fn (Callable[..., Any] | None): MLflow prediction callable.
        scorers (list[Scorer]): Scorers used for each row.
        checkpoint_dir (Path): Directory for completed row checkpoints.
        workers (int): Maximum number of concurrent evaluations.
        scope (Any): JSON-serializable configuration included in identity.

    Raises:
        ValueError: A saved checkpoint has an unexpected identity.
        RuntimeError: Evaluation returns missing or failed results.
    """
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_row(row: dict[str, Any]) -> None:
        identity = json.dumps({"row": row, "scope": scope}, sort_keys=True)
        key = hashlib.sha256(identity.encode()).hexdigest()
        destination = checkpoint_dir / f"{key}.json"
        record_id = row["inputs"]["dataset_record_id"]
        if destination.exists():
            saved = json.loads(destination.read_text(encoding="utf-8"))
            if saved.get("identity") != identity:
                raise ValueError(f"Invalid checkpoint for {record_id}")
            logger.info(
                "Checkpoint reused: %s (run %s)", record_id, saved["run_id"]
            )
            return
        result = mlflow.genai.evaluate(
            data=[row], predict_fn=predict_fn, scorers=scorers
        )
        if result.result_df is None or len(result.result_df) != 1:
            raise RuntimeError(f"Missing evaluation result for {record_id}")
        # MLflow can return an error row. Never checkpoint failed rows.
        error_columns = [
            column
            for column in result.result_df.columns
            if column in ("error", "error_message")
            or column.endswith("/error_message")
        ]
        if any(
            value is not None and str(value) not in ("", "nan", "None")
            for column in error_columns
            for value in result.result_df[column]
        ):
            raise RuntimeError(
                f"Evaluation failed for {record_id}; see run {result.run_id}"
            )
        saved = {
            "identity": identity,
            "record_id": record_id,
            "run_id": result.run_id,
            "results": json.loads(result.result_df.to_json(orient="records")),
        }
        temporary = checkpoint_dir / f"{key}.{uuid4().hex}.tmp"
        temporary.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        temporary.replace(destination)
        logger.info("Checkpoint saved: %s (run %s)", record_id, result.run_id)

    # Each evaluate call owns one row; the outer pool runs rows concurrently.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(evaluate_row, row) for row in data]
        for future in as_completed(futures):
            future.result()
