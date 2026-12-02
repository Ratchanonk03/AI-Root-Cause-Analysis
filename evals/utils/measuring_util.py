"""Record operation timings on evaluation traces."""

import logging
from time import perf_counter

import mlflow

logger = logging.getLogger(__name__)


def record_timing(name: str, started_at: float) -> float:
    """Record elapsed time for an evaluation operation.

    Args:
        name (str): Operation name used as the trace attribute prefix.
        started_at (float): Monotonic start time from perf_counter.

    Returns:
        float: Monotonic start time for the next operation.
    """
    finished_at = perf_counter()
    duration_seconds = finished_at - started_at
    logger.info("Timing %s: %.3fs", name, duration_seconds)

    try:
        span = mlflow.get_current_active_span()
        if span is not None:
            span.set_attribute(
                f"{name}.duration_seconds",
                duration_seconds,
            )
    except Exception:
        logger.warning(
            "Could not attach timing for %s",
            name,
            exc_info=True,
        )

    return perf_counter()
