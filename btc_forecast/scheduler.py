"""Periodic retraining loop (testable with injected retrain/sleep/log callables)."""
from __future__ import annotations

import logging
import time
from typing import Callable

log = logging.getLogger(__name__)


def _default_retrain() -> dict:
    from .config import load_settings
    from .training import retrain

    return retrain(load_settings())


def run_retrain_loop(
    interval_hours: float,
    *,
    max_iterations: int | None = None,
    retrain_fn: Callable[[], dict] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    log: Callable[..., None] = print,
) -> int:
    """Run retrain_fn every interval_hours; errors are logged and never stop the loop."""
    fn = retrain_fn or _default_retrain
    completed = 0
    while max_iterations is None or completed < max_iterations:
        try:
            result = fn()
            champion = (result or {}).get("champion", {})
            log(f"retrain iteration {completed + 1} done; champion={champion.get('version')}")
        except Exception as exc:  # keep the scheduler alive across transient failures
            logging.getLogger(__name__).exception("retrain iteration failed: %s", exc)
            log(f"retrain iteration {completed + 1} failed: {exc}")
        completed += 1
        if max_iterations is not None and completed >= max_iterations:
            break
        sleep_fn(interval_hours * 3600.0)
    return completed
