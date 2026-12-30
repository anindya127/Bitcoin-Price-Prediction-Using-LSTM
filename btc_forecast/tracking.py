"""Optional MLflow tracking adapter (SQLite backend, no server required)."""
from __future__ import annotations

import importlib.util
import logging
import math
from pathlib import Path
from typing import Any, Sequence

from .artifacts import slugify

log = logging.getLogger(__name__)


def tracking_available() -> bool:
    return importlib.util.find_spec("mlflow") is not None


def _resolve_uri(uri: str) -> tuple[str, Path | None]:
    """Resolve relative sqlite paths against cwd; returns (uri, artifact_root_or_None)."""
    if uri.startswith("sqlite:///"):
        rest = uri[len("sqlite:///") :]
        if rest == ":memory:":
            return uri, None
        db_path = Path(rest)
        if not db_path.is_absolute():
            db_path = db_path.resolve()
        return "sqlite:///" + db_path.as_posix(), db_path.parent / "mlruns"
    return uri, None


def _finite(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def log_benchmark_result(
    result: dict,
    *,
    experiment: str = "btc-forecast",
    tracking_uri: str = "sqlite:///mlflow.db",
    artifact_paths: Sequence[str | Path] = (),
) -> dict[str, str]:
    """Log one parent run (config + artifacts) and one nested child run per (model, seed)."""
    if not tracking_available():
        log.warning("mlflow not installed; skipping experiment tracking")
        return {}
    runs = result.get("runs") or []
    if not runs:
        return {}

    import mlflow
    from mlflow.tracking import MlflowClient

    uri, artifact_root = _resolve_uri(tracking_uri)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        artifact_location = artifact_root.as_uri() if artifact_root is not None else None
        client.create_experiment(experiment, artifact_location=artifact_location)
    mlflow.set_experiment(experiment)

    ids: dict[str, str] = {}
    with mlflow.start_run(run_name="benchmark"):
        for key, value in (result.get("config") or {}).items():
            mlflow.log_param(f"cfg_{key}", value if isinstance(value, (int, float, str, bool)) else str(value))
        for path in artifact_paths:
            p = Path(path)
            if p.exists():
                mlflow.log_artifact(str(p))
        for run in runs:
            slug = slugify(run["model"])
            seed = run.get("seed", 0)
            run_key = f"{run['model']}|seed={seed}"
            with mlflow.start_run(run_name=f"{slug}|seed={seed}", nested=True) as child:
                mlflow.log_param("model", run["model"])
                mlflow.log_param("slug", slug)
                mlflow.log_param("seed", seed)
                mlflow.log_param("deterministic", bool(run.get("deterministic", True)))
                for metric, value in (run.get("pooled") or {}).items():
                    fv = _finite(value)
                    if fv is not None:
                        mlflow.log_metric(f"pooled_{metric}", fv)
                for k, fold in enumerate(run.get("folds") or []):
                    for metric, value in fold.items():
                        fv = _finite(value)
                        if fv is not None:
                            mlflow.log_metric(f"fold_{k}_{metric}", fv)
                ids[run_key] = child.info.run_id
    return ids


def tag_run(run_id: str, tags: dict[str, str]) -> None:
    if not tracking_available():
        return
    import mlflow
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
    for key, value in tags.items():
        client.set_tag(run_id, key, str(value))
