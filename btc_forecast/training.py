"""Training pipeline: walk-forward evaluation -> gate -> full-history refit artifact -> registry -> tracking."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import benchmark, data, tracking
from .artifacts import ArtifactStore, data_fingerprint, slugify
from .config import Settings
from .models import Drift, LSTMModel, Model, MovingAverage, Naive, RidgeLags
from .registry import GateDecision, Registry, evaluate_gate


def model_for(name: str, settings: Settings) -> Model:
    if name == "naive":
        return Naive()
    if name == "drift":
        return Drift()
    if name == "ma":
        return MovingAverage(5)
    if name == "ridge":
        return RidgeLags(1.0)
    if name == "lstm":
        return LSTMModel(
            units=settings.training.units,
            epochs=settings.training.epochs,
            patience=settings.training.patience,
            batch_size=settings.training.batch_size,
            seed=0,
        )
    raise KeyError(name)


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _seed_summary(result: dict, model_name: str) -> dict:
    rows = benchmark.aggregate(result)
    for row in rows:
        if row["model"] == model_name:
            return {
                "rmse_usd": [float(row["rmse_usd"][0]), float(row["rmse_usd"][1])],
                "rmse_ratio_vs_naive": [float(row["rmse_ratio_vs_naive"][0]),
                                        float(row["rmse_ratio_vs_naive"][1])],
            }
    return {}


def train_pipeline(
    df: pd.DataFrame,
    settings: Settings,
    *,
    store: ArtifactStore | None = None,
    registry: Registry | None = None,
    track: bool = True,
    log=print,
) -> dict:
    lookback = settings.data.lookback
    ds = data.build_dataset(df, lookback)
    fp = data_fingerprint(df)
    result = benchmark.run_benchmark(
        df,
        seeds=settings.training.seeds,
        epochs=settings.training.epochs,
        units=settings.training.units,
        use_lstm=settings.training.use_lstm,
        lookback=lookback,
        n_folds=settings.training.n_folds,
        initial_train_frac=settings.training.initial_train_frac,
        log=None,
    )
    store = store or ArtifactStore(settings.paths.artifacts_dir)
    registry = registry or Registry(Path(settings.paths.artifacts_dir) / "registry.json")

    runs_by_key = {(r["model"], int(r.get("seed", 0))): r for r in result["runs"]}
    naive_name = Naive().name
    naive_run = runs_by_key[(naive_name, 0)]
    naive_rmse = float(naive_run["pooled"]["rmse_usd"])

    candidates: dict[str, dict] = {}
    ordered: list[dict] = []
    for name in settings.training.candidate_models:
        if name == "naive":
            continue
        model = model_for(name, settings)
        run = runs_by_key.get((model.name, 0))
        if run is None:
            log(f"candidate {name}: not present in benchmark result, skipping")
            continue
        pooled = dict(run["pooled"])
        pooled["rmse_ratio_vs_naive"] = pooled["rmse_usd"] / naive_rmse
        seed = int(run.get("seed", 0))
        evaluation = {
            "pooled": pooled,
            "folds": run["folds"],
            "seed": seed,
            "seeds_summary": _seed_summary(result, model.name),
        }
        # full-history refit of the same model class/config/seed: this is the serving artifact
        refit = model_for(name, settings)
        refit.fit(ds.X, ds.y)
        manifest = store.save(
            refit,
            model_name=refit.name,
            data=fp,
            evaluation=evaluation,
            training={
                "rows": int(len(ds.y)),
                "start": str(ds.dates[0].date()),
                "end": str(ds.dates[-1].date()),
                "data_sha256": fp["sha256"],
            },
            config=settings.model_dump(mode="json"),
            lookback=lookback,
        )
        decision = evaluate_gate(pooled, max_rmse_ratio=settings.registry.max_rmse_ratio,
                                 dm_alpha=settings.registry.dm_alpha)
        cand = {
            "model_name": refit.name,
            "slug": manifest["slug"],
            "version": manifest["version"],
            "source": "artifact",
            "requires": manifest["requires"],
            "created_at": manifest["created_at"],
            "decision": decision,
            "metrics": pooled,
            "seed": seed,
        }
        candidates[manifest["slug"]] = cand
        ordered.append(cand)
        log(f"candidate {refit.name} v{manifest['version']}: promoted={decision.promoted} reasons={decision.reasons}")

    passing = [c for c in ordered if c["decision"].promoted]
    winner = None
    if passing:
        winner = min(passing, key=lambda c: c["metrics"].get("rmse_usd", math.inf))
        for c in passing:
            if c is not winner:
                c["decision"] = replace(c["decision"], promoted=False,
                                        reasons=["another candidate passed with lower RMSE"])

    for c in ordered:
        entry = {k: c[k] for k in ("model_name", "slug", "version", "source", "requires", "created_at")}
        registry.record_decision(candidate=entry, decision=c["decision"], metrics=c["metrics"])

    ts = _utc_stamp()
    report_path = Path(settings.paths.reports_dir) / f"train_{ts}.json"
    report = {
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "data": fp,
        "candidates": {
            slug: {
                "model_name": c["model_name"],
                "slug": c["slug"],
                "version": c["version"],
                "decision": asdict(c["decision"]),
                "metrics": c["metrics"],
            }
            for slug, c in candidates.items()
        },
        "champion": registry.champion(),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    if track and settings.tracking.enabled:
        try:
            ids = tracking.log_benchmark_result(
                result,
                experiment=settings.tracking.experiment,
                tracking_uri=settings.tracking.tracking_uri,
                artifact_paths=[report_path],
            )
            for c in ordered:
                run_id = ids.get(f"{c['model_name']}|seed={c['seed']}")
                if run_id:
                    tracking.tag_run(run_id, {
                        "btc.promoted": str(bool(c["decision"].promoted)).lower(),
                        "btc.gate_reasons": "; ".join(c["decision"].reasons) or "passed",
                    })
        except Exception as exc:  # tracking must never fail training
            log(f"tracking failed (continuing): {exc}")
            logger = __import__("logging").getLogger(__name__)
            logger.warning("tracking failed: %s", exc)

    return {**report, "report_path": str(report_path)}


def retrain(settings: Settings, *, download: bool | None = None, log=print) -> dict:
    use_download = download if download is not None else settings.data.source == "download"
    if use_download:
        df = data.download(start=settings.data.download_start)
    else:
        df = data.load_snapshot(settings.paths.data)
    return train_pipeline(df, settings, track=settings.tracking.enabled, log=log)
