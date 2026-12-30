"""FastAPI inference service: /health, /ready, /model/info, /predict, /monitor/report, /metrics."""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from .. import __version__
from ..config import Settings, load_settings
from ..logging_utils import configure_logging, get_logger
from .schemas import PredictRequest, PredictResponse
from .state import ChampionState

log = get_logger("btc_forecast.service")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _check_api_key(request: Request) -> None:
    key = os.environ.get("BTC_FORECAST_API_KEY", "")
    if not key:
        return
    header = request.headers.get("x-api-key", "")
    ok = False
    if header:
        try:
            ok = hmac.compare_digest(header.encode("latin-1", "replace"), key.encode("utf-8"))
        except (UnicodeError, TypeError):
            ok = False
    if not ok:
        raise HTTPException(status_code=401, detail="invalid api key")


def _audit(settings: Settings, record: dict) -> None:
    path = Path(settings.audit.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


def _sanitize(value):
    """Replace non-finite floats (inf/nan echoed in validation errors) so JSONResponse can render them."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    return value


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    configure_logging(settings.logging.level, settings.logging.json_logs)

    prom = CollectorRegistry()
    metrics = {
        "http_requests_total": Counter("http_requests_total", "HTTP requests", ["method", "path", "status"],
                                       registry=prom),
        "http_request_duration_seconds": Histogram("http_request_duration_seconds", "HTTP latency",
                                                   ["method", "path"], registry=prom),
        "predictions_total": Counter("predictions_total", "Predictions served", ["model", "direction"], registry=prom),
        "predicted_log_return": Gauge("predicted_log_return", "Last predicted next-day log return", registry=prom),
        "input_drift_psi": Gauge("input_drift_psi", "Latest input PSI vs reference window", registry=prom),
        "drift_alert": Gauge("drift_alert", "1 when the latest drift level is alert", registry=prom),
        "model_champion_info": Gauge("model_champion_info", "Champion model info", ["model_id", "version"],
                                     registry=prom),
    }

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = ChampionState(settings)
        state.refresh(force=True)
        app.state.champion = state
        log.info("service_started", extra={"model_id": state.model_id, "served_by": state.served_by})
        yield

    app = FastAPI(title="BTC Forecast MLOps Service", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.metrics = metrics
    app.state.prom_registry = prom

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": _sanitize(jsonable_encoder(exc.errors()))})

    @app.middleware("http")
    async def access_log_middleware(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        path = request.url.path
        try:
            response = await call_next(request)
        except Exception:
            elapsed = time.perf_counter() - start
            metrics["http_requests_total"].labels(request.method, path, "500").inc()
            metrics["http_request_duration_seconds"].labels(request.method, path).observe(elapsed)
            log.exception("http_request_failed", extra={"request_id": request_id, "method": request.method,
                                                        "path": path, "duration_ms": round(elapsed * 1000.0, 2)})
            raise
        elapsed = time.perf_counter() - start
        metrics["http_requests_total"].labels(request.method, path, str(response.status_code)).inc()
        metrics["http_request_duration_seconds"].labels(request.method, path).observe(elapsed)
        response.headers["X-Request-ID"] = request_id
        log.info("http_request", extra={"request_id": request_id, "method": request.method, "path": path,
                                        "status": response.status_code, "duration_ms": round(elapsed * 1000.0, 2)})
        return response

    def champion(request: Request) -> ChampionState:
        state: ChampionState = request.app.state.champion
        state.refresh()
        return state

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(generate_latest(prom), media_type=CONTENT_TYPE_LATEST)

    @app.get("/ready")
    def ready(request: Request):
        _check_api_key(request)
        state = champion(request)
        ok, reason = state.ready()
        if ok:
            return {"status": "ready"}
        return JSONResponse(status_code=503, content={"status": "not_ready", "reason": reason})

    @app.get("/model/info")
    def model_info(request: Request) -> dict:
        _check_api_key(request)
        return champion(request).model_info()

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request):
        _check_api_key(request)
        state = champion(request)
        ok, reason = state.ready()
        if not ok:
            raise HTTPException(status_code=503, detail=reason)
        lookback = settings.data.lookback
        last_close: float | None = None
        if payload.closes is not None:
            if len(payload.closes) < lookback + 1:
                raise HTTPException(status_code=422,
                                    detail=f"closes must have at least lookback+1={lookback + 1} values")
            closes = np.asarray(payload.closes[-(lookback + 1):], dtype=float)
            returns = np.diff(np.log(closes))
            last_close = float(closes[-1])
        else:
            if len(payload.returns) < lookback:
                raise HTTPException(status_code=422, detail=f"returns must have at least lookback={lookback} values")
            returns = np.asarray(payload.returns[-lookback:], dtype=float)
        pred = float(state.predict_returns(returns))
        if not math.isfinite(pred):
            raise HTTPException(status_code=503, detail="model returned non-finite prediction")
        direction = "up" if pred > 0 else "down" if pred < 0 else "flat"
        predicted_price = float(last_close * math.exp(pred)) if last_close is not None else None
        state.record_inputs(returns)
        if settings.audit.log_inputs:
            record_inputs = [float(x) for x in returns]
        else:
            record_inputs = None
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
        audit_record = {
            "ts": _utc_now(),
            "request_id": request_id,
            "model_id": state.model_id,
            "model_version": state.model_version,
            "input_len": int(len(returns)),
            "input_sha256": hashlib.sha256(returns.tobytes()).hexdigest(),
            "prediction_log_return": pred,
            "direction": direction,
        }
        if record_inputs is not None:
            audit_record["returns"] = record_inputs
        _audit(settings, audit_record)
        metrics["predictions_total"].labels(state.model_id, direction).inc()
        metrics["predicted_log_return"].set(pred)
        metrics["model_champion_info"].labels(model_id=state.model_id, version=state.model_version).set(1)
        return PredictResponse(
            prediction_log_return=pred,
            predicted_price=predicted_price,
            direction=direction,
            model_id=state.model_id,
            model_version=state.model_version,
            served_by=state.served_by,
            lookback=lookback,
            request_id=request_id,
        )

    @app.get("/monitor/report")
    def monitor_report(request: Request):
        _check_api_key(request)
        state = champion(request)
        report = state.monitor_report()
        if report is None:
            return JSONResponse(status_code=409, content={
                "detail": "insufficient_samples",
                "have": len(state.buffer),
                "need": settings.monitoring.min_samples,
            })
        metrics["input_drift_psi"].set(float(report["psi"]))
        metrics["drift_alert"].set(1.0 if report["drift_level"] == "alert" else 0.0)
        return report

    return app


app = create_app()
