# Architecture

The platform wraps the research benchmark (`data` -> `models` -> `metrics` -> `benchmark`) with an operational
lifecycle: config -> training pipeline -> versioned artifacts + registry -> FastAPI service -> Prometheus ->
Grafana, with MLflow for experiment tracking, DVC for pipeline reproducibility, and a scheduler for retraining.

```mermaid
flowchart LR
    subgraph Data["Data"]
        CSV["data/btc_usd_daily.csv<br/>(committed snapshot)"] --> YF["optional yfinance download"]
    end

    subgraph Research["Research core"]
        DATA["data.py<br/>returns, windows, walk-forward folds"]
        MODELS["models.py<br/>Naive, Drift, MA, Ridge, LSTM"]
        METRICS["metrics.py<br/>RMSE, MAE, DM test"]
        BENCH["benchmark.py<br/>run_benchmark, _oof"]
        DATA --> BENCH
        MODELS --> BENCH
        METRICS --> BENCH
    end

    subgraph Train["Training pipeline (btc_forecast/training.py)"]
        TRAIN["train_pipeline / retrain"]
        GATE{"promotion gate<br/>RMSE ratio <= 0.98<br/>DM p < 0.05"}
        TRAIN --> GATE
    end

    subgraph Store["Artifacts and registry (gitignored)"]
        ART["ArtifactStore<br/>artifacts/slug/version/<br/>model.joblib | model.keras + manifest.json"]
        REG["Registry<br/>artifacts/registry.json<br/>champion + decision history"]
    end

    subgraph Track["Tracking and reproducibility"]
        MLF["MLflow<br/>sqlite:///mlflow.db + mlruns/"]
        DVC["DVC<br/>dvc.yaml stages: benchmark, backtest, monitor"]
    end

    subgraph Runtime["Serving runtime"]
        STATE["ChampionState<br/>loads champion, reloads on registry mtime change"]
        API["FastAPI service<br/>/health /ready /model/info /predict /monitor/report /metrics"]
        AUDIT["logs/predictions.jsonl<br/>JSONL audit log"]
        STATE --> API
        API --> AUDIT
    end

    subgraph Observability["Observability"]
        PROM["Prometheus<br/>scrape api:8000/metrics"]
        GRAF["Grafana<br/>BTC Forecast MLOps dashboard"]
        MON["monitor.py<br/>PSI + KS drift report"]
        PROM --> GRAF
    end

    subgraph Ops["Operations"]
        SCHED["scheduler.py<br/>retrain-loop every 24h"]
        GH["GitHub Actions<br/>ci.yml + retrain.yml (weekly cron)"]
        DOCKER["deploy/Dockerfile + docker-compose.yml<br/>api, scheduler (ops profile), prometheus, grafana"]
    end

    CSV --> BENCH
    YF --> TRAIN
    BENCH --> TRAIN
    GATE -->|promoted| REG
    GATE -->|rejected: reason recorded| REG
    TRAIN --> ART
    TRAIN --> MLF
    GATE -->|tags run| MLF
    REG --> STATE
    ART --> STATE
    STATE --> MON
    MON --> API
    API --> PROM
    SCHED --> TRAIN
    GH --> TRAIN
    DOCKER --> API
    DOCKER --> SCHED
    DVC --> BENCH
```

## Components

| Component | Module | Responsibility |
|---|---|---|
| Config | `btc_forecast/config.py`, `configs/default.yaml` | Typed settings; YAML defaults overridden by `BTC_FORECAST_*` env vars |
| Artifacts | `btc_forecast/artifacts.py` | Save/load model + `manifest.json`; data fingerprint, integrity hash, required backends |
| Registry | `btc_forecast/registry.py` | Champion pointer, decision history, promotion gate, rollback, atomic writes |
| Tracking | `btc_forecast/tracking.py` | Optional MLflow adapter: parent run + child run per (model, seed), params, metrics, artifacts, gate tags |
| Backtest | `btc_forecast/backtest.py` | Cost/slippage-aware positions from forecasts, equity curve, Sharpe, max drawdown, turnover |
| Monitor | `btc_forecast/monitor.py` | PSI + KS drift, drift levels, report writer, reference window from snapshot |
| Training | `btc_forecast/training.py` | Walk-forward evaluation -> gate -> full-history refit artifact -> registry -> MLflow -> report |
| Scheduler | `btc_forecast/scheduler.py` | Loop that calls retraining on an interval; exceptions never kill the loop |
| Service | `btc_forecast/service/` | FastAPI app, pydantic schemas, champion state, metrics, audit log, API key check |
| CLI | `btc_forecast/cli.py` | `run`, `train`, `promote`, `predict`, `backtest`, `monitor`, `serve`, `retrain`, `retrain-loop` |
| Deployment | `deploy/` | Multi-stage Dockerfile (non-root, healthcheck), Compose stack, Prometheus scrape config, Grafana provisioning + dashboard |

## Data flow

1. **Data**: `data/btc_usd_daily.csv` (or `yfinance` when `data.source: download`). A deterministic content
   fingerprint (sha256, rows, date range) is recorded in every manifest.
2. **Evaluation**: `train_pipeline` runs the walk-forward benchmark over the configured candidates (default
   `ridge`, `lstm`; naive is the baseline) and gates each candidate on the pooled out-of-sample metrics.
3. **Promotion**: a candidate replaces the built-in naive champion only if `rmse_ratio_vs_naive <= 0.98` AND
   `dm_p < 0.05` AND `dm_stat < 0`. Every decision (pass or reject, with reasons) is appended to the registry.
4. **Serving artifact**: the same model config/seed is refit on the full series and stored with its manifest;
   the artifact is loaded and its hash verified on every champion reload.
5. **Serving**: `ChampionState` checks the registry file mtime (throttled by `service.reload_seconds`) and swaps
   the champion. `/predict` scores the last `lookback` log returns, writes an audit record and updates Prometheus
   metrics. If the champion cannot be loaded (missing backend, lookback mismatch, corrupt artifact/registry),
   `/ready` returns 503 with the exact reason instead of silently serving something else.
6. **Monitoring**: submitted inputs fill a bounded rolling buffer; `/monitor/report` compares it with the
   reference window (training-tail returns from the snapshot) using PSI and KS and exposes gauges to Prometheus.
7. **Retraining**: `retrain-loop` (Compose `scheduler` profile) or the weekly GitHub Actions workflow runs
   `retrain`; on the static snapshot this is a deterministic no-op whose gate rejects candidates again, while
   `--download`/`data.source: download` refreshes the data first.
