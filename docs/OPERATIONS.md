# Operations Runbook

This runbook covers deploying, operating, retraining, promoting/rolling back models, and troubleshooting the
BTC forecast MLOps platform.

## 1. First deployment

```bash
cd deploy
cp .env.example .env
# edit .env: set GRAFANA_ADMIN_PASSWORD (required); set BTC_FORECAST_API_KEY to enable API auth
docker compose up --build -d api prometheus grafana
docker compose ps
curl -s localhost:8000/health
curl -s localhost:8000/ready
```

- API: http://localhost:8000 (`/docs` for the OpenAPI UI)
- Prometheus: http://localhost:9090 (target `api:8000` must be UP)
- Grafana: http://localhost:3000 (dashboard "BTC Forecast MLOps"; admin password from
  `GRAFANA_ADMIN_PASSWORD`)

The built-in champion on a fresh deployment is the naive model (`served_by: naive-fallback`); `/ready` is 200
immediately and `/predict` returns a zero log-return forecast. This is intentional: no model has passed the
promotion gate on the committed snapshot.

## 2. Environment variables

| Variable | Purpose |
|---|---|
| `GRAFANA_ADMIN_PASSWORD` | Required by `deploy/docker-compose.yml` for Grafana admin login |
| `BTC_FORECAST_API_KEY` | Static API key; when set, `/ready`, `/model/info`, `/predict`, `/monitor/report` require `X-API-Key`. `/health` and `/metrics` stay open |
| `BTC_FORECAST_CONFIG` | Path to a YAML config file (default `/app/configs/default.yaml` in containers) |
| `BTC_FORECAST_DATA__SOURCE` | `snapshot` (default, offline) or `download` (yfinance) for the scheduler/retrain |
| `BTC_FORECAST_DATA__LOOKBACK` | Lookback window in days (default 60); must match the champion artifact's lookback |
| `BTC_FORECAST_REGISTRY__MAX_RMSE_RATIO`, `BTC_FORECAST_REGISTRY__DM_ALPHA` | Promotion gate thresholds (default 0.98 / 0.05) |
| `BTC_FORECAST_MONITORING__PSI_WARN`, `__PSI_ALERT` | Drift thresholds (default 0.10 / 0.25) |
| `BTC_FORECAST_AUDIT__LOG_INPUTS` | Set `true` to store raw input returns in the audit log (default false) |
| `WITH_TF` | Compose build arg; `1` builds images with TensorFlow (needed to serve an LSTM champion) |

All keys can be overridden via `BTC_FORECAST_<SECTION>__<KEY>`.

## 3. Training and promotion

```bash
# local (uses configs/default.yaml and data/btc_usd_daily.csv)
btc-forecast train --no-lstm
btc-forecast promote --list

# with TensorFlow installed
btc-forecast train
```

`train` evaluates each candidate on the walk-forward split, applies the **promotion gate** and saves a
full-history refit artifact. Gate rules:

- promoted only if pooled RMSE ratio vs naive <= `registry.max_rmse_ratio` (0.98),
  Diebold-Mariano p < `registry.dm_alpha` (0.05) and DM stat < 0;
- only the best passing candidate is promoted; other passing candidates are recorded as rejected;
- rejected candidates still get an artifact and a manifest (for inspection) but the champion pointer stays.

Outputs: `artifacts/<slug>/<version>/` (model + `manifest.json`), `artifacts/registry.json`,
`reports/train_<UTC>.json`, MLflow runs in `mlflow.db` / `mlruns/`.

## 4. Rollback

```bash
btc-forecast promote --list                       # inspect champion + history
btc-forecast promote --rollback                   # previous promoted artifact
btc-forecast promote --rollback <version>         # a specific version from history
btc-forecast promote --rollback builtin-naive     # back to the built-in naive champion
```

Rollback writes `artifacts/registry.json` atomically; the API polls the file and swaps the champion within
`service.reload_seconds` (default 5s) without a restart. Verify with `curl localhost:8000/model/info`.

## 5. Serving an LSTM champion

LSTM artifacts require TensorFlow (`manifest.requires: ["tensorflow"]`) and are stored as `model.keras` plus a
`scaler` block in the manifest. The default `api` image has no TensorFlow; if an LSTM artifact is ever
promoted, `/ready` returns 503 `{"reason": "backend_unavailable: tensorflow"}` until you rebuild:

```bash
cd deploy
WITH_TF=1 docker compose build api scheduler
docker compose up -d api
```

The Python package installs TensorFlow with `pip install -e ".[tf]"`.

## 6. Monitoring and alerts

- Input drift: `GET /monitor/report` (409 `insufficient_samples` until `monitoring.min_samples`, default 30,
  inputs were observed) and `btc-forecast monitor [--csv PATH]`. PSI levels: ok < 0.10, warn < 0.25,
  alert >= 0.25; KS stat/p reported alongside.
- Prometheus metrics scraped from `/metrics` (`http_requests_total`, `http_request_duration_seconds`,
  `predictions_total`, `predicted_log_return`, `input_drift_psi`, `drift_alert`, `model_champion_info`).
- Suggested alert rules: `drift_alert == 1` for 15m, 5xx rate > 1% for 5m, p95 latency > 1s for 10m,
  `/ready` failing (container healthcheck).
- Audit log: `logs/predictions.jsonl` (JSONL: ts, request_id, model_id, model_version, input_len,
  input_sha256, prediction_log_return, direction; raw inputs only when `audit.log_inputs: true`).
- Reports are written to `reports/monitor_<UTC>.json` (service) and `reports/monitor_latest.json` (CLI `--out`).

## 7. Scheduled retraining

- **Compose scheduler** (profile `ops`): runs `retrain-loop --interval-hours 24`. Data source follows
  `BTC_FORECAST_DATA__SOURCE` (`snapshot` default; set `download` to fetch fresh data via yfinance — the `ops`
  image installs the `download` extra for this).
  ```bash
  docker compose --profile ops up -d scheduler
  docker compose logs -f scheduler
  ```
- **GitHub Actions** `.github/workflows/retrain.yml`: weekly cron (Monday 03:00 UTC) + manual
  `workflow_dispatch` with a `download` input. Uploads `reports/` and `artifacts/` as workflow artifacts; it
  never commits binaries.
- On the committed snapshot a retrain is deterministic: the same candidates are produced and the gate rejects
  them again (promotion no-op). Use `--download` or a refreshed CSV to change the outcome.

## 8. Experiment tracking (MLflow)

```bash
btc-forecast train                       # logs to sqlite:///mlflow.db, artifacts in mlruns/
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000
```

Each benchmark is a parent run (config params + artifacts) with one nested child run per (model, seed) carrying
pooled and per-fold metrics; gate outcomes are tagged as `btc.promoted` / `btc.gate_reasons`. If MLflow is not
installed or `tracking.enabled: false`, training logs a warning and continues.

## 9. Reproducible pipeline (DVC)

```bash
dvc stage list
dvc repro            # runs benchmark, backtest, monitor stages
dvc metrics show
```

Stages are defined in `dvc.yaml` with params in `params.yaml`; `dvc repro` runs benchmark, backtest and monitor
from a clean checkout (outputs land under untracked `reports/`). `params.yaml` overrides the matching keys from
`configs/default.yaml` (env vars override both), so changing a parameter invalidates the stage and actually
changes the output. `.dvcignore` keeps `__pycache__`/caches out of stage dependencies. The data snapshot remains
committed in git so clones and CI work offline; for larger datasets add a shared DVC remote
(`dvc remote add -d storage <url>`) and `dvc add` the data file.

## 10. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `/ready` 503 `registry_corrupt` | `artifacts/registry.json` is truncated/invalid. Restore from backup or delete it (falls back to naive champion) after inspecting `artifacts/`. |
| `/ready` 503 `artifact_missing` | Registry points to a version whose directory is missing (e.g. volume not mounted). Check the `artifacts` volume is shared between `scheduler` and `api`, or roll back. |
| `/ready` 503 `artifact_corrupt` | Model file bytes do not match `manifest.artifact_sha256`. Re-run `btc-forecast train`. |
| `/ready` 503 `backend_unavailable: tensorflow` | Champion is an LSTM artifact but image lacks TensorFlow. Rebuild with `WITH_TF=1`. |
| `/ready` 503 `lookback_mismatch` | Config `data.lookback` differs from the artifact's `lookback`. Set `BTC_FORECAST_DATA__LOOKBACK` to the artifact's value or retrain. |
| `POST /predict` 422 | Wrong payload: send exactly one of `returns` (>= lookback floats) or `closes` (>= lookback+1 positive floats), all finite. |
| 401 on API calls | `BTC_FORECAST_API_KEY` is set; send `X-API-Key: <key>`. |
| `/monitor/report` 409 | Fewer than `monitoring.min_samples` inputs observed since startup; send more `/predict` requests or lower the threshold. |
| Grafana shows "No data" | Check Prometheus target `api:8000` is UP (`http://localhost:9090/targets`) and `curl localhost:8000/metrics`. |
| Grafana container exits at startup | `GRAFANA_ADMIN_PASSWORD` is unset in `deploy/.env`. |
| Drift `alert` right after start | Expected with synthetic/degenerate test inputs; compare against the reference window and check the audit log. |

## 11. Logs and artifacts locations

| Path | Contents |
|---|---|
| `logs/predictions.jsonl` | Prediction audit records |
| `reports/train_<ts>.json`, `reports/monitor_<ts>.json`, `reports/backtest.json` | Training, drift and backtest reports |
| `artifacts/<slug>/<version>/` | Model file + manifest |
| `artifacts/registry.json` | Champion pointer + decision history |
| `mlflow.db`, `mlruns/` | MLflow tracking store and artifacts |
| Prometheus/Grafana data | Named volumes managed by Compose |

Services log single-line JSON (`{"ts", "level", "logger", "message", ...}`) to stdout; use `docker compose logs`.
