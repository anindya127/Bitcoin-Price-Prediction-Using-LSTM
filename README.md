# Bitcoin Next-Day Forecasting: LSTM vs. Naive Baselines — with an MLOps Platform

[![CI](https://github.com/anindya127/Bitcoin-Price-Prediction-Using-LSTM/actions/workflows/ci.yml/badge.svg)](https://github.com/anindya127/Bitcoin-Price-Prediction-Using-LSTM/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A reproducible benchmark that asks whether a Keras **LSTM** can forecast the next-day BTC-USD price better than
trivial baselines — and an **industrial MLOps platform** built around the resulting model: config-driven
training with experiment tracking, versioned artifacts and a statistical promotion gate, a FastAPI inference
service, drift monitoring on Prometheus/Grafana, cost-aware backtesting and scheduled retraining.

The benchmark uses **walk-forward (expanding-window) evaluation** on daily data, predicts **log returns** rather
than price levels, and judges every model against the **naive "tomorrow = today" forecast**. Everything runs
offline from a committed price snapshot (2015-01-01 to 2024-11-29, 3,621 daily rows).

## Results

Pooled over 5 walk-forward test folds (2021-01-06 to 2024-11-29, 1424 days). Mean ± std over 5 seeds for the LSTM; the other models are deterministic (std 0).

| Model | RMSE (USD) | MAE (USD) | RMSE ratio vs naive | Dir. accuracy (%) | DM p-value vs naive |
|---|---|---|---|---|---|
| Naive (random walk) | 1,439 ± 0 | 945 ± 0 | 1.000 ± 0.000 | n/a | - |
| Drift | 1,440 ± 0 | 947 ± 0 | 1.000 ± 0.000 | 49.9 ± 0.0 | 0.798 |
| Moving average (5d) | 1,563 ± 0 | 1,083 ± 0 | 1.086 ± 0.000 | 45.4 ± 0.0 | <0.001 |
| Ridge (lagged returns) | 1,454 ± 0 | 963 ± 0 | 1.010 ± 0.000 | 49.5 ± 0.0 | 0.121 |
| LSTM (32 units) | 1,438 ± 1 | 951 ± 1 | 0.999 ± 0.001 | 50.0 ± 0.2 | 0.806 |

Share of up-days in the test period (accuracy of 'always up'): 49.9%.

Per-fold test windows:

| Fold | Train days | Test days | Test period |
|---|---|---|---|
| 0 | 2136 | 284 | 2021-01-06 to 2021-10-16 |
| 1 | 2420 | 284 | 2021-10-17 to 2022-07-27 |
| 2 | 2704 | 284 | 2022-07-28 to 2023-05-07 |
| 3 | 2988 | 284 | 2023-05-08 to 2024-02-15 |
| 4 | 3272 | 288 | 2024-02-16 to 2024-11-29 |

<p align="center">
  <img src="docs/rmse_ratio.png" width="420" alt="RMSE ratio vs naive">
  <img src="docs/last_fold.png" width="420" alt="Actual vs predicted price, last fold">
</p>

**How to read this**

- **No model beats the naive forecast in a meaningful way.** The LSTM's pooled RMSE ratio is 0.999 ± 0.001 and
  its Diebold-Mariano p-value is 0.81: statistically indistinguishable from "tomorrow = today". Per fold it is
  slightly better in some folds (0.994-0.999) and slightly worse in others (up to 1.012); no fold-level win is large.
- **Ridge and the 5-day moving average are worse than naive** (ratios 1.010 and 1.086). The moving average
  is significantly worse (DM p < 0.001): recent returns carry no useful signal for the next day.
- **Directional accuracy is about 50% for everything** (LSTM 50.0 ± 0.2%, up-days are 49.9% of the test
  period). That means no tradable edge. Naive has no direction (it always predicts zero change), hence n/a.
- **The LSTM tracks the price closely only because yesterday's price is already a good forecast.** In the
  figure its curve is the actual curve shifted one day, the same as the naive line.
- Daily BTC returns are close to a random walk, so this outcome is the expected finding, not a failure to tune.
  No hyperparameters were tuned and no seeds or folds were selected.

## Evaluation protocol

| Item | Choice |
|---|---|
| Target | Next-day log return `log(close[t+1]/close[t])`; converted back to price as `close[t] * exp(r)` for USD metrics |
| Features | The previous 60 daily log returns |
| Splits | Expanding-window walk-forward: first 60% of samples are the initial training set, the remaining 40% is cut into 5 consecutive test folds; each fold trains on everything before it |
| Leakage control | Standardiser fitted on each fold's training part only; test windows always lie strictly after the training windows |
| Early stopping | LSTM only: last 10% of the training part is held out as validation; weights restored from the best validation epoch |
| Seeds | 5 seeds (0-4) for the LSTM (`keras.utils.set_random_seed`); the other models are deterministic |
| Metrics | RMSE and MAE in USD and on returns, directional accuracy, share of up-days, RMSE ratio vs naive, Diebold-Mariano test on squared price errors vs naive |

## Models

- **Naive**: predicted return 0 (tomorrow's price = today's). The bar every other model has to clear.
- **Drift**: mean training return.
- **Moving average**: mean of the last 5 returns.
- **Ridge**: ridge regression (alpha 1.0) on the 60 lagged returns.
- **LSTM**: one LSTM layer (32 units), dropout 0.1, dense output, Adam (1e-3), batch 64, at most 30 epochs, early stopping (patience 5).

## MLOps platform

The research code stays intact; the platform adds the operational lifecycle around it. The benchmark's
conclusion is preserved as a hard rule of the platform: **the naive model is the built-in champion** and the
**promotion gate** only replaces it when a candidate statistically beats naive out-of-sample (pooled RMSE
ratio <= 0.98 AND Diebold-Mariano p < 0.05 with a negative statistic). With the committed snapshot the gate
rejects the LSTM and Ridge with an explicit reason, so the service reports `served_by: naive-fallback` instead
of pretending there is an edge.

| Capability | Where |
|---|---|
| Config (YAML + `BTC_FORECAST_*` env) | `configs/default.yaml`, `btc_forecast/config.py` |
| Versioned artifacts + manifest hash | `btc_forecast/artifacts.py`, `artifacts/<slug>/<version>/` (gitignored) |
| Champion registry + promotion gate + rollback | `btc_forecast/registry.py` |
| Experiment tracking (MLflow, SQLite backend) | `btc_forecast/tracking.py` |
| Reproducible pipeline (DVC) | `dvc.yaml`, `params.yaml` |
| Cost-aware walk-forward backtest | `btc_forecast/backtest.py` |
| Input drift monitoring (PSI/KS) | `btc_forecast/monitor.py` |
| FastAPI inference service + Prometheus metrics | `btc_forecast/service/` |
| Periodic retraining | `btc_forecast/scheduler.py`, `.github/workflows/retrain.yml` |
| Docker / Compose / Prometheus / Grafana | `deploy/` |
| Architecture and runbook | [docs/architecture.md](docs/architecture.md), [docs/OPERATIONS.md](docs/OPERATIONS.md) |

### Quick start

```bash
git clone https://github.com/anindya127/Bitcoin-Price-Prediction-Using-LSTM.git
cd Bitcoin-Price-Prediction-Using-LSTM
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,service]"          # add ,mlops for MLflow + DVC, ,tf for the LSTM
pytest -q
python -m btc_forecast run               # original benchmark, writes results/ and docs/
python -m btc_forecast run --no-lstm     # baselines only, no TensorFlow needed
```

### CLI

The installed script is `btc-forecast`; `python -m btc_forecast ...` is equivalent.

| Command | What it does |
|---|---|
| `btc-forecast run [--no-lstm] [--download]` | Original benchmark (unchanged flags). Writes `results/btc.json`, `results/btc.md`, figures |
| `btc-forecast train [--no-lstm] [--no-track]` | Walk-forward evaluation -> gate -> full-history refit artifact -> registry -> MLflow |
| `btc-forecast promote --list` | Show current champion and full gate decision history |
| `btc-forecast promote --rollback [VERSION]` | Roll the champion back to a previous artifact (or `builtin-naive`) |
| `btc-forecast predict --returns "..."` / `--closes "..."` / `--csv PATH` | Next-day log-return forecast from the champion |
| `btc-forecast backtest [--no-lstm] [--model NAME]` | Cost-aware walk-forward backtest, writes `reports/backtest.json` and `docs/equity_curve.png` |
| `btc-forecast monitor [--csv PATH] [--out PATH] [--predictions PATH]` | Input drift report (PSI + KS) between the reference window and recent returns; `--predictions` (CSV `pred_ret,actual_ret`) attaches rolling error vs naive |
| `btc-forecast serve` | Run the FastAPI service with uvicorn |
| `btc-forecast retrain [--download]` | Training pipeline from the configured data source |
| `btc-forecast retrain-loop --interval-hours 24` | Long-running periodic retraining loop |

### Inference API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness (open, no auth) |
| `GET /ready` | 200 when the champion is loadable, else 503 with a reason (`backend_unavailable: tensorflow`, `lookback_mismatch`, `artifact_missing`, `artifact_corrupt`, `registry_corrupt`) |
| `GET /model/info` | Champion identity, version, metrics, requirements, gate decision |
| `POST /predict` | Body `{"returns": [...]}` (>= lookback floats) or `{"closes": [...]}` (>= lookback+1 positive floats). Returns predicted log return, implied next price, direction, model id/version, `served_by` |
| `GET /monitor/report` | Latest PSI/KS drift report over the rolling input buffer (409 until `monitoring.min_samples` observed) |
| `GET /metrics` | Prometheus exposition (open, internal scrape) |

```bash
curl -s localhost:8000/model/info
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"returns": [0.001, -0.002, ... 60 values ...]}'
```

If `BTC_FORECAST_API_KEY` is set, every endpoint except `/health` and `/metrics` requires the `X-API-Key` header.

### Promotion gate, artifacts and rollback

- `train` evaluates candidates on the walk-forward split (gate metrics), then refits the same model config on the
  full history for serving. The manifest separates `evaluation` (walk-forward OOF) from `training` (full refit).
- Artifacts live in `artifacts/<slug>/<version>/` with `model.joblib` (or `model.keras` + stored scaler for LSTM)
  and `manifest.json` containing a data fingerprint, git sha, config snapshot, library versions and an integrity
  hash (`artifact_sha256`); loading verifies the hash.
- `artifacts/registry.json` stores the champion pointer and every gate decision. Writes are atomic.
- The API polls the registry file and hot-swaps the champion without a restart.

Backtest on the committed snapshot (walk-forward out-of-sample days, 10 bps cost + 5 bps slippage):

| Strategy | Total return | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|
| Naive (flat) | 0.0% | 0.00 | 0.0% | 0 |
| Ridge (lagged returns) | -68.9% | -0.17 | -89.9% | 685 |
| Moving average (5d) | -94.2% | -0.86 | -96.7% | 328 |
| Buy and hold | +186.3% | 0.74 | -76.6% | 1 |

Directional accuracy near 50% plus turnover costs makes every forecast-driven strategy lose to buy-and-hold —
the expected consequence of the benchmark's "no edge" finding.
![Cost-aware equity curves](docs/equity_curve.png)

### Monitoring and observability

- `POST /predict` appends one JSONL audit record (request id, model id/version, input length, input sha256,
  prediction, direction) to `logs/predictions.jsonl` (raw inputs only when `audit.log_inputs: true`).
- `/monitor/report` and `btc-forecast monitor` return PSI (10 quantile bins) and a KS test of recent 1-day log
  returns against the reference window; levels: ok < 0.10, warn < 0.25, alert >= 0.25.
- Prometheus metrics: `http_requests_total`, `http_request_duration_seconds`, `predictions_total`,
  `predicted_log_return`, `input_drift_psi`, `drift_alert`, `model_champion_info`.
- Grafana dashboard `BTC Forecast MLOps` is provisioned automatically in Compose.

### Docker Compose stack

```bash
cd deploy
cp .env.example .env      # set GRAFANA_ADMIN_PASSWORD (and optionally BTC_FORECAST_API_KEY)
docker compose up --build api prometheus grafana
# API: http://localhost:8000  Prometheus: http://localhost:9090  Grafana: http://localhost:3000
docker compose --profile ops up -d scheduler    # periodic retraining every 24h
```

The `api` image is slim (core + service). If an LSTM model is ever promoted, rebuild with
`WITH_TF=1` (`docker build -f deploy/Dockerfile --target api --build-arg WITH_TF=1 .`); the manifest records
`requires: ["tensorflow"]` so `/ready` explains what is missing instead of failing silently.

### Experiment tracking (MLflow) and DVC

```bash
btc-forecast train                      # logs runs/metrics/artifacts to sqlite:///mlflow.db + mlruns/
mlflow ui --backend-store-uri sqlite:///mlflow.db
dvc repro                               # re-run benchmark/backtest/monitor stages (btc-forecast CLI)
```

MLflow logging is optional: if `mlflow` is not installed or `tracking.enabled` is false, training logs a warning
and continues. DVC uses the committed snapshot (`data/btc_usd_daily.csv`) so fresh clones stay fully offline.
DVC stage outputs go to untracked `reports/` paths, and `params.yaml` overrides the matching keys from
`configs/default.yaml` (env vars still win), so editing a param invalidates the stage and changes the result.

### Configuration

`configs/default.yaml` holds all defaults; any key can be overridden by environment variables prefixed
`BTC_FORECAST_` with `__` nesting (`BTC_FORECAST_BACKTEST__COST_BPS=15`). `BTC_FORECAST_CONFIG` points to a
different YAML file. When the default config path is used, `params.yaml` (DVC) is merged over
`configs/default.yaml` and env vars override both.

| Section | Key defaults |
|---|---|
| `data` | `source: snapshot`, `lookback: 60`, `download_start: "2015-01-01"` |
| `training` | `seeds: 5`, `epochs: 30`, `units: 32`, `batch_size: 64`, `patience: 5`, `n_folds: 5`, `initial_train_frac: 0.6`, `val_frac: 0.1`, `use_lstm: true`, `candidate_models: ["ridge", "lstm"]` |
| `backtest` | `cost_bps: 10`, `slippage_bps: 5`, `threshold: 0.0`, `long_only: false` |
| `monitoring` | `reference_days: 252`, `current_days: 252`, `min_samples: 30`, `psi_bins: 10`, `psi_warn: 0.10`, `psi_alert: 0.25` |
| `service` | `host: "0.0.0.0"`, `port: 8000`, `reload_seconds: 5` |
| `audit` | `log_inputs: false`, `path: "logs/predictions.jsonl"` |
| `tracking` | `enabled: true`, `tracking_uri: "sqlite:///mlflow.db"`, `experiment: "btc-forecast"` |
| `registry` | `max_rmse_ratio: 0.98`, `dm_alpha: 0.05` |
| `logging` | `level: "INFO"`, `json_logs: true` |
| `paths` | `data`, `results_dir`, `reports_dir`, `docs_dir`, `artifacts_dir`, `logs_dir` |

## Project layout

```
btc_forecast/   data.py, models.py, metrics.py, benchmark.py, plots.py (research core)
                config.py, logging_utils.py, artifacts.py, registry.py, tracking.py
                backtest.py, monitor.py, training.py, scheduler.py, cli.py
                service/ (schemas.py, state.py, api.py)
configs/        default.yaml
deploy/         Dockerfile, docker-compose.yml, prometheus/, grafana/, .env.example
data/           btc_usd_daily.csv (committed snapshot)
results/        btc.json, btc.md (benchmark outputs)
docs/           figures, architecture.md, OPERATIONS.md
tests/          pytest suite on synthetic random walks and AR(1) data (no internet needed)
dvc.yaml        DVC stages: benchmark, backtest, monitor
params.yaml     DVC params
legacy/         original notebook, kept for reference
```

## Testing and CI

`pytest -q` runs the offline test suite (no internet, no Docker): research core, config, logging, artifacts,
registry/gate, tracking (skipped without MLflow), backtest, monitor, training pipeline, service, CLI, deployment
assets, DVC config and workflows. `ruff check .` enforces lint. CI runs lint, tests on Python 3.11/3.12
(TensorFlow on 3.12), a CLI smoke test on the committed snapshot, a Docker build + container endpoint smoke test,
and `dvc stage list`. A weekly `Scheduled Retrain` workflow runs the training pipeline and uploads reports.

## Limitations

- **One asset, one period** (BTC-USD, 2015-2024). Results say nothing about other assets or regimes.
- **Only past returns as inputs.** No volume, on-chain, macro or sentiment features were tried.
- **Small, untuned LSTM** (32 units, no hyperparameter search), chosen to keep CPU runtime low. A bigger or tuned
  model might differ, though with ~0 predictable signal in daily returns there is little to find.
- **No live trading, order execution or custody integration.** The backtest is research-only; directional
  accuracy near 50% means there is no tradable edge even before the configured costs.
- **Multi-day forecasting is not evaluated.** Recursive multi-step forecasts compound error and are not reported.
- **Single static API key** (no OAuth/multi-tenancy); `/metrics` is unauthenticated for internal scraping.
- **MLflow and DVC use local file backends** (SQLite + local `mlruns/`, committed data snapshot); there is no
  shared remote configured.
- **Container assets are validated by CI** (build, endpoint smoke, compose config) rather than a local Docker
  daemon in this development environment; Grafana/Prometheus dashboards are validated as static JSON/YAML.
- Test folds are ~284 days each, so per-fold differences of ±1% in RMSE are within noise.

## License

MIT, see [LICENSE](LICENSE).
