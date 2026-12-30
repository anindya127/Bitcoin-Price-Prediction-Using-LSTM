# Design: Industrial MLOps Platform for BTC Next-Day Return Forecasting

Date: 2026-12-29
Status: Proposed (awaiting approval)
Upstream: https://github.com/anindya127/Bitcoin-Price-Prediction-Using-LSTM

## Intent and why

The upstream repository is a small, honest research benchmark: a Keras LSTM vs. naive / drift / moving-average /
ridge baselines on next-day BTC-USD log returns, evaluated with a walk-forward split on a committed daily snapshot.
Its conclusion is that nothing beats "tomorrow = today" (pooled RMSE ratio 0.999, direction ~50%). It is not a
system: there is no config, no model artifacts, no serving, no monitoring, no retraining, no deployment.

The request is to upgrade this into a **full industrial-use (MLOps) platform** and submit it back upstream as a
pull request. "Industrial" here means the complete operational lifecycle around the forecast:

- configuration and reproducible runs,
- experiment tracking (MLflow) and data/pipeline versioning (DVC),
- versioned model artifacts with a manifest and a promotion gate,
- train / predict / backtest / serve / monitor / retrain commands,
- a FastAPI inference service with authentication, metrics and audit logging,
- drift and performance monitoring exported to Prometheus and rendered in Grafana,
- scheduled retraining, Docker packaging, tests, CI and an operations runbook.

The benchmark's scientific honesty is preserved as a first-class constraint: the promotion gate only promotes a
model that statistically beats naive, so with today's data the service serves the naive model by design and reports
the rejection reason instead of pretending the LSTM has an edge.

## Goals

1. One configuration system (`configs/default.yaml` + `BTC_FORECAST_*` env overrides) shared by CLI, service,
   training, monitoring and DVC stages.
2. Reproducible training + evaluation with versioned, inspectable artifacts (manifest with data hash, git sha,
   config, scaler parameters, metrics, per-fold results, library versions).
3. Promotion gate: an artifact becomes champion only if walk-forward pooled RMSE ratio vs. naive is <= threshold
   (default 0.98) and the Diebold-Mariano test p-value vs. naive is < 0.05; otherwise the naive model stays
   champion and the rejection reason is recorded.
4. Backtest with transaction costs, slippage and position sizing (long/short/flat), producing equity curve, Sharpe,
   max drawdown, turnover, hit rate; compared against buy-and-hold.
5. FastAPI service: `/health`, `/ready`, `/model/info`, `/predict`, `/monitor/report`, `/metrics` (Prometheus);
   optional static API key; structured JSON logs; prediction audit log.
6. Monitoring: input drift (PSI + KS) against a reference window, prediction statistics, rolling model error vs.
   naive when labels are available; latest report exposed via API, CLI and Prometheus gauges.
7. Experiment tracking with MLflow (local SQLite backend + `mlruns/` artifacts, no server required) and pipeline
   reproducibility with DVC (`dvc.yaml`, `params.yaml`).
8. Scheduled retraining: `retrain` command (train -> evaluate -> track -> gate -> promote/reject), a container
   scheduler loop, and a GitHub Actions cron workflow.
9. Docker: multi-stage `Dockerfile` (non-root, healthcheck) and `docker-compose.yml` running api + scheduler +
   Prometheus + provisioned Grafana dashboard.
10. Quality: pytest suite covering every new module (offline, synthetic data), ruff lint, CI matrix
    (3.11 / 3.12), Docker smoke job, and an updated README plus `docs/OPERATIONS.md` runbook and
    `docs/architecture.md`.

## Non-goals

- No live trading, order execution, exchange keys or custody integration.
- No multi-asset support, no new data sources beyond the existing snapshot / optional yfinance download.
- No hyperparameter tuning or claims of predictive edge; the benchmark conclusion stands.
- No Kubernetes manifests, cloud-specific IaC, or managed MLflow deployment.
- No streaming/websocket ingestion, no multi-tenant auth/OAuth (single static API key is enough).
- No changes to existing results (`results/btc.json`, `results/btc.md`, figures) or to the legacy notebook.

## Anti-goals (failure conditions)

- Serving a model as champion without passing the statistical gate.
- Any data leakage (scaler fitted on test, target in features, shuffling across time).
- Making the repo/CI depend on network access, Docker, or paid infrastructure for its tests.
- Breaking the existing CLI (`python -m btc_forecast run --no-lstm ...`) or existing test suite.
- Bloated required dependencies: heavy stacks (TensorFlow, MLflow, DVC) stay optional extras and degrade gracefully.

## Constraints

- Upstream is a public repo the user does not own: delivery is a fork + pull request from the user's GitHub account;
  a `gh auth login` device flow with the user is required at submission time.
- Local dev machine: Windows, Python 3.14.9 (verifying core/service), Python 3.12 installable via winget (for
  TensorFlow/MLflow). Docker is NOT installed locally; container artifacts are validated in CI.
- Package targets Python >= 3.10; CI tests 3.11 and 3.12 (existing workflow).
- Tests must not need internet; all new tests use synthetic data (random walk / AR(1)) or small fixtures.
- Existing modules (`data.py`, `models.py`, `metrics.py`, `benchmark.py`, `plots.py`) stay importable with the same
  public behavior; new functionality is additive.

## Approaches considered

1. **In-place production upgrade** — extend the existing package with config/artifacts/service/monitoring, no
   experiment tracker or data versioning. Lowest risk, smallest deps, but not MLOps-grade: no tracking, no
   reproducibility pipeline, no dashboard.
2. **Layered service repo** — split library / service / pipelines / deploy into separate trees, with FastAPI and
   Docker but no MLflow/DVC/Grafana. Cleaner dependency boundaries, still misses the tracking/observability
   platform layer.
3. **Full MLOps platform (chosen)** — option 2 plus MLflow tracking, DVC pipeline, Prometheus + Grafana,
   scheduled retraining and a promotion gate. Larger PR and heavier optional dependencies, mitigated by keeping
   heavy pieces behind extras (`mlops`, `tf`, `service`, `dev`), local-file backends (SQLite MLflow, local DVC
   pipeline), and offline-capable tests. Chosen by the user.

## How (decided)

### Package layout (additive)

```
btc_forecast/
  config.py         pydantic-settings Settings loaded from YAML + BTC_FORECAST_* env
  logging_utils.py  JSON structured logging (stdlib only)
  artifacts.py      ArtifactStore: save/load model + manifest.json, sha256 hashing, tamper check
  registry.py       Pointer registry (current champion), promotion gate, atomic writes
  tracking.py       MLflow adapter (optional import; sqlite:///mlflow.db + mlruns/)
  backtest.py       cost-aware strategy backtest + equity curve + risk metrics
  monitor.py        PSI/KS drift, prediction stats, rolling error vs naive, report builder
  service/
    __init__.py
    schemas.py      pydantic request/response models
    state.py        champion loading, rolling input buffer, audit writer
    api.py          create_app() FastAPI app, middleware, endpoints, /metrics
  scheduler.py      retrain loop (injectable clock/sleep) + retrain pipeline wiring
  cli.py            existing `run` + new `train`, `promote`, `predict`, `backtest`, `monitor`,
                    `serve`, `retrain`, `retrain-loop`
configs/default.yaml
params.yaml          DVC params
dvc.yaml             DVC stages: benchmark, backtest, monitor (data snapshot stays committed in git)
deploy/
  Dockerfile         multi-stage; targets `api` (core+service) and `ops` (adds mlops+dvc, optional TF arg)
  docker-compose.yml api, scheduler (profile ops), prometheus, grafana
  prometheus/prometheus.yml
  grafana/provisioning/datasources/prometheus.yml
  grafana/provisioning/dashboards/dashboards.yml
  grafana/dashboards/btc_forecast.json
  .env.example
docs/
  architecture.md    component diagram (mermaid) + data flow
  OPERATIONS.md      runbook: train, promote, rollback, serve, retrain, alerts, troubleshooting
  superpowers/specs/2026-12-29-mlops-platform-design.md  (this document)
.github/workflows/
  ci.yml             updated: lint, tests (3.11/3.12), CLI smoke, docker build+health smoke, dvc validate
  retrain.yml        schedule (weekly cron) + workflow_dispatch: retrain, upload reports/artifacts
```

### Key decisions

- **Model artifact format**: directory `artifacts/<model_slug>/<version>/` containing `model.joblib` (or
  `model.keras` for LSTM when TensorFlow is available) and `manifest.json`. Version string is
  `<slug>-<YYYYMMDDTHHMMSSZ>-<sha256(data)[:8]>`. `manifest.json` stores: schema_version, model name/slug/version,
  created_at UTC, git_sha (if in a git checkout), resolved config snapshot, lookback, feature spec
  (`log_return`), data fingerprint (path, sha256, rows, start, end), scaler params where applicable, pooled and
  per-fold metrics (RMSE/MAE USD and return, directional accuracy, RMSE ratio vs naive, DM stat/p), baseline
  (naive) metrics, seed/determinism, library versions, and `artifact_sha256` over the model file + manifest core.
  Loading verifies the hash and raises on mismatch.
- **Registry**: `artifacts/registry.json` holds `current` (champion pointer) and a `history` of decisions
  (candidate, metrics, decision, reason, timestamp). Writes are atomic (temp file + `os.replace`). Rollback is
  switching `current` to a previous entry via `btc-forecast promote --rollback <version>`.
- **Default champion**: the naive model is always a valid champion (served in-process, no artifact needed) so the
  service is ready out of the box; the promotion gate only replaces it with a model that beats it statistically.
- **Promotion gate**: `promote` requires (a) candidate pooled RMSE ratio vs naive <= `max_rmse_ratio` (0.98) and
  (b) DM p-value < 0.05 with negative statistic (candidate better). Given current data the gate rejects the LSTM
  with an explicit reason, which is recorded in the registry history and in the MLflow run tags. Every non-naive
  model class is gate-eligible; the candidate for the gate is one pre-declared representative run (LSTM: seed 0
  from config; deterministic models are their single run). Best-of-seeds selection is forbidden (it is test-set
  selection). Seed variability (mean/std over configured seeds) is recorded in the manifest, but the gate reads
  the declared candidate's pooled metrics. If several candidates pass, the lowest pooled RMSE wins.
- **Served artifact = full-history refit**: `train`/`retrain` first scores a candidate with the walk-forward
  protocol (gate metrics), then refits the same model class/config/seed on the entire series and serializes that
  refit as the serving artifact. The manifest separates `evaluation` (walk-forward OOF metrics, what the gate
  reads) from `training` (full-history refit: rows, date range, data sha256) so the numbers are never
  misattributed.
- **Artifact persistence**: `artifacts/`, `reports/`, `logs/`, `mlflow.db` and `mlruns/` are gitignored; no model
  binaries are committed to the PR. Compose mounts a named `artifacts` volume into `api` and `scheduler`, and the
  API polls the registry file mtime (`registry.reload_seconds`, default 5) and swaps the champion without a
  restart. The retrain workflow uploads reports/artifacts as workflow artifacts instead of committing them.
- **Serving backend availability**: an LSTM manifest records `requires: ["tensorflow"]`. `/model/info` exposes
  it; when the champion needs a backend that cannot be imported in the running image, `/ready` returns 503 with
  `reason: backend_unavailable` (never a silent wrong answer). Ops rebuild the api image with
  `--build-arg WITH_TF=1` once an LSTM champion is actually promoted; today none passes the gate.
- **Retrain data source**: config `data.source` is `snapshot` (default; deterministic, offline) or `download`
  (yfinance, records the new data sha256 and date range in the manifest). `retrain-loop` and `retrain.yml` honor
  the config; the runbook states that snapshot retrains reproduce identical results and are promotion no-ops.
- **Backtest default**: `backtest` evaluates the benchmark's walk-forward out-of-sample predictions for all
  models (`--model` filter), not the flat naive champion. It writes per-model risk/turnover metrics JSON and an
  equity-curve figure, with the champion (if any artifact exists) flagged.
- **Backtest accounting**: position at close t from the forecast for t -> t+1; `pnl_t = pos_t * r_{t+1} -
  |pos_t - pos_{t-1}| * (cost_bps + slippage_bps) / 1e4`; one-day lag guaranteed (no lookahead). Position is
  sign(predicted return) when |pred| > threshold, else flat; long/short or long-only per config.
- **MLflow tracking**: experiment `btc-forecast`; one run per (model, seed) with params, pooled + per-fold
  metrics, figures, `results.json`, manifest artifact, and tags incl. gate decision. SQLite backend
  (`sqlite:///mlflow.db`) + `mlruns/` artifacts, both gitignored. If MLflow is not installed or disabled in
  config, training logs a warning and continues (tracking never blocks training). Tests use a temp store and skip
  when MLflow is absent.
- **DVC**: `dvc init` + `params.yaml` + `dvc.yaml` stages (`benchmark`, `backtest`, `monitor`) for local
  reproducibility (`dvc repro`). The committed CSV snapshot stays tracked in git to preserve the repo's
  out-of-the-box offline guarantee (CI and fresh clones work without a DVC remote); a local-filesystem DVC remote
  is documented as the place to push dataset versions for larger data later.
- **Service**: FastAPI app factory `create_app(settings=None)`; champion loaded in lifespan (artifact if present,
  otherwise naive). `/predict` accepts either `returns` (>= lookback floats, last lookback used) or `closes`
  (positive floats, >= lookback+1, converted to log returns); returns predicted log return, implied next price
  when closes were given, direction, model id/version, and `served_by` (`champion` or `naive-fallback`). Invalid
  or non-finite input -> 422. Optional API key: if `BTC_FORECAST_API_KEY` is set, all endpoints except `/health`
  and `/metrics` require `X-API-Key` (constant-time compare). `/ready` 503 until the model is loaded.
- **Monitoring**: reference = training-tail returns from the snapshot (first `reference_days` of the training part
  or full training part per config); current = last `current_days` (default 252) of observed/recent returns. PSI
  over 10 quantile bins with epsilon smoothing; KS 2-sample stat + p-value (scipy, already a transitive dep of
  scikit-learn). Levels: ok < 0.10, warn 0.10-0.25, alert > 0.25 (configurable). Drift report JSON includes
  windows, PSI, KS, mean/std shifts, prediction stats, and error-vs-naive when labels exist. Service keeps a
  bounded rolling buffer of submitted return values (in memory) and returns 409 from `/monitor/report` until
  `min_samples` (30) are available. Reports are written to `reports/monitor_<UTC>.json`.
- **Prometheus metrics**: `http_requests_total{method,path,status}`, `http_request_duration_seconds` histogram,
  `predictions_total{model,direction}`, `predicted_log_return` gauge, `input_drift_psi` gauge,
  `drift_level{gauge labels}` info gauge, `model_champion_info` info metric (version, created). `/metrics`
  unauthenticated (internal scrape network), documented in the runbook.
- **Structured logging**: stdlib logging with a JSON formatter (ts UTC, level, logger, message, request_id, and
  extra fields); uvicorn access logs routed through the same formatter. Prediction audit log is JSONL
  (`logs/predictions.jsonl`): request_id, ts, model id/version, input length, input sha256, output, direction,
  latency_ms; raw inputs not logged unless `audit.log_inputs: true`.
- **Retraining**: `retrain` = load/download data -> run benchmark with configured models -> save candidate
  artifacts -> MLflow tracking -> promotion gate -> update registry -> write `reports/retrain_<UTC>.json`.
  `retrain-loop` runs it on an interval (default 24h) with an injectable clock for tests. Compose service
  `scheduler` (profile `ops`) runs `retrain-loop`; GitHub Actions `retrain.yml` runs it weekly via cron and on
  demand, uploading reports as workflow artifacts.
- **Docker**: `python:3.12-slim`; builder stage installs into a venv; runtime stage copies venv, non-root user
  (uid 10001), `HEALTHCHECK` hitting `/health`, `uvicorn btc_forecast.service.api:app --host 0.0.0.0 --port 8000`.
  Target `api` = core + service extras; target `ops` = + mlops/dvc and optional TensorFlow via build arg
  `WITH_TF=0/1`. Compose provisions Prometheus scrape config and Grafana datasource + dashboard JSON; Grafana
  admin password comes from env (`GRAFANA_ADMIN_PASSWORD`, documented in `.env.example`, no baked credential).
- **CI**: `ci.yml` gets jobs: `lint` (ruff), `test` (matrix 3.11 with `[dev,service,mlops]`, 3.12 with
  `[dev,service,mlops,tf]`), `pytest -q`, CLI smoke (`run --no-lstm`, `train --no-lstm`, `backtest`, `monitor`),
  `docker` job (build target api, run container, curl `/health` and `/predict`, `docker compose config`), and
  `dvc stage list` sanity. `retrain.yml` is schedule + workflow_dispatch.
- **Backward compatibility**: existing `btc-forecast run` and all flags unchanged; existing `tests/` untouched and
  passing; new commands live alongside.

## What is left to the builder

- Exact pydantic-settings model field names and YAML structure (must cover the values named above).
- Choice of MLflow pyfunc wrapper vs. artifact-only logging, as long as runs, metrics, artifacts, tags and the gate
  decision are recorded offline in SQLite.
- Exact Grafana panel layout/JSON, Prometheus scrape interval, compose healthcheck timings.
- Details of DVC stage commands/params and `params.yaml` shape.
- Concrete test fixtures and synthetic series for the new tests.
- README/architecture/runbook wording.

## Environment notes (verified during design)

- Dev machine: Windows, `E:\WORK\Bitcoin-Price-Prediction-Using-LSTM`, git 2.56, Python 3.14.9 (no pip module;
  `ensurepip` present, pip 26.2.2). Python 3.12.10 and 3.11.9 are installable via winget.
- Docker is not installed locally; container/Grafana artifacts will be validated by CI (and static JSON/YAML
  validation locally).
- PyPI is reachable (HTTP 200 for fastapi index).
- No GitHub CLI or credentials on the machine; submission requires `gh auth login` (device flow) with the user.
