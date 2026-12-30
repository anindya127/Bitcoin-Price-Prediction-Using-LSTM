# MLOps Platform Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `btc_forecast` into an industrial MLOps platform (config, artifacts + promotion gate, MLflow tracking, DVC pipeline, cost-aware backtest, drift monitoring, FastAPI service, Prometheus/Grafana, scheduled retraining, Docker, CI, docs) and deliver it as a PR to the upstream repo.

**Architecture:** Additive evolution of the existing `btc_forecast` package. New modules (`config`, `logging_utils`, `artifacts`, `registry`, `tracking`, `backtest`, `monitor`, `training`, `scheduler`, `service/`) sit beside the untouched research modules (`data`, `models`, `metrics`, `benchmark`, `plots`). Config is YAML + `BTC_FORECAST_*` env; champion artifacts live in a gitignored `artifacts/` store with a JSON registry and statistical promotion gate (naive is the default champion); heavy deps (MLflow, DVC, TensorFlow) are optional extras.

**Tech Stack:** Python 3.10+ (CI 3.11/3.12), numpy/pandas/scikit-learn, pydantic-settings + PyYAML, FastAPI + uvicorn + prometheus-client, MLflow (SQLite backend), DVC, pytest, ruff, Docker/compose, Grafana/Prometheus.

**Spec:** `docs/superpowers/specs/2026-12-29-mlops-platform-design.md`

## Global Constraints

- Python >= 3.10; CI matrix 3.11 / 3.12. Tests must not require network or Docker; synthetic data only (`random_walk_df`, `ar1_df` fixtures).
- Existing CLI `python -m btc_forecast run` and all existing `tests/` stay green and unchanged in behavior.
- Heavy dependencies live in optional extras: `service`, `mlops`, `tf`, `download`, `dev`. Core deps stay numpy/pandas/scikit-learn/matplotlib.
- Never commit binaries or runtime output: `artifacts/`, `reports/`, `logs/`, `mlruns/`, `mlflow.db`, `.venv/` are gitignored.
- Gate thresholds: pooled RMSE ratio vs naive <= 0.98 AND Diebold-Mariano p < 0.05 AND DM stat < 0. Naive stays champion unless beaten.
- Config: YAML file (`configs/default.yaml`) overridden by env vars prefixed `BTC_FORECAST_` with `__` nesting (`BTC_FORECAST_BACKTEST__COST_BPS`). YAML path override: `BTC_FORECAST_CONFIG`.
- Loadback/feature contract: model input is a 1-D array of the last `lookback` daily log returns; `predict(X)` returns next-day log return(s).
- Go-to gate: `evaluate_gate(pooled, max_rmse_ratio, dm_alpha) -> GateDecision`.
- Every script/command must run on Windows (git-bash) and Linux.

## Review Focus

- **Malformed API input** (`closes` with zero/negative/non-finite values, wrong length, both or neither of `returns`/`closes`) must return 422 with a clear message, never 500. Tested in Task 9.
- **Corrupt/partial registry JSON** (truncated write, junk file) must raise a clear `RegistryCorruptError`, and atomic writes must never leave `.tmp` files or invalid JSON behind. Tested in Tasks 4 and 13 (reload path).
- **Model lookback mismatch**: a champion artifact trained with a different `lookback` than the running config must make `/ready` report `lookback_mismatch`, not crash inside numpy predict. Tested in Task 9.
- **Duplicate / idempotent promotion**: recording the same candidate twice keeps a valid registry and a single champion; rollback still works. Tested in Task 4.
- **Degenerate market data** (flat prices / zero-variance returns): backtest metrics stay finite (Sharpe 0.0, drawdown 0.0, costs still charged) and monitoring PSI stays finite. Tested in Tasks 6 and 7.

## Execution prerequisites (run once before Task 1)

```bash
winget install --id Python.Python.3.12 --exact --silent --accept-package-agreements --accept-source-agreements
PY="/c/Users/Administrator/AppData/Local/Programs/Python/Python312/python.exe"
cd /e/WORK/Bitcoin-Price-Prediction-Using-LSTM
"$PY" -m venv .venv
source .venv/Scripts/activate
python -m ensurepip -U
python -m pip install -U pip
python -m pip install -e ".[dev,service]"
python -m pip install pytest ruff
```

If winget installs elsewhere, locate `python.exe` under `~/AppData/Local/Programs/Python/Python312/`. Install `mlops` (`pip install -e ".[mlops]"`) before Task 5 and `tf` (`pip install -e ".[tf]"`) only if you want local LSTM runs; tests skip cleanly when those packages are absent. Docker is not installed locally — Task 12 assets are verified by static tests and CI.

---

### Task 1: Dependencies, ruff config, and config layer

**Files:**
- Modify: `pyproject.toml`
- Create: `configs/default.yaml`, `btc_forecast/config.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `load_settings(config_path: str | Path | None = None) -> Settings`; nested models `DataConfig`, `TrainingConfig`, `BacktestConfig`, `MonitoringConfig`, `ServiceConfig`, `AuditConfig`, `TrackingConfig`, `RegistryConfig`, `LoggingConfig`, `PathsConfig`.

- [ ] **Step 1: Update `pyproject.toml`** — dependencies stay `numpy>=1.26, pandas>=2.0, scikit-learn>=1.4, matplotlib>=3.8` plus `pydantic-settings>=2.2`, `PyYAML>=6.0`; optional-dependencies: `service = ["fastapi>=0.111", "uvicorn>=0.30", "prometheus-client>=0.20", "httpx>=0.27"]`, `mlops = ["mlflow>=2.14", "dvc>=3.50"]`, `tf = ["tensorflow-cpu>=2.16"]`, `download = ["yfinance>=0.2"]`, `dev = ["pytest>=8", "ruff>=0.5"]`. Add:
  ```toml
  [tool.ruff]
  line-length = 120
  target-version = "py310"
  [tool.ruff.lint]
  select = ["E", "F", "I"]
  ```
- [ ] **Step 2: Write failing tests** `tests/test_config.py`:
  ```python
  import pytest
  from pydantic import ValidationError
  from btc_forecast.config import load_settings


  def test_defaults(monkeypatch, tmp_path):
      monkeypatch.chdir(tmp_path)  # no configs/default.yaml here
      monkeypatch.delenv("BTC_FORECAST_CONFIG", raising=False)
      s = load_settings()
      assert s.data.source == "snapshot" and s.data.lookback == 60
      assert s.training.seeds == 5 and s.training.use_lstm is True
      assert s.training.candidate_models == ["ridge", "lstm"]
      assert s.backtest.cost_bps == 10.0 and s.backtest.slippage_bps == 5.0
      assert s.monitoring.psi_warn == 0.10 and s.monitoring.psi_alert == 0.25
      assert s.registry.max_rmse_ratio == 0.98 and s.registry.dm_alpha == 0.05
      assert s.paths.data == "data/btc_usd_daily.csv" and s.paths.artifacts_dir == "artifacts"
      assert s.tracking.enabled is True and s.tracking.experiment == "btc-forecast"
      assert s.service.port == 8000 and s.audit.path == "logs/predictions.jsonl"


  def test_yaml_then_env_precedence(monkeypatch, tmp_path):
      cfg = tmp_path / "c.yaml"
      cfg.write_text("registry:\n  max_rmse_ratio: 0.9\nbacktest:\n  cost_bps: 25\n")
      monkeypatch.setenv("BTC_FORECAST_CONFIG", str(cfg))
      monkeypatch.setenv("BTC_FORECAST_BACKTEST__COST_BPS", "42")
      s = load_settings()
      assert s.registry.max_rmse_ratio == 0.9
      assert s.backtest.cost_bps == 42.0
      assert s.data.lookback == 60


  def test_validation_rejects_bad_lookback(monkeypatch):
      monkeypatch.setenv("BTC_FORECAST_DATA__LOOKBACK", "1")
      with pytest.raises(ValidationError):
          load_settings()
  ```
- [ ] **Step 3: Run** `pytest tests/test_config.py -v` — expect `ModuleNotFoundError: btc_forecast.config`.
- [ ] **Step 4: Create `configs/default.yaml`** mirroring every default above (data, training, backtest, monitoring, service, audit, tracking, registry, logging, paths).
- [ ] **Step 5: Implement `btc_forecast/config.py`** — each section is a `BaseSettings` with `model_config = SettingsConfigDict(extra="ignore")`; bounds via `Field`: `lookback ge=2`, `seeds ge=1`, `epochs ge=1`, `initial_train_frac gt=0.1 lt=1.0`, `psi_bins ge=2`, `cost_bps ge=0`. `Settings(BaseSettings)` with `SettingsConfigDict(env_prefix="BTC_FORECAST_", env_nested_delimiter="__", extra="ignore")`, sections as `Field(default_factory=...)`, and `settings_customise_sources` returning `(init_settings, env_settings, dotenv_settings, yaml_file_settings, file_secret_settings)` where `yaml_file_settings` reads `os.environ.get("BTC_FORECAST_CONFIG", "configs/default.yaml")` (missing file → `{}`). `load_settings(config_path=None)`: if `config_path` is given, temporarily set `os.environ["BTC_FORECAST_CONFIG"]` to the absolute path, instantiate `Settings()`, and restore the previous env value in a `finally` block (no env leak between calls/tests); if `None`, just return `Settings()`. `TrainingConfig.candidate_models` default is `["ridge", "lstm"]` via `Field(default_factory=lambda: ["ridge", "lstm"])`.
- [ ] **Step 6: Run** `pytest tests/test_config.py -v` — expect 3 PASS.
- [ ] **Step 7: Commit**: `git add pyproject.toml configs/default.yaml btc_forecast/config.py tests/test_config.py && git commit -m "add config layer and project extras"`

---

### Task 2: Structured JSON logging

**Files:**
- Create: `btc_forecast/logging_utils.py`, `tests/test_logging_utils.py`

**Interfaces:**
- Produces: `configure_logging(level: str = "INFO", json_logs: bool = True) -> None`; `JsonFormatter(logging.Formatter)`; `get_logger(name: str) -> logging.Logger`.

- [ ] **Step 1: Write failing test** `tests/test_logging_utils.py`:
  ```python
  import io
  import json
  import logging
  from btc_forecast.logging_utils import JsonFormatter, configure_logging, get_logger


  def test_json_formatter_includes_extra_fields():
      stream = io.StringIO()
      handler = logging.StreamHandler(stream)
      handler.setFormatter(JsonFormatter())
      log = logging.getLogger("btc_forecast.test_json")
      log.handlers[:] = [handler]
      log.setLevel(logging.INFO)
      log.info("hello", extra={"request_id": "abc123", "n": 3})
      rec = json.loads(stream.getvalue().strip())
      assert rec["level"] == "INFO" and rec["logger"] == "btc_forecast.test_json"
      assert rec["message"] == "hello" and rec["request_id"] == "abc123" and rec["n"] == 3
      assert "ts" in rec


  def test_configure_logging_plain_text():
      configure_logging(level="INFO", json_logs=False)
      log = get_logger("btc_forecast.test_plain")
      assert log.isEnabledFor(logging.INFO)
      handler = logging.getLogger().handlers[0]
      assert not isinstance(handler.formatter, JsonFormatter)
  ```
- [ ] **Step 2: Run** `pytest tests/test_logging_utils.py -v` — expect import error.
- [ ] **Step 3: Implement `logging_utils.py`** — stdlib only. `JsonFormatter.format` builds `{"ts": UTC ISO-8601, "level", "logger", "message"}` plus any `record.__dict__` key not in the standard `LogRecord` field set, not starting with `_`, excluding `message/asctime/taskName`; adds `exc_info` (formatted) when `record.exc_info`. `configure_logging`: `logging.basicConfig(level=level.upper(), handlers=[logging.StreamHandler()], force=True)` and sets the formatter on the handler; idempotent.
- [ ] **Step 4: Run** tests — expect 2 PASS.
- [ ] **Step 5: Commit**: `git add btc_forecast/logging_utils.py tests/test_logging_utils.py && git commit -m "add structured json logging"`

---

### Task 3: Artifact store with manifest and integrity hashing

**Files:**
- Create: `btc_forecast/artifacts.py`, `tests/test_artifacts.py`

**Interfaces:**
- Consumes: `LSTMModel`, `RidgeLags` from `btc_forecast.models`; `build_dataset` from `btc_forecast.data`.
- Produces: exceptions `ArtifactError`, `ArtifactCorruptedError`, `BackendUnavailableError(backend)`; helpers `slugify(name) -> str`, `backend_available(name) -> bool`, `data_fingerprint(df) -> dict` (`sha256`, `rows`, `start`, `end`), `git_sha() -> str | None`, `model_requires(model) -> list[str]`, `make_version(slug, data_sha256, now=None) -> str`; class `ArtifactStore(root="artifacts")` with `save(model, *, model_name, data, evaluation, training, config, lookback, now=None) -> dict`, `load(slug, version)`, `manifest(slug, version) -> dict`, `path_for(slug, version) -> Path`, `versions(slug) -> list[str]`.

- [ ] **Step 1: Write failing tests** `tests/test_artifacts.py`:
  ```python
  import json
  from datetime import datetime, timezone
  import numpy as np
  import pytest
  from btc_forecast import artifacts
  from btc_forecast.artifacts import (ArtifactCorruptedError, ArtifactStore, BackendUnavailableError,
                                      data_fingerprint)
  from btc_forecast.data import build_dataset
  from btc_forecast.models import LSTMModel, RidgeLags

  EVAL = {"pooled": {"rmse_usd": 100.0, "mae_usd": 80.0, "dir_acc": 0.5,
                     "rmse_ratio_vs_naive": 0.99, "dm_stat": -0.2, "dm_p": 0.8},
          "folds": [], "seed": 0}

  def _save(store, df, now=datetime(2026, 1, 2, tzinfo=timezone.utc)):
      ds = build_dataset(df, 20)
      m = RidgeLags(1.0).fit(ds.X, ds.y)
      man = store.save(m, model_name=m.name, data=data_fingerprint(df), evaluation=EVAL,
                       training={"rows": len(ds.y), "start": "2020-01-02", "end": "2021-12-01"},
                       config={"lookback": 20}, lookback=20, now=now)
      return m, ds, man

  def test_save_load_roundtrip(tmp_path, random_walk_df):
      store = ArtifactStore(tmp_path / "artifacts")
      m, ds, man = _save(store, random_walk_df)
      fp = data_fingerprint(random_walk_df)
      assert man["version"] == f"ridge-lagged-returns-20260102T000000Z-{fp['sha256'][:8]}"
      assert man["schema_version"] == 1 and len(man["artifact_sha256"]) == 64
      assert man["requires"] == [] and man["feature_spec"] == "log_return"
      loaded = store.load(man["slug"], man["version"])
      assert np.allclose(loaded.predict(ds.X[:5]), m.predict(ds.X[:5]))
      assert store.versions("ridge-lagged-returns") == [man["version"]]

  def test_tamper_detected(tmp_path, random_walk_df):
      store = ArtifactStore(tmp_path / "artifacts")
      _, _, man = _save(store, random_walk_df)
      p = store.path_for(man["slug"], man["version"]) / man["artifact_file"]
      p.write_bytes(p.read_bytes() + b"x")
      with pytest.raises(ArtifactCorruptedError):
          store.load(man["slug"], man["version"])

  def test_missing_backend_raises(tmp_path, random_walk_df):
      store = ArtifactStore(tmp_path / "artifacts")
      _, _, man = _save(store, random_walk_df)
      mpath = store.path_for(man["slug"], man["version"]) / "manifest.json"
      meta = json.loads(mpath.read_text())
      meta["requires"] = ["tensorflow"]
      mpath.write_text(json.dumps(meta))
      monkeypatch = pytest.MonkeyPatch()
      monkeypatch.setattr(artifacts, "backend_available", lambda name: False)
      with pytest.raises(BackendUnavailableError) as exc:
          store.load(man["slug"], man["version"])
      assert exc.value.backend == "tensorflow"
      monkeypatch.undo()

  def test_model_requires_tensorflow_only_for_lstm():
      assert artifacts.model_requires(LSTMModel(units=4, epochs=1)) == ["tensorflow"]
      assert artifacts.model_requires(RidgeLags()) == []
  ```
- [ ] **Step 2: Run** `pytest tests/test_artifacts.py -v` — expect import error.
- [ ] **Step 3: Implement `artifacts.py`** — `slugify`: lowercase, runs of non-alphanumeric → `-`, strip `-` (`"LSTM (32 units)"` → `"lstm-32-units"`). `data_fingerprint`: sha256 over `df.to_csv().encode("utf-8")` (deterministic, no path dependence), rows, ISO date start/end from index. `make_version`: `f"{slug}-{now:%Y%m%dT%H%M%SZ}-{data_sha256[:8]}"` with `now = now or datetime.now(timezone.utc)`. `model_requires`: `["tensorflow"]` iff `isinstance(model, LSTMModel)` else `[]`. `save`: slug + version, dir `root/slug/version`; LSTM → `model.model_.save(dir/"model.keras")`, else `joblib.dump(model, dir/"model.joblib")`; build manifest dict with keys `schema_version, model_name, slug, version, created_at, lookback, feature_spec, requires, artifact_file, evaluation, training, config, git_sha, libraries (python/numpy versions)`; compute `artifact_sha256 = sha256(model_bytes + canonical_json(manifest_without_hash)).hexdigest()`; write manifest via temp + replace; return manifest. `load`: read manifest; if any `requires` backend unavailable raise `BackendUnavailableError(backend)`; recompute hash and compare, raise `ArtifactCorruptedError` on mismatch; keras path imports `keras` and `keras.models.load_model`; else `joblib.load`. `manifest` raises `FileNotFoundError` if absent. `git_sha`: `git rev-parse --short HEAD` via subprocess, `None` on any failure.
- [ ] **Step 4: Run** tests — expect 4 PASS.
- [ ] **Step 5: Commit**: `git add btc_forecast/artifacts.py tests/test_artifacts.py && git commit -m "add versioned artifact store with manifest hashing"`

---

### Task 4: Registry and statistical promotion gate

**Files:**
- Create: `btc_forecast/registry.py`, `tests/test_registry.py`

**Interfaces:**
- Produces: `DEFAULT_CHAMPION: dict`, `RegistryCorruptError(Exception)`, `GateDecision` dataclass (`promoted: bool`, `reasons: list[str]`, `rmse_ratio: float`, `dm_stat: float`, `dm_p: float`), `evaluate_gate(pooled: dict, *, max_rmse_ratio: float = 0.98, dm_alpha: float = 0.05) -> GateDecision`, `Registry(path="artifacts/registry.json")` with attribute `path: Path` and methods `.champion() -> dict`, `.history() -> list[dict]`, `.record_decision(*, candidate: dict, decision: GateDecision, metrics: dict) -> dict`, `.rollback(version: str | None = None) -> dict`, `.mtime() -> float`.

- [ ] **Step 1: Write failing tests** `tests/test_registry.py`:
  ```python
  import json, math
  import pytest
  from btc_forecast.registry import (DEFAULT_CHAMPION, GateDecision, Registry, RegistryCorruptError,
                                     evaluate_gate)

  def _pooled(ratio=0.999, stat=0.25, p=0.806, rmse=1438.0):
      return {"rmse_usd": rmse, "mae_usd": 951.0, "rmse_ratio_vs_naive": ratio, "dm_stat": stat, "dm_p": p}

  def test_gate_rejects_like_naive_candidate():
      d = evaluate_gate(_pooled())
      assert d.promoted is False and d.reasons and d.rmse_ratio == 0.999

  def test_gate_rejects_nan_metrics():
      d = evaluate_gate(_pooled(ratio=math.nan, stat=math.nan, p=math.nan))
      assert d.promoted is False

  def test_gate_promotes_clearly_better_candidate():
      d = evaluate_gate(_pooled(ratio=0.90, stat=-3.0, p=0.001), max_rmse_ratio=0.98, dm_alpha=0.05)
      assert d.promoted is True and d.reasons == []

  def test_missing_registry_returns_builtin_naive(tmp_path):
      reg = Registry(tmp_path / "artifacts" / "registry.json")
      assert reg.champion()["version"] == "builtin-naive"
      assert reg.champion() == DEFAULT_CHAMPION and reg.history() == []

  def test_record_rejection_and_promotion(tmp_path):
      reg = Registry(tmp_path / "artifacts" / "registry.json")
      cand = {"model_name": "Ridge (lagged returns)", "slug": "ridge-lagged-returns",
              "version": "ridge-lagged-returns-20260102T000000Z-abcd1234", "source": "artifact",
              "requires": [], "created_at": "2026-01-02T00:00:00Z"}
      reg.record_decision(candidate=cand, decision=evaluate_gate(_pooled()), metrics=_pooled())
      assert reg.champion()["version"] == "builtin-naive"
      assert reg.history()[-1]["promoted"] is False and reg.history()[-1]["reasons"]
      reg.record_decision(candidate=cand, decision=evaluate_gate(_pooled(ratio=0.9, stat=-3.0, p=0.001)),
                          metrics=_pooled(ratio=0.9, stat=-3.0, p=0.001))
      assert reg.champion()["version"] == cand["version"] and reg.champion()["slug"] == cand["slug"]
      assert "promoted_at" in reg.champion()
      assert not list((tmp_path / "artifacts").glob("*.tmp"))

  def test_duplicate_record_is_idempotent(tmp_path):
      reg = Registry(tmp_path / "artifacts" / "registry.json")
      cand = {"model_name": "M", "slug": "m", "version": "m-1", "source": "artifact", "requires": []}
      d = evaluate_gate(_pooled(ratio=0.9, stat=-3.0, p=0.001))
      reg.record_decision(candidate=cand, decision=d, metrics=_pooled())
      reg.record_decision(candidate=cand, decision=d, metrics=_pooled())
      reg.record_decision(candidate=cand, decision=d, metrics=_pooled())
      assert reg.champion()["version"] == "m-1"
      json.loads(reg.path.read_text())  # valid json

  def test_rollback(tmp_path):
      reg = Registry(tmp_path / "artifacts" / "registry.json")
      d = evaluate_gate(_pooled(ratio=0.9, stat=-3.0, p=0.001))
      a = {"model_name": "A", "slug": "a", "version": "a-1", "source": "artifact", "requires": []}
      b = {"model_name": "B", "slug": "b", "version": "b-1", "source": "artifact", "requires": []}
      reg.record_decision(candidate=a, decision=d, metrics={})
      reg.record_decision(candidate=b, decision=d, metrics={})
      assert reg.champion()["version"] == "b-1"
      reg.rollback()
      assert reg.champion()["version"] == "a-1"
      reg.rollback("builtin-naive")
      assert reg.champion()["version"] == "builtin-naive"

  def test_corrupt_registry_raises():
      import tempfile, pathlib
      p = pathlib.Path(tempfile.mkdtemp()) / "registry.json"
      p.write_text("{not json")
      with pytest.raises(RegistryCorruptError):
          Registry(p).champion()
  ```
- [ ] **Step 2: Run** `pytest tests/test_registry.py -v` — expect import error.
- [ ] **Step 3: Implement `registry.py`** — `DEFAULT_CHAMPION = {"model_name": "Naive (random walk)", "slug": "naive-random-walk", "version": "builtin-naive", "source": "builtin", "requires": [], "metrics": {}}`. `evaluate_gate`: NaN in ratio/stat/p → reject with "non-finite metrics"; ratio > max → reject; dm_p >= alpha → reject; dm_stat >= 0 → reject; else promote. `Registry` reads JSON `{"current": ..., "history": [...]}`; missing file → default; `json.JSONDecodeError` → `RegistryCorruptError`. `record_decision` appends `{"ts", "version", "slug", "model_name", "promoted", "reasons", "rmse_ratio", "dm_stat", "dm_p", "metrics"}`; if promoted and version differs from current, sets `current = {**candidate, "promoted_at": ts, "gate": {...}}`; if same version already current, keep (idempotent). Atomic write: `tmp = path.with_suffix(".json.tmp")`, write, `os.replace`, ensure parent dir exists. `rollback(version=None)`: `"builtin-naive"` → default; `None` → most recent earlier promoted version in history (excluding current); explicit version → matching promoted entry; else raise `ValueError`. `mtime()` → `path.stat().st_mtime` or `0.0`.
- [ ] **Step 4: Run** tests — expect 8 PASS.
- [ ] **Step 5: Commit**: `git add btc_forecast/registry.py tests/test_registry.py && git commit -m "add champion registry and statistical promotion gate"`

---

### Task 5: MLflow tracking adapter

**Files:**
- Create: `btc_forecast/tracking.py`, `tests/test_tracking.py`

**Interfaces:**
- Consumes: benchmark result dict (`config`, `runs`, `folds`).
- Produces: `tracking_available() -> bool`, `log_benchmark_result(result, *, experiment="btc-forecast", tracking_uri="sqlite:///mlflow.db", artifact_paths=()) -> dict[str, str]` (maps `"{model}|seed={seed}"` → child run id), `tag_run(run_id: str, tags: dict[str, str]) -> None`.

- [ ] **Step 1: Write failing test** `tests/test_tracking.py` (skip module if no mlflow):
  ```python
  import pytest
  from btc_forecast import benchmark, tracking

  pytestmark = pytest.mark.skipif(not tracking.tracking_available(), reason="mlflow not installed")

  def test_log_benchmark_result_offline_sqlite(tmp_path, random_walk_df):
      from mlflow.tracking import MlflowClient
      uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
      res = benchmark.run_benchmark(random_walk_df, use_lstm=False, lookback=20, n_folds=2)
      art = tmp_path / "btc.json"
      art.write_text("{}")
      ids = tracking.log_benchmark_result(res, experiment="exp-test", tracking_uri=uri, artifact_paths=[art])
      assert len(ids) == 4 and all(ids.values())
      client = MlflowClient(tracking_uri=uri)
      exp = client.get_experiment_by_name("exp-test")
      runs = client.search_runs([exp.experiment_id])
      assert len(runs) >= 5  # parent + child per (model, seed)
      key = next(iter(ids))
      child = client.get_run(ids[key])
      assert "pooled_rmse_usd" in child.data.metrics
      tracking.tag_run(ids[key], {"btc.promoted": "false", "btc.gate_reasons": "rmse_ratio 0.999 > 0.98"})
      assert client.get_run(ids[key]).data.tags["btc.promoted"] == "false"

  def test_missing_mlflow_degrades_gracefully(monkeypatch):
      monkeypatch.setattr(tracking, "tracking_available", lambda: False)
      assert tracking.log_benchmark_result({"runs": [], "config": {}}, tracking_uri="sqlite:///nope.db") == {}
  ```
- [ ] **Step 2: Run** `pytest tests/test_tracking.py -v` — expect import error (or skip if mlflow absent; still fails on import).
- [ ] **Step 3: Implement `tracking.py`** — lazy `import mlflow` inside functions; `tracking_available()` via `importlib.util.find_spec("mlflow") is not None`. If unavailable: `log_benchmark_result` logs a warning and returns `{}`. Otherwise: `mlflow.set_tracking_uri(uri)` (resolve relative `sqlite:///` to absolute path), `mlflow.set_experiment(experiment)`, start parent run (`run_name="benchmark"`), log config params as `cfg_<key>`, log pooled metrics of each model as `<slug>/pooled_<metric>` (skip NaN), log `artifact_paths`; then per run in `result["runs"]`: nested run `f"{slug}|seed={seed}"`, log params model/seed/deterministic + per-fold metrics `fold_{k}_{metric}` and pooled `pooled_<metric>`; collect ids. `tag_run`: `MlflowClient(tracking_uri=...).set_tag`. Return `{}` on any empty input. Resolve the module-level uri stored per call (builder may pass `_tracking_uri` through `tag_run` — default to `mlflow.get_tracking_uri()`).
- [ ] **Step 4: Run** tests (install mlflow first if needed: `pip install -e ".[mlops]"`). If mlflow cannot install on this machine's Python, record that and rely on CI; tests skip.
- [ ] **Step 5: Commit**: `git add btc_forecast/tracking.py tests/test_tracking.py && git commit -m "add mlflow tracking adapter (optional dependency)"`

---

### Task 6: Cost-aware backtest engine (+ benchmark OOF predictions)

**Files:**
- Modify: `btc_forecast/benchmark.py` (add `"_oof"` to result), `btc_forecast/plots.py` (add `plot_equity`)
- Create: `btc_forecast/backtest.py`, `tests/test_backtest.py`
- Modify: `tests/test_benchmark.py` (add OOF assertion — do NOT change existing assertions)

**Interfaces:**
- Consumes: `result["_oof"] = {"dates", "actual_ret", "preds": {model_name: {seed: np.ndarray}}}` from `benchmark.run_benchmark`; note `preds` values stay per-fold lists in the existing `preds` dict — `_oof["preds"]` holds **concatenated** arrays in fold order.
- Produces: `positions_from_forecasts(pred_ret, *, threshold=0.0, long_only=False) -> np.ndarray`; `backtest_strategy(actual_ret, pred_ret, *, cost_bps=10.0, slippage_bps=5.0, threshold=0.0, long_only=False) -> dict`; `run_backtest(result, *, cost_bps=10.0, slippage_bps=5.0, threshold=0.0, long_only=False, models=None) -> dict`; `plot_equity(curves: dict[str, np.ndarray], path: str) -> None`.

- [ ] **Step 1: Add `_oof` in `benchmark.run_benchmark`** — after the existing `all_idx = ...` line, include:
  ```python
  "_oof": {"dates": ds.dates[all_idx], "actual_ret": ds.y[all_idx],
           "preds": {m: {s: np.concatenate(f) for s, f in v.items()} for m, v in preds.items()}},
  ```
  and in `cli.py` `run`, pop `_oof` alongside `_plot` before JSON serialization (`res.pop("_oof", None)` after plotting). Add to `tests/test_benchmark.py`:
  ```python
  def test_benchmark_exposes_oof_predictions(random_walk_df):
      res = benchmark.run_benchmark(random_walk_df, use_lstm=False, lookback=20, n_folds=3)
      oof = res["_oof"]
      n = sum(f["n_test"] for f in res["folds"])
      assert len(oof["actual_ret"]) == n
      assert all(len(v[0]) == n for v in oof["preds"].values())
  ```
- [ ] **Step 2: Write failing tests** `tests/test_backtest.py`:
  ```python
  import math
  import numpy as np
  import pytest
  from btc_forecast import backtest, benchmark

  def test_positions_threshold_and_long_only():
      p = np.array([0.01, -0.02, 0.0, 0.001, -0.003])
      assert list(backtest.positions_from_forecasts(p, threshold=0.005)) == [1, -1, 0, 0, 0]
      assert list(backtest.positions_from_forecasts(p, threshold=0.005, long_only=True)) == [1, 0, 0, 0, 0]
      assert list(backtest.positions_from_forecasts(p, threshold=0.0)) == [1, -1, 0, 1, -1]

  def test_costs_and_equity_accounting():
      r = math.exp(0.01) - 1
      res = backtest.backtest_strategy(np.array([0.01, 0.01]), np.array([0.5, 0.5]),
                                       cost_bps=10.0, slippage_bps=5.0)
      e0 = 1 + r - 0.0015
      e1 = e0 * (1 + r)
      assert res["equity_curve"][0] == pytest.approx(e0)
      assert res["equity_curve"][1] == pytest.approx(e1)
      assert res["n_trades"] == 1 and res["hit_rate"] == pytest.approx(1.0)
      assert res["exposure"] == pytest.approx(1.0)

  def test_position_flip_charges_full_turnover():
      res = backtest.backtest_strategy(np.array([0.01, -0.01]), np.array([0.5, -0.5]),
                                       cost_bps=10.0, slippage_bps=5.0)
      r = math.exp(0.01) - 1
      rn = math.exp(-0.01) - 1
      e0 = 1 + r - 0.0015
      e1 = e0 * (1 + rn - 2 * 0.0015)
      assert res["equity_curve"][1] == pytest.approx(e1)
      assert res["n_trades"] == 2

  def test_flat_market_metrics_are_finite():
      z = np.zeros(50)
      res = backtest.backtest_strategy(z, np.full(50, 0.1), cost_bps=10.0, slippage_bps=5.0)
      assert math.isfinite(res["sharpe"]) and res["sharpe"] == 0.0
      assert res["max_drawdown"] == pytest.approx(0.0)
      assert res["total_return"] == pytest.approx(-0.0015)

  def test_run_backtest_over_benchmark_folds(random_walk_df):
      res = benchmark.run_benchmark(random_walk_df, use_lstm=False, lookback=20, n_folds=3)
      out = backtest.run_backtest(res, cost_bps=10.0, slippage_bps=5.0, models=["Naive (random walk)"])
      assert "Naive (random walk)" in out["models"] and "buy_and_hold" in out
      naive = out["models"]["Naive (random walk)"]
      assert naive["metrics"]["n_trades"] == 0
      assert len(naive["equity_curve"]) == len(res["_oof"]["actual_ret"])
      assert len(out["buy_and_hold"]["equity_curve"]) == len(res["_oof"]["actual_ret"])
  ```
- [ ] **Step 3: Run** `pytest tests/test_backtest.py -v` — expect failures/import errors.
- [ ] **Step 4: Implement `backtest.py`** — `positions_from_forecasts`: +1 where `pred > threshold`, -1 where `pred < -threshold`, else 0; `long_only` clips -1 to 0. `backtest_strategy`: iterate days, `simple_ret = exp(actual_ret) - 1`, `prev_pos` starts 0, `pnl = pos * simple_ret - abs(pos - prev_pos) * (cost_bps + slippage_bps) / 1e4`, equity compounds `equity *= (1 + pnl)`; metrics: `equity_curve` (starts before day 0? use list of post-day equity, len n), `total_return = equity[-1] - 1`, `cagr = equity[-1] ** (365.25 / n) - 1` (guard equity <= 0 → -1.0), `sharpe = mean(pnl)/std(pnl, ddof=1)*sqrt(365.25)` (std 0 or n<2 → 0.0), `max_drawdown = min(equity/cummax - 1)` (≤0), `turnover = sum(|Δpos|)/(n/365.25)`, `n_trades = count(|Δpos| > 0)`, `hit_rate = share(sign(pos)==sign(actual_ret) for pos!=0)` (None if no positions), `exposure = mean(pos != 0)`. `run_backtest`: pick seed `min(seeds)` from `_oof["preds"][name]`, filter `models` (case-exact names; `None` → all), buy_and_hold = positions all ones with entry cost. `plot_equity` in `plots.py`: matplotlib Agg, log or linear equity curves + legend, used by CLI.
- [ ] **Step 5: Run** `pytest tests/test_backtest.py tests/test_benchmark.py -v` — expect all PASS.
- [ ] **Step 6: Commit**: `git add btc_forecast/backtest.py btc_forecast/benchmark.py btc_forecast/plots.py btc_forecast/cli.py tests/test_backtest.py tests/test_benchmark.py && git commit -m "add cost-aware backtest and oof predictions"`

---

### Task 7: Drift monitoring

**Files:**
- Create: `btc_forecast/monitor.py`, `tests/test_monitor.py`

**Interfaces:**
- Consumes: `load_snapshot`, `log_returns` from `btc_forecast.data`.
- Produces: `psi(reference, current, *, bins=10, eps=1e-6) -> float`; `ks_test(reference, current) -> dict` (`stat`, `p`); `drift_level(value, *, warn=0.10, alert=0.25) -> Literal["ok","warn","alert"]`; `reference_returns(settings) -> np.ndarray`; `build_drift_report(reference, current, *, model=None, performance=None, psi_bins=10, psi_warn=0.10, psi_alert=0.25) -> dict`; `write_report(report, reports_dir, prefix="monitor") -> Path`.

- [ ] **Step 1: Write failing tests** `tests/test_monitor.py`:
  ```python
  import json, math
  import numpy as np
  from btc_forecast import monitor

  def test_psi_identical_is_zero_and_shifted_is_large():
      rng = np.random.default_rng(0)
      ref = rng.normal(0, 0.02, 2000)
      assert monitor.psi(ref, ref) < 1e-9
      shifted = rng.normal(0.05, 0.02, 2000)
      val = monitor.psi(ref, shifted)
      assert val > 0.25 and monitor.drift_level(val) == "alert"

  def test_psi_finite_on_constant_series():
      c = np.zeros(100)
      assert math.isfinite(monitor.psi(c, c))

  def test_ks_same_distribution():
      rng = np.random.default_rng(1)
      a = rng.normal(0, 1, 500)
      out = monitor.ks_test(a, a)
      assert out["stat"] == 0.0 and out["p"] == 1.0

  def test_drift_level_boundaries():
      assert monitor.drift_level(0.05) == "ok"
      assert monitor.drift_level(0.10) == "warn"
      assert monitor.drift_level(0.25) == "alert"

  def test_report_schema_and_writer(tmp_path):
      rng = np.random.default_rng(2)
      ref, cur = rng.normal(0, 0.02, 500), rng.normal(0, 0.02, 252)
      rep = monitor.build_drift_report(ref, cur, model={"model_id": "naive-random-walk@builtin-naive"})
      assert rep["schema_version"] == 1 and rep["drift_level"] == "ok"
      assert set(rep) >= {"generated_at", "psi", "ks", "windows", "model", "performance"}
      assert rep["windows"]["reference"]["n"] == 500 and rep["windows"]["current"]["n"] == 252
      p = monitor.write_report(rep, tmp_path)
      assert p.exists() and p.name.startswith("monitor_") and p.suffix == ".json"
      assert json.loads(p.read_text())["drift_level"] == "ok"
  ```
- [ ] **Step 2: Run** `pytest tests/test_monitor.py -v` — expect import error.
- [ ] **Step 3: Implement `monitor.py`** — PSI: quantile edges from reference (`np.quantile(ref, np.linspace(0, 1, bins+1))`), digitize both series on internal edges (`edges[1:-1]`, `np.digitize`), proportions + eps, sum `(cur - ref) * ln(cur/ref)`. `ks_test` uses `scipy.stats.ks_2samp` (scipy is a transitive dependency of scikit-learn; fallback to manual KS if scipy missing is not required). `reference_returns(settings)`: load snapshot CSV from `settings.paths.data`; `r = log_returns(close)`; `n_train = int(len(r) * settings.training.initial_train_frac)`; return `r[:n_train][-settings.monitoring.reference_days:]`. `build_drift_report`: keys `schema_version`, `generated_at` (UTC ISO), `drift_level`, `psi`, `ks`, `windows` (`reference`/`current` each `n`, `mean`, `std`), `model`, `performance`. `write_report`: `reports_dir.mkdir(parents=True, exist_ok=True)`, filename `f"{prefix}_{ts}.json"` (UTC compact), return path.
- [ ] **Step 4: Run** tests — expect 5 PASS.
- [ ] **Step 5: Commit**: `git add btc_forecast/monitor.py tests/test_monitor.py && git commit -m "add drift monitoring (psi, ks, report)"`

---

### Task 8: Training pipeline (walk-forward gate + full-refit artifact + registry + tracking)

**Files:**
- Create: `btc_forecast/training.py`, `tests/test_training.py`

**Interfaces:**
- Consumes: `load_settings`/`Settings`, `load_snapshot`/`download`/`build_dataset`, `run_benchmark`, `ArtifactStore`, `Registry`, `evaluate_gate`, `tracking`, `data_fingerprint`, `model_requires`.
- Produces: `model_for(name: str, settings: Settings) -> Model` (name in `{"naive","drift","ma","ridge","lstm"}`; `ma` → `MovingAverage(5)`); `train_pipeline(df, settings, *, store=None, registry=None, track=True, log=print) -> dict` (when `store`/`registry` are `None`, build `ArtifactStore(settings.paths.artifacts_dir)` and `Registry(Path(settings.paths.artifacts_dir) / "registry.json")`); `retrain(settings, *, download=None, log=print) -> dict`.

- [ ] **Step 1: Write failing tests** `tests/test_training.py`:
  ```python
  import json
  import pytest
  from btc_forecast.config import load_settings
  from btc_forecast.training import model_for, train_pipeline

  def _settings(tmp_path, csv):
      s = load_settings()
      s.paths.data = str(csv)
      s.paths.artifacts_dir = str(tmp_path / "artifacts")
      s.paths.reports_dir = str(tmp_path / "reports")
      s.data.lookback = 20
      s.training.use_lstm = False
      s.training.seeds = 1
      s.training.n_folds = 3
      s.training.candidate_models = ["ridge"]
      s.tracking.enabled = False
      return s

  def test_model_for_names():
      s = load_settings()
      assert model_for("naive", s).name.startswith("Naive")
      assert model_for("ma", s).name.startswith("Moving average")
      assert model_for("ridge", s).name.startswith("Ridge")
      with pytest.raises(KeyError):
          model_for("bogus", s)

  def test_random_walk_candidate_rejected_and_no_artifact_promoted(tmp_path, random_walk_df):
      csv = tmp_path / "d.csv"; random_walk_df.to_csv(csv)
      s = _settings(tmp_path, csv)
      out = train_pipeline(random_walk_df, s, track=False)
      cand = out["candidates"]["ridge-lagged-returns"]
      assert cand["decision"]["promoted"] is False
      assert out["champion"]["version"] == "builtin-naive"
      assert not (tmp_path / "artifacts" / "registry.json").exists() or \
          json.loads((tmp_path / "artifacts" / "registry.json").read_text())["current"]["version"] == "builtin-naive"
      rep = json.loads(open(out["report_path"]).read())
      assert rep["candidates"]["ridge-lagged-returns"]["decision"]["reasons"]

  def test_ar1_candidate_passes_gate_and_is_servable(tmp_path, ar1_df):
      csv = tmp_path / "a.csv"; ar1_df.to_csv(csv)
      s = _settings(tmp_path, csv)
      out = train_pipeline(ar1_df, s, track=False)
      cand = out["candidates"]["ridge-lagged-returns"]
      assert cand["decision"]["promoted"] is True
      assert out["champion"]["version"] == cand["version"]
      man = json.loads((tmp_path / "artifacts" / cand["slug"] / cand["version"] / "manifest.json").read_text())
      assert man["training"]["rows"] > 0 and man["evaluation"]["pooled"]["rmse_ratio_vs_naive"] < 0.98
      assert len(man["training"]["data_sha256"]) == 64
  ```
- [ ] **Step 2: Run** `pytest tests/test_training.py -v` — expect import error.
- [ ] **Step 3: Implement `training.py`** — flow of `train_pipeline`:
  1. `ds = build_dataset(df, lookback)`; `fp = data_fingerprint(df)`; run `benchmark.run_benchmark(df, seeds, epochs, units, use_lstm, lookback, n_folds, initial_train_frac)`.
  2. Resolve candidate model names: `model_for(name, settings)`; for each candidate: map to the matching benchmark model name (same `Model.name`), get seed-0 run's `pooled` + `folds` from `result["runs"]`; naive baseline = first run (seed 0).
  3. Skip saving artifacts for `"naive"`. For others: refit a fresh model instance on the FULL dataset (`model.fit(ds.X, ds.y)`), then `store.save(model, model_name=model.name, data=fp, evaluation={"pooled": pooled, "folds": folds, "seed": 0, "seeds_summary": aggregated mean/std from benchmark.aggregate for this model}, training={"rows": len(ds.y), "start": str(ds.dates[0].date()), "end": str(ds.dates[-1].date()), "data_sha256": fp["sha256"]}, config=settings.model_dump(mode="json") subset or full, lookback=lookback)`.
  4. Gate each candidate: `decision = evaluate_gate(pooled, max_rmse_ratio=settings.registry.max_rmse_ratio, dm_alpha=settings.registry.dm_alpha)`; pick the passing candidate with the lowest `rmse_usd` (if any). Record every candidate's decision via `registry.record_decision(candidate={...}, decision=decision, metrics=pooled)` in benchmark order, with the winner recorded last (or record decisions with promoted=False except winner — builder chooses; tests only assert winner promoted and champion).
     Note: `record_decision` promotes whenever `decision.promoted` is True; so for non-winner passing candidates compute a non-promoted decision or record only rejections + final winner. Simplest contract: compute all decisions; mark only the best passing candidate as promoted (others recorded with `GateDecision(promoted=False, reasons=["another candidate passed with lower RMSE"], ...)`).
  5. Tracking (if `track` and `settings.tracking.enabled`): `ids = log_benchmark_result(result, experiment=..., tracking_uri=...)`; for each candidate `tag_run(ids[key], {"btc.promoted": ..., "btc.gate_reasons": ...})`.
  6. Write report `reports/train_<ts>.json` = `{"created_at", "data": fp, "candidates": {slug: {"model_name", "slug", "version", "decision": asdict, "metrics": pooled}}, "champion": registry.champion()}`; return that dict plus `{"report_path": str(path)}`.
  `retrain(settings, download=None, log=print)`: source = `download` if provided else `settings.data.source == "download"`; `df = data.download(start=settings.data.download_start)` if download else `data.load_snapshot(settings.paths.data)`; create `ArtifactStore(settings.paths.artifacts_dir)`, `Registry(Path(settings.paths.artifacts_dir)/"registry.json")`; return `train_pipeline(df, settings, store=store, registry=registry, track=settings.tracking.enabled, log=log)`.
- [ ] **Step 4: Run** tests — expect 3 PASS (ar1 promotion should pass; if DM p is marginal, verify manually and adjust test fixtures only with real numbers—never fake metrics).
- [ ] **Step 5: Commit**: `git add btc_forecast/training.py tests/test_training.py && git commit -m "add training pipeline with gate, artifacts and tracking"`

---

### Task 9: FastAPI inference service

**Files:**
- Create: `btc_forecast/service/__init__.py`, `btc_forecast/service/schemas.py`, `btc_forecast/service/state.py`, `btc_forecast/service/api.py`, `tests/test_service.py`

**Interfaces:**
- Consumes: `Settings`, `Registry`, `ArtifactStore`, `Naive`, `monitor` (reference_returns, build_drift_report, write_report), `configure_logging`.
- Produces: `create_app(settings: Settings | None = None) -> FastAPI`; module-level `app = create_app()`; `ChampionState` with `.refresh(force=False)`, `.predict_returns(returns: np.ndarray) -> dict`, `.record_inputs(returns)`, `.current_returns() -> np.ndarray`, `.model_info() -> dict`, `.ready() -> tuple[bool, str | None]`, `.monitor_report() -> dict | None`; `PredictRequest`, `PredictResponse`.

- [ ] **Step 1: Write failing tests** `tests/test_service.py`:
  ```python
  import json
  from fastapi.testclient import TestClient
  from btc_forecast.config import load_settings
  from btc_forecast.service.api import create_app

  def _app(tmp_path):
      s = load_settings()
      s.paths.artifacts_dir = str(tmp_path / "artifacts")
      s.paths.reports_dir = str(tmp_path / "reports")
      s.paths.data = "data/btc_usd_daily.csv"
      s.audit.path = str(tmp_path / "logs" / "predictions.jsonl")
      s.monitoring.min_samples = 5
      return create_app(s)

  def test_health_ready_info_and_predict(tmp_path):
      with TestClient(_app(tmp_path)) as c:
          assert c.get("/health").json()["status"] == "ok"
          assert c.get("/ready").status_code == 200
          info = c.get("/model/info").json()
          assert info["version"] == "builtin-naive" and info["served_by"] == "naive-fallback"
          r = c.post("/predict", json={"returns": [0.01] * 60})
          assert r.status_code == 200
          body = r.json()
          assert body["prediction_log_return"] == 0.0 and body["direction"] == "flat"
          assert body["served_by"] == "naive-fallback" and body["lookback"] == 60
          assert "x-request-id" in {k.lower() for k in r.headers}
          r2 = c.post("/predict", json={"closes": [100.0 * (1.01 ** i) for i in range(61)]})
          assert r2.status_code == 200 and r2.json()["predicted_price"] is not None

  def test_validation_errors_are_422(tmp_path):
      with TestClient(_app(tmp_path)) as c:
          assert c.post("/predict", json={"returns": [0.01] * 5}).status_code == 422
          assert c.post("/predict", json={}).status_code == 422
          assert c.post("/predict", json={"returns": [0.01] * 60, "closes": [1.0] * 61}).status_code == 422
          assert c.post("/predict", json={"closes": [0.0] * 61}).status_code == 422
          assert c.post("/predict", json={"returns": [0.01] * 59 + [float("1e999")]}).status_code == 422

  def test_api_key_required_when_env_set(tmp_path, monkeypatch):
      monkeypatch.setenv("BTC_FORECAST_API_KEY", "secret-key")
      with TestClient(_app(tmp_path)) as c:
          assert c.get("/health").status_code == 200
          assert c.get("/model/info").status_code == 401
          assert c.get("/model/info", headers={"X-API-Key": "secret-key"}).status_code == 200
          assert c.post("/predict", json={"returns": [0.01] * 60}, headers={"X-API-Key": "wrong"}).status_code == 401

  def test_metrics_and_audit_log(tmp_path):
      with TestClient(_app(tmp_path)) as c:
          c.post("/predict", json={"returns": [0.01] * 60})
          text = c.get("/metrics").text
          for name in ["http_requests_total", "http_request_duration_seconds", "predictions_total",
                       "predicted_log_return", "input_drift_psi", "model_champion_info"]:
              assert name in text
          lines = (tmp_path / "logs" / "predictions.jsonl").read_text().strip().splitlines()
          rec = json.loads(lines[-1])
          assert rec["model_version"] == "builtin-naive" and len(rec["input_sha256"]) == 64

  def test_monitor_report_needs_samples_then_returns_report(tmp_path):
      with TestClient(_app(tmp_path)) as c:
          assert c.get("/monitor/report").status_code == 409
          for _ in range(5):
              c.post("/predict", json={"returns": [0.01] * 60})
          r = c.get("/monitor/report")
          assert r.status_code == 200 and "psi" in r.json() and r.json()["drift_level"] in {"ok", "warn", "alert"}

  def test_lookback_mismatch_makes_service_not_ready(tmp_path, ar1_df):
      from btc_forecast.training import train_pipeline
      s = load_settings()
      s.paths.data = str(tmp_path / "a.csv"); ar1_df.to_csv(tmp_path / "a.csv")
      s.paths.artifacts_dir = str(tmp_path / "artifacts"); s.paths.reports_dir = str(tmp_path / "reports")
      s.data.lookback = 20; s.training.use_lstm = False; s.training.seeds = 1; s.training.n_folds = 3
      s.training.candidate_models = ["ridge"]; s.tracking.enabled = False
      out = train_pipeline(ar1_df, s, track=False)
      assert out["champion"]["version"] != "builtin-naive"  # ar1_df promotes ridge (see test_training)
      s2 = load_settings()
      s2.paths.artifacts_dir = s.paths.artifacts_dir; s2.paths.reports_dir = s.paths.reports_dir
      s2.data.lookback = 60  # champion artifact was trained with lookback 20
      with TestClient(create_app(s2)) as c:
          r = c.get("/ready")
          assert r.status_code == 503 and "lookback_mismatch" in r.json()["reason"]

  def test_corrupt_registry_does_not_crash_startup(tmp_path):
      (tmp_path / "artifacts").mkdir()
      (tmp_path / "artifacts" / "registry.json").write_text("{oops")
      with TestClient(_app(tmp_path)) as c:
          assert c.get("/health").status_code == 200
          r = c.get("/ready")
          assert r.status_code == 503 and "registry_corrupt" in r.json()["reason"]
  ```
- [ ] **Step 2: Run** `pytest tests/test_service.py -v` — expect import error.
- [ ] **Step 3: Implement `schemas.py`** — `PredictRequest(BaseModel)` with `returns: list[float] | None`, `closes: list[float] | None`, `model_config = ConfigDict(extra="forbid")`, `@model_validator(mode="after")` requiring exactly one field, all values finite (`math.isfinite`), and `closes` all > 0; `PredictResponse` fields: `prediction_log_return: float`, `predicted_price: float | None`, `direction: Literal["up", "down", "flat"]`, `model_id: str`, `model_version: str`, `served_by: Literal["champion", "naive-fallback"]`, `lookback: int`, `request_id: str`.
- [ ] **Step 4: Implement `state.py`** — `ChampionState(settings)`: owns `Registry(Path(artifacts_dir)/"registry.json")`, `ArtifactStore(artifacts_dir)`, current model object, `model_id`, `served_by`, `not_ready_reason`, `last_mtime`, `buffer = deque(maxlen=settings.monitoring.current_days)`. `refresh(force=False)`: if `not force and registry.mtime() == last_mtime` return; on `RegistryCorruptError` set `model=None`, `not_ready_reason="registry_corrupt"`; when champion source == "builtin" → model = `Naive()`, `served_by="naive-fallback"`; else `store.load(slug, version)` catching `BackendUnavailableError` → `not_ready_reason=f"backend_unavailable: {backend}"`, `ArtifactCorruptedError` → `"artifact_corrupt"`, `FileNotFoundError` → `"artifact_missing"`; then check `manifest["lookback"] == settings.data.lookback`, else `not_ready_reason=f"lookback_mismatch: manifest={m} configured={c}"` and model unusable. Valid champion → `served_by="champion"`, `not_ready_reason=None`. `ready()` → `(not_ready_reason is None, not_ready_reason)`. `predict_returns(returns)`: requires ready; `Naive` → 0.0; else `float(model.predict(np.asarray(returns, float)[None, :])[0])`. `model_info()`: `{"model_name", "slug", "version", "model_id", "source", "served_by", "requires", "ready", "not_ready_reason", "created_at", "metrics", "lookback"}`. `record_inputs(returns)`: append each value to deque. `monitor_report()`: if `len(buffer) < settings.monitoring.min_samples` return None; build report with `monitor.reference_returns(settings)`, `np.asarray(buffer)`, `model={"model_id": self.model_id}`; write via `monitor.write_report(report, settings.paths.reports_dir)`.
- [ ] **Step 5: Implement `api.py`** — `create_app(settings=None)`: settings default `load_settings()`; `configure_logging(settings.logging.level, settings.logging.json)`; dedicated `CollectorRegistry()`; metrics `Counter("http_requests_total", ..., ["method","path","status"])`, `Histogram("http_request_duration_seconds", ..., ["method","path"])`, `Counter("predictions_total", ..., ["model","direction"])`, `Gauge("predicted_log_return", ...)`, `Gauge("input_drift_psi", ...)`, `Gauge("drift_alert", ...)`, `Gauge("model_champion_info", ..., ["model_id","version"])`. Lifespan: create `ChampionState`, `refresh(force=True)`, store on `app.state.champion`. Middleware: assign `request_id` (`X-Request-ID` header or uuid4 hex), time the request, observe histogram + counter, log access JSON, set response header. Helpers: `_api_key_ok(request)` reads `os.environ.get("BTC_FORECAST_API_KEY")`; empty/unset → open; else `hmac.compare_digest(header, key)` → 401 `{"detail": "invalid api key"}`. Routes: `GET /health` (open), `GET /metrics` (open, `Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)`), `GET /ready` → 200 `{"status": "ready"}` or 503 `{"status": "not_ready", "reason": ...}`; `GET /model/info` → state.model_info(); `POST /predict` → refresh state, if not ready 503 `{"detail": not_ready_reason}`, build returns (closes branch: need `len(closes) >= lookback + 1`, else 422; take trailing `lookback+1` closes, `np.diff(np.log(closes))`; predicted_price = `closes[-1] * exp(pred)`), record inputs, audit JSONL append (add `"returns": list(returns)` only when `settings.audit.log_inputs` is true), metric updates (`model_champion_info.labels(model_id=self.model_id, version=version).set(1)`, `predictions_total`), response; `GET /monitor/report` → 409 `{"detail": "insufficient_samples", "have": n, "need": settings.monitoring.min_samples}` or 200 report with gauges set (psi, drift_alert). Module-level `app = create_app()`.
- [ ] **Step 6: Run** `pytest tests/test_service.py -v` — expect all PASS.
- [ ] **Step 7: Commit**: `git add btc_forecast/service tests/test_service.py && git commit -m "add fastapi inference service with auth, audit log and prometheus metrics"`

---

### Task 10: Retrain scheduler loop

**Files:**
- Create: `btc_forecast/scheduler.py`, `tests/test_scheduler.py`

**Interfaces:**
- Produces: `run_retrain_loop(interval_hours: float, *, max_iterations: int | None = None, retrain_fn: Callable[[], dict] | None = None, sleep_fn: Callable[[float], None] = time.sleep, log=print) -> int`.

- [ ] **Step 1: Write failing tests** `tests/test_scheduler.py`:
  ```python
  from btc_forecast.scheduler import run_retrain_loop

  def test_loop_runs_max_iterations_and_sleeps_between():
      calls, sleeps = [], []
      def retrain_fn():
          calls.append(1)
          return {"champion": {"version": "builtin-naive"}}
      n = run_retrain_loop(2.0, max_iterations=3, retrain_fn=retrain_fn, sleep_fn=sleeps.append, log=lambda *_: None)
      assert n == 3 and len(calls) == 3
      assert sleeps == [7200.0, 7200.0]

  def test_loop_survives_exceptions():
      calls = []
      def boom():
          calls.append(1)
          raise RuntimeError("data down")
      n = run_retrain_loop(1.0, max_iterations=2, retrain_fn=boom, sleep_fn=lambda s: None, log=lambda *_: None)
      assert n == 2 and len(calls) == 2
  ```
- [ ] **Step 2: Run** `pytest tests/test_scheduler.py -v` — expect import error.
- [ ] **Step 3: Implement `scheduler.py`** — default `retrain_fn`: lazy `from .config import load_settings; from .training import retrain as _retrain; s = load_settings(); return _retrain(s)`. Loop: iterate `i = 0`, while `max_iterations is None or i < max_iterations`: run `retrain_fn()` inside `try/except Exception: log.exception(...)`; `i += 1`; if last iteration (`max_iterations is not None and i >= max_iterations`) break; `sleep_fn(interval_hours * 3600)`. Return completed iterations.
- [ ] **Step 4: Run** tests — expect 2 PASS.
- [ ] **Step 5: Commit**: `git add btc_forecast/scheduler.py tests/test_scheduler.py && git commit -m "add retrain scheduler loop"`

---

### Task 11: CLI wiring for all commands

**Files:**
- Modify: `btc_forecast/cli.py`
- Create: `tests/test_cli.py`

**Interfaces:**
- Consumes: `load_settings`, `training.retrain/train_pipeline`, `Registry`, `backtest.run_backtest`, `monitor`, `service.api.create_app`, `scheduler.run_retrain_loop`.
- Produces: CLI subcommands `run` (unchanged), `train`, `promote`, `predict`, `backtest`, `monitor`, `serve`, `retrain`, `retrain-loop`; `main(argv=None) -> int`.

- [ ] **Step 1: Write failing tests** `tests/test_cli.py`:
  ```python
  import json
  import yaml
  import pytest
  from btc_forecast import cli

  @pytest.fixture
  def cfg(tmp_path, random_walk_df):
      csv = tmp_path / "d.csv"; random_walk_df.to_csv(csv)
      cfg = {"paths": {"data": str(csv), "artifacts_dir": str(tmp_path / "a"),
                       "reports_dir": str(tmp_path / "r"), "docs_dir": str(tmp_path / "d"),
                       "results_dir": str(tmp_path / "res")},
             "data": {"lookback": 20}, "training": {"use_lstm": False, "seeds": 1, "n_folds": 3,
                       "candidate_models": ["ridge"]}, "tracking": {"enabled": False},
             "monitoring": {"min_samples": 3}}
      p = tmp_path / "c.yaml"; p.write_text(yaml.safe_dump(cfg))
      return p

  def test_train_promote_list_and_predict(cfg, capsys):
      assert cli.main(["train", "--config", str(cfg)]) == 0
      out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
      assert "candidates" in out and "champion" in out
      assert cli.main(["promote", "--config", str(cfg), "--list"]) == 0
      printed = json.loads(capsys.readouterr().out)
      assert printed["champion"]["version"] == "builtin-naive"
      assert cli.main(["predict", "--config", str(cfg), "--returns", ",".join(["0.01"] * 20)]) == 0
      body = json.loads(capsys.readouterr().out)
      assert body["prediction_log_return"] == 0.0

  def test_backtest_and_monitor_commands(cfg, capsys, tmp_path):
      assert cli.main(["backtest", "--config", str(cfg), "--no-lstm"]) == 0
      res = json.loads((tmp_path / "r" / "backtest.json").read_text())
      assert "models" in res and "buy_and_hold" in res
      assert cli.main(["monitor", "--config", str(cfg)]) == 0
      rep = json.loads(capsys.readouterr().out)
      assert "psi" in rep and rep["drift_level"] in {"ok", "warn", "alert"}

  def test_retrain_loop_max_iterations(cfg, capsys, tmp_path):
      assert cli.main(["retrain-loop", "--config", str(cfg), "--interval-hours", "1",
                       "--max-iterations", "1"]) == 0
      reports = list((tmp_path / "r").glob("train_*.json"))
      assert len(reports) == 1
  ```
- [ ] **Step 2: Run** `pytest tests/test_cli.py -v` — expect failures.
- [ ] **Step 3: Implement CLI subcommands** in `cli.py` (keep existing `run` verbatim; pop `_oof` and `_plot` before JSON):
  - `train [--config] [--no-lstm] [--no-track]`: `s = load_settings(cfg)`; `s.training.use_lstm = False` if `--no-lstm`; `out = training.retrain(s, download=False if s.data.source=="snapshot" else None, log=print)`; `print(json.dumps(out, default=str))`; return 0.
  - `promote [--config] [--list] [--rollback [VERSION]]`: default/`--list` → print JSON `{"champion": reg.champion(), "history": reg.history()}`; `--rollback` → `reg.rollback(version)` prints new champion; return 0.
  - `predict [--config] (--returns CSV | --closes CSV | --csv PATH)`: build returns from args; `ChampionState(s)` + `refresh(force=True)`; if not ready print error & return 1; output JSON like `PredictResponse` (without request_id or with "cli"); for `--returns`, require len ≥ lookback (last lookback used); `--closes` converts log returns; `--csv` reads `Close` column (same as closes).
  - `backtest [--config] [--no-lstm] [--model NAME] [--out DIR]`: load snapshot/download, run benchmark with settings params, `run_backtest(...)` using `s.backtest` fields, write `Path(out)/backtest.json` (default `s.paths.reports_dir`), `plots.plot_equity` to `docs_dir/equity_curve.png`, print summary JSON (metrics per model).
  - `monitor [--config] [--csv PATH] [--out PATH]`: data from csv or snapshot; `r = log_returns(close)`; reference = `r[:n_train][-reference_days:]`; current = `r[-current_days:]`; `build_drift_report`; write `out` or `write_report`; print JSON report.
  - `serve [--config] [--host] [--port]`: `uvicorn.run(create_app(s), host=..., port=...)`.
  - `retrain [--config] [--download] [--no-lstm]`: `self` as train but `download=True` if `--download` else None.
  - `retrain-loop [--config] [--interval-hours 24] [--max-iterations N]`: `out = run_retrain_loop(...)`; log summary; return 0.
- [ ] **Step 4: Run** `pytest tests/test_cli.py -v` — expect PASS.
- [ ] **Step 5: Commit**: `git add btc_forecast/cli.py tests/test_cli.py && git commit -m "wire train/promote/predict/backtest/monitor/serve/retrain cli commands"`

---

### Task 12: Docker, Prometheus, Grafana deployment assets

**Files:**
- Create: `deploy/Dockerfile`, `deploy/docker-compose.yml`, `deploy/prometheus/prometheus.yml`, `deploy/grafana/provisioning/datasources/prometheus.yml`, `deploy/grafana/provisioning/dashboards/dashboards.yml`, `deploy/grafana/dashboards/btc_forecast.json`, `deploy/.env.example`, `tests/test_deploy_assets.py`
- Modify: `.gitignore` (add `artifacts/`, `reports/`, `logs/`, `mlruns/`, `mlflow.db`, `.venv/`, `.ruff_cache/`, `.pytest_cache/`)

**Interfaces:**
- Produces: static deployment files validated by tests; compose services `api`, `scheduler` (profile `ops`), `prometheus`, `grafana`; volumes `artifacts`, `logs`, `reports`; Dockerfile stages `builder`, `api` (default final), `ops`; build args `WITH_TF=0`.

- [ ] **Step 1: Write failing tests** `tests/test_deploy_assets.py`:
  ```python
  import json
  from pathlib import Path
  import yaml

  ROOT = Path(__file__).resolve().parent.parent
  D = ROOT / "deploy"

  def test_dockerfile_contract():
      text = (D / "Dockerfile").read_text()
      for needle in ["FROM python:3.12-slim", "HEALTHCHECK", "USER appuser", "EXPOSE 8000",
                     "uvicorn btc_forecast.service.api:app", "WITH_TF", "AS api", "AS ops"]:
          assert needle in text
      assert "pip install" in text and ".[service]" in text and ".[mlops]" in text

  def test_compose_contract():
      c = yaml.safe_load((D / "docker-compose.yml").read_text())
      assert set(c["services"]) >= {"api", "scheduler", "prometheus", "grafana"}
      assert "profiles" in c["services"]["scheduler"]
      assert "8000:8000" in c["services"]["api"]["ports"]
      assert "9090:9090" in c["services"]["prometheus"]["ports"]
      assert "3000:3000" in c["services"]["grafana"]["ports"]
      assert set(c["volumes"]) >= {"artifacts", "logs", "reports"}
      assert "GRAFANA_ADMIN_PASSWORD" in json.dumps(c["services"]["grafana"])
      assert "healthcheck" in c["services"]["api"]

  def test_prometheus_and_grafana_assets():
      pr = yaml.safe_load((D / "prometheus" / "prometheus.yml").read_text())
      targets = [t for sc in pr["scrape_configs"] for t in sc["static_configs"][0]["targets"]]
      assert "api:8000" in targets
      ds = yaml.safe_load((D / "grafana/provisioning/datasources/prometheus.yml").read_text())
      assert any(d.get("url") == "http://prometheus:9090" for d in ds["datasources"])
      dash = json.loads((D / "grafana/dashboards/btc_forecast.json").read_text())
      assert dash["title"] and len(dash["panels"]) >= 4
      blob = json.dumps(dash)
      for m in ["http_requests_total", "input_drift_psi", "predictions_total", "model_champion_info"]:
          assert m in blob
      env = (D / ".env.example").read_text()
      assert "GRAFANA_ADMIN_PASSWORD" in env and "BTC_FORECAST_API_KEY" in env
  ```
- [ ] **Step 2: Run** `pytest tests/test_deploy_assets.py -v` — expect failures.
- [ ] **Step 3: Create the assets**:
  - Dockerfile: `builder` stage (python:3.12-slim, `ARG WITH_TF=0`, venv at `/opt/venv`, `pip install ".[service]"`, plus `pip install ".[tf]"` when WITH_TF=1); `api` stage copies venv + `btc_forecast`, `configs`, `data`, `pyproject.toml`, `README.md` into `/app`, creates non-root `appuser` (uid 10001), `RUN mkdir -p artifacts reports logs && chown -R appuser /app`, `USER appuser`, `HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"`, `EXPOSE 8000`, `CMD ["uvicorn", "btc_forecast.service.api:app", "--host", "0.0.0.0", "--port", "8000"]`; `ops` stage `FROM api`, `USER root`, installs `".[mlops]"` (plus tf if `WITH_TF=1`), `RUN chown -R appuser /opt/venv`, `USER appuser`, `CMD ["python", "-m", "btc_forecast", "retrain-loop", "--interval-hours", "24"]`.
  - docker-compose.yml: as described; api build context `..`, dockerfile `deploy/Dockerfile`, target `api`; volumes artifacts/logs/reports mounted at `/app/...`; env `BTC_FORECAST_CONFIG=/app/configs/default.yaml`; healthcheck test curl/python urllib; scheduler target `ops`, profiles `["ops"]`, same volumes; prometheus mounts `./prometheus/prometheus.yml`; grafana mounts provisioning + dashboards dirs, env `GF_SECURITY_ADMIN_PASSWORD=${GRAFANA_ADMIN_PASSWORD:?set GRAFANA_ADMIN_PASSWORD in deploy/.env}`.
  - prometheus.yml: scrape interval 15s, job `btc-forecast-api`, target `api:8000`, metrics path `/metrics`.
  - grafana datasource yaml; dashboard provider yaml (`path: /var/lib/grafana/dashboards`); dashboard JSON: title "BTC Forecast MLOps", 6+ panels (request rate, error rate, p95 latency, predictions by direction, predicted log return, input drift PSI, drift alert, champion info table/stat) with valid `gridPos` and `targets` exprs referencing the metrics.
  - `.env.example`: `GRAFANA_ADMIN_PASSWORD=change-me`, `BTC_FORECAST_API_KEY=`, `BTC_FORECAST_DATA__SOURCE=snapshot`.
- [ ] **Step 4: Run** tests — expect PASS.
- [ ] **Step 5: Commit**: `git add deploy .gitignore tests/test_deploy_assets.py && git commit -m "add docker, compose, prometheus and grafana assets"`

---

### Task 13: DVC reproducible pipeline

**Files:**
- Create: `params.yaml`, `dvc.yaml`, `tests/test_dvc_config.py`
- DVC state: run `dvc init` if dvc is installed (creates `.dvc/`), and commit `.dvc/`; otherwise document as builder note and commit `.dvc/config` + `.dvc/.gitignore` manually matching DVC defaults.

**Interfaces:**
- Produces: `dvc.yaml` stages `benchmark`, `backtest`, `monitor`; `params.yaml` keys matching CLI/config values.

- [ ] **Step 1: Write failing test** `tests/test_dvc_config.py`:
  ```python
  from pathlib import Path
  import yaml

  ROOT = Path(__file__).resolve().parent.parent

  def test_dvc_stages_and_paths():
      dvc = yaml.safe_load((ROOT / "dvc.yaml").read_text())
      assert set(dvc["stages"]) >= {"benchmark", "backtest", "monitor"}
      for stage in dvc["stages"].values():
          assert stage["cmd"].startswith("python -m btc_forecast ")
      for st in dvc["stages"].values():
          for dep in st.get("deps", []):
              assert (ROOT / dep).exists(), dep
      params = yaml.safe_load((ROOT / "params.yaml").read_text())
      for key in ["seeds", "lookback", "n_folds", "cost_bps", "slippage_bps", "threshold"]:
          assert key in params

  def test_dvc_stage_params_exist_in_params_file():
      dvc = yaml.safe_load((ROOT / "dvc.yaml").read_text())
      params = yaml.safe_load((ROOT / "params.yaml").read_text())
      for st in dvc["stages"].values():
          for p in st.get("params", []):
              assert p in params, p
  ```
- [ ] **Step 2: Run** `pytest tests/test_dvc_config.py -v` — expect file-not-found failures.
- [ ] **Step 3: Create `params.yaml`** with: `seeds: 5`, `epochs: 30`, `units: 32`, `lookback: 60`, `n_folds: 5`, `initial_train_frac: 0.6`, `cost_bps: 10.0`, `slippage_bps: 5.0`, `threshold: 0.0`, `long_only: false`, `psi_warn: 0.10`, `psi_alert: 0.25`. **Create `dvc.yaml`**:
  ```yaml
  stages:
    benchmark:
      cmd: python -m btc_forecast run --no-lstm --out results --docs docs
      deps: [btc_forecast, data/btc_usd_daily.csv, configs/default.yaml]
      params: [seeds, epochs, units, lookback, n_folds, initial_train_frac]
      outs: [results/btc.json, results/btc.md]
    backtest:
      cmd: python -m btc_forecast backtest --no-lstm --out reports
      deps: [btc_forecast, data/btc_usd_daily.csv, configs/default.yaml]
      params: [cost_bps, slippage_bps, threshold, long_only, lookback]
      outs: [reports/backtest.json, docs/equity_curve.png]
    monitor:
      cmd: python -m btc_forecast monitor --out reports/monitor_latest.json
      deps: [btc_forecast, data/btc_usd_daily.csv, configs/default.yaml]
      params: [lookback, psi_warn, psi_alert]
      outs: [reports/monitor_latest.json]
  ```
  Note: existing `results/btc.json` and `results/btc.md` are tracked in git — `dvc repro benchmark` would conflict with `dvc` outputs. Use `--no-lstm` outputs into `results/` only if DVC is expected to manage them: keep outs as `results/btc.json`, `results/btc.md` and note in `docs/OPERATIONS.md` that DVC manages these outputs afterward (`dvc add`/commit changes). If `dvc init` is available, run `dvc stage list` to verify; if DVC is not installable locally, verify via the YAML test and CI's `dvc stage list`.
- [ ] **Step 4: Run** `pytest tests/test_dvc_config.py -v` — expect 2 PASS. If `dvc` is installed: `dvc stage list` prints 3 stages; commit `.dvc/` too.
- [ ] **Step 5: Commit**: `git add params.yaml dvc.yaml tests/test_dvc_config.py .dvc 2>/dev/null || git add params.yaml dvc.yaml tests/test_dvc_config.py; git commit -m "add dvc reproducible pipeline"`

---

### Task 14: CI and scheduled retrain workflow

**Files:**
- Modify: `.github/workflows/ci.yml`
- Create: `.github/workflows/retrain.yml`, `tests/test_workflows.py`

**Interfaces:**
- Produces: `ci.yml` jobs: `lint`, `test` (3.11 without tf, 3.12 with tf), `docker`, `dvc`; `retrain.yml`: schedule `0 3 * * 1` + `workflow_dispatch`.

- [ ] **Step 1: Write failing test** `tests/test_workflows.py`:
  ```python
  from pathlib import Path
  import yaml

  W = Path(__file__).resolve().parent.parent / ".github" / "workflows"

  def test_ci_workflow_has_required_jobs():
      ci = yaml.safe_load((W / "ci.yml").read_text())
      assert {"lint", "test", "docker", "dvc"} <= set(ci["jobs"])
      blob = (W / "ci.yml").read_text()
      assert "ruff check" in blob and "pytest" in blob
      assert "docker build" in blob and "dvc stage list" in blob

  def test_retrain_workflow_schedule_and_upload():
      rt = yaml.safe_load((W / "retrain.yml").read_text())
      on = rt.get("on", rt.get(True))
      assert "schedule" in on and "workflow_dispatch" in on
      blob = (W / "retrain.yml").read_text()
      assert "retrain" in blob and "upload-artifact" in blob
  ```
- [ ] **Step 2: Run** `pytest tests/test_workflows.py -v` — expect failures.
- [ ] **Step 3: Rewrite `ci.yml`**: trigger push to `[master, main]` + PRs; jobs:
  - `lint`: ubuntu, py3.12, `pip install -e ".[dev,service]"`, `ruff check .`.
  - `test`: matrix include: `{python: "3.11", extras: ".[dev,service,mlops]"}` and `{python: "3.12", extras: ".[dev,service,mlops,tf]"}`; `pip install -e "$EXTRAS"`; `pytest -q`; CLI smoke: `python -m btc_forecast run --no-lstm --out /tmp/results --docs /tmp/docs`, `python -m btc_forecast train --no-lstm --no-track`, `python -m btc_forecast backtest --no-lstm`, `python -m btc_forecast monitor`.
  - `docker`: ubuntu, `docker build -f deploy/Dockerfile --target api -t btc-forecast:test .`, run container detached on 8000, poll `/health`, curl `/predict` with json returns, `docker compose -f deploy/docker-compose.yml config` (set `GRAFANA_ADMIN_PASSWORD` env).
  - `dvc`: ubuntu, install `.[dev,service,mlops]`, `if [ ! -d .dvc ]; then dvc init --no-scm; fi`, `dvc stage list` (must list benchmark, backtest, monitor).
- [ ] **Step 4: Create `retrain.yml`**: `on: {schedule: [{cron: "0 3 * * 1"}], workflow_dispatch: {inputs: {download: {type: boolean, default: true}}}}`; job: checkout, setup-python 3.12, `pip install -e ".[dev,service,mlops,download]"`, `python -m btc_forecast retrain --download` (or `--no-lstm` to keep runtime bounded — choose `--no-lstm` and note it), `actions/upload-artifact@v4` for `reports/` and `artifacts/`.
- [ ] **Step 5: Run** `pytest tests/test_workflows.py -v` — expect 2 PASS.
- [ ] **Step 6: Commit**: `git add .github/workflows tests/test_workflows.py && git commit -m "extend ci with lint, service, docker, dvc and add scheduled retrain workflow"`

---

### Task 15: Documentation (README, architecture, operations runbook)

**Files:**
- Modify: `README.md`
- Create: `docs/architecture.md`, `docs/OPERATIONS.md`, `tests/test_docs.py`

**Interfaces:**
- Produces: docs that a reviewer can follow; README keeps the honest benchmark results table/figures and adds the MLOps sections.

- [ ] **Step 1: Write failing test** `tests/test_docs.py`:
  ```python
  from pathlib import Path

  ROOT = Path(__file__).resolve().parent.parent

  def test_readme_covers_platform_sections():
      text = (ROOT / "README.md").read_text(encoding="utf-8")
      for needle in ["No model beats the naive forecast", "btc-forecast train", "btc-forecast serve",
                     "docker compose", "Prometheus", "Grafana", "/predict", "promotion gate", "MLflow", "DVC"]:
          assert needle in text, needle

  def test_architecture_and_runbook_exist():
      arch = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
      ops = (ROOT / "docs" / "OPERATIONS.md").read_text(encoding="utf-8")
      assert "```mermaid" in arch and "FastAPI" in arch and "registry" in arch.lower()
      for needle in ["rollback", "retrain", "GRAFANA_ADMIN_PASSWORD", "BTC_FORECAST_API_KEY", "drift"]:
          assert needle.lower() in ops.lower(), needle
  ```
- [ ] **Step 2: Run** `pytest tests/test_docs.py -v` — expect failures.
- [ ] **Step 3: Rewrite `README.md`** — preserve benchmark results table, figures, evaluation protocol, models, limitations and conclusion; add: platform overview, architecture link, quick start (venv, `pip install -e ".[dev,service]"`, `pytest`, CLI commands table), "Running the platform" (train/promote/predict/backtest/monitor/serve/retrain, `btc-forecast run` still works), Docker compose quickstart (`cd deploy && cp .env.example .env && set password && docker compose up --build api prometheus grafana`, `docker compose --profile ops up -d scheduler`), API endpoint table with curl examples, configuration table (section/field/default), artifacts & promotion-gate explanation (naive champion, thresholds, rollback), monitoring/drift + Prometheus/Grafana URLs, MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`), DVC (`dvc repro`), retraining schedule, updated project layout, expanded limitations.
- [ ] **Step 4: Write `docs/architecture.md`** — mermaid component + data-flow diagram (data snapshot → benchmark/training → artifact store+registry+MLflow → FastAPI service → Prometheus → Grafana; scheduler loop; DVC pipeline), short text on each component and the gate.
- [ ] **Step 5: Write `docs/OPERATIONS.md`** — runbook: first deploy, environment variables (`GRAFANA_ADMIN_PASSWORD`, `BTC_FORECAST_API_KEY`, `BTC_FORECAST_CONFIG`, `BTC_FORECAST_DATA__SOURCE`), retrain (snapshot vs download), promotion & rollback (`btc-forecast promote --rollback <version>`), rebuilding api with `WITH_TF=1` when an LSTM champion exists, monitoring/alert thresholds, Prometheus/Grafana URLs, MLflow UI, troubleshooting (not ready reasons: `registry_corrupt`, `backend_unavailable: tensorflow`, `lookback_mismatch`, `artifact_missing`, `artifact_corrupt`), log locations.
- [ ] **Step 6: Run** `pytest tests/test_docs.py -v` — expect 2 PASS.
- [ ] **Step 7: Commit**: `git add README.md docs/architecture.md docs/OPERATIONS.md tests/test_docs.py && git commit -m "document mlops platform, architecture and operations runbook"`

---

### Task 16: End-to-end verification on the real snapshot

**Files:** no new source files; fixes only if verification finds defects.

- [ ] **Step 1: Run full test suite** `pytest -q` — expect all tests PASS (LSTM/MLflow tests may skip if the extras are absent; record which).
- [ ] **Step 2: Run CLI end-to-end on real data** (in a scratch copy of config dirs so tracked `results/` stay untouched where required):
  ```bash
  python -m btc_forecast run --no-lstm --out /tmp/verify_results --docs /tmp/verify_docs
  python -m btc_forecast train --no-lstm --no-track
  python -m btc_forecast promote --list
  python -m btc_forecast predict --returns "$(python -c 'print(",".join(["0.001"]*60))')"
  python -m btc_forecast backtest --no-lstm
  python -m btc_forecast monitor
  ```
  Expect: `train` writes artifacts + report, gate rejects ridge/LSTM (reasons printed), champion stays `builtin-naive`, `predict` succeeds, `backtest` writes `reports/backtest.json` + `docs/equity_curve.png`, `monitor` prints a report with `drift_level`.
- [ ] **Step 3: Service smoke** — start `uvicorn btc_forecast.service.api:app` in background, curl `/health`, `/ready`, `/model/info`, `POST /predict`, `/metrics`, `/monitor/report` (409 then 200 after enough calls), stop the server.
- [ ] **Step 4: Lint** `ruff check .` — expect no errors (fix any).
- [ ] **Step 5: Verify git hygiene** — `git status --short` shows no `artifacts/`, `reports/`, `logs/`, `mlflow.db`, `mlruns/`, `.venv/`; `git diff --stat master...HEAD` review.
- [ ] **Step 6: Commit fixes** (if any): `git add -A && git commit -m "fix issues found in end-to-end verification"`

---

### Task 17: Fork, push, and open the PR

**Files:** none (git/remote operations only).

- [ ] **Step 1: Authenticate GitHub** — install `gh` if missing (winget `GitHub.cli`), run `gh auth login --web --git-protocol https` as a PTY background process and give the user the one-time device code to enter in the browser (never type a password/token). Verify `gh auth status`.
- [ ] **Step 2: Fix commit identity** — `git config user.name "$(gh api user -q .login)"` and `git config user.email "$(gh api user -q .id)+$(gh api user -q .login)@users.noreply.github.com"`; re-author the branch commits to that identity (`git rebase --exec 'git commit --amend --no-edit --reset-author' master...HEAD`).
- [ ] **Step 3: Fork and push** — `gh repo fork anindya127/Bitcoin-Price-Prediction-Using-LSTM --remote --remote-name fork` (clones/uses existing), `git remote -v` confirm fork remote, `git push -u fork feat/mlops-platform`.
- [ ] **Step 4: Open PR** — `gh pr create --repo anindya127/Bitcoin-Price-Prediction-Using-LSTM --head "<user>:feat/mlops-platform" --base master --title "Industrial MLOps platform: artifacts, gate, tracking, service, monitoring, deployment" --body-file <pr_body.md>` with a body summarizing changes, verification (test counts, commands run), honest result (gate rejects models; naive stays champion), and notes on optional extras/Docker verification. Print the PR URL to the user.
