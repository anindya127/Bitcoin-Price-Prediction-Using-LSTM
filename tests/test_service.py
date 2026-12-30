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
        raw = b'{"returns": [' + b"0.01," * 59 + b"1e999]}"
        assert c.post("/predict", content=raw, headers={"content-type": "application/json"}).status_code == 422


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
    s.paths.data = str(tmp_path / "a.csv")
    ar1_df.to_csv(tmp_path / "a.csv")
    s.paths.artifacts_dir = str(tmp_path / "artifacts")
    s.paths.reports_dir = str(tmp_path / "reports")
    s.data.lookback = 20
    s.training.use_lstm = False
    s.training.seeds = 1
    s.training.n_folds = 3
    s.training.candidate_models = ["ridge"]
    s.tracking.enabled = False
    out = train_pipeline(ar1_df, s, track=False)
    assert out["champion"]["version"] != "builtin-naive"  # ar1_df promotes ridge (see test_training)
    s2 = load_settings()
    s2.paths.artifacts_dir = s.paths.artifacts_dir
    s2.paths.reports_dir = s.paths.reports_dir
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


def test_registry_wrong_shape_is_503_not_crash(tmp_path):
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "registry.json").write_text('{"current": null, "history": []}')
    with TestClient(_app(tmp_path)) as c:
        assert c.get("/health").status_code == 200
        r = c.get("/ready")
        assert r.status_code == 503 and "registry_corrupt" in r.json()["reason"]


def test_truncated_manifest_is_503_not_crash(tmp_path):
    adir = tmp_path / "artifacts"
    ver = adir / "m" / "v"
    ver.mkdir(parents=True)
    (ver / "manifest.json").write_text("{trunc")
    (adir / "registry.json").write_text(json.dumps({
        "current": {"model_name": "M", "slug": "m", "version": "v", "source": "artifact", "requires": []},
        "history": [],
    }))
    with TestClient(_app(tmp_path)) as c:
        assert c.get("/health").status_code == 200
        r = c.get("/ready")
        assert r.status_code == 503 and "artifact_corrupt" in r.json()["reason"]


def test_non_ascii_api_key_header_returns_401(tmp_path, monkeypatch):
    monkeypatch.setenv("BTC_FORECAST_API_KEY", "secret-key")
    with TestClient(_app(tmp_path)) as c:
        r = c.get("/model/info", headers=[(b"x-api-key", b"s\xe9cret")])
        assert r.status_code == 401


def test_unhandled_errors_are_counted_and_logged(tmp_path):
    app = _app(tmp_path)

    @app.get("/boom")
    def boom():
        raise RuntimeError("boom")

    with TestClient(app, raise_server_exceptions=False) as c:
        assert c.get("/boom").status_code == 500
        assert 'http_requests_total{method="GET",path="/boom",status="500"}' in c.get("/metrics").text
