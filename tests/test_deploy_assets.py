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
    prom_ds = next(d for d in ds["datasources"] if d.get("url") == "http://prometheus:9090")
    assert prom_ds.get("uid") == "prometheus"
    dash = json.loads((D / "grafana/dashboards/btc_forecast.json").read_text())
    assert dash["title"] and len(dash["panels"]) >= 4
    for panel in dash["panels"]:
        assert panel["datasource"]["uid"] == prom_ds["uid"]
    blob = json.dumps(dash)
    for m in ["http_requests_total", "input_drift_psi", "predictions_total", "model_champion_info"]:
        assert m in blob
    env = (D / ".env.example").read_text()
    assert "GRAFANA_ADMIN_PASSWORD" in env and "BTC_FORECAST_API_KEY" in env
