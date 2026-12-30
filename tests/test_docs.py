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
