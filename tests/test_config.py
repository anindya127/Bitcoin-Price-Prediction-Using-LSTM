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


def test_params_yaml_overrides_defaults_and_env_beats_params(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BTC_FORECAST_CONFIG", raising=False)
    (tmp_path / "params.yaml").write_text("lookback: 20\ncost_bps: 25.0\n")
    s = load_settings()
    assert s.data.lookback == 20 and s.backtest.cost_bps == 25.0
    monkeypatch.setenv("BTC_FORECAST_DATA__LOOKBACK", "30")
    assert load_settings().data.lookback == 30
