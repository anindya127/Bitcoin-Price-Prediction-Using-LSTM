"""Configuration: YAML file (configs/default.yaml) overridden by BTC_FORECAST_* env vars."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict


class _Section(BaseModel):
    model_config = {"extra": "ignore"}


class DataConfig(_Section):
    source: Literal["snapshot", "download"] = "snapshot"
    lookback: int = Field(default=60, ge=2)
    download_start: str = "2015-01-01"


class TrainingConfig(_Section):
    seeds: int = Field(default=5, ge=1)
    epochs: int = Field(default=30, ge=1)
    units: int = Field(default=32, ge=1)
    batch_size: int = Field(default=64, ge=1)
    patience: int = Field(default=5, ge=1)
    initial_train_frac: float = Field(default=0.6, gt=0.1, lt=1.0)
    n_folds: int = Field(default=5, ge=1)
    val_frac: float = Field(default=0.1, ge=0.0, lt=0.5)
    use_lstm: bool = True
    candidate_models: list[str] = Field(default_factory=lambda: ["ridge", "lstm"])


class BacktestConfig(_Section):
    cost_bps: float = Field(default=10.0, ge=0)
    slippage_bps: float = Field(default=5.0, ge=0)
    threshold: float = Field(default=0.0, ge=0)
    long_only: bool = False


class MonitoringConfig(_Section):
    reference_days: int = Field(default=252, ge=10)
    current_days: int = Field(default=252, ge=10)
    min_samples: int = Field(default=30, ge=1)
    psi_bins: int = Field(default=10, ge=2)
    psi_warn: float = 0.10
    psi_alert: float = 0.25


class ServiceConfig(_Section):
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    reload_seconds: int = Field(default=5, ge=0)


class AuditConfig(_Section):
    log_inputs: bool = False
    path: str = "logs/predictions.jsonl"


class TrackingConfig(_Section):
    enabled: bool = True
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment: str = "btc-forecast"


class RegistryConfig(_Section):
    max_rmse_ratio: float = 0.98
    dm_alpha: float = 0.05


class LoggingConfig(_Section):
    level: str = "INFO"
    json_logs: bool = True


class PathsConfig(_Section):
    data: str = "data/btc_usd_daily.csv"
    results_dir: str = "results"
    reports_dir: str = "reports"
    docs_dir: str = "docs"
    artifacts_dir: str = "artifacts"
    logs_dir: str = "logs"


def _yaml_settings_source(settings_cls: type[BaseSettings]) -> PydanticBaseSettingsSource:
    class _YamlSource(PydanticBaseSettingsSource):
        def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
            return None, field_name, False

        def __call__(self) -> dict[str, Any]:
            path = Path(os.environ.get("BTC_FORECAST_CONFIG", "configs/default.yaml"))
            if not path.exists():
                return {}
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}

    return _YamlSource(settings_cls)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BTC_FORECAST_", env_nested_delimiter="__", extra="ignore")

    data: DataConfig = Field(default_factory=DataConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    service: ServiceConfig = Field(default_factory=ServiceConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    registry: RegistryConfig = Field(default_factory=RegistryConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings, env_settings, dotenv_settings, _yaml_settings_source(settings_cls), file_secret_settings)


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load settings from YAML + env. `config_path` temporarily overrides BTC_FORECAST_CONFIG."""
    if config_path is None:
        return Settings()
    prev = os.environ.get("BTC_FORECAST_CONFIG")
    os.environ["BTC_FORECAST_CONFIG"] = str(Path(config_path).resolve())
    try:
        return Settings()
    finally:
        if prev is None:
            os.environ.pop("BTC_FORECAST_CONFIG", None)
        else:
            os.environ["BTC_FORECAST_CONFIG"] = prev
