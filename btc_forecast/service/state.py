"""Champion loading, reload-on-registry-change, rolling input buffer and drift reports for the API."""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .. import monitor
from ..artifacts import ArtifactCorruptedError, ArtifactStore, BackendUnavailableError
from ..config import Settings
from ..models import Naive
from ..registry import Registry, RegistryCorruptError


class _KerasAdapter:
    """Wraps a raw Keras LSTM + the stored scaler so predict(X[n, lookback]) works like other models."""

    def __init__(self, keras_model: Any, mean: float, std: float):
        self.keras_model = keras_model
        self.mean = float(mean)
        self.std = float(std) or 1.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=float) - self.mean) / self.std
        out = self.keras_model.predict(Xs[..., None], verbose=0).ravel()
        return np.asarray(out, dtype=float) * self.std + self.mean


class ChampionState:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.registry = Registry(Path(settings.paths.artifacts_dir) / "registry.json")
        self.store = ArtifactStore(settings.paths.artifacts_dir)
        self.model: Any = None
        self.model_id = "naive-random-walk@builtin-naive"
        self.model_version = "builtin-naive"
        self.served_by: str = "naive-fallback"
        self.not_ready_reason: str | None = None
        self.requires: list[str] = []
        self.lookback: int | None = settings.data.lookback
        self.champion_info: dict = {}
        self.last_mtime: float | None = None
        self.buffer: deque[float] = deque(maxlen=settings.monitoring.current_days)
        self._reference: np.ndarray | None = None

    def _not_ready(self, reason: str, champion: dict | None) -> None:
        self.model = None
        self.not_ready_reason = reason
        self.served_by = "naive-fallback"
        self.champion_info = dict(champion or {})
        self.model_id = f"{self.champion_info.get('slug', 'unknown')}@{self.champion_info.get('version', 'unknown')}"
        self.model_version = str(self.champion_info.get("version", "unknown"))

    def refresh(self, force: bool = False) -> None:
        mtime = self.registry.mtime()
        if not force and self.last_mtime is not None and mtime == self.last_mtime:
            return
        self.last_mtime = mtime
        try:
            champ = self.registry.champion()
        except RegistryCorruptError:
            self._not_ready("registry_corrupt", None)
            return
        slug = champ.get("slug")
        version = champ.get("version")
        if champ.get("source") == "builtin":
            self.model = Naive()
            self.served_by = "naive-fallback"
            self.not_ready_reason = None
            self.requires = []
            self.lookback = self.settings.data.lookback
            self.model_id = f"{slug}@{version}"
            self.model_version = str(version)
            self.champion_info = {
                "model_name": champ.get("model_name"),
                "slug": slug,
                "version": version,
                "source": "builtin",
                "requires": [],
                "created_at": None,
                "metrics": champ.get("metrics", {}),
                "gate": None,
            }
            return
        try:
            manifest = self.store.manifest(slug, version)
            model = self.store.load(slug, version)
        except BackendUnavailableError as exc:
            self._not_ready(f"backend_unavailable: {exc.backend}", champ)
            return
        except ArtifactCorruptedError:
            self._not_ready("artifact_corrupt", champ)
            return
        except FileNotFoundError:
            self._not_ready("artifact_missing", champ)
            return
        manifest_lookback = manifest.get("lookback")
        if manifest_lookback != self.settings.data.lookback:
            self._not_ready(
                f"lookback_mismatch: manifest={manifest_lookback} configured={self.settings.data.lookback}", champ
            )
            return
        requires = list(manifest.get("requires", []))
        if "tensorflow" in requires:
            scaler = manifest.get("scaler") or {}
            if "mean" in scaler and "std" in scaler:
                model = _KerasAdapter(model, scaler["mean"], scaler["std"])
        self.model = model
        self.served_by = "champion"
        self.not_ready_reason = None
        self.requires = requires
        self.lookback = manifest_lookback
        self.model_id = f"{slug}@{version}"
        self.model_version = str(version)
        self.champion_info = {
            "model_name": manifest.get("model_name"),
            "slug": slug,
            "version": version,
            "source": "artifact",
            "requires": requires,
            "created_at": manifest.get("created_at"),
            "metrics": (manifest.get("evaluation") or {}).get("pooled", {}),
            "gate": champ.get("gate"),
        }

    def ready(self) -> tuple[bool, str | None]:
        return self.not_ready_reason is None and self.model is not None, self.not_ready_reason

    def predict_returns(self, returns: np.ndarray) -> float:
        if isinstance(self.model, Naive):
            return 0.0
        pred = self.model.predict(np.asarray(returns, dtype=float)[None, :])
        return float(np.asarray(pred, dtype=float).ravel()[0])

    def record_inputs(self, returns: np.ndarray) -> None:
        for value in np.asarray(returns, dtype=float).ravel():
            self.buffer.append(float(value))

    def current_returns(self) -> np.ndarray:
        return np.asarray(list(self.buffer), dtype=float)

    def model_info(self) -> dict:
        ok, reason = self.ready()
        info = dict(self.champion_info)
        info.update({
            "model_id": self.model_id,
            "served_by": self.served_by if ok else "naive-fallback",
            "requires": self.requires,
            "ready": ok,
            "not_ready_reason": reason,
            "lookback": self.lookback,
        })
        return info

    def monitor_report(self) -> dict | None:
        if len(self.buffer) < self.settings.monitoring.min_samples:
            return None
        if self._reference is None:
            self._reference = monitor.reference_returns(self.settings)
        rep = monitor.build_drift_report(
            self._reference,
            self.current_returns(),
            model={"model_id": self.model_id, "version": self.model_version},
            psi_bins=self.settings.monitoring.psi_bins,
            psi_warn=self.settings.monitoring.psi_warn,
            psi_alert=self.settings.monitoring.psi_alert,
        )
        monitor.write_report(rep, self.settings.paths.reports_dir)
        return rep
