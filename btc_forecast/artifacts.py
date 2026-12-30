"""Versioned model artifacts: model file + manifest.json with integrity hash and required backends."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .models import LSTMModel

ARTIFACT_SCHEMA_VERSION = 1
FEATURE_SPEC = "log_return"


class ArtifactError(Exception):
    """Base error for artifact operations."""


class ArtifactCorruptedError(ArtifactError):
    """Stored artifact bytes do not match the manifest hash."""


class BackendUnavailableError(ArtifactError):
    """Artifact needs a library (e.g. tensorflow) that is not installed."""

    def __init__(self, backend: str):
        self.backend = backend
        super().__init__(f"backend unavailable: {backend}")


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def backend_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def model_requires(model: Any) -> list[str]:
    return ["tensorflow"] if isinstance(model, LSTMModel) else []


def data_fingerprint(df: pd.DataFrame) -> dict:
    """Deterministic content hash + date range of the price frame (path independent)."""
    payload = df.to_csv().encode("utf-8")
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "rows": int(len(df)),
        "start": str(df.index[0].date()),
        "end": str(df.index[-1].date()),
    }


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def make_version(slug: str, data_sha256: str, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"{slug}-{now.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}-{data_sha256[:8]}"


def _canonical(core: dict) -> bytes:
    return json.dumps(core, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _artifact_hash(model_bytes: bytes, core: dict) -> str:
    h = hashlib.sha256()
    h.update(model_bytes)
    h.update(_canonical(core))
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


class ArtifactStore:
    """Directory layout: <root>/<slug>/<version>/{model.joblib|model.keras, manifest.json}."""

    def __init__(self, root: str | Path = "artifacts"):
        self.root = Path(root)

    def path_for(self, slug: str, version: str) -> Path:
        return self.root / slug / version

    def save(
        self,
        model: Any,
        *,
        model_name: str,
        data: dict,
        evaluation: dict,
        training: dict,
        config: dict,
        lookback: int,
        now: datetime | None = None,
    ) -> dict:
        slug = slugify(model_name)
        version = make_version(slug, data["sha256"], now)
        adir = self.path_for(slug, version)
        adir.mkdir(parents=True, exist_ok=True)
        requires = model_requires(model)
        if "tensorflow" in requires:
            artifact_file = "model.keras"
            model.model_.save(adir / artifact_file)
        else:
            import joblib

            artifact_file = "model.joblib"
            joblib.dump(model, adir / "model.joblib")
        created_at = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        core = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "model_name": model_name,
            "slug": slug,
            "version": version,
            "created_at": created_at,
            "lookback": int(lookback),
            "feature_spec": FEATURE_SPEC,
            "requires": requires,
            "artifact_file": artifact_file,
            "evaluation": evaluation,
            "training": training,
            "config": config,
            "git_sha": git_sha(),
            "libraries": {"python": platform.python_version(), "numpy": np.__version__},
        }
        if "tensorflow" in requires:
            scaler = getattr(model, "scaler_", None)
            if scaler is not None:
                core["scaler"] = {"mean": float(scaler.mean_), "std": float(scaler.std_)}
        model_bytes = (adir / artifact_file).read_bytes()
        manifest = {**core, "artifact_sha256": _artifact_hash(model_bytes, core)}
        _write_json_atomic(adir / "manifest.json", manifest)
        return manifest

    def manifest(self, slug: str, version: str) -> dict:
        path = self.path_for(slug, version) / "manifest.json"
        if not path.exists():
            raise FileNotFoundError(f"manifest not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ArtifactCorruptedError(f"invalid manifest JSON at {path}: {exc}") from exc
        required = ("schema_version", "slug", "version", "artifact_file", "artifact_sha256", "lookback", "requires")
        if (not isinstance(data, dict) or any(k not in data for k in required)
                or not isinstance(data["artifact_file"], str) or not isinstance(data["requires"], list)):
            raise ArtifactCorruptedError(f"incomplete manifest at {path}")
        return data

    def load(self, slug: str, version: str) -> Any:
        manifest = self.manifest(slug, version)
        for backend in manifest.get("requires", []):
            if not backend_available(backend):
                raise BackendUnavailableError(backend)
        adir = self.path_for(slug, version)
        artifact_file = manifest["artifact_file"]
        model_bytes = (adir / artifact_file).read_bytes()
        core = {k: v for k, v in manifest.items() if k != "artifact_sha256"}
        if _artifact_hash(model_bytes, core) != manifest.get("artifact_sha256"):
            raise ArtifactCorruptedError(f"artifact hash mismatch for {slug}@{version}")
        if artifact_file.endswith(".keras"):
            import keras

            return keras.models.load_model(adir / artifact_file)
        import joblib

        return joblib.load(adir / artifact_file)

    def versions(self, slug: str) -> list[str]:
        base = self.root / slug
        if not base.exists():
            return []
        return sorted(p.name for p in base.iterdir() if p.is_dir() and (p / "manifest.json").exists())
