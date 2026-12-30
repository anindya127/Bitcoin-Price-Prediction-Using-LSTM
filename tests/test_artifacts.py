import json
from datetime import datetime, timezone

import numpy as np
import pytest

from btc_forecast import artifacts
from btc_forecast.artifacts import ArtifactCorruptedError, ArtifactStore, BackendUnavailableError, data_fingerprint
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


def test_truncated_manifest_raises_corrupted(tmp_path, random_walk_df):
    store = ArtifactStore(tmp_path / "artifacts")
    _, _, man = _save(store, random_walk_df)
    mpath = store.path_for(man["slug"], man["version"]) / "manifest.json"
    raw = mpath.read_text()
    mpath.write_text(raw[: len(raw) // 2])
    with pytest.raises(ArtifactCorruptedError):
        store.load(man["slug"], man["version"])


def test_incomplete_manifest_raises_corrupted(tmp_path, random_walk_df):
    store = ArtifactStore(tmp_path / "artifacts")
    _, _, man = _save(store, random_walk_df)
    mpath = store.path_for(man["slug"], man["version"]) / "manifest.json"
    meta = json.loads(mpath.read_text())
    del meta["artifact_file"]
    mpath.write_text(json.dumps(meta))
    with pytest.raises(ArtifactCorruptedError):
        store.load(man["slug"], man["version"])
