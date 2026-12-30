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
    csv = tmp_path / "d.csv"
    random_walk_df.to_csv(csv)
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
    csv = tmp_path / "a.csv"
    ar1_df.to_csv(csv)
    s = _settings(tmp_path, csv)
    out = train_pipeline(ar1_df, s, track=False)
    cand = out["candidates"]["ridge-lagged-returns"]
    assert cand["decision"]["promoted"] is True
    assert out["champion"]["version"] == cand["version"]
    man = json.loads((tmp_path / "artifacts" / cand["slug"] / cand["version"] / "manifest.json").read_text())
    assert man["training"]["rows"] > 0 and man["evaluation"]["pooled"]["rmse_ratio_vs_naive"] < 0.98
    assert len(man["training"]["data_sha256"]) == 64
