import json
import math
import pathlib
import tempfile

import pytest

from btc_forecast.registry import DEFAULT_CHAMPION, Registry, RegistryCorruptError, evaluate_gate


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
    p = pathlib.Path(tempfile.mkdtemp()) / "registry.json"
    p.write_text("{not json")
    with pytest.raises(RegistryCorruptError):
        Registry(p).champion()


@pytest.mark.parametrize("payload", [
    '{"current": null, "history": []}',
    '{"current": [], "history": []}',
    '{"current": {}, "history": []}',
    '{"current": {"slug": "a", "version": "v", "source": "artifact"}, "history": {}}',
])
def test_wrong_shape_registry_raises(tmp_path, payload):
    p = tmp_path / "registry.json"
    p.write_text(payload)
    with pytest.raises(RegistryCorruptError):
        Registry(p).champion()
