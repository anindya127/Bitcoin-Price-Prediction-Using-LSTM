import json
import math

import numpy as np
import pytest

from btc_forecast import monitor


def test_psi_identical_is_zero_and_shifted_is_large():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 0.02, 2000)
    assert monitor.psi(ref, ref) < 1e-9
    shifted = rng.normal(0.05, 0.02, 2000)
    val = monitor.psi(ref, shifted)
    assert val > 0.25 and monitor.drift_level(val) == "alert"


def test_psi_finite_on_constant_series():
    c = np.zeros(100)
    assert math.isfinite(monitor.psi(c, c))


def test_ks_same_distribution():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 500)
    out = monitor.ks_test(a, a)
    assert out["stat"] == 0.0 and out["p"] == 1.0


def test_drift_level_boundaries():
    assert monitor.drift_level(0.05) == "ok"
    assert monitor.drift_level(0.10) == "warn"
    assert monitor.drift_level(0.25) == "alert"


def test_report_schema_and_writer(tmp_path):
    rng = np.random.default_rng(2)
    ref, cur = rng.normal(0, 0.02, 500), rng.normal(0, 0.02, 252)
    rep = monitor.build_drift_report(ref, cur, model={"model_id": "naive-random-walk@builtin-naive"})
    assert rep["schema_version"] == 1 and rep["drift_level"] in {"ok", "warn"}
    assert rep["ks"]["p"] > 0.05  # same distribution: no significant KS difference
    assert set(rep) >= {"generated_at", "psi", "ks", "windows", "model", "performance"}
    assert rep["windows"]["reference"]["n"] == 500 and rep["windows"]["current"]["n"] == 252
    same = monitor.build_drift_report(ref, ref)
    assert same["drift_level"] == "ok" and same["psi"] == 0.0
    p = monitor.write_report(rep, tmp_path)
    assert p.exists() and p.name.startswith("monitor_") and p.suffix == ".json"
    assert json.loads(p.read_text())["drift_level"] == rep["drift_level"]


def test_performance_vs_naive_metrics():
    actual = np.array([0.01, -0.02, 0.03])
    pred = np.array([0.01, -0.01, 0.02])
    out = monitor.performance_vs_naive(actual, pred)
    err = pred - actual
    assert out["n"] == 3
    assert out["rmse_ret"] == pytest.approx(float(np.sqrt(np.mean(err ** 2))))
    assert out["rmse_naive"] == pytest.approx(float(np.sqrt(np.mean(actual ** 2))))
    assert out["rmse_ratio_vs_naive"] == pytest.approx(out["rmse_ret"] / out["rmse_naive"])
    assert out["dir_acc"] == pytest.approx(1.0)
