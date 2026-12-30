import pytest

from btc_forecast import benchmark, tracking

pytestmark = pytest.mark.skipif(not tracking.tracking_available(), reason="mlflow not installed")


def test_log_benchmark_result_offline_sqlite(tmp_path, random_walk_df, monkeypatch):
    from mlflow.tracking import MlflowClient
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.chdir(workdir)  # assert artifacts do not fall back to ./mlruns in cwd
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    res = benchmark.run_benchmark(random_walk_df, use_lstm=False, lookback=20, n_folds=2)
    art = tmp_path / "btc.json"
    art.write_text("{}")
    ids = tracking.log_benchmark_result(res, experiment="exp-test", tracking_uri=uri, artifact_paths=[art])
    assert len(ids) == 4 and all(ids.values())
    client = MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("exp-test")
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) >= 5  # parent + child per (model, seed)
    key = next(iter(ids))
    child = client.get_run(ids[key])
    assert "pooled_rmse_usd" in child.data.metrics
    tracking.tag_run(ids[key], {"btc.promoted": "false", "btc.gate_reasons": "rmse_ratio 0.999 > 0.98"})
    assert client.get_run(ids[key]).data.tags["btc.promoted"] == "false"
    assert (tmp_path / "mlruns").exists()  # artifacts stored next to the sqlite db
    assert not (workdir / "mlruns").exists()


def test_missing_mlflow_degrades_gracefully(monkeypatch):
    monkeypatch.setattr(tracking, "tracking_available", lambda: False)
    assert tracking.log_benchmark_result({"runs": [], "config": {}}, tracking_uri="sqlite:///nope.db") == {}
