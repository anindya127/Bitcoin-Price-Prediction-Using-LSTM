import json

import pytest
import yaml

from btc_forecast import cli


@pytest.fixture
def cfg(tmp_path, random_walk_df):
    csv = tmp_path / "d.csv"
    random_walk_df.to_csv(csv)
    cfg = {"paths": {"data": str(csv), "artifacts_dir": str(tmp_path / "a"),
                     "reports_dir": str(tmp_path / "r"), "docs_dir": str(tmp_path / "d"),
                     "results_dir": str(tmp_path / "res")},
           "data": {"lookback": 20}, "training": {"use_lstm": False, "seeds": 1, "n_folds": 3,
                                                    "candidate_models": ["ridge"]},
           "tracking": {"enabled": False}, "monitoring": {"min_samples": 3}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_train_promote_list_and_predict(cfg, capsys):
    assert cli.main(["train", "--config", str(cfg)]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert "candidates" in out and "champion" in out
    assert cli.main(["promote", "--config", str(cfg), "--list"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["champion"]["version"] == "builtin-naive"
    assert cli.main(["predict", "--config", str(cfg), "--returns", ",".join(["0.01"] * 20)]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["prediction_log_return"] == 0.0


def test_backtest_and_monitor_commands(cfg, capsys, tmp_path):
    assert cli.main(["backtest", "--config", str(cfg), "--no-lstm"]) == 0
    capsys.readouterr()  # discard backtest summary printed before the monitor command
    res = json.loads((tmp_path / "r" / "backtest.json").read_text())
    assert "models" in res and "buy_and_hold" in res
    assert cli.main(["monitor", "--config", str(cfg)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert "psi" in rep and rep["drift_level"] in {"ok", "warn", "alert"}


def test_retrain_loop_max_iterations(cfg, capsys, tmp_path):
    assert cli.main(["retrain-loop", "--config", str(cfg), "--interval-hours", "1",
                     "--max-iterations", "1"]) == 0
    reports = list((tmp_path / "r").glob("train_*.json"))
    assert len(reports) == 1


def test_backtest_docs_override(cfg, capsys, tmp_path):
    out_docs = tmp_path / "figs"
    assert cli.main(["backtest", "--config", str(cfg), "--no-lstm", "--docs", str(out_docs)]) == 0
    assert (out_docs / "equity_curve.png").exists()


def test_monitor_with_predictions_csv(cfg, capsys, tmp_path):
    pred_csv = tmp_path / "preds.csv"
    rows = ["pred_ret,actual_ret"] + [f"{0.01 * ((-1) ** i)},{0.01 * ((-1) ** i)}" for i in range(40)]
    pred_csv.write_text("\n".join(rows))
    assert cli.main(["monitor", "--config", str(cfg), "--predictions", str(pred_csv)]) == 0
    rep = json.loads(capsys.readouterr().out)
    perf = rep["performance"]
    assert perf is not None and perf["n"] == 40 and perf["rmse_ratio_vs_naive"] < 1.0
