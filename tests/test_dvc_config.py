from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_dvc_stages_and_paths():
    dvc = yaml.safe_load((ROOT / "dvc.yaml").read_text())
    assert set(dvc["stages"]) >= {"benchmark", "backtest", "monitor"}
    for stage in dvc["stages"].values():
        assert stage["cmd"].startswith("python -m btc_forecast ")
    for st in dvc["stages"].values():
        for dep in st.get("deps", []):
            assert (ROOT / dep).exists(), dep
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    for key in ["seeds", "lookback", "n_folds", "cost_bps", "slippage_bps", "threshold"]:
        assert key in params


def test_dvc_stage_params_exist_in_params_file():
    dvc = yaml.safe_load((ROOT / "dvc.yaml").read_text())
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    for st in dvc["stages"].values():
        for p in st.get("params", []):
            assert p in params, p
