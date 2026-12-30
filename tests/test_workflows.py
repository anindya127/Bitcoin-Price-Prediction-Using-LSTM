from pathlib import Path

import yaml

W = Path(__file__).resolve().parent.parent / ".github" / "workflows"


def test_ci_workflow_has_required_jobs():
    ci = yaml.safe_load((W / "ci.yml").read_text())
    assert {"lint", "test", "docker", "dvc"} <= set(ci["jobs"])
    blob = (W / "ci.yml").read_text()
    assert "ruff check" in blob and "pytest" in blob
    assert "docker build" in blob and "dvc stage list" in blob and "dvc repro" in blob


def test_retrain_workflow_schedule_and_upload():
    rt = yaml.safe_load((W / "retrain.yml").read_text())
    on = rt.get("on", rt.get(True))
    assert "schedule" in on and "workflow_dispatch" in on
    blob = (W / "retrain.yml").read_text()
    assert "retrain" in blob and "upload-artifact" in blob
