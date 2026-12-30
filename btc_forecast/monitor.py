"""Input-drift and performance monitoring: PSI, KS, drift report."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from . import data
from .config import Settings


def psi(reference: Any, current: Any, *, bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index over quantile bins of the reference window."""
    ref = np.asarray(reference, dtype=float).ravel()
    cur = np.asarray(current, dtype=float).ravel()
    if ref.size == 0 or cur.size == 0:
        return 0.0
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if edges.size < 2:
        return 0.0  # constant reference: no binning possible, no measurable shift
    full_edges = np.concatenate(([-np.inf], edges[1:-1], [np.inf]))
    ref_counts = np.histogram(ref, bins=full_edges)[0].astype(float)
    cur_counts = np.histogram(cur, bins=full_edges)[0].astype(float)
    ref_prop = np.clip(ref_counts / max(ref_counts.sum(), 1.0), eps, None)
    cur_prop = np.clip(cur_counts / max(cur_counts.sum(), 1.0), eps, None)
    return float(np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop)))


def ks_test(reference: Any, current: Any) -> dict:
    from scipy.stats import ks_2samp

    res = ks_2samp(np.asarray(reference, dtype=float), np.asarray(current, dtype=float))
    return {"stat": float(res.statistic), "p": float(res.pvalue)}


def drift_level(value: float, *, warn: float = 0.10, alert: float = 0.25) -> Literal["ok", "warn", "alert"]:
    if value >= alert:
        return "alert"
    if value >= warn:
        return "warn"
    return "ok"


def performance_vs_naive(actual_ret: Any, pred_ret: Any) -> dict:
    """Out-of-sample forecast error vs the naive (zero log return) forecast, when labels are available."""
    from . import metrics

    a = np.asarray(actual_ret, dtype=float).ravel()
    p = np.asarray(pred_ret, dtype=float).ravel()
    if a.size != p.size:
        raise ValueError("actual_ret and pred_ret must have the same length")
    if a.size == 0:
        return {"n": 0, "rmse_ret": None, "rmse_naive": None, "rmse_ratio_vs_naive": None,
                "mae_ret": None, "dir_acc": None}
    rmse_ret = metrics.rmse(a, p)
    rmse_naive = metrics.rmse(a, np.zeros_like(a))
    dir_acc = metrics.directional_accuracy(a, p)
    return {
        "n": int(a.size),
        "rmse_ret": rmse_ret,
        "rmse_naive": rmse_naive,
        "rmse_ratio_vs_naive": (rmse_ret / rmse_naive) if rmse_naive > 0 else None,
        "mae_ret": metrics.mae(a, p),
        "dir_acc": None if np.isnan(dir_acc) else dir_acc,
    }


def reference_returns(settings: Settings) -> np.ndarray:
    """Last `reference_days` log returns of the initial training portion of the snapshot."""
    df = data.load_snapshot(settings.paths.data)
    r = data.log_returns(df["Close"].to_numpy(dtype=float))
    n_train = int(len(r) * settings.training.initial_train_frac)
    return r[:n_train][-settings.monitoring.reference_days:]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def build_drift_report(
    reference: Any,
    current: Any,
    *,
    model: dict | None = None,
    performance: dict | None = None,
    psi_bins: int = 10,
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
) -> dict:
    ref = np.asarray(reference, dtype=float).ravel()
    cur = np.asarray(current, dtype=float).ravel()
    value = psi(ref, cur, bins=psi_bins)
    return {
        "schema_version": 1,
        "generated_at": _utc_now(),
        "drift_level": drift_level(value, warn=psi_warn, alert=psi_alert),
        "psi": float(value),
        "ks": ks_test(ref, cur),
        "windows": {
            "reference": {"n": int(ref.size), "mean": float(ref.mean()) if ref.size else 0.0,
                          "std": float(ref.std()) if ref.size else 0.0},
            "current": {"n": int(cur.size), "mean": float(cur.mean()) if cur.size else 0.0,
                        "std": float(cur.std()) if cur.size else 0.0},
        },
        "model": model or {},
        "performance": performance,
    }


def write_report(report: dict, reports_dir: str | Path, prefix: str = "monitor") -> Path:
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"{prefix}_{ts}.json"
    import json

    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path
