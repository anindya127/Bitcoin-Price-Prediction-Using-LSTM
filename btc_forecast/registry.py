"""Champion registry and statistical promotion gate.

The naive model is the built-in default champion. A candidate replaces it only if it beats naive
out-of-sample: pooled RMSE ratio <= max_rmse_ratio AND Diebold-Mariano p < dm_alpha AND DM stat < 0.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CHAMPION: dict[str, Any] = {
    "model_name": "Naive (random walk)",
    "slug": "naive-random-walk",
    "version": "builtin-naive",
    "source": "builtin",
    "requires": [],
    "metrics": {},
}


class RegistryCorruptError(Exception):
    """Registry file exists but is not valid registry JSON."""


@dataclass
class GateDecision:
    promoted: bool
    reasons: list[str]
    rmse_ratio: float
    dm_stat: float
    dm_p: float


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def evaluate_gate(pooled: dict, *, max_rmse_ratio: float = 0.98, dm_alpha: float = 0.05) -> GateDecision:
    ratio = _to_float(pooled.get("rmse_ratio_vs_naive"))
    stat = _to_float(pooled.get("dm_stat"))
    p = _to_float(pooled.get("dm_p"))
    reasons: list[str] = []
    if not all(math.isfinite(v) for v in (ratio, stat, p)):
        reasons.append("non-finite metrics")
    else:
        if ratio > max_rmse_ratio:
            reasons.append(f"rmse_ratio {ratio:.3f} > {max_rmse_ratio:.3f}")
        if p >= dm_alpha:
            reasons.append(f"dm_p {p:.4f} >= {dm_alpha:.4f}")
        if stat >= 0:
            reasons.append(f"dm_stat {stat:.3f} >= 0 (candidate not better than naive)")
    return GateDecision(promoted=not reasons, reasons=reasons, rmse_ratio=ratio, dm_stat=stat, dm_p=p)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class Registry:
    """JSON file: {"current": champion entry, "history": [decision, ...]} with atomic writes."""

    def __init__(self, path: str | Path = "artifacts/registry.json"):
        self.path = Path(path)

    def _empty(self) -> dict:
        return {"current": dict(DEFAULT_CHAMPION), "history": []}

    def _read(self) -> dict:
        if not self.path.exists():
            return self._empty()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RegistryCorruptError(f"invalid registry JSON at {self.path}: {exc}") from exc
        if not isinstance(data, dict) or "current" not in data or "history" not in data:
            raise RegistryCorruptError(f"invalid registry structure at {self.path}")
        current = data["current"]
        history = data["history"]
        valid_current = (
            isinstance(current, dict)
            and isinstance(current.get("slug"), str) and bool(current["slug"])
            and isinstance(current.get("version"), str) and bool(current["version"])
            and isinstance(current.get("source"), str) and bool(current["source"])
        )
        if not valid_current or not isinstance(history, list) or not all(isinstance(h, dict) for h in history):
            raise RegistryCorruptError(f"invalid registry structure at {self.path}")
        return data

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, self.path)

    def champion(self) -> dict:
        return dict(self._read()["current"])

    def history(self) -> list[dict]:
        return list(self._read()["history"])

    def record_decision(self, *, candidate: dict, decision: GateDecision, metrics: dict) -> dict:
        data = self._read()
        ts = _utc_now()
        entry = {
            "ts": ts,
            "model_name": candidate.get("model_name"),
            "slug": candidate.get("slug"),
            "version": candidate.get("version"),
            "promoted": bool(decision.promoted),
            "reasons": list(decision.reasons),
            "rmse_ratio": decision.rmse_ratio,
            "dm_stat": decision.dm_stat,
            "dm_p": decision.dm_p,
            "metrics": metrics,
            "candidate": dict(candidate),
        }
        data["history"].append(entry)
        if decision.promoted and data["current"].get("version") != candidate.get("version"):
            gate = {
                "rmse_ratio": decision.rmse_ratio,
                "dm_stat": decision.dm_stat,
                "dm_p": decision.dm_p,
                "reasons": list(decision.reasons),
            }
            data["current"] = {**candidate, "promoted_at": ts, "gate": gate}
        self._write(data)
        return dict(data["current"])

    def rollback(self, version: str | None = None) -> dict:
        data = self._read()
        current_version = data["current"].get("version")
        if version in ("builtin-naive", DEFAULT_CHAMPION["version"]):
            data["current"] = dict(DEFAULT_CHAMPION)
            self._write(data)
            return dict(data["current"])
        promoted = [h for h in data["history"] if h.get("promoted") and h.get("candidate")]
        if version is None:
            prior = [h for h in promoted if h["version"] != current_version]
            if not prior:
                data["current"] = dict(DEFAULT_CHAMPION)
                self._write(data)
                return dict(data["current"])
            target = prior[-1]
        else:
            matching = [h for h in promoted if h["version"] == version]
            if not matching:
                raise ValueError(f"no promoted registry entry for version {version!r}")
            target = matching[-1]
        gate = {
            "rmse_ratio": target["rmse_ratio"],
            "dm_stat": target["dm_stat"],
            "dm_p": target["dm_p"],
            "reasons": list(target.get("reasons", [])),
        }
        data["current"] = {**target["candidate"], "promoted_at": target["ts"], "gate": gate}
        self._write(data)
        return dict(data["current"])

    def mtime(self) -> float:
        try:
            return self.path.stat().st_mtime
        except FileNotFoundError:
            return 0.0
