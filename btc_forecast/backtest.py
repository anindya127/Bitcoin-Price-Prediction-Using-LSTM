"""Cost-aware strategy backtest over walk-forward out-of-sample predictions."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

DAYS_PER_YEAR = 365.25


def positions_from_forecasts(pred_ret: Any, *, threshold: float = 0.0, long_only: bool = False) -> np.ndarray:
    """+1 where pred > threshold, -1 where pred < -threshold, else flat (0)."""
    p = np.asarray(pred_ret, dtype=float)
    pos = np.zeros(len(p), dtype=int)
    pos[p > threshold] = 1
    pos[p < -threshold] = -1
    if long_only:
        pos = np.maximum(pos, 0)
    return pos


def _summary(equity_curve: list[float], pnl: np.ndarray, simple: np.ndarray, pos: np.ndarray, actual_ret: np.ndarray,
             dpos: np.ndarray) -> dict:
    n = len(pnl)
    if n == 0:
        return {
            "equity_curve": [], "total_return": 0.0, "cagr": 0.0, "sharpe": 0.0, "max_drawdown": 0.0,
            "turnover": 0.0, "n_trades": 0, "hit_rate": None, "exposure": 0.0,
        }
    equity = np.asarray(equity_curve, dtype=float)
    total_return = float(equity[-1] - 1.0)
    cagr = float(equity[-1] ** (DAYS_PER_YEAR / n) - 1.0) if equity[-1] > 0 else -1.0
    # Sharpe of net PnL; a zero-variance market has no risk to measure, so report 0.0
    if n < 2 or float(np.std(simple, ddof=1)) == 0.0 or float(np.std(pnl, ddof=1)) == 0.0:
        sharpe = 0.0
    else:
        sharpe = float(np.mean(pnl) / np.std(pnl, ddof=1) * math.sqrt(DAYS_PER_YEAR))
    peak = np.maximum.accumulate(equity)
    max_drawdown = float(np.min(equity / peak - 1.0))
    turnover = float(np.sum(dpos) / (n / DAYS_PER_YEAR))
    n_trades = int(np.sum(dpos > 0))
    mask = pos != 0
    hit_rate = float(np.mean(np.sign(pos[mask]) == np.sign(actual_ret[mask]))) if mask.any() else None
    exposure = float(np.mean(pos != 0))
    return {
        "equity_curve": [float(x) for x in equity],
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "turnover": turnover,
        "n_trades": n_trades,
        "hit_rate": hit_rate,
        "exposure": exposure,
    }


def backtest_strategy(
    actual_ret: Any,
    pred_ret: Any,
    *,
    cost_bps: float = 10.0,
    slippage_bps: float = 5.0,
    threshold: float = 0.0,
    long_only: bool = False,
) -> dict:
    """Positions taken at close t earn the next-day return actual_ret[t]; costs charged on position changes."""
    a = np.asarray(actual_ret, dtype=float)
    pos = positions_from_forecasts(pred_ret, threshold=threshold, long_only=long_only).astype(float)
    n = len(a)
    if n == 0:
        return _summary([], np.array([]), np.array([]), np.array([]), np.array([]), np.array([]))
    cost_rate = (cost_bps + slippage_bps) / 1e4
    simple = np.exp(a) - 1.0
    prev_pos = np.concatenate([[0.0], pos[:-1]])
    dpos = np.abs(pos - prev_pos)
    pnl = pos * simple - dpos * cost_rate
    equity = np.cumprod(1.0 + pnl)
    return _summary([float(x) for x in equity], pnl, simple, pos, a, dpos)


def _split_metrics(res: dict) -> dict:
    return {"metrics": {k: v for k, v in res.items() if k != "equity_curve"}, "equity_curve": res["equity_curve"]}


def run_backtest(
    result: dict,
    *,
    cost_bps: float = 10.0,
    slippage_bps: float = 5.0,
    threshold: float = 0.0,
    long_only: bool = False,
    models: list[str] | None = None,
) -> dict:
    """Backtest every (selected) model's walk-forward OOF forecasts plus buy-and-hold."""
    oof = result.get("_oof") or {}
    actual = np.asarray(oof.get("actual_ret", []), dtype=float)
    preds = oof.get("preds", {})
    names = list(preds) if models is None else [m for m in models if m in preds]
    out: dict[str, Any] = {
        "config": {"cost_bps": cost_bps, "slippage_bps": slippage_bps, "threshold": threshold,
                   "long_only": long_only, "n_days": int(len(actual))},
        "models": {},
        "buy_and_hold": {},
    }
    for name in names:
        seed = min(preds[name])
        res = backtest_strategy(actual, np.asarray(preds[name][seed], dtype=float), cost_bps=cost_bps,
                                slippage_bps=slippage_bps, threshold=threshold, long_only=long_only)
        out["models"][name] = _split_metrics(res)
    bh = backtest_strategy(actual, np.ones(len(actual)), cost_bps=cost_bps, slippage_bps=slippage_bps,
                           threshold=0.0, long_only=False)
    out["buy_and_hold"] = _split_metrics(bh)
    return out
