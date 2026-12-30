import math

import numpy as np
import pytest

from btc_forecast import backtest, benchmark


def test_positions_threshold_and_long_only():
    p = np.array([0.01, -0.02, 0.0, 0.001, -0.003])
    assert list(backtest.positions_from_forecasts(p, threshold=0.005)) == [1, -1, 0, 0, 0]
    assert list(backtest.positions_from_forecasts(p, threshold=0.005, long_only=True)) == [1, 0, 0, 0, 0]
    assert list(backtest.positions_from_forecasts(p, threshold=0.0)) == [1, -1, 0, 1, -1]


def test_costs_and_equity_accounting():
    r = math.exp(0.01) - 1
    res = backtest.backtest_strategy(np.array([0.01, 0.01]), np.array([0.5, 0.5]),
                                     cost_bps=10.0, slippage_bps=5.0)
    e0 = 1 + r - 0.0015
    e1 = e0 * (1 + r)
    assert res["equity_curve"][0] == pytest.approx(e0)
    assert res["equity_curve"][1] == pytest.approx(e1)
    assert res["n_trades"] == 1 and res["hit_rate"] == pytest.approx(1.0)
    assert res["exposure"] == pytest.approx(1.0)


def test_position_flip_charges_full_turnover():
    res = backtest.backtest_strategy(np.array([0.01, -0.01]), np.array([0.5, -0.5]),
                                     cost_bps=10.0, slippage_bps=5.0)
    r = math.exp(0.01) - 1
    rn = math.exp(-0.01) - 1
    e0 = 1 + r - 0.0015
    e1 = e0 * (1 - rn - 2 * 0.0015)  # short position profits from the -1% day
    assert res["equity_curve"][1] == pytest.approx(e1)
    assert res["n_trades"] == 2


def test_flat_market_metrics_are_finite():
    z = np.zeros(50)
    res = backtest.backtest_strategy(z, np.full(50, 0.1), cost_bps=10.0, slippage_bps=5.0)
    assert math.isfinite(res["sharpe"]) and res["sharpe"] == 0.0
    assert res["max_drawdown"] == pytest.approx(0.0)
    assert res["total_return"] == pytest.approx(-0.0015)


def test_run_backtest_over_benchmark_folds(random_walk_df):
    res = benchmark.run_benchmark(random_walk_df, use_lstm=False, lookback=20, n_folds=3)
    out = backtest.run_backtest(res, cost_bps=10.0, slippage_bps=5.0, models=["Naive (random walk)"])
    assert "Naive (random walk)" in out["models"] and "buy_and_hold" in out
    naive = out["models"]["Naive (random walk)"]
    assert naive["metrics"]["n_trades"] == 0
    assert len(naive["equity_curve"]) == len(res["_oof"]["actual_ret"])
    assert len(out["buy_and_hold"]["equity_curve"]) == len(res["_oof"]["actual_ret"])
