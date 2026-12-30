"""Command line interface.

python -m btc_forecast run|train|promote|predict|backtest|monitor|serve|retrain|retrain-loop ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load_df(settings, csv_path: str | None = None):
    from . import data

    return data.load_snapshot(csv_path or settings.paths.data)


def _parse_floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def _cmd_run(a) -> int:
    from . import benchmark, data, plots

    df = data.download() if a.download else data.load_snapshot(a.data)
    res = benchmark.run_benchmark(df, seeds=a.seeds, epochs=a.epochs, units=a.units, use_lstm=not a.no_lstm,
                                  log=print)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plot = res.pop("_plot")
    res.pop("_oof", None)
    (out / "btc.json").write_text(json.dumps(res, indent=2, default=float))
    md = benchmark.to_markdown(res)
    (out / "btc.md").write_text(md)
    print(md)
    if a.docs:
        d = Path(a.docs)
        d.mkdir(parents=True, exist_ok=True)
        res["_plot"] = plot
        plots.plot_last_fold(res, str(d / "last_fold.png"))
        plots.plot_ratio_bars(benchmark.aggregate(res), str(d / "rmse_ratio.png"))
    print(f"runtime: {res['runtime_s']:.0f} s")
    return 0


def _cmd_train(a) -> int:
    from . import training
    from .config import load_settings

    s = load_settings(a.config)
    if a.no_lstm:
        s.training.use_lstm = False
    if a.no_track:
        s.tracking.enabled = False
    download = True if s.data.source == "download" else False
    out = training.retrain(s, download=download, log=print)
    print(json.dumps(out, default=str))
    return 0


def _cmd_promote(a) -> int:
    from .config import load_settings
    from .registry import Registry

    s = load_settings(a.config)
    reg = Registry(Path(s.paths.artifacts_dir) / "registry.json")
    if a.rollback is not None:
        version = None if a.rollback == "__auto__" else a.rollback
        champ = reg.rollback(version)
        print(json.dumps(champ, default=str))
        return 0
    print(json.dumps({"champion": reg.champion(), "history": reg.history()}, default=str))
    return 0


def _cmd_predict(a) -> int:
    from .config import load_settings
    from .service.state import ChampionState

    s = load_settings(a.config)
    lookback = s.data.lookback
    last_close: float | None = None
    if a.returns is not None:
        values = _parse_floats(a.returns)
        if len(values) < lookback:
            print(f"error: need at least {lookback} returns, got {len(values)}")
            return 1
        returns = np.asarray(values[-lookback:], dtype=float)
    elif a.closes is not None:
        closes = np.asarray(_parse_floats(a.closes), dtype=float)
        if len(closes) < lookback + 1:
            print(f"error: need at least {lookback + 1} closes, got {len(closes)}")
            return 1
        closes = closes[-(lookback + 1):]
        returns = np.diff(np.log(closes))
        last_close = float(closes[-1])
    elif a.csv is not None:
        df = _load_df(s, a.csv)
        closes = df["Close"].to_numpy(dtype=float)
        if len(closes) < lookback + 1:
            print(f"error: need at least {lookback + 1} rows in CSV")
            return 1
        closes = closes[-(lookback + 1):]
        returns = np.diff(np.log(closes))
        last_close = float(closes[-1])
    else:
        print("error: provide --returns, --closes or --csv")
        return 1
    state = ChampionState(s)
    state.refresh(force=True)
    ok, reason = state.ready()
    if not ok or state.model is None:
        print(json.dumps({"error": "model_not_ready", "reason": reason}))
        return 1
    pred = state.predict_returns(returns)
    direction = "up" if pred > 0 else "down" if pred < 0 else "flat"
    body = {
        "prediction_log_return": pred,
        "predicted_price": float(last_close * np.exp(pred)) if last_close is not None else None,
        "direction": direction,
        "model_id": state.model_id,
        "model_version": state.model_version,
        "served_by": state.served_by,
        "lookback": lookback,
    }
    print(json.dumps(body))
    return 0


def _cmd_backtest(a) -> int:
    from . import backtest, benchmark, plots
    from .config import load_settings

    s = load_settings(a.config)
    use_lstm = s.training.use_lstm and not a.no_lstm
    df = _load_df(s)
    res = benchmark.run_benchmark(
        df,
        seeds=s.training.seeds,
        epochs=s.training.epochs,
        units=s.training.units,
        use_lstm=use_lstm,
        lookback=s.data.lookback,
        n_folds=s.training.n_folds,
        initial_train_frac=s.training.initial_train_frac,
        log=None,
    )
    out = backtest.run_backtest(
        res,
        cost_bps=s.backtest.cost_bps,
        slippage_bps=s.backtest.slippage_bps,
        threshold=s.backtest.threshold,
        long_only=s.backtest.long_only,
        models=a.model or None,
    )
    out_dir = Path(a.out or s.paths.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "backtest.json").write_text(json.dumps(out, indent=2, default=float))
    curves = {name: entry["equity_curve"] for name, entry in out["models"].items()}
    curves["Buy and hold"] = out["buy_and_hold"]["equity_curve"]
    docs_dir = Path(a.docs or s.paths.docs_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)
    plots.plot_equity(curves, str(docs_dir / "equity_curve.png"))
    summary = {
        "config": out["config"],
        "models": {name: entry["metrics"] for name, entry in out["models"].items()},
        "buy_and_hold": out["buy_and_hold"]["metrics"],
    }
    print(json.dumps(summary, indent=2, default=float))
    return 0


def _cmd_monitor(a) -> int:
    from . import data, monitor
    from .config import load_settings

    s = load_settings(a.config)
    df = _load_df(s, a.csv)
    r = data.log_returns(df["Close"].to_numpy(dtype=float))
    n_train = int(len(r) * s.training.initial_train_frac)
    reference = r[:n_train][-s.monitoring.reference_days:]
    current = r[-s.monitoring.current_days:]
    performance = None
    if a.predictions:
        import pandas as pd

        try:
            preds = pd.read_csv(a.predictions)
            preds = preds.tail(s.monitoring.current_days)
            performance = monitor.performance_vs_naive(preds["actual_ret"].to_numpy(dtype=float),
                                                      preds["pred_ret"].to_numpy(dtype=float))
        except (KeyError, ValueError, OSError) as exc:
            print(f"error: predictions file must be a CSV with pred_ret,actual_ret columns: {exc}")
            return 1
    rep = monitor.build_drift_report(
        reference,
        current,
        performance=performance,
        psi_bins=s.monitoring.psi_bins,
        psi_warn=s.monitoring.psi_warn,
        psi_alert=s.monitoring.psi_alert,
    )
    if a.out:
        out_path = Path(a.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    else:
        monitor.write_report(rep, s.paths.reports_dir)
    print(json.dumps(rep, default=str))
    return 0


def _cmd_serve(a) -> int:
    import uvicorn

    from .config import load_settings
    from .service.api import create_app

    s = load_settings(a.config)
    host = a.host or s.service.host
    port = a.port or s.service.port
    uvicorn.run(create_app(s), host=host, port=port)
    return 0


def _cmd_retrain(a) -> int:
    from . import training
    from .config import load_settings

    s = load_settings(a.config)
    if getattr(a, "no_lstm", False):
        s.training.use_lstm = False
    if getattr(a, "no_track", False):
        s.tracking.enabled = False
    download = True if a.download else None
    out = training.retrain(s, download=download, log=print)
    print(json.dumps(out, default=str))
    return 0


def _cmd_retrain_loop(a) -> int:
    from . import training
    from .config import load_settings
    from .scheduler import run_retrain_loop

    s = load_settings(a.config)
    if a.no_lstm:
        s.training.use_lstm = False

    def retrain_fn():
        return training.retrain(s, download=(True if s.data.source == "download" else False), log=print)

    run_retrain_loop(a.interval_hours, max_iterations=a.max_iterations, retrain_fn=retrain_fn, log=print)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="btc_forecast")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run the walk-forward benchmark")
    run.add_argument("--seeds", type=int, default=5)
    run.add_argument("--epochs", type=int, default=30)
    run.add_argument("--units", type=int, default=32)
    run.add_argument("--no-lstm", action="store_true")
    run.add_argument("--download", action="store_true", help="fetch fresh data with yfinance instead of the snapshot")
    run.add_argument("--data", default=None, help="path to a Date,Open,High,Low,Close,Volume CSV")
    run.add_argument("--out", default="results")
    run.add_argument("--docs", default="docs", help="where figures go ('' to skip)")
    run.set_defaults(func=_cmd_run)

    train = sub.add_parser("train", help="evaluate candidates, apply the gate, save artifacts")
    train.add_argument("--config", default=None)
    train.add_argument("--no-lstm", action="store_true")
    train.add_argument("--no-track", action="store_true")
    train.set_defaults(func=_cmd_train)

    promote = sub.add_parser("promote", help="show registry or roll back the champion")
    promote.add_argument("--config", default=None)
    promote.add_argument("--list", action="store_true")
    promote.add_argument("--rollback", nargs="?", const="__auto__", default=None, metavar="VERSION")
    promote.set_defaults(func=_cmd_promote)

    predict = sub.add_parser("predict", help="predict next-day log return with the champion model")
    predict.add_argument("--config", default=None)
    predict.add_argument("--returns", default=None, help="comma separated recent log returns")
    predict.add_argument("--closes", default=None, help="comma separated recent closes")
    predict.add_argument("--csv", default=None, help="CSV with a Close column; uses the most recent rows")
    predict.set_defaults(func=_cmd_predict)

    bt = sub.add_parser("backtest", help="cost-aware walk-forward backtest")
    bt.add_argument("--config", default=None)
    bt.add_argument("--no-lstm", action="store_true")
    bt.add_argument("--model", action="append", default=None, help="model name filter (repeatable)")
    bt.add_argument("--out", default=None)
    bt.add_argument("--docs", default=None, help="directory for the equity curve figure")
    bt.set_defaults(func=_cmd_backtest)

    mon = sub.add_parser("monitor", help="compute input drift report (PSI/KS)")
    mon.add_argument("--config", default=None)
    mon.add_argument("--csv", default=None)
    mon.add_argument("--out", default=None)
    mon.add_argument("--predictions", default=None,
                     help="optional CSV with pred_ret,actual_ret columns to attach rolling performance vs naive")
    mon.set_defaults(func=_cmd_monitor)

    serve = sub.add_parser("serve", help="run the FastAPI inference service")
    serve.add_argument("--config", default=None)
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.set_defaults(func=_cmd_serve)

    retrain = sub.add_parser("retrain", help="retrain candidates from configured data source")
    retrain.add_argument("--config", default=None)
    retrain.add_argument("--download", action="store_true")
    retrain.add_argument("--no-lstm", action="store_true")
    retrain.add_argument("--no-track", action="store_true")
    retrain.set_defaults(func=_cmd_retrain)

    loop = sub.add_parser("retrain-loop", help="periodic retraining loop")
    loop.add_argument("--config", default=None)
    loop.add_argument("--interval-hours", type=float, default=24.0)
    loop.add_argument("--max-iterations", type=int, default=None)
    loop.add_argument("--no-lstm", action="store_true")
    loop.set_defaults(func=_cmd_retrain_loop)

    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    return a.func(a)
