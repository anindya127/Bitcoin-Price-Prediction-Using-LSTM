from btc_forecast.scheduler import run_retrain_loop


def test_loop_runs_max_iterations_and_sleeps_between():
    calls, sleeps = [], []

    def retrain_fn():
        calls.append(1)
        return {"champion": {"version": "builtin-naive"}}

    n = run_retrain_loop(2.0, max_iterations=3, retrain_fn=retrain_fn, sleep_fn=sleeps.append, log=lambda *_: None)
    assert n == 3 and len(calls) == 3
    assert sleeps == [7200.0, 7200.0]


def test_loop_survives_exceptions():
    calls = []

    def boom():
        calls.append(1)
        raise RuntimeError("data down")

    n = run_retrain_loop(1.0, max_iterations=2, retrain_fn=boom, sleep_fn=lambda s: None, log=lambda *_: None)
    assert n == 2 and len(calls) == 2
