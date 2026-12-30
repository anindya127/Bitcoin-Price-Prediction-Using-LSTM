import io
import json
import logging

from btc_forecast.logging_utils import JsonFormatter, configure_logging, get_logger


def test_json_formatter_includes_extra_fields():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    log = logging.getLogger("btc_forecast.test_json")
    log.handlers[:] = [handler]
    log.setLevel(logging.INFO)
    log.info("hello", extra={"request_id": "abc123", "n": 3})
    rec = json.loads(stream.getvalue().strip())
    assert rec["level"] == "INFO" and rec["logger"] == "btc_forecast.test_json"
    assert rec["message"] == "hello" and rec["request_id"] == "abc123" and rec["n"] == 3
    assert "ts" in rec


def test_configure_logging_plain_text():
    configure_logging(level="INFO", json_logs=False)
    log = get_logger("btc_forecast.test_plain")
    assert log.isEnabledFor(logging.INFO)
    handler = logging.getLogger().handlers[0]
    assert not isinstance(handler.formatter, JsonFormatter)
