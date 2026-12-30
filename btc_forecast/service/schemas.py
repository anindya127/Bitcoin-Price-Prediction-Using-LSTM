"""Request/response schemas for the inference API."""
from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    returns: list[float] | None = None
    closes: list[float] | None = None

    @model_validator(mode="after")
    def _validate_inputs(self) -> "PredictRequest":
        if (self.returns is None) == (self.closes is None):
            raise ValueError("provide exactly one of 'returns' or 'closes'")
        values = self.returns if self.returns is not None else self.closes
        if not values:
            raise ValueError("input array must be non-empty")
        if not all(math.isfinite(v) for v in values):
            raise ValueError("all input values must be finite")
        if self.closes is not None and not all(v > 0 for v in self.closes):
            raise ValueError("closes must be all > 0")
        return self


class PredictResponse(BaseModel):
    prediction_log_return: float
    predicted_price: float | None
    direction: Literal["up", "down", "flat"]
    model_id: str
    model_version: str
    served_by: Literal["champion", "naive-fallback"]
    lookback: int
    request_id: str
