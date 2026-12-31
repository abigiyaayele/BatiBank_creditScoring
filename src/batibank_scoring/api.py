"""Scoring API. It builds features with the same code as training."""

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import AwareDatetime, BaseModel, Field

from batibank_scoring.config import load_settings
from batibank_scoring.features import build_features
from batibank_scoring.policy import decide
from batibank_scoring.scorecard import Scorecard

NOTICE = (
    "Risk is the estimated chance that the customer makes no payment on the platform in the "
    "outcome window. It is a proxy, not a probability of loan default."
)


class Transaction(BaseModel):
    transaction_id: str = Field(min_length=1)
    time: AwareDatetime
    amount: float = Field(description="Positive for a payment, negative for money coming in")
    product_category: str = Field(min_length=1)
    provider_id: str = Field(min_length=1)


class ScoreRequest(BaseModel):
    customer_id: str = Field(min_length=1)
    as_of: AwareDatetime | None = Field(None, description="Scoring time; now by default")
    transactions: list[Transaction] = Field(min_length=1, max_length=10_000)


class ScoreResponse(BaseModel):
    customer_id: str
    decision: Literal["offer", "review"]
    score: int | None = Field(description="Higher is safer; empty if there was no recent activity")
    risk: float | None
    band: str | None
    limit_ugx: int
    days: int
    reasons: list[str]
    notice: str = NOTICE


class Health(BaseModel):
    status: Literal["ok"]
    trained_as_of: str
    trained_on_original_data: bool


def create_app(model: Path, config: Path) -> FastAPI:
    """The scorecard is read once, at start, so a missing file stops the service at once."""
    card, details = Scorecard.load(model)
    policy = load_settings(config).policy
    app = FastAPI(title="Bati Bank customer risk scoring", description=NOTICE, version="1.0.0")

    @app.get("/health")
    def health() -> Health:
        return Health(
            status="ok",
            trained_as_of=details["trained_as_of"],
            trained_on_original_data=details["original_data"],
        )

    @app.get("/scorecard")
    def scorecard() -> dict[str, dict[str, list[float]]]:
        """The points for each feature. A bin's limit belongs to the bin below it."""
        return {
            name: {"limits": bins.edges, "points": [float(p) for p in card.points_[name]]}
            for name, bins in card.bins_.items()
        }

    @app.post("/score")
    def score(request: ScoreRequest) -> ScoreResponse:
        ids = [t.transaction_id for t in request.transactions]
        if len(set(ids)) != len(ids):
            raise HTTPException(422, "A transaction_id appears more than once")
        if any(t.amount == 0 for t in request.transactions):
            raise HTTPException(422, "An amount cannot be zero")
        as_of = pd.Timestamp(request.as_of or datetime.now(UTC)).tz_convert("UTC")
        frame = pd.DataFrame(
            {
                "CustomerId": request.customer_id,
                "TransactionStartTime": pd.to_datetime(
                    [t.time for t in request.transactions], utc=True
                ),
                "Amount": [t.amount for t in request.transactions],
                "ProductCategory": [t.product_category for t in request.transactions],
                "ProviderId": [t.provider_id for t in request.transactions],
            }
        )
        features = build_features(frame, as_of, details["observation_days"])
        if features.empty:
            return ScoreResponse(
                customer_id=request.customer_id, decision="review", score=None, risk=None,
                band=None, limit_ugx=0, days=0,
                reasons=[f"No transaction in the last {details['observation_days']} days"],
            )  # fmt: skip
        row = decide(card, features, policy).iloc[0]
        return ScoreResponse(customer_id=request.customer_id, **{str(k): v for k, v in row.items()})

    return app


def from_environment() -> FastAPI:
    """Entry point for ``uvicorn --factory``."""
    return create_app(
        Path(os.environ.get("SCORECARD_PATH", "models/scorecard.json")),
        Path(os.environ.get("CONFIG_PATH", "configs/scoring.toml")),
    )
