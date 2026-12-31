from dataclasses import replace

import pandas as pd
import pytest

from batibank_scoring.config import (
    DEFAULT_BANDS,
    Band,
    PolicySettings,
    Settings,
)
from batibank_scoring.labels import make_snapshot
from batibank_scoring.policy import decide
from batibank_scoring.scorecard import Scorecard

POLICY = Settings().policy


@pytest.fixture(scope="module")
def scored(transactions):
    snapshot = make_snapshot(transactions, pd.Timestamp("2018-12-15", tz="UTC"), Settings())
    card = Scorecard().fit(snapshot.features, snapshot.label)
    return card, snapshot.features, decide(card, snapshot.features, POLICY)


def test_limits_follow_the_written_rules(scored):
    _, features, decisions = scored
    shares = {band.name: band.limit_share for band in POLICY.bands}
    offers = decisions[decisions["decision"] == "offer"]
    assert set(offers["band"]) == {"A", "B", "C"}
    allowed = features.loc[offers.index, "spend_total"] * offers["band"].map(shares)
    assert (offers["limit_ugx"] <= allowed).all()
    assert (offers["limit_ugx"] % POLICY.round_to == 0).all()
    assert offers["limit_ugx"].between(POLICY.min_limit, POLICY.max_limit).all()


def test_high_risk_and_thin_histories_go_to_a_person(scored):
    _, features, decisions = scored
    thin = features["payments"] + features["money_in_count"] < POLICY.min_transactions
    assert thin.any()
    review = decisions[thin | (decisions["band"] == "D")]
    assert (review["decision"] == "review").all()
    assert (review[["limit_ugx", "days"]] == 0).all(axis=None)


def test_a_big_spender_is_capped(scored):
    card, features, decisions = scored
    best = decisions.index[decisions["band"] == "A"][:1]
    rich = features.loc[best].assign(spend_total=1e9)
    assert decide(card, rich, POLICY)["limit_ugx"].max() <= POLICY.max_limit


def test_reasons_are_the_largest_losses_in_order(scored):
    card, features, decisions = scored
    lost = card.points_lost(features).iloc[0].sort_values(ascending=False)
    reasons = decisions["reasons"].iloc[0]
    expected = [value for value in lost.head(3) if value > 0]
    for value, reason in zip(expected, reasons, strict=True):
        assert f"({-value} points)" in reason


def test_unsafe_policies_are_refused():
    with pytest.raises(ValueError, match="longer than the outcome window"):
        replace(Settings(), policy=PolicySettings((Band("A", 0.1, 0.5, 60),)))
    with pytest.raises(ValueError, match="lowest risk"):
        PolicySettings(DEFAULT_BANDS[::-1])
