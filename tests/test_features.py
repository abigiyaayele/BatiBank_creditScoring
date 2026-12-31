import pandas as pd
import pytest
from conftest import payments

from batibank_scoring.features import FEATURES, build_features

AS_OF = pd.Timestamp("2019-01-31", tz="UTC")


def test_values_for_a_customer_worked_out_by_hand():
    rows = payments(
        [
            ("a", "2019-01-11", 100),  # 20 days before
            ("a", "2019-01-26", 300),  # 5 days before
            ("a", "2019-01-26 12:00", -400),  # money in
        ]
    )
    customer = build_features(rows, AS_OF, 30).loc["a"]
    assert customer["recency_days"] == 4.5
    assert customer["payments"] == 2
    assert customer["spend_total"] == 400
    assert customer["spend_median"] == 200
    assert customer["money_in_count"] == 1
    assert customer["money_in_ratio"] == 0.5
    assert customer["longest_gap_days"] == 15
    assert customer["active_weeks"] == 2
    assert customer["last_week_share"] == pytest.approx(2 / 3)


def test_the_silence_before_scoring_counts_as_a_gap():
    rows = payments([("a", "2019-01-10", 50), ("a", "2019-01-11", 50)])
    assert build_features(rows, AS_OF, 30).loc["a", "longest_gap_days"] == 20


def test_nothing_on_or_after_the_scoring_date_is_used(transactions):
    as_of = pd.Timestamp("2019-01-14", tz="UTC")
    past = transactions[transactions["TransactionStartTime"] < as_of]
    pd.testing.assert_frame_equal(
        build_features(transactions, as_of, 30), build_features(past, as_of, 30)
    )
    exactly_then = payments([("a", "2019-01-31", 10)])
    assert build_features(exactly_then, AS_OF, 30).empty


def test_customers_outside_the_window_are_not_scored():
    rows = payments([("old", "2018-12-01", 10), ("new", "2019-01-20", 10)])
    assert list(build_features(rows, AS_OF, 30).index) == ["new"]


def test_money_in_only_gives_no_missing_values():
    features = build_features(payments([("a", "2019-01-20", -10)]), AS_OF, 30)
    assert features.loc["a", "payments"] == 0
    assert features.loc["a", "money_in_ratio"] == 1
    assert features.notna().all(axis=None)


def test_row_order_does_not_matter(transactions):
    as_of = pd.Timestamp("2019-01-14", tz="UTC")
    shuffled = transactions.sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(
        build_features(transactions, as_of, 30), build_features(shuffled, as_of, 30)
    )


def test_fraud_flag_is_never_a_feature(transactions):
    as_of = pd.Timestamp("2019-01-14", tz="UTC")
    without = transactions.drop(columns="FraudResult")
    assert list(build_features(without, as_of, 30).columns) == list(FEATURES)
