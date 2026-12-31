from dataclasses import replace

import pandas as pd
import pytest
from conftest import ROOT, payments

from batibank_scoring.config import LabelSettings, Settings, Windows, load_settings
from batibank_scoring.labels import (
    make_snapshot,
    proxy_label,
    rfms,
    rfms_score,
    scoring_dates,
)

AS_OF = pd.Timestamp("2019-01-01", tz="UTC")
SILENT = LabelSettings("silent")


def label(rows, customer="a", settings=SILENT):
    return proxy_label(payments(rows), pd.Index([customer]), AS_OF, 30, settings).loc[customer]


def test_silent_customers_are_high_risk():
    assert label([("a", "2018-12-20", 10)]) == 1
    assert label([("a", "2019-01-01", 10)]) == 0
    assert label([("a", "2019-01-30 23:59", 10)]) == 0


def test_a_payment_after_the_window_does_not_count():
    assert label([("a", "2019-01-31", 10)]) == 1


def test_money_coming_in_is_not_a_payment():
    assert label([("a", "2019-01-10", -500)]) == 1


def test_label_ignores_everything_before_the_scoring_date(transactions):
    as_of = pd.Timestamp("2019-01-14", tz="UTC")
    settings = Settings()
    snapshot = make_snapshot(transactions, as_of, settings)
    future = transactions[transactions["TransactionStartTime"] >= as_of]
    again = proxy_label(future, snapshot.features.index, as_of, 30, settings.label)
    pd.testing.assert_series_equal(snapshot.label, again)


def test_scoring_dates_leave_separate_outcome_windows(transactions):
    train, test = scoring_dates(transactions, Settings())
    assert (test - train).days == 30
    last = transactions["TransactionStartTime"].max()
    assert test + pd.Timedelta(days=30) <= last
    assert train - pd.Timedelta(days=30) >= transactions["TransactionStartTime"].min().floor("D")


def test_too_little_data_is_refused(transactions):
    long = replace(Settings(), windows=Windows(outcome_days=60))
    with pytest.raises(ValueError, match="at least 150 full days"):
        scoring_dates(transactions, long)


def test_rfms_score_orders_customers_sensibly():
    rows = [("best", f"2019-01-{day:02d}", 20_000) for day in range(1, 31)]
    rows += [("middle", "2019-01-05", 6_000), ("middle", "2019-01-20", 6_000)]
    behaviour = rfms(payments(rows), pd.Index(["best", "middle", "gone"]), AS_OF, 30)
    score = rfms_score(behaviour, 30)
    assert score["best"] == 16
    assert score["gone"] == 4
    assert 4 < score["middle"] < 16


def test_every_silent_customer_is_also_low_rfms(transactions):
    as_of = pd.Timestamp("2019-01-14", tz="UTC")
    silent = make_snapshot(transactions, as_of, Settings()).label
    low = make_snapshot(transactions, as_of, Settings(), LabelSettings("low_rfms")).label
    assert (low >= silent).all()
    assert low.sum() > silent.sum()


def test_settings_file_loads_and_bad_values_are_refused():
    assert load_settings(ROOT / "configs/scoring.toml").windows.outcome_days == 30
    with pytest.raises(ValueError, match="Unknown label"):
        LabelSettings("default")  # type: ignore[arg-type]
