"""The proxy target: what a customer does in the days *after* the scoring date.

The data has no loans, so no label here is a default. "Silent" is the closest observable
event to a missed 30-day instalment: the customer makes no payment on the platform during
the time when repayment would fall due.
"""

from dataclasses import dataclass

import pandas as pd

from batibank_scoring.config import LabelSettings, Settings
from batibank_scoring.data import DataError
from batibank_scoring.features import DAY, build_features, days_until

RFMS = ["recency", "frequency", "monetary", "stability"]


@dataclass(frozen=True)
class Snapshot:
    """Customers as they looked on one scoring date, and what they did next."""

    as_of: pd.Timestamp
    features: pd.DataFrame
    label: pd.Series


def scoring_dates(
    transactions: pd.DataFrame, settings: Settings
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The latest pair of (training, test) dates whose outcome windows do not overlap."""
    windows = settings.windows
    end = transactions["TransactionStartTime"].max().floor("D")
    test = end - windows.outcome_days * DAY
    train = test - windows.outcome_days * DAY
    first = transactions["TransactionStartTime"].min().floor("D")
    if train - windows.observation_days * DAY < first:
        needed = windows.observation_days + 2 * windows.outcome_days
        raise DataError(f"The data must cover at least {needed} full days")
    return train, test


def make_snapshot(
    transactions: pd.DataFrame,
    as_of: pd.Timestamp,
    settings: Settings,
    label: LabelSettings | None = None,
) -> Snapshot:
    features = build_features(transactions, as_of, settings.windows.observation_days)
    target = proxy_label(
        transactions, features.index, as_of, settings.windows.outcome_days, label or settings.label
    )
    return Snapshot(as_of, features, target)


def proxy_label(
    transactions: pd.DataFrame,
    customers: pd.Index,
    start: pd.Timestamp,
    days: int,
    settings: LabelSettings,
) -> pd.Series:
    """1 for high risk, 0 for low risk, from payments in ``[start, start + days)``."""
    behaviour = rfms(transactions, customers, start, days)
    if settings.definition == "silent":
        high_risk = behaviour["frequency"] == 0
    else:
        high_risk = rfms_score(behaviour, days) <= settings.low_rfms_max_score
    return high_risk.astype(int).rename("high_risk")


def rfms(
    transactions: pd.DataFrame, customers: pd.Index, start: pd.Timestamp, days: int
) -> pd.DataFrame:
    """Recency, frequency, monetary value and stability of payments in a window.

    Stability is the share of weeks with a payment. The first version's "seasonality" was
    the most common month, which says nothing about a customer in 90 days of data.
    """
    end = start + days * DAY
    times = transactions["TransactionStartTime"]
    paid = transactions[(times >= start) & (times < end) & (transactions["Amount"] > 0)]
    age = days_until(paid["TransactionStartTime"], end)
    frame = pd.DataFrame(
        {
            "CustomerId": paid["CustomerId"],
            "age": age,
            "amount": paid["Amount"],
            "week": (age // 7),
        }
    )
    grouped = frame.groupby("CustomerId")
    result = pd.DataFrame(
        {
            "recency": grouped["age"].min(),
            "frequency": grouped["age"].count(),
            "monetary": grouped["amount"].sum(),
            "stability": grouped["week"].nunique() / -(-days // 7),
        }
    ).reindex(customers)
    return result.fillna({"recency": float(days), "frequency": 0, "monetary": 0, "stability": 0})


def rfms_score(behaviour: pd.DataFrame, days: int) -> pd.Series:
    """Score each part from 1 (worst) to 4 (best) and add them: 4 to 16.

    The cut-offs are fixed, not quantiles, so a label means the same thing on every date.
    """
    unbounded = float("inf")
    cuts = {
        "recency": [-1, days / 8, days / 4, days / 2, unbounded],
        "frequency": [-1, 1, 3, 8, unbounded],
        "monetary": [-1, 5_000, 25_000, 100_000, unbounded],
        "stability": [-1, 0.2, 0.4, 0.6, unbounded],
    }
    total = pd.Series(0, index=behaviour.index)
    for part in RFMS:
        points = [4, 3, 2, 1] if part == "recency" else [1, 2, 3, 4]
        total += pd.cut(behaviour[part], cuts[part], labels=points).astype(int)
    return total.rename("rfms_score")
