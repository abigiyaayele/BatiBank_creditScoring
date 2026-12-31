"""Customer features from the days before a scoring date.

Training and the API both call ``build_features``, so a customer gets the same features
in both places.
"""

import numpy as np
import pandas as pd

# In the Xente data a positive Amount leaves the customer's account (a payment) and a
# negative Amount enters it. Adding them up, as the first version did, makes an active
# customer with money coming in look like a poor one.
FEATURES = {
    "recency_days": "Days since the last transaction",
    "payments": "Number of payments",
    "active_days": "Days with at least one transaction",
    "active_weeks": "Weeks with at least one transaction",
    "last_week_share": "Share of transactions in the last 7 days",
    "longest_gap_days": "Longest gap without a transaction",
    "spend_total": "Total paid (UGX)",
    "spend_median": "Typical payment (UGX)",
    "spend_max": "Largest payment (UGX)",
    "money_in_count": "Number of times money came in",
    "money_in_ratio": "Money in, as a share of all money moved",
    "categories": "Product categories used",
    "providers": "Providers used",
    "financial_share": "Share of transactions in financial services",
    "airtime_share": "Share of transactions in airtime",
}

DAY = pd.Timedelta(days=1)


def days_until(times: pd.Series, moment: pd.Timestamp) -> pd.Series:
    return (moment - times).dt.total_seconds() / 86_400


def build_features(
    transactions: pd.DataFrame, as_of: pd.Timestamp, observation_days: int
) -> pd.DataFrame:
    """One row per customer active in ``[as_of - observation_days, as_of)``.

    Transactions on or after ``as_of`` are ignored, so nothing from the future can leak in.
    ``FraudResult`` is not used: when a bank would learn of a fraud is not in the data.
    """
    start = as_of - observation_days * DAY
    times = transactions["TransactionStartTime"]
    window = transactions[(times >= start) & (times < as_of)]
    window = window.sort_values("TransactionStartTime", kind="stable")
    if window.empty:
        return pd.DataFrame(columns=list(FEATURES), dtype=float).rename_axis("CustomerId")

    age = days_until(window["TransactionStartTime"], as_of)
    paid = window["Amount"].where(window["Amount"] > 0)
    received = -window["Amount"].where(window["Amount"] < 0)
    rows = pd.DataFrame(
        {
            "CustomerId": window["CustomerId"],
            "age": age,
            # Days and weeks are counted back from the scoring date, not by calendar, so
            # every scoring date sees the same number of them.
            "day": np.ceil(age),
            "week": np.ceil(age / 7),
            "gap": -age.groupby(window["CustomerId"]).diff(),
            "paid": paid,
            "received": received,
            "last_week": age <= 7,
            "category": window["ProductCategory"],
            "provider": window["ProviderId"],
            "financial": window["ProductCategory"] == "financial_services",
            "airtime": window["ProductCategory"] == "airtime",
        }
    )
    grouped = rows.groupby("CustomerId")
    recency = grouped["age"].min()
    spend_total = grouped["paid"].sum()
    received_total = grouped["received"].sum()
    # The open gap up to the scoring date counts too: it is the one that matters most.
    longest_gap = pd.concat([grouped["gap"].max(), recency], axis=1).max(axis=1)

    features = pd.DataFrame(
        {
            "recency_days": recency,
            "payments": grouped["paid"].count(),
            "active_days": grouped["day"].nunique(),
            "active_weeks": grouped["week"].nunique(),
            "last_week_share": grouped["last_week"].mean(),
            "longest_gap_days": longest_gap,
            "spend_total": spend_total,
            "spend_median": grouped["paid"].median().fillna(0),
            "spend_max": grouped["paid"].max().fillna(0),
            "money_in_count": grouped["received"].count(),
            "money_in_ratio": received_total / (spend_total + received_total),
            "categories": grouped["category"].nunique(),
            "providers": grouped["provider"].nunique(),
            "financial_share": grouped["financial"].mean(),
            "airtime_share": grouped["airtime"].mean(),
        }
    )
    return features[list(FEATURES)].astype(float)
