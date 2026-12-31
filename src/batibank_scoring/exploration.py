"""Patterns in the raw transactions that change how the label should be read."""

from typing import Any

import pandas as pd

FRIDAY = 4
SAME_MOMENT_SECONDS = 60
CREDIT_RATES = [0.5, 0.05, 0.02]


def explore(transactions: pd.DataFrame) -> dict[str, Any]:
    credits = paired_credits(transactions)
    friday = is_friday(transactions)
    paid = transactions["Amount"] > 0
    daily = (
        transactions[paid]
        .groupby([transactions["TransactionStartTime"].dt.floor("D"), friday])["CustomerId"]
        .nunique()
        .groupby(level=1)
        .median()
    )
    share = transactions["CustomerId"].value_counts(normalize=True)
    return {
        "credits": int((transactions["Amount"] < 0).sum()),
        "credits_after_payment": len(credits),
        "credit_rates": [
            {
                "rate": rate,
                "credits": int((credits["rate"] == rate).sum()),
                "friday_share": float(credits.loc[credits["rate"] == rate, "friday"].mean()),
            }
            for rate in CREDIT_RATES
            if (credits["rate"] == rate).any()
        ],
        "median_paying_customers_friday": float(daily.get(True, 0)),
        "median_paying_customers_other_days": float(daily.get(False, 0)),
        "busiest_customer_share": float(share.iloc[0]),
    }


def is_friday(transactions: pd.DataFrame) -> pd.Series:
    return (transactions["TransactionStartTime"].dt.dayofweek == FRIDAY).rename("friday")


def paired_credits(transactions: pd.DataFrame) -> pd.DataFrame:
    """Credits within a minute of the same customer's payment, as a share of that payment."""
    ordered = transactions.sort_values(["CustomerId", "TransactionStartTime"], kind="stable")
    customer = ordered.groupby("CustomerId")
    before = customer["Amount"].shift()
    seconds = customer["TransactionStartTime"].diff().dt.total_seconds()
    pair = (ordered["Amount"] < 0) & (before > 0) & (seconds <= SAME_MOMENT_SECONDS)
    return pd.DataFrame(
        {
            "rate": (-ordered["Amount"] / before).round(3)[pair],
            "friday": is_friday(ordered)[pair],
        }
    )
