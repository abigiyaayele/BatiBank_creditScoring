from pathlib import Path

import pandas as pd
import pytest

from batibank_scoring.data import load_transactions
from batibank_scoring.synthetic import make_transactions

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return make_transactions(customers=700)


@pytest.fixture(scope="session")
def data_path(raw, tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("data") / "training.csv"
    raw.to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def transactions(data_path) -> pd.DataFrame:
    return load_transactions(data_path)[0]


def payments(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """Clean transactions from (customer, time, amount)."""
    frame = pd.DataFrame(rows, columns=["CustomerId", "TransactionStartTime", "Amount"])
    frame["TransactionStartTime"] = pd.to_datetime(
        frame["TransactionStartTime"], utc=True, format="ISO8601"
    )
    return frame.assign(
        TransactionId=[str(i) for i in range(len(frame))],
        ProviderId="1",
        ProductId="1",
        ChannelId="3",
        ProductCategory="airtime",
        Value=frame["Amount"].abs(),
        FraudResult=0,
    )
