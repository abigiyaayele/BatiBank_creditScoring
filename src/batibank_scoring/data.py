"""Load the Xente transactions and refuse files that would give misleading features."""

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

ID_COLUMNS = ["TransactionId", "CustomerId", "ProviderId", "ProductId", "ChannelId"]
REQUIRED_COLUMNS = [
    *ID_COLUMNS,
    "ProductCategory",
    "Amount",
    "Value",
    "TransactionStartTime",
    "FraudResult",
]
MAX_INVALID_SHARE = 0.01

# From the saved outputs in notebooks/original, so a new download can be compared with the
# file the project started from.
ORIGINAL_FILE = {
    "rows": 95_662,
    "customers": 3_742,
    "fraud_rows": 193,
    "amount_mean": 6717.846,
}


class DataError(ValueError):
    """The input file cannot be used."""


@dataclass(frozen=True)
class QualityReport:
    rows_read: int
    duplicate_rows: int
    invalid_rows: int
    rows: int
    customers: int
    fraud_rows: int
    amount_mean: float
    money_in_share: float
    amount_differs_from_value: int
    first_transaction: str
    last_transaction: str
    matches_original_file: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_transactions(path: Path) -> tuple[pd.DataFrame, QualityReport]:
    """Return clean transactions in time order, and what was found while cleaning them.

    Identifiers may be in Zindi's form ("CustomerId_4406") or, as in the first notebooks'
    ``data2.csv``, plain numbers. Both become the same text.
    """
    if not path.exists():
        raise DataError(f"{path} not found. The README explains how to get the Xente data.")
    raw = pd.read_csv(path, dtype={column: "string" for column in ID_COLUMNS})
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise DataError(f"{path} is missing the columns: {', '.join(missing)}")
    if raw.empty:
        raise DataError(f"{path} has no rows")

    frame = raw[REQUIRED_COLUMNS].drop_duplicates()
    duplicates = len(raw) - len(frame)
    frame = frame.assign(
        **{name: frame[name].str.removeprefix(f"{name}_") for name in ID_COLUMNS},
        Amount=pd.to_numeric(frame["Amount"], errors="coerce"),
        Value=pd.to_numeric(frame["Value"], errors="coerce"),
        FraudResult=pd.to_numeric(frame["FraudResult"], errors="coerce"),
        TransactionStartTime=pd.to_datetime(
            frame["TransactionStartTime"], errors="coerce", utc=True, format="ISO8601"
        ),
    )

    valid = (
        frame.notna().all(axis=1)
        & (frame["Value"] >= 0)
        & (frame["Amount"] != 0)
        & frame["FraudResult"].isin([0, 1])
    )
    invalid = int((~valid).sum())
    if invalid / len(frame) > MAX_INVALID_SHARE:
        raise DataError(
            f"{invalid:,} of {len(frame):,} rows are invalid, more than {MAX_INVALID_SHARE:.0%}"
        )
    frame = frame[valid].astype({"FraudResult": int})

    conflicting = frame["TransactionId"].duplicated()
    if conflicting.any():
        example = frame.loc[conflicting, "TransactionId"].iloc[0]
        raise DataError(
            f"{int(conflicting.sum()):,} transaction ids repeat with different details, "
            f"such as {example}"
        )

    # TransactionId breaks ties so that the order never depends on the file.
    frame = frame.sort_values(["TransactionStartTime", "TransactionId"], ignore_index=True)
    return frame, _quality_report(frame, len(raw), duplicates, invalid)


def _quality_report(
    frame: pd.DataFrame, rows_read: int, duplicates: int, invalid: int
) -> QualityReport:
    found = {
        "rows": len(frame),
        "customers": int(frame["CustomerId"].nunique()),
        "fraud_rows": int(frame["FraudResult"].sum()),
        "amount_mean": round(float(frame["Amount"].mean()), 3),
    }
    return QualityReport(
        rows_read=rows_read,
        duplicate_rows=duplicates,
        invalid_rows=invalid,
        rows=len(frame),
        customers=int(found["customers"]),
        fraud_rows=int(found["fraud_rows"]),
        amount_mean=found["amount_mean"],
        money_in_share=round(float((frame["Amount"] < 0).mean()), 4),
        amount_differs_from_value=int((frame["Amount"].abs() != frame["Value"]).sum()),
        first_transaction=frame["TransactionStartTime"].min().isoformat(),
        last_transaction=frame["TransactionStartTime"].max().isoformat(),
        matches_original_file=found == ORIGINAL_FILE,
    )
