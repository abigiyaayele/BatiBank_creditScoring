"""Command line entry point: ``batibank <command>``."""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from batibank_scoring.config import load_settings
from batibank_scoring.data import DataError, load_transactions
from batibank_scoring.features import build_features
from batibank_scoring.labels import make_snapshot, scoring_dates
from batibank_scoring.pipeline import run
from batibank_scoring.policy import decide
from batibank_scoring.scorecard import Scorecard
from batibank_scoring.synthetic import make_transactions

logger = logging.getLogger("batibank_scoring")
DEFAULT_DATA = Path("data/raw/training.csv")
DEFAULT_CONFIG = Path("configs/scoring.toml")


def check(args: argparse.Namespace) -> None:
    """Check the data and print what the two scoring dates would contain."""
    transactions, quality = load_transactions(args.data)
    print(json.dumps(quality.to_dict(), indent=2))
    settings = load_settings(args.config)
    for name, date in zip(("training", "test"), scoring_dates(transactions, settings), strict=True):
        snapshot = make_snapshot(transactions, date, settings)
        print(
            f"{name}: {date.date()}, {len(snapshot.label):,} customers, "
            f"{snapshot.label.mean():.1%} labelled high risk"
        )


def train(args: argparse.Namespace) -> None:
    """Train, test on the later date, and write the scorecard and the reports."""
    run(args.data, load_settings(args.config), args.artifacts, args.reports)


def score(args: argparse.Namespace) -> None:
    """Score every active customer on a date and write one row for each."""
    transactions, _ = load_transactions(args.data)
    card, details = Scorecard.load(args.model)
    last_day = transactions["TransactionStartTime"].max().floor("D")
    as_of = pd.Timestamp(args.as_of, tz="UTC") if args.as_of else last_day
    features = build_features(transactions, as_of, details["observation_days"])
    if features.empty:
        raise DataError(f"No customer was active in the days before {as_of.date()}")
    decisions = decide(card, features, load_settings(args.config).policy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    decisions.assign(reasons=decisions["reasons"].map("; ".join)).to_csv(args.output)
    logger.info("Scored %s customers as of %s: %s", len(decisions), as_of.date(), args.output)


def sample(args: argparse.Namespace) -> None:
    """Write made-up transactions in the same format."""
    args.data.parent.mkdir(parents=True, exist_ok=True)
    make_transactions().to_csv(args.data, index=False)
    logger.info("Wrote made-up transactions to %s", args.data)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="batibank", description=__doc__)
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("check", help=check.__doc__)
    command.add_argument("--data", type=Path, default=DEFAULT_DATA)
    command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    command.set_defaults(run=check)

    command = commands.add_parser("train", help=train.__doc__)
    command.add_argument("--data", type=Path, default=DEFAULT_DATA)
    command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    command.add_argument("--artifacts", type=Path, default=Path("models"))
    command.add_argument("--reports", type=Path, default=Path("reports"))
    command.set_defaults(run=train)

    command = commands.add_parser("score", help=score.__doc__)
    command.add_argument("--data", type=Path, default=DEFAULT_DATA)
    command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    command.add_argument("--model", type=Path, default=Path("models/scorecard.json"))
    command.add_argument("--as-of", help="Scoring date, YYYY-MM-DD; the last day by default")
    command.add_argument("--output", type=Path, default=Path("demo/scores.csv"))
    command.set_defaults(run=score)

    command = commands.add_parser("sample", help=sample.__doc__)
    command.add_argument("--data", type=Path, default=Path("demo/training.csv"))
    command.set_defaults(run=sample)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (DataError, FileNotFoundError) as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
