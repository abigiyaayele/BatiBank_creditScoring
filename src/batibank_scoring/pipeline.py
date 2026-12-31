"""The whole workflow: check, build features, train, test on a later date, and report."""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from batibank_scoring import figures, report
from batibank_scoring.config import LabelSettings, Settings
from batibank_scoring.data import load_transactions
from batibank_scoring.evaluation import bootstrap_auc, by_group, evaluate, population_stability
from batibank_scoring.exploration import explore, is_friday
from batibank_scoring.features import DAY
from batibank_scoring.labels import Snapshot, make_snapshot, proxy_label, scoring_dates
from batibank_scoring.models import SCORECARD, candidates, tune
from batibank_scoring.policy import decide
from batibank_scoring.scorecard import Scorecard

logger = logging.getLogger(__name__)


def run(data: Path, settings: Settings, artifacts: Path, reports: Path) -> dict[str, Any]:
    """Run everything and return the results that were written to ``reports``."""
    transactions, quality = load_transactions(data)
    logger.info("Loaded %s transactions, %s customers", quality.rows, quality.customers)
    if not quality.matches_original_file:
        logger.warning("This is not the original Xente file; the report will say so")

    train_date, test_date = scoring_dates(transactions, settings)
    train = make_snapshot(transactions, train_date, settings)
    test = make_snapshot(transactions, test_date, settings)
    logger.info("Train %s customers, test %s customers", len(train.label), len(test.label))

    # Everything is chosen on the training date. The test date is only measured.
    models: dict[str, Any] = {}
    rows, predictions = {}, {}
    for name in candidates(settings):
        logger.info("Tuning %s", name)
        models[name], chosen, cv_auc, cv_spread = tune(name, train.features, train.label, settings)
        predictions[name] = models[name].predict_proba(test.features)[:, 1]
        rows[name] = {
            "cv_auc": cv_auc,
            "cv_auc_spread": cv_spread,
            **evaluate(test.label, predictions[name]),
            "settings": chosen,
        }
    validation = settings.validation
    intervals = bootstrap_auc(
        test.label, predictions, SCORECARD, validation.bootstrap_samples, validation.seed
    )
    comparison = pd.DataFrame(rows).T.join(intervals)

    card: Scorecard = models[SCORECARD]
    risk = predictions[SCORECARD]
    scores = card.credit_score(test.features)
    results: dict[str, Any] = {
        "data": quality.to_dict(),
        "patterns": explore(transactions),
        "snapshots": {
            name: {
                "as_of": str(snapshot.as_of.date()),
                "customers": len(snapshot.label),
                "high_risk_rate": float(snapshot.label.mean()),
            }
            for name, snapshot in (("train", train), ("test", test))
        },
        "models": json.loads(comparison.to_json(orient="index")),
        "features": {
            name: {
                "information_value": bins.information_value,
                "used": name in card.bins_,
                "dropped_because": card.dropped_.get(name),
                "stability_index": population_stability(train.features[name], test.features[name]),
            }
            for name, bins in card.all_bins_.items()
        },
        "score_stability_index": population_stability(card.credit_score(train.features), scores),
        "groups": _groups(train, test, risk),
        "policy": _policy(card, test, settings),
        "label_checks": _label_checks(transactions, train, test, settings),
        "errors": _errors(test, scores),
    }

    artifacts.mkdir(parents=True, exist_ok=True)
    card.save(
        artifacts / "scorecard.json",
        {
            "trained_as_of": str(train_date.date()),
            "observation_days": settings.windows.observation_days,
            "outcome_days": settings.windows.outcome_days,
            "label": settings.label.definition,
            "original_data": quality.matches_original_file,
        },
    )
    _write_reports(results, card, comparison, transactions, test, risk, scores, reports)
    logger.info("Wrote %s and %s", artifacts / "scorecard.json", reports / "results.md")
    return results


def _groups(train: Snapshot, test: Snapshot, risk: np.ndarray) -> dict[str, list[dict[str, Any]]]:
    """Behavioural groups. The data holds no protected characteristics to compare."""
    features = test.features
    groupings = {
        "Seen on the training date": pd.Series(
            np.where(features.index.isin(train.features.index), "Yes", "No"), index=features.index
        ),
        "Transactions observed": pd.cut(
            features["payments"] + features["money_in_count"],
            [0, 2, 10, np.inf],
            labels=["1 to 2", "3 to 10", "More than 10"],
        ).astype(str),
        "Uses financial services": pd.Series(
            np.where(features["financial_share"] > 0, "Yes", "No"), index=features.index
        ),
    }
    return {
        name: json.loads(by_group(test.label, risk, groups).to_json(orient="records"))
        for name, groups in groupings.items()
    }


def _policy(card: Scorecard, test: Snapshot, settings: Settings) -> list[dict[str, Any]]:
    decisions = decide(card, test.features, settings.policy).join(test.label)
    table = decisions.groupby(["band", "decision"]).agg(
        customers=("score", "size"),
        actual_rate=("high_risk", "mean"),
        median_limit=("limit_ugx", "median"),
        total_limit=("limit_ugx", "sum"),
    )
    return json.loads(table.reset_index().to_json(orient="records"))


def _label_checks(
    transactions: pd.DataFrame, train: Snapshot, test: Snapshot, settings: Settings
) -> list[dict[str, Any]]:
    """How much the result depends on the label, including one label that is built wrongly."""
    days = settings.windows.observation_days
    low_rfms = LabelSettings("low_rfms", settings.label.low_rfms_max_score)

    def same_days(snapshot: Snapshot) -> pd.Series:
        start = snapshot.as_of - days * DAY
        return proxy_label(transactions, snapshot.features.index, start, days, low_rfms)

    def next_days(
        label: LabelSettings, source: pd.DataFrame = transactions
    ) -> tuple[pd.Series, pd.Series]:
        outcome = settings.windows.outcome_days
        return (
            proxy_label(source, train.features.index, train.as_of, outcome, label),
            proxy_label(source, test.features.index, test.as_of, outcome, label),
        )

    silent = LabelSettings("silent")

    versions = {
        "Silent in the next window": next_days(silent),
        "Silent except on Fridays": next_days(silent, transactions[~is_friday(transactions)]),
        "Low RFMS in the next window": next_days(low_rfms),
        "Low RFMS in the same window (wrong)": (same_days(train), same_days(test)),
    }
    checks = []
    for name, (train_label, test_label) in versions.items():
        card = Scorecard(settings.scorecard).fit(train.features, train_label)
        metrics = evaluate(test_label, card.predict_proba(test.features)[:, 1])
        checks.append({"label": name, "high_risk_rate": metrics["actual_rate"], **metrics})
    return checks


def _errors(test: Snapshot, scores: pd.Series) -> dict[str, Any]:
    """Compare customers in the best fifth who went silent with those who did not."""
    best = scores >= scores.quantile(0.8)
    missed = best & (test.label == 1)
    kept = best & (test.label == 0)
    columns = ["recency_days", "payments", "active_weeks", "spend_total", "last_week_share"]
    return {
        "best_fifth_customers": int(best.sum()),
        "went_silent": int(missed.sum()),
        "median_went_silent": test.features.loc[missed, columns].median().to_dict(),
        "median_kept_paying": test.features.loc[kept, columns].median().to_dict(),
    }


def _write_reports(
    results: dict[str, Any],
    card: Scorecard,
    comparison: pd.DataFrame,
    transactions: pd.DataFrame,
    test: Snapshot,
    risk: np.ndarray,
    scores: pd.Series,
    reports: Path,
) -> None:
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    table = card.table()
    table.round({"high_risk_rate": 4, "woe": 4}).to_csv(reports / "scorecard.csv", index=False)

    frame = pd.DataFrame({"actual": test.label, "predicted": risk, "score": scores})
    # Customers with the same score always stay together, so there can be fewer than ten groups.
    frame["group"] = pd.qcut(frame["score"], 10, duplicates="drop")
    deciles = frame.groupby("group", observed=True).agg(
        customers=("actual", "size"),
        predicted=("predicted", "mean"),
        actual=("actual", "mean"),
        lowest=("score", "min"),
        highest=("score", "max"),
    )
    deciles["scores"] = [
        f"{low} to {high}" for low, high in zip(deciles["lowest"], deciles["highest"], strict=True)
    ]
    (reports / "results.md").write_text(report.render(results, table, deciles))

    images = reports / "figures"
    dates = results["snapshots"]
    figures.timeline(
        transactions,
        (
            pd.Timestamp(dates["train"]["as_of"], tz="UTC"),
            pd.Timestamp(dates["test"]["as_of"], tz="UTC"),
        ),
        images / "timeline.png",
    )
    figures.calibration(deciles.sort_values("predicted"), images / "calibration.png")
    figures.risk_by_score(deciles, float(test.label.mean()), images / "risk_by_score.png")
    figures.model_comparison(
        comparison[["auc", "auc_low", "auc_high"]].astype(float), images / "models.png"
    )
