"""Metrics for a risk ranking whose probabilities must also be believable."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def evaluate(y: pd.Series, probability: np.ndarray) -> dict[str, float]:
    slope, intercept = calibration_line(y, probability)
    return {
        "auc": float(roc_auc_score(y, probability)),
        "gini": float(2 * roc_auc_score(y, probability) - 1),
        "ks": ks_statistic(y, probability),
        "average_precision": float(average_precision_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        "predicted_rate": float(np.mean(probability)),
        "actual_rate": float(np.mean(y)),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
    }


def ks_statistic(y: pd.Series, probability: np.ndarray) -> float:
    """The largest gap between the share of bad and of good customers above a cut-off."""
    frame = pd.DataFrame({"y": np.asarray(y), "p": probability})
    counts = frame.groupby("p")["y"].agg(["sum", "count"]).sort_index(ascending=False)
    bad = counts["sum"].cumsum() / counts["sum"].sum()
    good = (counts["count"] - counts["sum"]).cumsum() / (counts["count"] - counts["sum"]).sum()
    return float((bad - good).abs().max())


def calibration_line(y: pd.Series, probability: np.ndarray) -> tuple[float, float]:
    """Slope 1 and intercept 0 are perfect. A slope below 1 means overconfident."""
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    log_odds = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    if np.ptp(log_odds) == 0:
        return float("nan"), float("nan")
    line = LogisticRegression(alpha=0, max_iter=1000).fit(log_odds, y)
    return float(line.coef_[0, 0]), float(line.intercept_[0])


def bootstrap_auc(
    y: pd.Series, probabilities: dict[str, np.ndarray], reference: str, samples: int, seed: int
) -> pd.DataFrame:
    """95% intervals for each AUC, and for its difference from ``reference``.

    All models see the same resampled customers, so the differences are paired.
    """
    random = np.random.default_rng(seed)
    target = np.asarray(y)
    draws: dict[str, list[float]] = {name: [] for name in probabilities}
    while len(draws[reference]) < samples:
        rows = random.integers(0, len(target), len(target))
        if target[rows].min() == target[rows].max():
            continue
        for name, probability in probabilities.items():
            draws[name].append(float(roc_auc_score(target[rows], probability[rows])))
    aucs = pd.DataFrame(draws)
    difference = aucs.sub(aucs[reference], axis=0)
    return pd.DataFrame(
        {
            "auc_low": aucs.quantile(0.025),
            "auc_high": aucs.quantile(0.975),
            "difference_low": difference.quantile(0.025),
            "difference_high": difference.quantile(0.975),
        }
    )


def population_stability(before: pd.Series, after: pd.Series, bins: int = 10) -> float:
    """PSI: under 0.1 is usually read as stable, over 0.25 as a real shift."""
    edges = np.unique(np.quantile(before, np.linspace(0, 1, bins + 1)[1:-1]))
    shares = []
    for values in (before, after):
        index = np.searchsorted(edges, values.to_numpy(dtype=float), side="left")
        counts = np.bincount(index, minlength=len(edges) + 1) + 0.5
        shares.append(counts / counts.sum())
    old, new = shares
    return float(((new - old) * np.log(new / old)).sum())


def by_group(y: pd.Series, probability: np.ndarray, groups: pd.Series) -> pd.DataFrame:
    """Compare predicted with actual risk inside each group of customers."""
    frame = pd.DataFrame({"y": np.asarray(y), "p": probability, "group": np.asarray(groups)})
    rows = []
    for name, part in frame.groupby("group", sort=True):
        both = part["y"].nunique() == 2
        rows.append(
            {
                "group": name,
                "customers": len(part),
                "actual_rate": part["y"].mean(),
                "predicted_rate": part["p"].mean(),
                "auc": roc_auc_score(part["y"], part["p"]) if both else float("nan"),
            }
        )
    return pd.DataFrame(rows)
