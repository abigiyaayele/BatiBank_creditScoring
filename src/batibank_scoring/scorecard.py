"""A points scorecard: weight-of-evidence bins, logistic regression, and reasons.

The fitted scorecard is a table of numbers. It is saved as JSON, so a reviewer can read
exactly what is applied to a customer, and loading it never runs code.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from batibank_scoring.config import ScorecardSettings


@dataclass(frozen=True)
class FeatureBins:
    """Bin ``i`` holds values in ``(edges[i - 1], edges[i]]``; the ends are open."""

    edges: list[float]
    woe: list[float]
    customers: list[int]
    high_risk: list[int]
    information_value: float

    def index(self, values: pd.Series) -> np.ndarray:
        return np.searchsorted(self.edges, values.to_numpy(dtype=float), side="left")

    def transform(self, values: pd.Series) -> np.ndarray:
        return np.asarray(self.woe)[self.index(values)]


def fit_bins(values: pd.Series, y: pd.Series, max_bins: int, min_share: float) -> FeatureBins:
    """Quantile bins, merged until risk only rises or only falls across them.

    A monotonic pattern can be explained to a customer, and small bumps between bins are
    usually noise. WoE is ln(share of all good customers / share of all bad customers).
    """
    x = values.to_numpy(dtype=float)
    target = y.to_numpy()
    # "lower" keeps the limits at values customers really have, such as whole payments.
    shares = np.linspace(0, 1, 2 * max_bins + 1)[1:-1]
    edges = np.unique(np.quantile(x, shares, method="lower"))
    edges = edges[edges < x.max()]
    index = np.searchsorted(edges, x, side="left")
    total = np.bincount(index, minlength=len(edges) + 1)
    bad = np.bincount(index, weights=target, minlength=len(edges) + 1)
    rising = np.corrcoef(pd.Series(x).rank(), target)[0, 1] >= 0 if len(edges) else True

    cuts, counts, bads = list(edges), list(total), list(bad)
    while cuts:
        rate = np.array(bads) / np.maximum(counts, 1)
        step = np.diff(rate) if rising else -np.diff(rate)
        smallest = int(np.argmin(counts))
        if step.min() < 0:
            left = int(np.argmin(step))
        elif counts[smallest] < min_share * len(x) or len(counts) > max_bins:
            # Join the smallest bin to the neighbour with the most similar risk.
            left = min(
                (i for i in (smallest - 1, smallest) if 0 <= i < len(cuts)),
                key=lambda i: step[i],
            )
        else:
            break
        counts[left] += counts.pop(left + 1)
        bads[left] += bads.pop(left + 1)
        cuts.pop(left)

    high = np.array(bads)
    low = np.array(counts) - high
    # Half a customer in each cell keeps the logarithm finite when a bin has only one class.
    share_low = (low + 0.5) / (low + 0.5).sum()
    share_high = (high + 0.5) / (high + 0.5).sum()
    woe = np.log(share_low / share_high)
    return FeatureBins(
        edges=[float(cut) for cut in cuts],
        woe=[float(value) for value in woe],
        customers=[int(count) for count in counts],
        high_risk=[int(count) for count in high],
        information_value=float(((share_low - share_high) * woe).sum()),
    )


class Scorecard(ClassifierMixin, BaseEstimator):
    """Predicts the proxy probability of high risk, and gives the points behind it."""

    def __init__(self, settings: ScorecardSettings | None = None, alpha: float = 1.0) -> None:
        self.settings = settings
        self.alpha = alpha

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
        settings = self.settings or ScorecardSettings()
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("Training needs both high-risk and low-risk customers")
        self.classes_ = np.array([0, 1])
        self.all_bins_ = {
            str(name): fit_bins(X[name], y, settings.max_bins, settings.min_bin_share) for name in X
        }
        woe = pd.DataFrame(
            {name: bins.transform(X[name]) for name, bins in self.all_bins_.items()}, index=X.index
        )
        self.dropped_: dict[str, str] = {}
        chosen = self._select(woe, settings)
        # A higher WoE means lower risk, so every coefficient must be negative. A positive one
        # comes from features that overlap, and would give reasons that contradict the data.
        while True:
            model = LogisticRegression(alpha=self.alpha, max_iter=1000).fit(woe[chosen], y)
            coefficients = pd.Series(model.coef_[0], index=chosen)
            if coefficients.max() < 0 or len(chosen) == 1:
                break
            worst = str(coefficients.idxmax())
            self.dropped_[worst] = "adds nothing beside the other features"
            chosen.remove(worst)
        self.coefficients_ = {name: float(value) for name, value in coefficients.items()}
        self.intercept_ = float(model.intercept_[0])
        self.bins_ = {name: self.all_bins_[name] for name in chosen}
        self._scale(settings)
        return self

    def _select(self, woe: pd.DataFrame, settings: ScorecardSettings) -> list[str]:
        strength: dict[str, float] = {
            name: bins.information_value for name, bins in self.all_bins_.items()
        }
        correlation = woe.corr().abs().to_dict()
        chosen: list[str] = []
        for name in sorted(strength, key=lambda n: -strength[n]):
            twin = next(
                (c for c in chosen if correlation[name][c] > settings.max_correlation), None
            )
            if strength[name] < settings.min_information_value:
                self.dropped_[name] = "information value too low"
            elif twin:
                self.dropped_[name] = f"too similar to {twin}"
            else:
                chosen.append(name)
        if not chosen:
            raise ValueError("No feature separates high-risk from low-risk customers")
        return chosen

    def _scale(self, settings: ScorecardSettings) -> None:
        """Turn log-odds into points, spread evenly so that each feature stands on its own."""
        factor = settings.points_to_double_odds / np.log(2)
        offset = settings.base_score - factor * np.log(settings.base_odds)
        share = (offset - factor * self.intercept_) / len(self.bins_)
        self.points_ = {
            name: [round(share - factor * self.coefficients_[name] * woe) for woe in bins.woe]
            for name, bins in self.bins_.items()
        }

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        log_odds = np.full(len(X), self.intercept_)
        for name, bins in self.bins_.items():
            log_odds += self.coefficients_[name] * bins.transform(X[name])
        high = 1 / (1 + np.exp(-log_odds))
        return np.column_stack([1 - high, high])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def points(self, X: pd.DataFrame) -> pd.DataFrame:
        """Points for each customer (row) and feature (column)."""
        return pd.DataFrame(
            {
                name: np.asarray(self.points_[name])[bins.index(X[name])]
                for name, bins in self.bins_.items()
            },
            index=X.index,
        )

    def credit_score(self, X: pd.DataFrame) -> pd.Series:
        """The credit-style score: the plain sum of the points."""
        return self.points(X).sum(axis=1).rename("score")

    def points_lost(self, X: pd.DataFrame) -> pd.DataFrame:
        """How far below the best possible answer each feature is: the reasons for a score."""
        points = self.points(X)
        return pd.DataFrame(
            {name: max(values) - points[name] for name, values in self.points_.items()}
        )

    def table(self) -> pd.DataFrame:
        """The whole scorecard, one row per bin."""
        rows = []
        for name, bins in self.bins_.items():
            limits = [-np.inf, *bins.edges, np.inf]
            for i, points in enumerate(self.points_[name]):
                rows.append(
                    {
                        "feature": name,
                        "above": limits[i],
                        "up_to": limits[i + 1],
                        "customers": bins.customers[i],
                        "high_risk_rate": bins.high_risk[i] / max(bins.customers[i], 1),
                        "woe": bins.woe[i],
                        "points": points,
                    }
                )
        return pd.DataFrame(rows)

    def save(self, path: Path, details: dict[str, Any]) -> None:
        content = {
            "details": details,
            "intercept": self.intercept_,
            "coefficients": self.coefficients_,
            "points": self.points_,
            "bins": {name: asdict(bins) for name, bins in self.bins_.items()},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> tuple[Self, dict[str, Any]]:
        content = json.loads(path.read_text())
        card = cls()
        card.classes_ = np.array([0, 1])
        card.intercept_ = content["intercept"]
        card.coefficients_ = content["coefficients"]
        card.points_ = content["points"]
        card.bins_ = {name: FeatureBins(**bins) for name, bins in content["bins"].items()}
        return card, content["details"]
