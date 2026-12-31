"""Turn a risk estimate into a suggested limit and duration, using written rules."""

import numpy as np
import pandas as pd

from batibank_scoring.config import PolicySettings
from batibank_scoring.features import FEATURES
from batibank_scoring.scorecard import Scorecard

REASONS_SHOWN = 3


def decide(card: Scorecard, features: pd.DataFrame, policy: PolicySettings) -> pd.DataFrame:
    """One row per customer: score, risk, decision, limit, days and the main reasons."""
    risk = card.predict_proba(features)[:, 1]
    band = np.searchsorted([band.max_risk for band in policy.bands], risk, side="left")
    names = np.array([*(b.name for b in policy.bands), "D"])
    share = np.array([*(b.limit_share for b in policy.bands), 0.0])
    days = np.array([*(b.days for b in policy.bands), 0])

    limit = np.minimum(features["spend_total"] * share[band], policy.max_limit)
    limit = limit // policy.round_to * policy.round_to
    count = features["payments"] + features["money_in_count"]
    offer = (count >= policy.min_transactions) & (limit >= policy.min_limit)

    return pd.DataFrame(
        {
            "score": card.credit_score(features),
            "risk": risk.round(4),
            "band": names[band],
            "decision": np.where(offer, "offer", "review"),
            "limit_ugx": np.where(offer, limit, 0).astype(int),
            "days": np.where(offer, days[band], 0),
            "reasons": _reasons(card, features),
        },
        index=features.index,
    )


def _reasons(card: Scorecard, features: pd.DataFrame) -> list[list[str]]:
    """The features that cost the most points against the best possible answer."""
    lost = card.points_lost(features)
    reasons = []
    for customer, row in enumerate(lost.to_numpy()):
        worst = [i for i in np.argsort(-row, kind="stable")[:REASONS_SHOWN] if row[i] > 0]
        reasons.append(
            [
                f"{FEATURES[lost.columns[i]]}: "
                f"{features[lost.columns[i]].iloc[customer]:,.4g} ({-row[i]} points)"
                for i in worst
            ]
        )
    return reasons
