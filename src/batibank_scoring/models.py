"""The models that are compared, each tuned by cross-validation on the training date only."""

from typing import Any

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from batibank_scoring.config import Settings
from batibank_scoring.scorecard import Scorecard

SCORECARD = "Scorecard"
RECENCY_ONLY = "Recency only"


def _recency(X: pd.DataFrame) -> pd.DataFrame:
    return X[["recency_days"]]


def candidates(settings: Settings) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Each model with the settings to search. Recency alone is the bar to beat."""
    seed = settings.validation.seed
    return {
        "Average rate": (DummyClassifier(strategy="prior"), {}),
        RECENCY_ONLY: (
            make_pipeline(FunctionTransformer(_recency), StandardScaler(), LogisticRegression()),
            {},
        ),
        SCORECARD: (Scorecard(settings.scorecard), {"alpha": [0.3, 1, 3, 10, 30, 100]}),
        "Random forest": (
            RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1),
            {"min_samples_leaf": [5, 10, 20, 40], "max_features": [0.2, 0.4, 0.7]},
        ),
        "LightGBM": (
            LGBMClassifier(random_state=seed, n_jobs=1, verbose=-1, subsample_freq=1),
            {
                "n_estimators": [50, 100, 200, 400],
                "learning_rate": [0.02, 0.05],
                "num_leaves": [4, 8, 15],
                "min_child_samples": [20, 40, 80],
                "subsample": [0.7, 1.0],
                "colsample_bytree": [0.5, 0.8],
                "reg_lambda": [0, 1, 10],
            },
        ),
    }


def tune(
    name: str, X: pd.DataFrame, y: pd.Series, settings: Settings
) -> tuple[Any, dict[str, Any], float, float]:
    """Return the fitted model, its settings, and its cross-validated AUC and spread.

    Log loss picks the settings, because it rewards good probabilities as well as good order.
    """
    model, choices = candidates(settings)[name]
    folds = StratifiedKFold(
        settings.validation.folds, shuffle=True, random_state=settings.validation.seed
    )
    combinations = 1
    for values in choices.values():
        combinations *= len(values)
    search = RandomizedSearchCV(
        model,
        choices,
        n_iter=min(combinations, settings.validation.search_iterations),
        scoring={"log_loss": "neg_log_loss", "auc": "roc_auc"},
        refit="log_loss",
        cv=folds,
        random_state=settings.validation.seed,
        n_jobs=-1,
        error_score="raise",
    ).fit(X, y)
    best = search.best_index_
    fitted = search.best_estimator_
    if name == "LightGBM":
        # Boosted trees tend to be overconfident, so their output is recalibrated.
        fitted = CalibratedClassifierCV(fitted, method="sigmoid", cv=folds).fit(X, y)
    return (
        fitted,
        search.best_params_,
        float(search.cv_results_["mean_test_auc"][best]),
        float(search.cv_results_["std_test_auc"][best]),
    )
