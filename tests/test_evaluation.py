import numpy as np
import pandas as pd
import pytest

from batibank_scoring.evaluation import (
    bootstrap_auc,
    by_group,
    calibration_line,
    evaluate,
    population_stability,
)


@pytest.fixture(scope="module")
def outcome():
    random = np.random.default_rng(0)
    probability = random.beta(2, 5, 20_000)
    return pd.Series((random.random(20_000) < probability).astype(int)), probability


def test_true_probabilities_look_calibrated(outcome):
    slope, intercept = calibration_line(*outcome)
    assert slope == pytest.approx(1, abs=0.15)
    assert intercept == pytest.approx(0, abs=0.15)


def test_overconfident_probabilities_have_a_slope_below_one(outcome):
    y, probability = outcome
    odds = (probability / (1 - probability)) ** 2
    assert calibration_line(y, odds / (1 + odds))[0] < 0.7


def test_perfect_and_constant_predictions():
    y = pd.Series([0, 0, 1, 1])
    assert evaluate(y, np.array([0.1, 0.2, 0.8, 0.9]))["ks"] == 1
    constant = evaluate(y, np.full(4, 0.5))
    assert constant["auc"] == 0.5
    assert constant["ks"] == 0


def test_interval_contains_the_auc_and_the_reference_differs_by_zero(outcome):
    y, probability = outcome
    noise = np.random.default_rng(1).random(len(y))
    table = bootstrap_auc(y, {"model": probability, "noise": noise}, "model", 200, 0)
    auc = evaluate(y, probability)["auc"]
    assert table.loc["model", "auc_low"] < auc < table.loc["model", "auc_high"]
    assert table.loc["model", "difference_low"] == 0
    assert table.loc["noise", "difference_high"] < 0


def test_stability_index_sees_a_shift():
    values = pd.Series(np.random.default_rng(0).normal(size=3000))
    assert population_stability(values, values) == pytest.approx(0)
    assert population_stability(values, values + 1) > 0.25


def test_group_with_one_class_has_no_auc():
    table = by_group(pd.Series([0, 1, 0, 0]), np.array([0.2, 0.9, 0.1, 0.1]), list("aabb"))
    assert table["auc"].isna().tolist() == [False, True]
