import json

import numpy as np
import pandas as pd
import pytest

from batibank_scoring.config import ScorecardSettings, Settings
from batibank_scoring.labels import make_snapshot
from batibank_scoring.scorecard import Scorecard, fit_bins


@pytest.fixture(scope="module")
def snapshot(transactions):
    return make_snapshot(transactions, pd.Timestamp("2018-12-15", tz="UTC"), Settings())


@pytest.fixture(scope="module")
def card(snapshot):
    return Scorecard().fit(snapshot.features, snapshot.label)


def test_weight_of_evidence_matches_the_definition():
    # 100 low values with 10 bad, 100 high values with 40 bad.
    x = pd.Series([0.0] * 100 + [1.0] * 100)
    y = pd.Series([1] * 10 + [0] * 90 + [1] * 40 + [0] * 60)
    bins = fit_bins(x, y, max_bins=5, min_share=0.05)
    assert bins.customers == [100, 100]
    assert bins.high_risk == [10, 40]
    assert bins.woe[0] == pytest.approx(np.log((90 / 150) / (10 / 50)), abs=0.05)
    assert bins.woe[1] == pytest.approx(np.log((60 / 150) / (40 / 50)), abs=0.05)


def test_risk_moves_one_way_across_bins_and_no_bin_is_tiny():
    random = np.random.default_rng(0)
    x = pd.Series(random.normal(size=2000))
    y = pd.Series((random.random(2000) < 0.3 + 0.1 * np.sin(3 * x) + 0.1 * (x > 0)).astype(int))
    bins = fit_bins(x, y, max_bins=6, min_share=0.05)
    steps = np.diff(bins.woe)
    assert (steps <= 0).all() or (steps >= 0).all()
    assert 2 <= len(bins.woe) <= 6
    assert min(bins.customers) >= 100
    assert sum(bins.customers) == 2000


def test_constant_feature_carries_no_information():
    bins = fit_bins(pd.Series([3.0] * 50), pd.Series([0, 1] * 25), 6, 0.05)
    assert bins.edges == []
    assert bins.information_value == 0


def test_a_bin_with_one_class_stays_finite():
    x = pd.Series([0.0] * 50 + [1.0] * 50)
    bins = fit_bins(x, pd.Series([0] * 50 + [0, 1] * 25), 6, 0.05)
    assert np.isfinite(bins.woe).all()


def test_values_never_seen_in_training_get_the_end_bins(card, snapshot):
    extreme = pd.concat([snapshot.features.min() - 1e9, snapshot.features.max() + 1e9], axis=1).T
    assert np.isfinite(card.predict_proba(extreme)).all()


def test_score_matches_the_probability(card, snapshot):
    settings = ScorecardSettings()
    probability = card.predict_proba(snapshot.features)[:, 1]
    exact = settings.base_score + settings.points_to_double_odds * np.log2(
        (1 - probability) / probability / settings.base_odds
    )
    # Each feature's points are rounded once.
    assert np.abs(card.credit_score(snapshot.features) - exact).max() <= len(card.bins_) / 2


def test_more_evidence_of_low_risk_never_costs_points(card):
    assert all(value < 0 for value in card.coefficients_.values())
    for name, bins in card.bins_.items():
        order = np.argsort(bins.woe)
        assert (np.diff(np.array(card.points_[name])[order]) >= 0).all()


def test_points_lost_explain_the_whole_gap_to_the_best_score(card, snapshot):
    best = sum(max(points) for points in card.points_.values())
    lost = card.points_lost(snapshot.features).sum(axis=1)
    assert (card.credit_score(snapshot.features) + lost == best).all()


def test_saved_scorecard_gives_identical_answers(card, snapshot, tmp_path):
    path = tmp_path / "scorecard.json"
    card.save(path, {"trained_as_of": "2018-12-15"})
    loaded, details = Scorecard.load(path)
    assert details == {"trained_as_of": "2018-12-15"}
    assert json.loads(path.read_text())["points"] == card.points_
    np.testing.assert_array_equal(
        loaded.predict_proba(snapshot.features), card.predict_proba(snapshot.features)
    )
    assert loaded.credit_score(snapshot.features).equals(card.credit_score(snapshot.features))


def test_one_class_is_refused(snapshot):
    with pytest.raises(ValueError, match="both"):
        Scorecard().fit(snapshot.features, snapshot.label * 0)


def test_noise_is_refused():
    random = np.random.default_rng(1)
    X = pd.DataFrame({"a": random.normal(size=5000)})
    y = pd.Series(random.integers(0, 2, 5000))
    with pytest.raises(ValueError, match="No feature separates"):
        Scorecard().fit(X, y)
