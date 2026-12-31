import json
from dataclasses import replace

import numpy as np
import pytest

from batibank_scoring.cli import main
from batibank_scoring.config import Settings, ValidationSettings
from batibank_scoring.features import build_features
from batibank_scoring.labels import scoring_dates
from batibank_scoring.models import SCORECARD
from batibank_scoring.pipeline import run
from batibank_scoring.scorecard import Scorecard

FAST = replace(
    Settings(), validation=ValidationSettings(folds=3, search_iterations=2, bootstrap_samples=50)
)


@pytest.fixture(scope="module")
def finished(data_path, tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    return folder, run(data_path, FAST, folder / "artifacts", folder / "reports")


def test_every_output_is_written(finished):
    folder, results = finished
    assert (folder / "artifacts/scorecard.json").exists()
    written = json.loads((folder / "reports/metrics.json").read_text())
    assert written["snapshots"] == results["snapshots"]
    for name in ["timeline", "calibration", "risk_by_score", "models"]:
        assert (folder / f"reports/figures/{name}.png").stat().st_size > 5_000


def test_report_warns_that_the_data_is_not_real(finished):
    report = (finished[0] / "reports/results.md").read_text()
    assert "not from the real Xente data" in report
    assert "nan" not in report.lower().replace("financial", "")


def test_scorecard_learns_the_planted_pattern(finished):
    models = finished[1]["models"]
    assert models[SCORECARD]["auc_low"] > 0.55
    assert models["Average rate"]["auc"] == 0.5


def test_label_from_the_same_days_looks_too_good(finished):
    checks = {check["label"]: check["auc"] for check in finished[1]["label_checks"]}
    assert checks["Low RFMS in the same window (wrong)"] > 0.95
    assert checks["Silent in the next window"] < 0.9


def test_saved_scorecard_reproduces_the_reported_result(finished, transactions):
    folder, results = finished
    card, details = Scorecard.load(folder / "artifacts/scorecard.json")
    _, test_date = scoring_dates(transactions, FAST)
    features = build_features(transactions, test_date, details["observation_days"])
    probability = card.predict_proba(features)[:, 1]
    expected = results["models"][SCORECARD]["predicted_rate"]
    assert np.mean(probability) == pytest.approx(expected)


def test_command_line_reports_a_missing_file_without_a_traceback(tmp_path, caplog):
    assert main(["check", "--data", str(tmp_path / "no.csv")]) == 1
    assert "not found" in caplog.text


def test_command_line_makes_and_checks_sample_data(tmp_path, capsys):
    path = tmp_path / "demo.csv"
    assert main(["sample", "--data", str(path)]) == 0
    assert main(["check", "--data", str(path)]) == 0
    assert "test: 2019-01-14" in capsys.readouterr().out
