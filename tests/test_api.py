import copy
import json

import pandas as pd
import pytest
from conftest import ROOT
from fastapi.testclient import TestClient

from batibank_scoring.api import create_app
from batibank_scoring.cli import main
from batibank_scoring.config import Settings
from batibank_scoring.labels import make_snapshot
from batibank_scoring.scorecard import Scorecard

AS_OF = pd.Timestamp("2019-01-14", tz="UTC")


@pytest.fixture(scope="module")
def model_path(transactions, tmp_path_factory):
    snapshot = make_snapshot(transactions, pd.Timestamp("2018-12-15", tz="UTC"), Settings())
    path = tmp_path_factory.mktemp("model") / "scorecard.json"
    Scorecard().fit(snapshot.features, snapshot.label).save(
        path, {"trained_as_of": "2018-12-15", "observation_days": 30, "original_data": False}
    )
    return path


@pytest.fixture(scope="module")
def client(model_path):
    return TestClient(create_app(model_path, ROOT / "configs/scoring.toml"))


@pytest.fixture
def request_body():
    return copy.deepcopy(json.loads((ROOT / "examples/request.json").read_text()))


def test_health_says_what_the_model_was_trained_on(client):
    assert client.get("/health").json() == {
        "status": "ok",
        "trained_as_of": "2018-12-15",
        "trained_on_original_data": False,
    }


def test_example_request_is_scored(client, request_body):
    answer = client.post("/score", json=request_body).json()
    assert 0 < answer["risk"] < 1
    assert answer["reasons"]
    assert "not a probability of loan default" in answer["notice"]


def test_api_and_batch_agree_for_the_same_customers(
    client, model_path, data_path, transactions, tmp_path
):
    output = tmp_path / "scores.csv"
    arguments = ["--data", str(data_path), "--model", str(model_path), "--as-of", "2019-01-14"]
    arguments += ["--config", str(ROOT / "configs/scoring.toml"), "--output", str(output)]
    assert main(["score", *arguments]) == 0
    batch = pd.read_csv(output, dtype={"CustomerId": str}).set_index("CustomerId")
    for customer in batch.index[:25]:
        history = transactions[transactions["CustomerId"] == customer]
        body = {
            "customer_id": customer,
            "as_of": AS_OF.isoformat(),
            "transactions": [
                {
                    "transaction_id": row["TransactionId"],
                    "time": row["TransactionStartTime"].isoformat(),
                    "amount": row["Amount"],
                    "product_category": row["ProductCategory"],
                    "provider_id": row["ProviderId"],
                }
                for row in history.to_dict(orient="records")
            ],
        }
        answer = client.post("/score", json=body).json()
        for field in ["score", "risk", "band", "decision", "limit_ugx", "days"]:
            assert answer[field] == batch.loc[customer, field], field


def test_customer_with_no_recent_activity_goes_to_a_person(client, request_body):
    request_body["as_of"] = "2020-01-01T00:00:00Z"
    answer = client.post("/score", json=request_body).json()
    assert answer["decision"] == "review"
    assert answer["score"] is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"transactions": []}, "at least 1 item"),
        ({"as_of": "2019-01-14T00:00:00"}, "timezone"),
    ],
)
def test_bad_requests_are_refused(client, request_body, change, message):
    answer = client.post("/score", json=request_body | change)
    assert answer.status_code == 422
    assert message in answer.text


def test_repeated_ids_and_zero_amounts_are_refused(client, request_body):
    repeated = copy.deepcopy(request_body)
    repeated["transactions"][1]["transaction_id"] = "1"
    assert "more than once" in client.post("/score", json=repeated).text
    request_body["transactions"][0]["amount"] = 0
    assert client.post("/score", json=request_body).status_code == 422


def test_scorecard_endpoint_has_one_more_bin_than_limits(client):
    for feature in client.get("/scorecard").json().values():
        assert len(feature["points"]) == len(feature["limits"]) + 1


def test_missing_model_stops_the_service(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_app(tmp_path / "no.json", ROOT / "configs/scoring.toml")
