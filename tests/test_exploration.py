import pytest
from conftest import payments

from batibank_scoring.exploration import explore, paired_credits


def test_only_credits_right_after_the_same_customers_payment_are_paired():
    rows = payments(
        [
            ("a", "2019-01-04T10:00:00", 1000),  # a Friday
            ("a", "2019-01-04T10:00:20", -500),
            ("b", "2019-01-04T10:00:30", -50),  # another customer, no payment
            ("a", "2019-01-07T10:00:00", 2000),
            ("a", "2019-01-07T10:05:00", -100),  # five minutes later
        ]
    )
    pairs = paired_credits(rows)
    assert pairs["rate"].tolist() == [0.5]
    assert pairs["friday"].tolist() == [True]


def test_summary_counts():
    rows = payments(
        [
            ("a", "2019-01-04", 10),
            ("b", "2019-01-04", 10),
            ("a", "2019-01-07", 10),
            ("a", "2019-01-07T00:00:10", -0.5),
        ]
    )
    found = explore(rows)
    assert found["median_paying_customers_friday"] == 2
    assert found["median_paying_customers_other_days"] == 1
    assert found["credit_rates"] == [{"rate": 0.05, "credits": 1, "friday_share": 0.0}]
    assert found["busiest_customer_share"] == pytest.approx(0.75)
