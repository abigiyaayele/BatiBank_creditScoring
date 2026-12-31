"""Made-up transactions in the Xente file format, for tests and the demo.

The real data may not be redistributed. Results on this data say nothing about real
customers, and the pipeline marks every report made from it.
"""

import numpy as np
import pandas as pd

CATEGORIES = ["airtime", "financial_services", "utility_bill", "data_bundles", "tv", "ticket"]
START = pd.Timestamp("2018-11-15", tz="UTC")
DAYS = 90


def make_transactions(customers: int = 1200, seed: int = 7) -> pd.DataFrame:
    """Customers pay at their own rate; some stop for good at a random moment."""
    random = np.random.default_rng(seed)
    parts = []
    for customer in range(1, customers + 1):
        rate = random.lognormal(-1.6, 1.0)  # transactions a day
        # Less active customers are more likely to stop: the pattern a model should find.
        stops = random.random() < 0.75 / (1 + 4 * rate)
        begins = random.uniform(0, 45)
        ends = random.uniform(begins + 1, DAYS + 0.4) if stops else DAYS + 0.4
        count = max(1, random.poisson(rate * (ends - begins)))
        favourite = random.dirichlet(np.full(len(CATEGORIES), 0.6))
        category = random.choice(len(CATEGORIES), size=count, p=favourite)
        size = np.round(random.lognormal(7.2 + random.normal(0, 0.6), 0.9, size=count), -1) + 10
        money_in = (category == 1) & (random.random(count) < 0.7)
        parts.append(
            pd.DataFrame(
                {
                    "CustomerId": f"CustomerId_{customer}",
                    "ProviderId": [f"ProviderId_{1 + c % 6}" for c in category],
                    "ProductId": [f"ProductId_{1 + c}" for c in category],
                    "ProductCategory": [CATEGORIES[c] for c in category],
                    "ChannelId": random.choice(["ChannelId_2", "ChannelId_3"], size=count),
                    "Amount": np.where(money_in, -size, size),
                    "Value": size.astype(int),
                    "seconds": random.uniform(begins, ends, size=count) * 86_400,
                }
            )
        )
    frame = pd.concat(parts, ignore_index=True).sort_values("seconds", ignore_index=True)
    # Fixed ends, so that any number of customers covers the same 90 full days.
    frame.loc[0, "seconds"] = 0
    frame.loc[len(frame) - 1, "seconds"] = (DAYS + 0.4) * 86_400
    times = START + pd.to_timedelta(frame.pop("seconds").round(), unit="s")
    frame["TransactionStartTime"] = times.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    frame["FraudResult"] = (random.random(len(frame)) < 0.002).astype(int)
    frame.insert(0, "TransactionId", [f"TransactionId_{i}" for i in range(1, len(frame) + 1)])
    return frame
