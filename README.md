# Bati Bank: customer risk scorecard for buy-now-pay-later

A bank wants to offer short-term credit to customers of an online shop, but has only their shopping
history. This project turns that history into an explainable score, tests it on a later period, and
serves it through an API.

**The data has no loans, so nothing here predicts default.** The model predicts a stand-in, or
*proxy*: whether a customer makes no payment on the platform in the next 30 days, when an
instalment would fall due. The score is a way to start lending carefully and collect real
repayment data. It is not ready to replace a credit check.

## Main results

Trained on customers as they looked on 15 December 2018 and tested on 14 January 2019
([full report](reports/results.md)).

| | Result on the test date |
| --- | --- |
| Customers scored | 1,916, of whom 52.2% went silent |
| Ranking quality (ROC-AUC) | 0.841, 95% interval 0.823 to 0.859 |
| Using only days since the last transaction | 0.774 |
| Best alternative, LightGBM | 0.848, better by 0.001 to 0.012 |
| Predicted and actual rate | 55.6% and 52.2% |
| Lowest and highest tenth of scores | 92.3% and 5.9% went silent |

![Share of customers who went silent, by score group](reports/figures/risk_by_score.png)

- **A readable scorecard costs very little accuracy.** It is used instead of LightGBM because every
  point can be explained to a customer.
- **Being regular matters more than spending more.** Active days, days since the last transaction and
  the number of providers used move the score most.
- **Half of all customers go silent.** Most should not get automatic credit from this data alone. The
  example policy makes an offer to 503 of the 1,916 and sends the rest to a person.
- **Friday credits may be buying activity.** Credits worth exactly half of a payment appear 2,438
  times, 97% of them on Fridays, and about twice as many customers pay on Fridays. The score still
  works when Friday payments are ignored in the label (AUC 0.829).

## How it works

```mermaid
flowchart LR
    A[Transactions] --> B[Check schema,<br/>duplicates, dates]
    B --> C[Features from the<br/>30 days before]
    B --> D[Proxy label from the<br/>30 days after]
    C --> E[Tune five models on<br/>the training date]
    D --> E
    E --> F[Test once on<br/>the later date]
    E --> G[scorecard.json]
    G --> H[API and<br/>batch scoring]
    P[Lending policy] --> H
```

The dates are what make the result believable:

```
15 Nov          15 Dec          14 Jan          13 Feb
  |-- features --|--- label ----|                          training
                 |-- features --|--- label ----|           test
```

Building the label and the features from the same days, as is common with recency, frequency and
monetary value, gives an AUC of 0.973 here. The model then only repeats what it was told.

**Features.** 15 measures of recency, regularity, spending, credits and variety, one row per customer.
The fraud flag is not used, because the data does not say when a fraud became known.

**Scorecard.** Each feature is cut into bins in which risk only rises or only falls, converted to
weight of evidence, and weighted by logistic regression. Overlapping features are dropped, as is any
whose weight would contradict its own data. A score of 600 means two good outcomes for each bad one,
and every 40 points doubles that.

**Limits.** The first version claimed to predict the best loan amount and duration. Without loans,
nobody can. Limits now come from rules in [`configs/scoring.toml`](configs/scoring.toml): a share of
recent spending, never longer than 30 days, and no automatic refusals.

## Model comparison

| Model | Test AUC (95% interval) | KS | Brier score | Calibration slope |
| --- | --- | --- | --- | --- |
| Average rate | 0.500 | 0.000 | 0.250 | - |
| Recency only | 0.774 (0.754 to 0.795) | 0.425 | 0.198 | 0.94 |
| **Scorecard** | **0.841 (0.823 to 0.859)** | **0.538** | **0.162** | **1.01** |
| Random forest | 0.845 (0.828 to 0.864) | 0.560 | 0.160 | 1.07 |
| LightGBM | 0.848 (0.831 to 0.866) | 0.568 | 0.158 | 1.11 |

A calibration slope of 1 means the predicted chances are neither too extreme nor too cautious.

![Predicted and actual risk](reports/figures/calibration.png)

## Run it

You need [uv](https://docs.astral.sh/uv/). These work straight after cloning:

```bash
make setup   # install the locked dependencies
make test
make demo    # the whole workflow on made-up transactions, written to demo/
make api     # http://localhost:8000/docs, with the trained scorecard in models/
```

`docker compose up --build` also starts the API.

**To reproduce the results**, download `training.csv` from the
[Xente Fraud Detection Challenge](https://zindi.africa/competitions/xente-fraud-detection-challenge/data)
on Zindi (free account) and save it as `data/raw/training.csv`. Its rules do not allow sharing the
file, so it is not in this repository. Then:

```bash
make check      # compare the file with the one used here
make pipeline   # rewrites models/ and reports/ in under a minute
make score      # score every customer, to demo/scores.csv
```

## Example

```bash
curl --json @examples/request.json http://localhost:8000/score
```

```json
{
    "customer_id": "example",
    "decision": "offer",
    "score": 627,
    "risk": 0.2419,
    "band": "C",
    "limit_ugx": 6000,
    "days": 14,
    "reasons": [
        "Days with at least one transaction: 4 (-63 points)",
        "Days since the last transaction: 2.188 (-43 points)",
        "Providers used: 3 (-22 points)"
    ],
    "notice": "Risk is the estimated chance that the customer makes no payment on the platform in the outcome window. It is a proxy, not a probability of loan default."
}
```

The points show how far each answer is below the best possible one. `GET /scorecard` returns every
bin and its points, and `GET /health` says what the model was trained on.

## Data

95,662 transactions by 3,742 customers of Xente, an e-commerce platform in Uganda, from 15 November
2018 to 13 February 2019, in Ugandan shillings. A positive `Amount` is a payment and a negative one
is a credit to the customer. The file has no duplicates or missing values. In 2,565 rows, `Value` is
not the size of `Amount`; only `Amount` is used.

## Project structure

```
configs/scoring.toml        windows, label, scorecard, validation and lending policy
src/batibank_scoring/
  data.py                   load and check the transactions
  features.py  labels.py    before the scoring date, and after it
  scorecard.py              bins, points, reasons, saving as JSON
  models.py  evaluation.py  tuning, metrics, intervals, stability
  pipeline.py               the whole run
  exploration.py  report.py  figures.py
  policy.py  api.py  cli.py
models/scorecard.json       the trained scorecard, readable as text
reports/                    results, metrics and charts from the last run
docs/audit.md               what was wrong in the first version
notebooks/original/         the first version, unchanged
tests/
```

## Technology choices

| Choice | Reason |
| --- | --- |
| Own weight-of-evidence code | A few short, tested functions. `xverse`, used before, failed with pandas 2.2 |
| Scorecard saved as JSON | A reviewer can read it, and loading it cannot run code as a pickle can |
| LightGBM and random forest | To measure what the simple model gives up |
| FastAPI | Checks requests and documents itself |
| uv, Ruff, mypy, pytest, GitHub Actions | Same versions and checks everywhere |
| No MLflow, DVC or database | One small file and one model; settings and results are versioned in Git |

## Tests

`make test` runs 65 tests. They check, among other things, that no feature changes when future
transactions are added, that the points add up to the score, that the API and batch scoring agree
for the same customers, and that the report warns when the data is not the real file. `make lint` runs
Ruff and mypy. CI runs all of this, the demo pipeline and the Docker image on each pull request.

## Recommendations for the bank

1. Start with small limits for bands A and B, and record every repayment.
2. Replace the proxy with real defaults as soon as there are enough, and compare the two.
3. Ask Xente what the Friday credits are before treating Friday activity as a sign of reliability.
4. Have a person review thin histories. The score separates customers with one or two transactions
   less well (AUC 0.691).

## Limitations

- **The proxy may be wrong.** A silent customer may repay, and an active one may not. The two have
  not been compared.
- **Fairness is untested.** There is no age, gender, income or location. Customers who do not use
  financial services are usually scored as high risk, which may disadvantage some groups.
- **Risk is overstated for returning customers:** 43.9% predicted, 31.7% actual.
- **One season and one test date.** 90 days allow one training and one test period, and both touch
  the year-end holidays.
- **Not production-ready.** The API has no login or rate limit, and trusts the history it is sent.

## Next steps

Zindi's later [Xente Credit Scoring Challenge](https://zindi.africa/competitions/xente-credit-scoring-challenge/data)
has actual loans with a default flag. Testing this method on it would show how much the proxy
is worth.

Author: Abigiya Ayele
