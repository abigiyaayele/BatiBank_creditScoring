# Results

Written by `make pipeline`. The target is a **proxy**: a customer is high risk if they make no payment on the platform in the outcome window. It is not a loan default.

## Data

|  |  |
| --- | --- |
| Transactions | 95,662 |
| Customers | 3,742 |
| Period | 2018-11-15 to 2019-02-13 |
| Duplicate rows removed | 0 |
| Invalid rows removed | 0 |
| Credits (money to the customer) | 39.9% |
| Transactions where `Value` is not the size of `Amount` | 2,565 |


| Snapshot | Scoring date | Customers | High risk |
| --- | --- | --- | --- |
| Train | 2018-12-15 | 1,485 | 54.5% |
| Test | 2019-01-14 | 1,916 | 52.2% |

![Customers active each day](figures/timeline.png)

### Credits and Fridays

23,496 of the 38,189 credits come within a minute of a payment by the same customer, often as an exact share of it. They look like cashback or commission, not income. That is a reading of the pattern: the data does not say what they are.

| Credit, as a share of the payment | Credits | On a Friday |
| --- | --- | --- |
| 50% | 2,438 | 96.8% |
| 5% | 12,797 | 16.9% |
| 2% | 6,106 | 18.6% |

On a typical Friday 433 customers paid for something, against 200 on other days. The busiest customer alone made 4.3% of all transactions.

## Model comparison

Settings were chosen by cross-validation on the training date. The other columns are from the test date, one outcome window later.

| Model | CV AUC | Test AUC (95% interval) | KS | Brier | Predicted / actual | Calibration slope | AUC minus scorecard (95%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Average rate | 0.500 | 0.500 (0.500 to 0.500) | 0.000 | 0.250 | 54.5% / 52.2% | - | -0.359 to -0.323 |
| Recency only | 0.789 | 0.774 (0.754 to 0.795) | 0.425 | 0.198 | 56.1% / 52.2% | 0.94 | -0.083 to -0.051 |
| Scorecard | 0.853 | 0.841 (0.823 to 0.859) | 0.538 | 0.162 | 55.6% / 52.2% | 1.01 | +0.000 to +0.000 |
| Random forest | 0.866 | 0.845 (0.828 to 0.864) | 0.560 | 0.160 | 55.1% / 52.2% | 1.07 | -0.003 to +0.011 |
| LightGBM | 0.863 | 0.848 (0.831 to 0.866) | 0.568 | 0.158 | 55.6% / 52.2% | 1.11 | +0.001 to +0.012 |

![Model comparison](figures/models.png)

## The scorecard on the test date

| Score | Customers | Predicted | Went silent |
| --- | --- | --- | --- |
| 324 to 417 | 207 | 95.0% | 92.3% |
| 418 to 456 | 181 | 88.8% | 80.7% |
| 457 to 484 | 226 | 81.6% | 80.5% |
| 487 to 516 | 159 | 73.3% | 68.6% |
| 517 to 539 | 191 | 65.6% | 68.1% |
| 540 to 570 | 186 | 52.8% | 49.5% |
| 571 to 592 | 195 | 40.4% | 40.0% |
| 593 to 622 | 191 | 29.3% | 20.9% |
| 623 to 677 | 195 | 18.1% | 10.8% |
| 678 to 762 | 185 | 7.1% | 5.9% |

![Risk by score](figures/risk_by_score.png)

![Calibration](figures/calibration.png)

### What the lending policy would have done

The limits are business rules from `configs/scoring.toml`. They were written before the real data was used and are not tuned to it.

| Band | Decision | Customers | Went silent | Median limit (UGX) | Total (UGX) |
| --- | --- | --- | --- | --- | --- |
| A | offer | 49 | 0.0% | 77,000 | 6,538,000 |
| B | offer | 182 | 8.2% | 26,000 | 10,643,500 |
| C | offer | 272 | 15.4% | 8,250 | 4,361,000 |
| C | review | 13 | 0.0% | 0 | 0 |
| D | review | 1,400 | 67.4% | 0 | 0 |

### Points

A customer's score is the sum of one row for each feature.

| Feature | Value | Customers | Went silent (train) | Points |
| --- | --- | --- | --- | --- |
| Days with at least one transaction | up to 1 | 640 | 78.8% | 50 |
| Days with at least one transaction | 1 to 2 | 214 | 57.0% | 76 |
| Days with at least one transaction | 2 to 3 | 141 | 49.6% | 84 |
| Days with at least one transaction | 3 to 5 | 160 | 41.9% | 92 |
| Days with at least one transaction | 5 to 11 | 214 | 19.2% | 120 |
| Days with at least one transaction | over 11 | 116 | 5.2% | 155 |
| Days since the last transaction | up to 0.558 | 248 | 14.5% | 161 |
| Days since the last transaction | 0.558 to 2.65 | 247 | 32.0% | 118 |
| Days since the last transaction | 2.65 to 9.57 | 371 | 55.5% | 77 |
| Days since the last transaction | 9.57 to 17.2 | 248 | 69.4% | 52 |
| Days since the last transaction | 17.2 to 25.5 | 247 | 83.8% | 17 |
| Days since the last transaction | over 25.5 | 124 | 88.7% | 1 |
| Providers used | up to 1 | 437 | 89.0% | 36 |
| Providers used | 1 to 2 | 240 | 56.7% | 77 |
| Providers used | 2 to 3 | 589 | 40.9% | 91 |
| Providers used | over 3 | 219 | 20.1% | 113 |
| Total paid (UGX) | up to 500 | 131 | 90.8% | 61 |
| Total paid (UGX) | 500 to 3,500 | 242 | 82.6% | 67 |
| Total paid (UGX) | 3,500 to 11,000 | 263 | 61.2% | 76 |
| Total paid (UGX) | 11,000 to 44,000 | 354 | 47.7% | 81 |
| Total paid (UGX) | 44,000 to 119,000 | 247 | 38.1% | 84 |
| Total paid (UGX) | over 119,000 | 248 | 27.0% | 88 |
| Share of transactions in financial services | up to 0 | 221 | 91.4% | 40 |
| Share of transactions in financial services | over 0 | 1,264 | 48.1% | 83 |
| Share of transactions in airtime | up to 0 | 316 | 79.7% | 65 |
| Share of transactions in airtime | over 0 | 1,169 | 47.7% | 82 |
| Typical payment (UGX) | up to 500 | 176 | 83.5% | 71 |
| Typical payment (UGX) | 500 to 1,000 | 385 | 54.3% | 79 |
| Typical payment (UGX) | over 1,000 | 924 | 49.1% | 80 |

### Features

| Feature | Information value | Shift from train to test (PSI) | In the scorecard |
| --- | --- | --- | --- |
| Days with at least one transaction | 1.302 | 0.008 | yes |
| Number of payments | 1.294 | 0.053 | no: too similar to active_days |
| Credits received | 1.278 | 0.079 | no: too similar to active_days |
| Days since the last transaction | 1.221 | 0.178 | yes |
| Providers used | 1.214 | 0.042 | yes |
| Weeks with at least one transaction | 1.130 | 0.005 | no: too similar to active_days |
| Product categories used | 1.069 | 0.021 | no: too similar to providers |
| Total paid (UGX) | 0.839 | 0.051 | yes |
| Credits, as a share of all money moved | 0.747 | 0.051 | no: too similar to providers |
| Share of transactions in the last 7 days | 0.730 | 0.008 | no: too similar to recency_days |
| Largest payment (UGX) | 0.564 | 0.051 | no: too similar to spend_total |
| Longest gap without a transaction | 0.558 | 0.073 | no: too similar to recency_days |
| Share of transactions in financial services | 0.534 | 0.065 | yes |
| Share of transactions in airtime | 0.314 | 0.040 | yes |
| Typical payment (UGX) | 0.227 | 0.034 | yes |

The score itself shifted by 0.058 (PSI).

## Is the label sound?

The Friday row counts a customer as silent unless they pay on some other day, in case a Friday offer alone brings customers back. The last row shows the mistake this design avoids: a label made from the same days as the features looks excellent, because the model only repeats what it was given.

| Label | High risk | Scorecard AUC on the test date |
| --- | --- | --- |
| Silent in the next window | 52.2% | 0.841 |
| Silent except on Fridays | 60.1% | 0.829 |
| Low RFMS in the next window | 59.3% | 0.831 |
| Low RFMS in the same window (wrong) | 27.8% | 0.973 |

## Groups of customers

The data has no age, gender, income or location, so fairness between protected groups cannot be tested. These are the groups that can be compared.

| Group |  | Customers | Predicted | Went silent | AUC |
| --- | --- | --- | --- | --- | --- |
| Seen on the training date | No | 1,216 | 62.3% | 64.0% | 0.820 |
| Seen on the training date | Yes | 700 | 43.9% | 31.7% | 0.839 |
| Transactions observed | 1 to 2 | 449 | 87.2% | 83.5% | 0.691 |
| Transactions observed | 3 to 10 | 853 | 60.5% | 58.9% | 0.739 |
| Transactions observed | More than 10 | 614 | 25.7% | 20.0% | 0.777 |
| Uses financial services | No | 232 | 90.9% | 83.6% | 0.658 |
| Uses financial services | Yes | 1,684 | 50.7% | 47.9% | 0.837 |

## Where the scorecard is wrong

Of the 407 customers with the best scores, 34 went silent. Their medians before scoring:

| Feature | Went silent | Kept paying |
| --- | --- | --- |
| Days since the last transaction | 2.2 | 1.4 |
| Number of payments | 16.0 | 18.0 |
| Weeks with at least one transaction | 4.0 | 4.0 |
| Total paid (UGX) | 66,270.0 | 76,000.0 |
| Share of transactions in the last 7 days | 0.2 | 0.3 |
