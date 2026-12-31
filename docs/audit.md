# Audit of the first version (June 2024)

What the repository contained before it was rebuilt, and what was done about it. The original
notebooks are kept unchanged in `notebooks/original/`; the original scripts are in the Git history.

| Found | Evidence | Now |
| --- | --- | --- |
| The models predicted fraud, not credit risk | `modeling.ipynb` sets `RiskCategory = FraudResult`, which is 1 for 0.2% of transactions | A proxy label from customer behaviour, named as a proxy everywhere |
| The good/bad customer labels were never used | `rfms_score.ipynb` creates them and stops at a WoE error | One label definition feeds the models |
| Recency was measured from today | `pd.Timestamp.now()` gives about 2,000 days for everyone, and more days raised the score | Measured from the scoring date |
| Four unscaled numbers were averaged | Money, in the thousands, decided the whole score | Each part gets 1 to 4 points |
| The label came from the same days as the features | Recency, frequency and monetary value define the label and are natural model inputs | Features come from before the scoring date, the label from after it |
| The "good" cluster was one customer | In `feature_eng.ipynb` its average customer id is exactly 7343 and its frequency is 4,091 | One row per customer |
| Random split by transaction | One customer could be in both training and test data | One row per customer, tested on a later date |
| Row identifiers were model inputs | `model.ipynb` keeps `TransactionId`, `BatchId` and `CustomerId` | Behaviour only |
| ROC-AUC was calculated from yes/no predictions | `roc_auc_score(y_test, y_pred)` | Calculated from probabilities |
| WoE used the wrong formula | It divided within each bin instead of by the total good and bad customers | Standard definition, with tests |
| Scores were almost all 800, and loan terms were a placeholder | `800 - 700 * p`, with p close to 0; offers of up to 36 months | Log-odds score; limits come from a written policy |
| `model.ipynb` was run out of order | It uses a `Risk` column that no cell creates | One command runs everything |
| Nothing could be run | No data, placeholder paths, `if name == "main"`, an empty workflow in `.Github/`, Windows-only UTF-16 requirements | Locked dependencies, tests and CI |

No passwords, keys or tokens were found in the files or the Git history.
