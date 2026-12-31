"""Write reports/results.md. Every number comes from the run; none is typed in."""

from typing import Any

import numpy as np
import pandas as pd

from batibank_scoring.features import FEATURES

NOT_ORIGINAL = """> **These results are not from the real Xente data.** The input file is not the
> original one, so nothing here describes real customers.

"""


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join(f"| {' | '.join(cells)} |" for cells in lines)


def _number(value: float | None, digits: int = 3) -> str:
    return "-" if value is None or not np.isfinite(value) else f"{value:,.{digits}f}"


def _limit(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3g}"


def _range(above: float, up_to: float) -> str:
    if np.isinf(above) and np.isinf(up_to):
        return "any"
    if np.isinf(above):
        return f"up to {_limit(up_to)}"
    if np.isinf(up_to):
        return f"over {_limit(above)}"
    return f"{_limit(above)} to {_limit(up_to)}"


def _patterns(patterns: dict[str, Any]) -> list[str]:
    return [
        "### Credits and Fridays\n",
        f"{patterns['credits_after_payment']:,} of the {patterns['credits']:,} credits come within "
        "a minute of a payment by the same customer, often as an exact share of it. They look like "
        "cashback or commission, not income. That is a reading of the pattern: the data does not "
        "say what they are.\n",
        markdown_table(
            ["Credit, as a share of the payment", "Credits", "On a Friday"],
            [
                [f"{r['rate']:.0%}", f"{r['credits']:,}", f"{r['friday_share']:.1%}"]
                for r in patterns["credit_rates"]
            ],
        ),
        f"\nOn a typical Friday {patterns['median_paying_customers_friday']:,.0f} customers paid "
        f"for something, against {patterns['median_paying_customers_other_days']:,.0f} on other "
        f"days. The busiest customer alone made {patterns['busiest_customer_share']:.1%} of all "
        "transactions.\n",
    ]


def render(results: dict[str, Any], scorecard: pd.DataFrame, deciles: pd.DataFrame) -> str:
    data, train, test = results["data"], results["snapshots"]["train"], results["snapshots"]["test"]
    sections = [
        "# Results\n",
        "" if data["matches_original_file"] else NOT_ORIGINAL,
        "Written by `make pipeline`. The target is a **proxy**: a customer is high risk if they "
        "make no payment on the platform in the outcome window. It is not a loan default.\n",
        "## Data\n",
        markdown_table(
            ["", ""],
            [
                ["Transactions", f"{data['rows']:,}"],
                ["Customers", f"{data['customers']:,}"],
                ["Period", f"{data['first_transaction'][:10]} to {data['last_transaction'][:10]}"],
                ["Duplicate rows removed", f"{data['duplicate_rows']:,}"],
                ["Invalid rows removed", f"{data['invalid_rows']:,}"],
                ["Credits (money to the customer)", f"{data['money_in_share']:.1%}"],
                [
                    "Transactions where `Value` is not the size of `Amount`",
                    f"{data['amount_differs_from_value']:,}",
                ],
            ],
        ),
        "\n",
        markdown_table(
            ["Snapshot", "Scoring date", "Customers", "High risk"],
            [
                [name, s["as_of"], f"{s['customers']:,}", f"{s['high_risk_rate']:.1%}"]
                for name, s in (("Train", train), ("Test", test))
            ],
        ),
        "\n![Customers active each day](figures/timeline.png)\n",
        *_patterns(results["patterns"]),
        "## Model comparison\n",
        "Settings were chosen by cross-validation on the training date. The other columns are "
        "from the test date, one outcome window later.\n",
        markdown_table(
            ["Model", "CV AUC", "Test AUC (95% interval)", "KS", "Brier", "Predicted / actual",
             "Calibration slope", "AUC minus scorecard (95%)"],
            [
                [
                    name,
                    _number(m["cv_auc"]),
                    f"{m['auc']:.3f} ({m['auc_low']:.3f} to {m['auc_high']:.3f})",
                    _number(m["ks"]),
                    _number(m["brier"]),
                    f"{m['predicted_rate']:.1%} / {m['actual_rate']:.1%}",
                    _number(m["calibration_slope"], 2),
                    f"{m['difference_low']:+.3f} to {m['difference_high']:+.3f}",
                ]
                for name, m in results["models"].items()
            ],
        ),
        "\n![Model comparison](figures/models.png)\n",
        "## The scorecard on the test date\n",
        markdown_table(
            ["Score", "Customers", "Predicted", "Went silent"],
            [
                [row["scores"], f"{row['customers']:,}", f"{row['predicted']:.1%}",
                 f"{row['actual']:.1%}"]
                for row in deciles.to_dict(orient="records")
            ],
        ),
        "\n![Risk by score](figures/risk_by_score.png)\n",
        "![Calibration](figures/calibration.png)\n",
        "### What the lending policy would have done\n",
        "The limits are business rules from `configs/scoring.toml`. They were written before the "
        "real data was used and are not tuned to it.\n",
        markdown_table(
            ["Band", "Decision", "Customers", "Went silent", "Median limit (UGX)", "Total (UGX)"],
            [
                [p["band"], p["decision"], f"{p['customers']:,}", f"{p['actual_rate']:.1%}",
                 f"{p['median_limit']:,.0f}", f"{p['total_limit']:,}"]
                for p in results["policy"]
            ],
        ),
        "\n### Points\n",
        "A customer's score is the sum of one row for each feature.\n",
        markdown_table(
            ["Feature", "Value", "Customers", "Went silent (train)", "Points"],
            [
                [FEATURES[row["feature"]], _range(row["above"], row["up_to"]),
                 f"{row['customers']:,}", f"{row['high_risk_rate']:.1%}", str(row["points"])]
                for row in scorecard.to_dict(orient="records")
            ],
        ),
        "\n### Features\n",
        markdown_table(
            ["Feature", "Information value", "Shift from train to test (PSI)", "In the scorecard"],
            [
                [FEATURES[name], _number(f["information_value"]), _number(f["stability_index"]),
                 "yes" if f["used"] else f"no: {f['dropped_because']}"]
                for name, f in sorted(
                    results["features"].items(), key=lambda item: -item[1]["information_value"]
                )
            ],
        ),
        f"\nThe score itself shifted by {results['score_stability_index']:.3f} (PSI).\n",
        "## Is the label sound?\n",
        "The Friday row counts a customer as silent unless they pay on some other day, in case "
        "a Friday offer alone brings customers back. The last row shows the mistake this design "
        "avoids: a label made from the same days as the features looks excellent, because the "
        "model only repeats what it was given.\n",
        markdown_table(
            ["Label", "High risk", "Scorecard AUC on the test date"],
            [[c["label"], f"{c['high_risk_rate']:.1%}", _number(c["auc"])]
             for c in results["label_checks"]],
        ),
        "\n## Groups of customers\n",
        "The data has no age, gender, income or location, so fairness between protected groups "
        "cannot be tested. These are the groups that can be compared.\n",
        markdown_table(
            ["Group", "", "Customers", "Predicted", "Went silent", "AUC"],
            [
                [name, g["group"], f"{g['customers']:,}", f"{g['predicted_rate']:.1%}",
                 f"{g['actual_rate']:.1%}", _number(g["auc"])]
                for name, groups in results["groups"].items() for g in groups
            ],
        ),
        "\n## Where the scorecard is wrong\n",
        f"Of the {results['errors']['best_fifth_customers']:,} customers with the best scores, "
        f"{results['errors']['went_silent']:,} went silent. Their medians before scoring:\n",
        markdown_table(
            ["Feature", "Went silent", "Kept paying"],
            [
                [FEATURES[name], _number(value, 1),
                 _number(results["errors"]["median_kept_paying"][name], 1)]
                for name, value in results["errors"]["median_went_silent"].items()
            ],
        ),
    ]  # fmt: skip
    return "\n".join(part for part in sections if part) + "\n"
