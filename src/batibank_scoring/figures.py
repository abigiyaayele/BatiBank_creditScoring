"""Charts for the report. Each answers one question."""

from pathlib import Path

import matplotlib as mpl
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.dates import date2num
from matplotlib.ticker import PercentFormatter

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"


def _axes(title: str, xlabel: str, ylabel: str, height: float = 4.2) -> Axes:
    _, axes = plt.subplots(figsize=(7.5, height), layout="constrained")
    axes.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=12)
    axes.set_xlabel(xlabel, color=MUTED)
    axes.set_ylabel(ylabel, color=MUTED)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.tick_params(colors=MUTED, length=0)
    axes.set_axisbelow(True)
    return axes


def _save(axes: Axes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = axes.figure
    figure.savefig(path, dpi=160)  # type: ignore[union-attr]
    plt.close(figure)  # type: ignore[arg-type]


def timeline(
    transactions: pd.DataFrame, dates: tuple[pd.Timestamp, pd.Timestamp], path: Path
) -> None:
    days = transactions["TransactionStartTime"].dt.floor("D").dt.tz_localize(None)
    customers = (
        transactions.groupby(days)["CustomerId"].nunique().iloc[:-1]
    )  # the last day is cut short
    axes = _axes("Customers active each day, and the two scoring dates", "", "Customers")
    axes.plot(customers.index, customers, color=BLUE, linewidth=2)
    top = customers.max() * 1.12
    for name, date in zip(("Train", "Test"), dates, strict=True):
        moment = date.tz_localize(None)
        axes.axvline(float(date2num(moment)), color=INK, linewidth=1, linestyle=(0, (4, 3)))
        axes.annotate(
            f"{name}: {moment:%d %b}",
            (moment, top),
            xytext=(5, 0),
            textcoords="offset points",
            color=INK,
            va="top",
        )
    axes.set_ylim(0, top)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    _save(axes, path)


def calibration(table: pd.DataFrame, path: Path) -> None:
    axes = _axes(
        "Does the predicted risk happen?",
        "Predicted chance of going silent",
        "Customers who went silent",
        5.2,
    )
    limit = min(1.0, max(table["predicted"].max(), table["actual"].max()) * 1.12)
    axes.plot([0, limit], [0, limit], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    axes.annotate(
        "Perfect", (limit * 0.12, limit * 0.12), xytext=(-8, 8), textcoords="offset points",
        color=MUTED, ha="right",
    )  # fmt: skip
    axes.plot(table["predicted"], table["actual"], color=BLUE, linewidth=2, marker="o")
    axes.set(xlim=(0, limit), ylim=(0, limit))
    axes.xaxis.set_major_formatter(PercentFormatter(1, 0))
    axes.yaxis.set_major_formatter(PercentFormatter(1, 0))
    axes.grid(color=GRID, linewidth=0.8)
    _save(axes, path)


def risk_by_score(table: pd.DataFrame, average: float, path: Path) -> None:
    axes = _axes(
        "Share of customers who went silent, by score group",
        "Score, from the lowest tenth of customers to the highest",
        "Went silent",
    )
    axes.bar(table["scores"], table["actual"], color=BLUE, width=0.72)
    axes.axhline(average, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    axes.annotate(
        f"Average {average:.0%}", (len(table) - 0.5, average), xytext=(0, 4),
        textcoords="offset points", ha="right", color=MUTED,
    )  # fmt: skip
    axes.yaxis.set_major_formatter(PercentFormatter(1, 0))
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.tick_params(axis="x", labelsize=8)
    _save(axes, path)


def model_comparison(models: pd.DataFrame, path: Path) -> None:
    ordered = models.sort_values("auc")
    axes = _axes(
        "Ranking quality on the later test date",
        "ROC-AUC with 95% interval (0.5 is guessing)",
        "",
        3.4,
    )
    errors = [ordered["auc"] - ordered["auc_low"], ordered["auc_high"] - ordered["auc"]]
    axes.errorbar(
        ordered["auc"], ordered.index, xerr=errors, fmt="o", color=BLUE, markersize=8, linewidth=2
    )
    for y, value in enumerate(ordered["auc"]):
        axes.annotate(
            f"{value:.3f}", (value, y), xytext=(0, 9), textcoords="offset points",
            ha="center", color=INK, fontsize=9,
        )  # fmt: skip
    axes.set_ylim(-0.5, len(ordered) - 0.4)
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    _save(axes, path)
