"""Typed settings, read from configs/scoring.toml."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

LabelDefinition = Literal["silent", "low_rfms"]


@dataclass(frozen=True)
class Windows:
    observation_days: int = 30
    outcome_days: int = 30

    def __post_init__(self) -> None:
        if self.observation_days < 7 or self.outcome_days < 7:
            raise ValueError("Observation and outcome windows must be at least 7 days")


@dataclass(frozen=True)
class LabelSettings:
    definition: LabelDefinition = "silent"
    low_rfms_max_score: int = 6

    def __post_init__(self) -> None:
        if self.definition not in ("silent", "low_rfms"):
            raise ValueError(f"Unknown label definition: {self.definition!r}")
        if not 4 <= self.low_rfms_max_score < 16:
            raise ValueError("low_rfms_max_score must be between 4 and 15")


@dataclass(frozen=True)
class ScorecardSettings:
    max_bins: int = 6
    min_bin_share: float = 0.05
    min_information_value: float = 0.02
    max_correlation: float = 0.75
    base_score: int = 600
    base_odds: float = 2.0
    points_to_double_odds: int = 40


@dataclass(frozen=True)
class ValidationSettings:
    folds: int = 5
    search_iterations: int = 20
    bootstrap_samples: int = 1000
    seed: int = 42


@dataclass(frozen=True)
class Settings:
    windows: Windows = field(default_factory=Windows)
    label: LabelSettings = field(default_factory=LabelSettings)
    scorecard: ScorecardSettings = field(default_factory=ScorecardSettings)
    validation: ValidationSettings = field(default_factory=ValidationSettings)


def load_settings(path: Path) -> Settings:
    with path.open("rb") as file:
        raw = tomllib.load(file)
    return Settings(
        windows=Windows(**raw["windows"]),
        label=LabelSettings(**raw["label"]),
        scorecard=ScorecardSettings(**raw["scorecard"]),
        validation=ValidationSettings(**raw["validation"]),
    )
