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
class Band:
    name: str
    max_risk: float
    limit_share: float
    days: int


@dataclass(frozen=True)
class PolicySettings:
    bands: tuple[Band, ...]
    min_transactions: int = 3
    min_limit: int = 1_000
    max_limit: int = 500_000
    round_to: int = 500

    def __post_init__(self) -> None:
        risks = [band.max_risk for band in self.bands]
        if not risks or risks != sorted(set(risks)):
            raise ValueError("Policy bands must be listed from the lowest risk to the highest")


DEFAULT_BANDS = (Band("A", 0.05, 0.5, 30), Band("B", 0.15, 0.3, 30), Band("C", 0.30, 0.15, 14))


@dataclass(frozen=True)
class Settings:
    windows: Windows = field(default_factory=Windows)
    label: LabelSettings = field(default_factory=LabelSettings)
    scorecard: ScorecardSettings = field(default_factory=ScorecardSettings)
    validation: ValidationSettings = field(default_factory=ValidationSettings)
    policy: PolicySettings = field(default_factory=lambda: PolicySettings(DEFAULT_BANDS))

    def __post_init__(self) -> None:
        if max(band.days for band in self.policy.bands) > self.windows.outcome_days:
            raise ValueError("A policy duration is longer than the outcome window")


def load_settings(path: Path) -> Settings:
    with path.open("rb") as file:
        raw = tomllib.load(file)
    policy = raw["policy"]
    bands = tuple(Band(**band) for band in policy.pop("bands"))
    return Settings(
        windows=Windows(**raw["windows"]),
        label=LabelSettings(**raw["label"]),
        scorecard=ScorecardSettings(**raw["scorecard"]),
        validation=ValidationSettings(**raw["validation"]),
        policy=PolicySettings(bands=bands, **policy),
    )
