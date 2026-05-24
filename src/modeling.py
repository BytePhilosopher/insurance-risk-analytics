"""Predictive models for claim probability and severity. Built out in task 4."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ModelArtifact:
    name: str
    model: object
    feature_names: list[str]
    metrics: dict[str, float]


def train_test_split_by_time(
    df: pd.DataFrame,
    date_col: str = "TransactionMonth",
    holdout_frac: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-aware split — the most recent ``holdout_frac`` of months is the test set."""
    months = np.sort(df[date_col].dt.to_period("M").unique())
    cut = months[int(np.ceil(len(months) * (1 - holdout_frac)))]
    train = df[df[date_col].dt.to_period("M") < cut]
    test = df[df[date_col].dt.to_period("M") >= cut]
    return train, test
