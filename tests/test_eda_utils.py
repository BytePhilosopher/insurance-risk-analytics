"""Smoke tests for the src/ utility modules. Run as part of CI."""

from __future__ import annotations

import pandas as pd
import pytest

from src import data_loader, eda_utils
from src.hypothesis_tests import claim_frequency_test, claim_severity_test


@pytest.fixture
def toy_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "PolicyID": [1, 2, 3, 4, 5, 6],
            "TransactionMonth": pd.to_datetime(
                ["2014-02-01", "2014-03-01", "2014-04-01",
                 "2014-05-01", "2014-06-01", "2014-07-01"]
            ),
            "Province": ["Gauteng", "Gauteng", "Western Cape",
                         "Western Cape", "Gauteng", "Western Cape"],
            "Gender": ["Male", "Female", "Male", "Female", "Male", "Female"],
            "TotalPremium": [100.0, 200.0, 150.0, 300.0, 250.0, 50.0],
            "TotalClaims": [0.0, 50.0, 200.0, 0.0, 100.0, 0.0],
        }
    )


def test_add_derived_columns(toy_df: pd.DataFrame) -> None:
    out = data_loader.add_derived_columns(toy_df)
    assert {"LossRatio", "HasClaim", "Margin"}.issubset(out.columns)
    assert out["HasClaim"].sum() == 3
    # Premiums sum 1050, claims sum 350 -> portfolio loss ratio 350/1050
    assert eda_utils.loss_ratio(out) == pytest.approx(350 / 1050)


def test_loss_ratio_by_province(toy_df: pd.DataFrame) -> None:
    df = data_loader.add_derived_columns(toy_df)
    summary = eda_utils.loss_ratio_by(df, "Province")
    assert set(summary.index) == {"Gauteng", "Western Cape"}
    assert summary["LossRatio"].notna().all()


def test_missing_summary_handles_no_missing(toy_df: pd.DataFrame) -> None:
    out = eda_utils.missing_summary(toy_df)
    assert out.empty


def test_claim_frequency_test_smoke(toy_df: pd.DataFrame) -> None:
    df = data_loader.add_derived_columns(toy_df)
    result = claim_frequency_test(df, "Gender", "Male", "Female")
    assert 0 <= result.pvalue <= 1
    assert result.n_a > 0 and result.n_b > 0


def test_claim_severity_test_smoke(toy_df: pd.DataFrame) -> None:
    df = data_loader.add_derived_columns(toy_df)
    # Only one claim per gender in toy fixture so severity test should still run
    # without error (may return NaN p-value, which is acceptable for a smoke test).
    result = claim_severity_test(df, "Province", "Gauteng", "Western Cape")
    assert result.name == "claim_severity"
