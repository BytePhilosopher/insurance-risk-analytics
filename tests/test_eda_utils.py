"""Smoke tests for the src/ utility modules. Run as part of CI."""

from __future__ import annotations

import pandas as pd
import pytest

from src import data_loader, eda_utils
from src.hypothesis_tests import (
    build_results_table,
    chi_squared_test,
    claim_frequency_test,
    claim_severity_test,
    equivalence_check,
    margin_test,
)
from src.modeling import (
    engineer_features,
    expected_premium,
    select_feature_columns,
    train_test_split_by_time,
)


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


def test_margin_test_smoke(toy_df: pd.DataFrame) -> None:
    df = data_loader.add_derived_columns(toy_df)
    result = margin_test(df, "Province", "Gauteng", "Western Cape")
    assert result.name == "margin"
    assert result.n_a > 0 and result.n_b > 0
    assert result.test == "Welch t-test"


def test_chi_squared_test_smoke(toy_df: pd.DataFrame) -> None:
    df = data_loader.add_derived_columns(toy_df)
    result = chi_squared_test(df, "Province")
    assert result.test == "Pearson chi-squared"
    # 0 <= p <= 1 unless degenerate
    assert (pd.isna(result.pvalue) or 0 <= result.pvalue <= 1)


def test_equivalence_check_returns_frame(toy_df: pd.DataFrame) -> None:
    df = data_loader.add_derived_columns(toy_df)
    out = equivalence_check(df, "Province", "Gauteng", "Western Cape", ["Gender", "TotalPremium"])
    assert {"covariate", "test", "pvalue", "balanced"}.issubset(out.columns)


def test_build_results_table_columns(toy_df: pd.DataFrame) -> None:
    df = data_loader.add_derived_columns(toy_df)
    table = build_results_table([
        claim_frequency_test(df, "Province", "Gauteng", "Western Cape"),
        margin_test(df, "Province", "Gauteng", "Western Cape"),
    ])
    assert {"name", "pvalue", "decision"}.issubset(table.columns)
    assert table["decision"].isin({"Reject H0", "Fail to reject H0"}).all()


def test_engineer_features_adds_vehicle_age(toy_df: pd.DataFrame) -> None:
    df = toy_df.assign(RegistrationYear=[2010, 2012, 2015, 2008, 2014, 2016])
    out = engineer_features(df, reference_year=2015)
    assert "VehicleAge" in out.columns
    assert "PolicyMonthIndex" in out.columns
    # 2016 clipped at 0 (cannot be negative)
    assert out["VehicleAge"].min() >= 0


def test_time_split_holdout_takes_latest_months(toy_df: pd.DataFrame) -> None:
    train, test = train_test_split_by_time(toy_df, holdout_frac=0.5)
    assert len(train) + len(test) == len(toy_df)
    # the test set should contain only the later half of months
    if len(test) > 0 and len(train) > 0:
        assert test["TransactionMonth"].min() >= train["TransactionMonth"].max()


def test_expected_premium_applies_loadings() -> None:
    import numpy as np
    p = np.array([0.01, 0.05])
    sev = np.array([20_000.0, 30_000.0])
    out = expected_premium(p, sev, expense_loading=0.15, profit_margin=0.10)
    # Expected = p * sev * 1.25
    assert out[0] == pytest.approx(0.01 * 20_000 * 1.25)
    assert out[1] == pytest.approx(0.05 * 30_000 * 1.25)
