"""A/B-style tests across portfolio segments. Filled out in task 3."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class TestResult:
    name: str
    statistic: float
    pvalue: float
    n_a: int
    n_b: int
    effect: float

    def reject(self, alpha: float = 0.05) -> bool:
        return self.pvalue < alpha


def claim_frequency_test(
    df: pd.DataFrame, group_col: str, a: str, b: str
) -> TestResult:
    """Two-proportion z-test for claim frequency between two groups."""
    sub = df[df[group_col].isin([a, b])]
    counts = sub.groupby(group_col, observed=True)["HasClaim"].agg(["sum", "size"])
    p_a, n_a = counts.loc[a, "sum"], counts.loc[a, "size"]
    p_b, n_b = counts.loc[b, "sum"], counts.loc[b, "size"]
    pooled = (p_a + p_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (p_a / n_a - p_b / n_b) / se if se else np.nan
    p = 2 * (1 - stats.norm.cdf(abs(z))) if not np.isnan(z) else np.nan
    return TestResult("claim_frequency", z, p, n_a, n_b, p_a / n_a - p_b / n_b)


def claim_severity_test(
    df: pd.DataFrame, group_col: str, a: str, b: str
) -> TestResult:
    """Welch t-test on claim severity (TotalClaims | HasClaim==1)."""
    sub = df[(df[group_col].isin([a, b])) & (df["HasClaim"] == 1)]
    grp_a = sub.loc[sub[group_col] == a, "TotalClaims"]
    grp_b = sub.loc[sub[group_col] == b, "TotalClaims"]
    t, p = stats.ttest_ind(grp_a, grp_b, equal_var=False, nan_policy="omit")
    return TestResult(
        "claim_severity", float(t), float(p), len(grp_a), len(grp_b),
        float(grp_a.mean() - grp_b.mean()),
    )
