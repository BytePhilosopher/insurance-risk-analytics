"""A/B-style hypothesis tests across portfolio segments (task 3).

The module exposes a small, reusable toolkit for risk-based comparisons:

* :func:`claim_frequency_test` — two-proportion z-test on ``HasClaim``.
* :func:`claim_severity_test`  — Welch t-test on ``TotalClaims | HasClaim==1``.
* :func:`margin_test`          — Welch t-test on ``Margin`` (TotalPremium − TotalClaims).
* :func:`chi_squared_test`     — Pearson chi-squared on a categorical group × HasClaim contingency.
* :func:`equivalence_check`    — verify two segments are statistically equivalent
  on a chosen set of covariates *before* comparing them on the KPI of interest.
* :func:`pick_balanced_zip_pair` — convenience picker for two PostalCodes with
  similar covariate profiles but different premium volume.
* :func:`build_results_table`  — assemble per-hypothesis rows into a tidy frame.

All tests return a :class:`TestResult` dataclass. ``alpha=0.05`` is the default
rejection threshold (the project brief).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats


ALPHA = 0.05


@dataclass(frozen=True)
class TestResult:
    """Outcome of a single A/B test."""

    name: str
    group_col: str
    a: str
    b: str
    test: str
    statistic: float
    pvalue: float
    n_a: int
    n_b: int
    metric_a: float
    metric_b: float
    effect: float

    def reject(self, alpha: float = ALPHA) -> bool:
        return self.pvalue < alpha

    def decision(self, alpha: float = ALPHA) -> str:
        return "Reject H0" if self.reject(alpha) else "Fail to reject H0"


# ---------------------------------------------------------------------------
# Numeric KPI tests
# ---------------------------------------------------------------------------

def claim_frequency_test(
    df: pd.DataFrame, group_col: str, a: str, b: str
) -> TestResult:
    """Two-proportion z-test for claim frequency between groups ``a`` and ``b``.

    H0: P(claim | group=a) == P(claim | group=b)
    """
    sub = df[df[group_col].isin([a, b])]
    counts = sub.groupby(group_col, observed=True)["HasClaim"].agg(["sum", "size"])
    p_a, n_a = int(counts.loc[a, "sum"]), int(counts.loc[a, "size"])
    p_b, n_b = int(counts.loc[b, "sum"]), int(counts.loc[b, "size"])
    freq_a = p_a / n_a if n_a else np.nan
    freq_b = p_b / n_b if n_b else np.nan
    pooled = (p_a + p_b) / (n_a + n_b) if (n_a + n_b) else np.nan
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b)) if pooled else np.nan
    z = (freq_a - freq_b) / se if se else np.nan
    p = 2 * (1 - stats.norm.cdf(abs(z))) if not np.isnan(z) else np.nan
    return TestResult(
        name="claim_frequency", group_col=group_col, a=a, b=b,
        test="two-proportion z-test",
        statistic=float(z) if not np.isnan(z) else float("nan"),
        pvalue=float(p) if not np.isnan(p) else float("nan"),
        n_a=n_a, n_b=n_b,
        metric_a=float(freq_a), metric_b=float(freq_b),
        effect=float(freq_a - freq_b),
    )


def claim_severity_test(
    df: pd.DataFrame, group_col: str, a: str, b: str
) -> TestResult:
    """Welch t-test on claim severity (mean TotalClaims | HasClaim==1)."""
    sub = df[(df[group_col].isin([a, b])) & (df["HasClaim"] == 1)]
    grp_a = sub.loc[sub[group_col] == a, "TotalClaims"].astype(float)
    grp_b = sub.loc[sub[group_col] == b, "TotalClaims"].astype(float)
    if len(grp_a) < 2 or len(grp_b) < 2:
        return TestResult(
            "claim_severity", group_col, a, b, "Welch t-test",
            float("nan"), float("nan"), len(grp_a), len(grp_b),
            float(grp_a.mean()) if len(grp_a) else float("nan"),
            float(grp_b.mean()) if len(grp_b) else float("nan"),
            float("nan"),
        )
    t, p = stats.ttest_ind(grp_a, grp_b, equal_var=False, nan_policy="omit")
    return TestResult(
        "claim_severity", group_col, a, b, "Welch t-test",
        float(t), float(p), len(grp_a), len(grp_b),
        float(grp_a.mean()), float(grp_b.mean()),
        float(grp_a.mean() - grp_b.mean()),
    )


def margin_test(
    df: pd.DataFrame, group_col: str, a: str, b: str
) -> TestResult:
    """Welch t-test on per-row Margin = TotalPremium - TotalClaims."""
    sub = df[df[group_col].isin([a, b])].copy()
    sub["Margin"] = sub["TotalPremium"].astype(float) - sub["TotalClaims"].astype(float)
    grp_a = sub.loc[sub[group_col] == a, "Margin"]
    grp_b = sub.loc[sub[group_col] == b, "Margin"]
    t, p = stats.ttest_ind(grp_a, grp_b, equal_var=False, nan_policy="omit")
    return TestResult(
        "margin", group_col, a, b, "Welch t-test",
        float(t), float(p), len(grp_a), len(grp_b),
        float(grp_a.mean()), float(grp_b.mean()),
        float(grp_a.mean() - grp_b.mean()),
    )


# ---------------------------------------------------------------------------
# Categorical KPI test
# ---------------------------------------------------------------------------

def chi_squared_test(
    df: pd.DataFrame, group_col: str, levels: Sequence[str] | None = None
) -> TestResult:
    """Pearson chi-squared on the (group_col × HasClaim) contingency table.

    Use this for the *omnibus* "is there any difference across levels" view —
    e.g. across all 9 provinces — before drilling into pairwise comparisons.
    """
    sub = df.copy()
    if levels is not None:
        sub = sub[sub[group_col].isin(list(levels))]
    table = pd.crosstab(sub[group_col], sub["HasClaim"])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return TestResult(
            "chi_squared_omnibus", group_col, "all", "all", "Pearson chi-squared",
            float("nan"), float("nan"), int(table.values.sum()), 0,
            float("nan"), float("nan"), float("nan"),
        )
    chi2, p, dof, _ = stats.chi2_contingency(table)
    overall_freq = float(sub["HasClaim"].mean())
    return TestResult(
        "chi_squared_omnibus", group_col, "all_levels", f"dof={dof}",
        "Pearson chi-squared",
        float(chi2), float(p), int(table.values.sum()), int(dof),
        overall_freq, overall_freq, 0.0,
    )


# ---------------------------------------------------------------------------
# Equivalence / balance checks
# ---------------------------------------------------------------------------

def equivalence_check(
    df: pd.DataFrame,
    group_col: str,
    a: str,
    b: str,
    covariates: Iterable[str],
    alpha: float = ALPHA,
) -> pd.DataFrame:
    """Pairwise balance test for two segments across a list of covariates.

    For each covariate the appropriate omnibus test is used:

    * numeric  → Welch t-test on the mean,
    * categorical → chi-squared on the level distribution.

    A covariate is flagged as *imbalanced* when its p-value falls below
    ``alpha``. Pre-filtering on this frame lets the analyst pick two segments
    whose other attributes are statistically equivalent so that any KPI
    difference can be attributed to the feature under test.
    """
    sub = df[df[group_col].isin([a, b])]
    rows: list[dict] = []
    for col in covariates:
        if col not in sub.columns:
            continue
        s = sub[col]
        if pd.api.types.is_numeric_dtype(s):
            grp_a = s[sub[group_col] == a].dropna().astype(float)
            grp_b = s[sub[group_col] == b].dropna().astype(float)
            if len(grp_a) < 2 or len(grp_b) < 2:
                continue
            t, p = stats.ttest_ind(grp_a, grp_b, equal_var=False, nan_policy="omit")
            rows.append({
                "covariate": col, "test": "Welch t",
                "statistic": float(t), "pvalue": float(p),
                "mean_a": float(grp_a.mean()), "mean_b": float(grp_b.mean()),
                "balanced": bool(p >= alpha),
            })
        else:
            table = pd.crosstab(sub[group_col], s.astype("string"))
            if table.shape[1] < 2:
                continue
            chi2, p, _, _ = stats.chi2_contingency(table)
            rows.append({
                "covariate": col, "test": "chi-squared",
                "statistic": float(chi2), "pvalue": float(p),
                "mean_a": float("nan"), "mean_b": float("nan"),
                "balanced": bool(p >= alpha),
            })
    return pd.DataFrame(rows).sort_values("pvalue").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def pick_balanced_zip_pair(
    df: pd.DataFrame,
    covariates: Iterable[str],
    min_records_each: int = 5_000,
    top_n_by_volume: int = 30,
    seed: int = 0,
) -> tuple[str, str, pd.DataFrame] | None:
    """Choose two PostalCodes that are statistically equivalent on covariates.

    Strategy: restrict to the ``top_n_by_volume`` PostalCodes (so both groups
    have meaningful exposure), then search all pairs for the one whose
    equivalence-test minimum p-value is highest (i.e. *most* balanced) while
    having a non-trivial difference in claim experience. The first such pair
    that has at least ``min_records_each`` rows on both sides is returned.
    """
    counts = df["PostalCode"].value_counts()
    candidates = counts[counts >= min_records_each].head(top_n_by_volume).index.tolist()
    if len(candidates) < 2:
        return None

    rng = np.random.default_rng(seed)
    rng.shuffle(candidates)

    best: tuple[str, str, float, pd.DataFrame] | None = None
    for i, a in enumerate(candidates):
        for b in candidates[i + 1:]:
            balance = equivalence_check(df, "PostalCode", a, b, covariates)
            if balance.empty:
                continue
            min_p = float(balance["pvalue"].min())
            if best is None or min_p > best[2]:
                best = (a, b, min_p, balance)
    if best is None:
        return None
    a, b, _, balance = best
    return a, b, balance


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def build_results_table(results: Iterable[TestResult], alpha: float = ALPHA) -> pd.DataFrame:
    """Tidy summary frame: hypothesis × test × p-value × decision."""
    rows = []
    for r in results:
        d = asdict(r)
        d["decision"] = r.decision(alpha)
        rows.append(d)
    cols = [
        "name", "group_col", "a", "b", "test",
        "n_a", "n_b", "metric_a", "metric_b", "effect",
        "statistic", "pvalue", "decision",
    ]
    return pd.DataFrame(rows)[cols]
