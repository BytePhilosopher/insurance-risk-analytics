"""Reusable helpers for the EDA notebook.

Keeps the notebook focused on storytelling — every non-trivial computation
or plot lives here so it can be unit-tested and reused in tasks 2-4.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ---------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------

def loss_ratio(df: pd.DataFrame) -> float:
    """Portfolio-level loss ratio = sum(TotalClaims) / sum(TotalPremium)."""
    premium = df["TotalPremium"].sum()
    return float(df["TotalClaims"].sum() / premium) if premium else float("nan")


def loss_ratio_by(df: pd.DataFrame, group: str | Sequence[str]) -> pd.DataFrame:
    """Aggregate loss ratio, claim frequency, severity, and exposure by group."""
    grouped = df.groupby(group, dropna=False, observed=True)
    out = grouped.agg(
        Policies=("PolicyID", "nunique"),
        Records=("TotalPremium", "size"),
        TotalPremium=("TotalPremium", "sum"),
        TotalClaims=("TotalClaims", "sum"),
        ClaimCount=("HasClaim", "sum"),
    )
    out["LossRatio"] = out["TotalClaims"] / out["TotalPremium"].replace(0, np.nan)
    out["ClaimFrequency"] = out["ClaimCount"] / out["Records"]
    # Severity = avg claim size *given* a claim happened
    claim_mask = df["HasClaim"] == 1
    severity = (
        df.loc[claim_mask].groupby(group, dropna=False, observed=True)["TotalClaims"].mean()
    )
    out["ClaimSeverity"] = severity
    return out.sort_values("LossRatio", ascending=False)


def missing_summary(df: pd.DataFrame, top_n: int | None = None) -> pd.DataFrame:
    """Return a frame of missing counts and percentages, sorted desc."""
    missing = df.isna().sum()
    pct = (missing / len(df) * 100).round(2)
    out = pd.DataFrame({"missing": missing, "pct_missing": pct})
    out = out[out["missing"] > 0].sort_values("missing", ascending=False)
    return out.head(top_n) if top_n else out


def dtype_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compact dtype + cardinality + sample-value summary."""
    rows = []
    for col in df.columns:
        s = df[col]
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "non_null": s.notna().sum(),
                "n_unique": s.nunique(dropna=True),
                "sample": s.dropna().iloc[0] if s.notna().any() else None,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

PALETTE = "viridis"


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["axes.titleweight"] = "bold"


def plot_numeric_distributions(
    df: pd.DataFrame,
    cols: Iterable[str],
    *,
    log: bool = False,
    ncols: int = 3,
    bins: int = 50,
) -> plt.Figure:
    cols = [c for c in cols if c in df.columns]
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, cols):
        data = df[col].dropna()
        if log:
            data = data[data > 0]
            ax.set_xscale("log")
        ax.hist(data, bins=bins, color=sns.color_palette(PALETTE, 6)[2], edgecolor="white")
        ax.set_title(col)
        ax.set_ylabel("count")
    for ax in axes[len(cols):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def plot_categorical_counts(
    df: pd.DataFrame,
    cols: Iterable[str],
    *,
    top_n: int = 10,
    ncols: int = 2,
) -> plt.Figure:
    cols = [c for c in cols if c in df.columns]
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, cols):
        counts = df[col].value_counts(dropna=False).head(top_n)
        sns.barplot(
            x=counts.values,
            y=counts.index.astype(str),
            ax=ax,
            palette=PALETTE,
            hue=counts.index.astype(str),
            legend=False,
        )
        ax.set_title(f"{col} (top {top_n})")
        ax.set_xlabel("count")
    for ax in axes[len(cols):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def plot_loss_ratio_bar(
    summary: pd.DataFrame,
    *,
    title: str,
    portfolio_loss_ratio: float | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Horizontal bar chart of LossRatio by group, with portfolio reference line."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, max(3, 0.45 * len(summary))))
    sub = summary.sort_values("LossRatio")
    sns.barplot(
        x=sub["LossRatio"],
        y=sub.index.astype(str),
        ax=ax,
        palette=PALETTE,
        hue=sub.index.astype(str),
        legend=False,
    )
    if portfolio_loss_ratio is not None:
        ax.axvline(portfolio_loss_ratio, color="crimson", linestyle="--", lw=2,
                   label=f"Portfolio = {portfolio_loss_ratio:.1%}")
        ax.legend(loc="lower right")
    ax.set_xlabel("Loss Ratio (TotalClaims / TotalPremium)")
    ax.set_ylabel("")
    ax.set_title(title)
    return ax


def correlation_heatmap(
    df: pd.DataFrame,
    cols: Iterable[str],
    *,
    title: str = "Correlation matrix",
) -> plt.Figure:
    cols = [c for c in cols if c in df.columns]
    corr = df[cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(0.9 * len(cols) + 2, 0.7 * len(cols) + 2))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig


def monthly_trend(
    df: pd.DataFrame,
    *,
    date_col: str = "TransactionMonth",
) -> pd.DataFrame:
    """Per-month claim frequency, severity, loss ratio, exposure."""
    months = df.groupby(df[date_col].dt.to_period("M"))
    out = months.agg(
        Policies=("PolicyID", "nunique"),
        Records=("TotalPremium", "size"),
        TotalPremium=("TotalPremium", "sum"),
        TotalClaims=("TotalClaims", "sum"),
        ClaimCount=("HasClaim", "sum"),
    )
    out["ClaimFrequency"] = out["ClaimCount"] / out["Records"]
    out["LossRatio"] = out["TotalClaims"] / out["TotalPremium"].replace(0, np.nan)
    claim_rows = df[df["HasClaim"] == 1]
    out["ClaimSeverity"] = claim_rows.groupby(claim_rows[date_col].dt.to_period("M"))[
        "TotalClaims"
    ].mean()
    out.index = out.index.to_timestamp()
    return out
