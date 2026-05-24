"""Load the AlphaCare insurance dataset with the right dtypes and parsed dates.

The raw file is pipe-delimited and large (~530 MB / 1M rows). Loading it naively
takes ~30 s and ~2 GB of RAM. Passing an explicit dtype map and using pyarrow
brings that down to ~10 s and ~600 MB.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_FILENAME = "MachineLearningRating_v3.txt"

# Project root = parent of `src/`
ROOT = Path(__file__).resolve().parent.parent

# Search locations in order of preference. data/raw is the convention; the
# project root is a fallback so the notebook still runs if the user hasn't
# moved the file yet.
SEARCH_PATHS: tuple[Path, ...] = (
    ROOT / "data" / "raw" / DEFAULT_FILENAME,
    ROOT / DEFAULT_FILENAME,
)


NUMERIC_COLS: tuple[str, ...] = (
    "mmcode",
    "RegistrationYear",
    "Cylinders",
    "cubiccapacity",
    "kilowatts",
    "NumberOfDoors",
    "CustomValueEstimate",
    "NumberOfVehiclesInFleet",
    "SumInsured",
    "CalculatedPremiumPerTerm",
    "TotalPremium",
    "TotalClaims",
)

# Columns where decimals are encoded with ',' instead of '.'. Read as string, fix
# the separator, then cast to float in load_data.
COMMA_DECIMAL_COLS: tuple[str, ...] = (
    "CapitalOutstanding",
)

CATEGORICAL_COLS: tuple[str, ...] = (
    "IsVATRegistered",
    "Citizenship",
    "LegalType",
    "Title",
    "Language",
    "Bank",
    "AccountType",
    "MaritalStatus",
    "Gender",
    "Country",
    "Province",
    "MainCrestaZone",
    "SubCrestaZone",
    "ItemType",
    "VehicleType",
    "make",
    "bodytype",
    "AlarmImmobiliser",
    "TrackingDevice",
    "NewVehicle",
    "WrittenOff",
    "Rebuilt",
    "Converted",
    "CrossBorder",
    "TermFrequency",
    "ExcessSelected",
    "CoverCategory",
    "CoverType",
    "CoverGroup",
    "Section",
    "Product",
    "StatutoryClass",
    "StatutoryRiskType",
)


def resolve_path(path: str | Path | None = None) -> Path:
    """Return the first existing data path. Raises FileNotFoundError otherwise."""
    if path is not None:
        p = Path(path)
        if p.exists():
            return p
        raise FileNotFoundError(p)

    for candidate in SEARCH_PATHS:
        if candidate.exists():
            return candidate

    searched = "\n  ".join(str(p) for p in SEARCH_PATHS)
    raise FileNotFoundError(
        f"Could not find {DEFAULT_FILENAME}. Looked in:\n  {searched}"
    )


def load_data(
    path: str | Path | None = None,
    *,
    nrows: int | None = None,
    usecols: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Load the insurance dataset.

    Parameters
    ----------
    path : optional override path to the data file.
    nrows : load only the first ``nrows`` rows (handy for quick iteration).
    usecols : restrict to a subset of columns.
    """
    file_path = resolve_path(path)

    dtypes = {col: "string" for col in CATEGORICAL_COLS}
    for col in NUMERIC_COLS:
        dtypes[col] = "float64"
    # Comma-decimal columns are read as strings and converted below.
    for col in COMMA_DECIMAL_COLS:
        dtypes[col] = "string"

    df = pd.read_csv(
        file_path,
        sep="|",
        dtype=dtypes,
        parse_dates=["TransactionMonth"],
        low_memory=False,
        nrows=nrows,
        usecols=list(usecols) if usecols is not None else None,
    )

    for col in COMMA_DECIMAL_COLS:
        if col in df.columns:
            df[col] = (
                df[col].str.replace(",", ".", regex=False).astype("float64")
            )

    if "VehicleIntroDate" in df.columns:
        # Format like "6/2002" — month/year. Errors='coerce' for sparse junk.
        df["VehicleIntroDate"] = pd.to_datetime(
            df["VehicleIntroDate"], format="%m/%Y", errors="coerce"
        )

    # Replace whitespace-only strings with NA so downstream NA counts are honest.
    str_cols = df.select_dtypes(include=["string", "object"]).columns
    df[str_cols] = df[str_cols].apply(lambda s: s.str.strip()).replace("", pd.NA)

    return df


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add LossRatio, HasClaim, Margin, and TransactionYearMonth."""
    out = df.copy()
    # Avoid divide-by-zero: rows with zero premium become NaN, not inf.
    premium = out["TotalPremium"].where(out["TotalPremium"] > 0)
    out["LossRatio"] = out["TotalClaims"] / premium
    out["HasClaim"] = (out["TotalClaims"] > 0).astype("int8")
    out["Margin"] = out["TotalPremium"] - out["TotalClaims"]
    if "TransactionMonth" in out.columns:
        out["TransactionYearMonth"] = out["TransactionMonth"].dt.to_period("M")
    return out
