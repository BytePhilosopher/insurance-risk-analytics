"""Produce a cleaned, analysis-ready version of the AlphaCare insurance dataset.

Usage
-----
    python -m src.clean_data
    # or
    python src/clean_data.py --input data/raw/MachineLearningRating_v3.txt \\
                             --output data/processed/insurance_clean.parquet

Cleaning steps applied (driven by findings from notebooks/01_eda.ipynb):

1. Drop rows missing either ``TotalPremium`` or ``TotalClaims`` (outcome columns).
2. Drop rows missing ``PolicyID`` or ``UnderwrittenCoverID`` (identifiers).
3. Fill the binary flag columns (``WrittenOff``, ``Rebuilt``, ``Converted``,
   ``CrossBorder``, ``NewVehicle``) with ``'No'`` where missing — domain logic:
   absence of the flag in source systems means "not flagged".
4. Median-impute the four numeric vehicle features (``Cylinders``,
   ``cubiccapacity``, ``kilowatts``, ``NumberOfDoors``) **within VehicleType**.
5. Replace remaining sparse categorical NAs with the literal string ``'Unknown'``.
6. Strip whitespace and empty strings (already handled by ``data_loader``).
7. Add the derived columns (``LossRatio``, ``HasClaim``, ``Margin``).
8. Write to parquet for fast downstream loading.

The script is deterministic — same input file produces the same output file
byte-for-byte, which is what DVC needs to reliably detect change.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src import data_loader

logger = logging.getLogger(__name__)


FLAG_COLS: tuple[str, ...] = (
    "WrittenOff",
    "Rebuilt",
    "Converted",
    "CrossBorder",
    "NewVehicle",
)

VEHICLE_NUMERIC_COLS: tuple[str, ...] = (
    "Cylinders",
    "cubiccapacity",
    "kilowatts",
    "NumberOfDoors",
)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the documented cleaning recipe and return a fresh frame."""
    out = df.copy()
    start = len(out)

    out = out.dropna(subset=["PolicyID", "UnderwrittenCoverID", "TotalPremium", "TotalClaims"])
    logger.info("Dropped %d rows missing identifiers or outcomes", start - len(out))

    for col in FLAG_COLS:
        if col in out.columns:
            out[col] = out[col].fillna("No")

    for col in VEHICLE_NUMERIC_COLS:
        if col in out.columns and "VehicleType" in out.columns:
            out[col] = out.groupby("VehicleType", observed=True)[col].transform(
                lambda s: s.fillna(s.median())
            )
            # Anything still NA (whole VehicleType group missing) gets the global median
            out[col] = out[col].fillna(out[col].median())

    # Replace remaining categorical NAs with 'Unknown'. Use the project's known
    # categorical list so we don't accidentally touch numeric columns.
    for col in data_loader.CATEGORICAL_COLS:
        if col in out.columns:
            out[col] = out[col].fillna("Unknown")

    out = data_loader.add_derived_columns(out)

    logger.info("Cleaned dataset: %d rows × %d cols", *out.shape)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/MachineLearningRating_v3.txt"),
        help="Path to the raw pipe-delimited file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/insurance_clean.parquet"),
        help="Where to write the cleaned parquet.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("Loading %s", args.input)
    raw = data_loader.load_data(args.input)

    cleaned = clean(raw)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(args.output, index=False)
    logger.info("Wrote %s (%.1f MB)", args.output, args.output.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
