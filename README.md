# Insurance Risk Analytics

End-to-end exploratory analysis, hypothesis testing, and predictive modelling of an
18-month South African short-term motor insurance portfolio.

The goal is to quantify **risk** (claim frequency × severity) and **profitability**
(loss ratio = `TotalClaims / TotalPremium`) so that AlphaCare Insurance Solutions can
refine its pricing strategy and target low-risk segments.

## Dataset

`MachineLearningRating_v3.txt` — pipe-delimited (`|`), ~1,000,099 rows, 52 columns,
covering transactions from **Feb 2014 – Aug 2015**. Key fields:

| Group       | Columns |
|-------------|---------|
| Policy      | `PolicyID`, `UnderwrittenCoverID`, `TransactionMonth` |
| Client      | `Gender`, `MaritalStatus`, `LegalType`, `Citizenship`, `Language`, `Title` |
| Location    | `Country`, `Province`, `PostalCode`, `MainCrestaZone`, `SubCrestaZone` |
| Vehicle     | `make`, `Model`, `VehicleType`, `RegistrationYear`, `cubiccapacity`, `kilowatts`, `bodytype`, `CustomValueEstimate`, `SumInsured` |
| Cover       | `CoverCategory`, `CoverType`, `CoverGroup`, `Section`, `Product` |
| Outcome     | `TotalPremium`, `TotalClaims`, `CalculatedPremiumPerTerm` |

The raw file should live under `data/raw/` and is tracked with **DVC**, not Git.

## Project structure

```
insurance-risk-analytics/
├── .github/workflows/ci.yml   # lint + tests on every push
├── data/                       # tracked by DVC
│   └── raw/MachineLearningRating_v3.txt
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_hypothesis_testing.ipynb
│   └── 03_modeling.ipynb
├── src/
│   ├── data_loader.py          # typed, cached loading of the raw file
│   ├── eda_utils.py            # loss-ratio, plotting, summary helpers
│   ├── hypothesis_tests.py     # A/B tests across segments (task 3)
│   └── modeling.py             # severity / probability models (task 4)
├── reports/final_report.md
├── tests/
├── requirements.txt
└── README.md
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Pull the tracked data from the DVC remote into data/raw and data/processed
dvc pull

jupyter lab notebooks/01_eda.ipynb
```

## Data pipeline (DVC)

The raw and cleaned datasets are versioned with [DVC](https://dvc.org) and stored
in a **local remote** at `~/dvc-storage/insurance-risk-analytics` — only the small
`.dvc` pointer files are committed to Git.

### Layout

| Path                                            | Tracked by | Notes                         |
|-------------------------------------------------|-----------:|-------------------------------|
| `data/raw/MachineLearningRating_v3.txt`         | DVC        | v1 — original pipe-delimited file (~530 MB) |
| `data/processed/insurance_clean.parquet`        | DVC        | v2 — output of `src/clean_data.py` (~15 MB) |
| `data/raw/MachineLearningRating_v3.txt.dvc`     | Git        | Hash + size pointer           |
| `data/processed/insurance_clean.parquet.dvc`    | Git        | Hash + size pointer           |
| `.dvc/config`                                   | Git        | Declares the `localstorage` remote |

### Reproducing the pipeline from scratch

```bash
# 1. Clone and install
git clone <repo-url> && cd insurance-risk-analytics
pip install -r requirements.txt

# 2. Point DVC at your local remote (path is in .dvc/config; create the directory
#    or change the URL if you want it somewhere else)
mkdir -p ~/dvc-storage/insurance-risk-analytics

# 3. Pull the tracked data
dvc pull                              # fetches data/raw + data/processed

# 4. Reproduce the cleaning step from the raw file
python -m src.clean_data \
    --input  data/raw/MachineLearningRating_v3.txt \
    --output data/processed/insurance_clean.parquet
```

### Updating a tracked dataset

```bash
# After editing the underlying file
dvc add data/processed/insurance_clean.parquet
git add data/processed/insurance_clean.parquet.dvc
git commit -m "data: cleaned dataset v3 — drop duplicate UnderwrittenCoverIDs"
dvc push
```

`dvc add` rewrites the `.dvc` pointer with the new hash; committing it together
with the related code change keeps data and analysis tightly versioned.

## Branching & workflow

| Branch    | Purpose                                            |
|-----------|----------------------------------------------------|
| `main`    | Stable, reviewed work only                         |
| `task-1`  | Git/CI setup + Exploratory Data Analysis           |
| `task-2`  | DVC pipeline                                       |
| `task-3`  | Hypothesis testing                                 |
| `task-4`  | Predictive modelling                               |

CI (GitHub Actions) runs `flake8` and `pytest` on every push.
