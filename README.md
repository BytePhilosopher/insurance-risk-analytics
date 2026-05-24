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

# Put the raw file in data/raw/ (or leave it at the repo root — the loader checks both)
jupyter lab notebooks/01_eda.ipynb
```

## Branching & workflow

| Branch    | Purpose                                            |
|-----------|----------------------------------------------------|
| `main`    | Stable, reviewed work only                         |
| `task-1`  | Git/CI setup + Exploratory Data Analysis           |
| `task-2`  | DVC pipeline                                       |
| `task-3`  | Hypothesis testing                                 |
| `task-4`  | Predictive modelling                               |

CI (GitHub Actions) runs `flake8` and `pytest` on every push.
