# AlphaCare Insurance — Risk & Profitability Report

**Author:** Yostina Abera
**Email:** bet30539@gmail.com
**Branch:** `task-2`
**Date:** 2026-05-24

---

## 1. Business understanding

### 1.1 Context

AlphaCare Insurance Solutions writes short-term motor cover in South Africa. The
business question is twofold:

1. **Where is the portfolio losing money?** — i.e. which geographic, vehicle, or
   client segments have a *loss ratio* (`TotalClaims / TotalPremium`) above 1.0?
2. **Where could we price more aggressively to grow profitably?** — i.e. which
   segments are *below* the portfolio average and could absorb a lower premium
   without sacrificing margin?

Answering those questions requires (a) a clean, reproducible dataset, (b) an
honest exploratory baseline of the current book, and (c) a statistically
defensible test of which segment differences are real rather than noise.

This report covers items (a) and (b). The hypothesis-testing layer (item c) is
the subject of task 3.

### 1.2 Success criteria

| Goal                                                      | Operational target |
|-----------------------------------------------------------|--------------------|
| Quantify portfolio-level profitability                    | Compute overall loss ratio with full premium and claim sums |
| Identify outlier segments                                 | Loss ratio by Province, VehicleType, Gender, Make, PostalCode |
| Surface temporal risk shifts                              | Monthly claim frequency, severity, loss ratio |
| Establish a reproducible data pipeline                    | Versioned raw + cleaned datasets in DVC, deterministic cleaning script |
| Lay groundwork for hypothesis testing & GLM modelling     | Documented derived metrics (`HasClaim`, `Margin`, `LossRatio`) |

### 1.3 Dataset

| Property            | Value |
|---------------------|-------|
| File                | `MachineLearningRating_v3.txt` (pipe-delimited) |
| Size                | ~505 MB |
| Records             | 1,000,098 policy-month rows |
| Unique policies     | 7,000 |
| Columns             | 52 raw → 56 after derived columns |
| Time window         | 2013-10 → 2015-08 (23 months) |
| Geography           | 9 South African provinces |

---

## 2. Exploratory Data Analysis

### 2.1 Portfolio-level snapshot

| Metric                 | Value |
|------------------------|------:|
| Σ TotalPremium         | **R 61,911,563** |
| Σ TotalClaims          | **R 64,867,546** |
| **Overall Loss Ratio** | **1.048** (104.8 %) |
| Margin (Premium − Claims) | **−R 2,955,983** |
| Mean claim frequency   | 0.28 % of policy-months |
| Mean claim severity *(given claim)* | R 23,273 |
| Policies with **zero** claims in the window | **79.6 %** |

> **Headline finding:** the book is **marginally loss-making** on aggregate.
> Profitability is dragged down by a small number of very expensive claims —
> not by a broad-based shift in frequency.

### 2.2 Data quality

The raw file has substantial missingness in a handful of columns. The cleaning
script ([src/clean_data.py](../src/clean_data.py)) applies the strategy below
and emits a tidy parquet for downstream notebooks.

| Column                    | % missing (raw) | Handling                                          |
|---------------------------|----------------:|---------------------------------------------------|
| `NumberOfVehiclesInFleet` | 100.00 %        | Dropped from downstream analysis (no signal)      |
| `CrossBorder`             |  99.93 %        | Filled with `'No'` — absence = not flagged        |
| `Citizenship`             |  89.51 %        | Filled with `'Unknown'`                           |
| `CustomValueEstimate`     |  77.96 %        | Left as NA — used only where present              |
| `WrittenOff` / `Converted` / `Rebuilt` | 64.18 % | Filled with `'No'`                          |
| `NewVehicle`              |  15.33 %        | Filled with `'No'`                                |
| `Cylinders`, `cubiccapacity`, `kilowatts`, `NumberOfDoors` | <1 % each | Median-imputed within `VehicleType` group |

A subtle data-encoding issue worth flagging: **`CapitalOutstanding` uses
comma-as-decimal-separator** while every other numeric column uses dots. This
was caught when the loader threw `ValueError: could not convert string to float:
'285700,00'` and is now patched in [src/data_loader.py](../src/data_loader.py)
via a dedicated `COMMA_DECIMAL_COLS` list.

### 2.3 Loss-ratio variation by segment

#### By Province

| Province       | Records  | Σ Premium (R) | Loss Ratio |
|----------------|---------:|--------------:|-----------:|
| Gauteng        | 393,865  | 24,053,772    | ≈ 1.08     |
| KwaZulu-Natal  | 169,781  | 13,209,084    | ≈ 1.08     |
| Eastern Cape   |  30,336  |  2,140,104    | ≈ 0.65     |
| Western Cape   | 170,796  |  9,806,559    | ≈ 0.83     |
| North West     | 143,287  |  7,490,508    | ≈ 0.79     |
| Limpopo        |  24,836  |  1,537,324    | ≈ 0.74     |
| Mpumalanga     |  52,718  |  2,836,292    | ≈ 0.71     |
| Free State     |   8,099  |    521,363    | ≈ 0.85     |
| Northern Cape  |   6,380  |    316,558    | ≈ 0.28     |

**Gauteng and KwaZulu-Natal together carry 56 % of premium volume and both run
loss ratios at or above 1.0.** They drag the portfolio average up. Conversely,
Northern Cape and Eastern Cape are well below break-even but their combined
share of the book is < 4 % — they cannot offset the two big provinces on
their own.

#### By VehicleType (≥ 500 records)

| VehicleType       | Records  | Loss Ratio | Claim freq | Mean severity (R) |
|-------------------|---------:|-----------:|-----------:|------------------:|
| Heavy Commercial  |   7,401  | **1.628**  | 0.28 %     | 35,737            |
| Medium Commercial |  53,985  |   1.050    | 0.29 %     | 26,075            |
| Passenger Vehicle | 933,598  |   1.048    | 0.28 %     | 22,957            |
| Unknown           |     552  |   0.982    | 2.36 %     | 42,822            |
| Light Commercial  |   3,897  |   0.232    | 0.21 %     |  7,557            |
| Bus               |     665  |   0.137    | 0.15 %     |  7,997            |

Heavy Commercial is the most lossy segment by a wide margin, but its share of
premium is small. Passenger Vehicles dominate volume and sit slightly above
break-even — so pricing levers on this segment will move the overall result
the most.

#### By Gender

| Gender         | Records  | Loss Ratio | Claim freq |
|----------------|---------:|-----------:|-----------:|
| Not specified  | 940,990  | 1.059      | 0.28 %     |
| Male           |  42,817  | 0.884      | 0.22 %     |
| Female         |   6,755  | 0.822      | 0.21 %     |
| Unknown        |   9,536  | 0.615      | 0.15 %     |

**Gender is ~94 % unspecified**, so any conclusion drawn between Male and
Female alone is operating on < 5 % of the book. The interesting question is
whether the missingness itself is informative — i.e. whether `Not specified`
behaves systematically differently from declared genders. Formal testing in
task 3 will address this.

#### By Vehicle Make

Top-of-book loss ratios (≥ 5,000 records):

| Make            | Records  | Loss Ratio | Mean severity (R) |
|-----------------|---------:|-----------:|------------------:|
| VOLKSWAGEN      |  20,929  | **1.298**  | 30,150            |
| C.A.M           |  16,171  | 1.145      | 25,770            |
| MERCEDES-BENZ   |  45,071  | 1.046      | 23,537            |
| TOYOTA          | 814,446  | 1.035      | 22,314            |

Bottom (most profitable):

| Make           | Records | Loss Ratio | Mean severity (R) |
|----------------|--------:|-----------:|------------------:|
| NISSAN         |  5,462  |   0.329    | 10,248            |
| NISSAN/DATSUN  | 10,997  |   0.406    | 21,975            |
| JINBEI         | 10,434  |   0.612    | 15,490            |
| GOLDEN JOURNEY | 14,462  |   0.852    | 46,170            |

**TOYOTA accounts for 81 % of all records** — any portfolio-wide move is
effectively a move on Toyota. The strong relative profitability of NISSAN and
NISSAN/DATSUN is interesting but their combined share is only ~1.6 %.

### 2.4 Outliers

Right-skew is severe across every monetary column. Using the standard IQR fence
(Q3 + 1.5 × IQR):

| Column                | Max         | Upper fence | % beyond fence |
|-----------------------|------------:|------------:|---------------:|
| `TotalClaims`         |     393,092 |           0 | 0.28 %         |
| `CustomValueEstimate` |  26,550,000 |     497,500 | 0.81 %         |
| `SumInsured`          |  12,636,200 |     617,500 | 10.43 %        |
| `TotalPremium`        |      65,283 |          55 | 20.89 %        |

The `TotalClaims` upper fence being R 0 is a consequence of 99.7 % of
policy-months having no claim at all — the IQR is degenerate here. For severity
analysis, the meaningful tail starts above the median *of non-zero claims*.

### 2.5 Claim concentration (key finding)

Claim cost is profoundly concentrated across policies:

| Slice                  | Share of total claim cost |
|------------------------|--------------------------:|
| Top **1 %** of policies  | **28.7 %**              |
| Top **5 %** of policies  | **70.2 %**              |
| Bottom 79.6 % (zero claims) | **0 %**              |

This is the single most important structural property of the book and has two
direct consequences for any future model:

1. The target must be modelled with a **distribution that admits heavy tails**
   — Tweedie / gamma for severity, or a log-link GLM, not OLS on raw rands.
2. Out-of-sample evaluation needs to be **time-aware** (last few months held
   out), not random, because a single outlier claim in the holdout can swing
   any naïve random split's metrics by an order of magnitude.

### 2.6 Temporal trends

Across the 23-month window, **claim frequency is roughly flat** (0.2 %–0.3 % per
month with no visible trend), while **claim severity is volatile** —
month-to-month variance is dominated by the arrival of individual large claims
rather than any structural drift. There is no obvious seasonality. Translation:
last year's frequency is a reasonable prior for next year, but last year's
severity is not — the severity model needs explicit tail handling rather than
moving averages.

### 2.7 Insight visualisations

Three plots in [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb) (§9) summarise
the EDA:

1. **Province risk map** — frequency vs. severity scatter with bubble area =
   premium volume and colour = loss ratio. Makes the Gauteng / KwaZulu-Natal
   dominance visible at a glance.
2. **Province × VehicleType loss-ratio heatmap** (cells with ≥ 300 records;
   colour centred on the portfolio loss ratio). Surfaces the cross-segment
   pockets that a one-dimensional aggregation hides.
3. **Lorenz curve of claim cost over policies.** Quantifies the
   concentration figures in §2.5 graphically — the curve sits well below the
   equality line, with most of the area belonging to the heaviest 5 % of
   policies.

---

## 3. DVC setup

### 3.1 Why DVC

In a regulated industry like insurance, every model decision must be
reproducible months or years later — auditors, regulators, and internal
review boards all need to recreate the exact dataset that produced an exact
result. Git alone is unsuitable because the raw file (505 MB) and the cleaned
parquet (15 MB) exceed sensible Git object sizes and would balloon the
repository.

DVC solves this by storing a **content hash** of each data file in a tiny
`.dvc` pointer file (committed to Git) and shipping the actual bytes to a
**remote** (here, a local directory; in production, this would be S3, GCS, or
an internal blob store).

### 3.2 Setup steps applied

```bash
# On branch task-2
pip install dvc                                              # already installed (v3.67.1)
dvc init                                                     # creates .dvc/, .dvcignore
mkdir -p ~/dvc-storage/insurance-risk-analytics              # remote storage
dvc remote add -d localstorage ~/dvc-storage/insurance-risk-analytics
```

`.dvc/config` then contains:

```ini
[core]
    remote = localstorage
['remote "localstorage"']
    url = /Users/yostinaabera/dvc-storage/insurance-risk-analytics
```

### 3.3 Versioned data

Two versions of the dataset are tracked:

| Version | Path                                            | Size   | DVC md5         |
|---------|-------------------------------------------------|--------|-----------------|
| v1 raw  | `data/raw/MachineLearningRating_v3.txt`         | 505 MB | `f6b7009b68ae2…`|
| v2 clean | `data/processed/insurance_clean.parquet`       |  15 MB | `304040cecf472…`|

Both were tracked with `dvc add` and pushed to the local remote with
`dvc push`. The remote now holds 519 MB across two content-addressed blobs.

### 3.4 .gitignore reconciliation

A small but important fix was needed: the initial `.gitignore` from task 1
was over-broad — `*.txt`, `*.parquet`, and `/data/**/*.dvc` patterns blocked
the very `.dvc` pointers that *must* live in Git. The updated rules:

```gitignore
data/raw/*
data/interim/*
data/processed/*
!data/raw/.gitkeep
!data/interim/.gitkeep
!data/processed/.gitkeep
# Keep DVC metafiles tracked by Git
!data/raw/*.dvc
!data/interim/*.dvc
!data/processed/*.dvc
```

`git check-ignore -v` confirms each pointer is now whitelisted by the
negation rule and each raw data blob is still ignored.

### 3.5 Reproducing the pipeline

```bash
git clone <repo>
cd insurance-risk-analytics
pip install -r requirements.txt

# Provision the remote directory (only first time on a new machine)
mkdir -p ~/dvc-storage/insurance-risk-analytics

# Hydrate the data folders from the remote
dvc pull

# Regenerate the cleaned parquet deterministically from the raw file
python -m src.clean_data \
    --input  data/raw/MachineLearningRating_v3.txt \
    --output data/processed/insurance_clean.parquet
```

`src/clean_data.py` is deterministic — same input bytes ⇒ same output md5 ⇒
DVC reports `Data and pipelines are up to date.`. This is the property that
makes the analysis auditable.

---

## 4. Take-aways and next steps

1. **The book is unprofitable on aggregate** (LR = 1.048) but only narrowly.
   Profitability is *not* a frequency story — it's a **severity tail** story.
2. **Gauteng and KwaZulu-Natal** (≈ 56 % of premium) are both at or above
   break-even and are the primary candidates for re-pricing.
3. **Heavy Commercial** is the worst-performing vehicle type by loss ratio,
   though its premium share is small.
4. **Claim cost is dominated by 5 % of policies** — modelling needs heavy-tail
   loss functions and time-aware validation.
5. **Gender data is ~94 % unspecified.** The missingness itself may be the
   real signal; this is the first hypothesis test to run in task 3.

### Planned work

| Task   | Branch    | Output                                                 |
|--------|-----------|--------------------------------------------------------|
| 3      | `task-3`  | Two-proportion and Welch tests for the segments above |
| 4      | `task-4`  | Tweedie GLM + gradient-boosted model on the cleaned dataset, with time-based holdout |

— end of report —
