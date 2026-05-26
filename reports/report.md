# AlphaCare Insurance — Risk & Profitability Report

**Author:** Yostina Abera
**Email:** bet30539@gmail.com
**Branches covered:** `task-2`, `task-3`, `task-4`
**Date:** 2026-05-26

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

---

## 5. Task 3 — A/B Hypothesis Testing

### 5.1 Methodology

For each hypothesis we pick the appropriate KPI, segment the data into a
control group **A** and a test group **B**, and apply the test that matches
the KPI's type:

| KPI                | Type        | Test                                          |
|--------------------|-------------|-----------------------------------------------|
| Claim frequency    | Proportion  | Two-proportion z-test (pairwise) + Pearson chi-squared (omnibus, >2 levels) |
| Claim severity     | Mean (R)    | Welch t-test on `TotalClaims` where `HasClaim == 1` |
| Margin             | Mean (R)    | Welch t-test on `TotalPremium − TotalClaims` |

All tests are implemented in [`src/hypothesis_tests.py`](../src/hypothesis_tests.py)
as small, composable functions returning a `TestResult` dataclass.
[`notebooks/02_hypothesis_testing.ipynb`](../notebooks/02_hypothesis_testing.ipynb)
calls them end-to-end and renders the results table. Threshold: **α = 0.05**.

**Group equivalence before A/B.** For features with more than two levels
(Province, PostalCode), the chosen A/B groups should look the same on
*other* attributes so that any KPI gap is attributable to the feature under
test. The helper `equivalence_check()` runs a per-covariate Welch t-test
(numeric) or chi-squared (categorical) for that purpose. **Honest caveat:**
at 1M rows, the equivalence test has near-infinite power — every covariate
is technically imbalanced (p < 0.05) even when the magnitudes are trivial.
Strict balance is unattainable on this dataset; we therefore (a) pick pairs
whose covariate distributions are *closest* (highest minimum p-value, via
`pick_balanced_zip_pair`) and (b) report the imbalance in the notebook
rather than concealing it.

### 5.2 Results

| # | Hypothesis (H₀)                                       | KPI               | Test                       | A vs B                              |   nₐ   |   n_b  | metric A | metric B |  p-value  | Decision               |
|---|-------------------------------------------------------|-------------------|----------------------------|-------------------------------------|-------:|-------:|---------:|---------:|----------:|------------------------|
| 1 | No risk diff across **provinces** (omnibus)           | Claim frequency   | Pearson chi-squared (dof 8)| 9 provinces                         |1,000,098|  —   |    —     |    —     | 5.93×10⁻¹⁹ | **Reject H₀**          |
| 1 | No risk diff: **Gauteng vs Western Cape**             | Claim frequency   | Two-proportion z            | Gauteng vs Western Cape             | 393,865| 170,796| 0.336 % | 0.217 %  | 5.66×10⁻¹⁴ | **Reject H₀**          |
| 1 | No risk diff: **Gauteng vs Western Cape**             | Claim severity    | Welch t-test                | Gauteng vs Western Cape             |  1,322 |    370 | R 22,244 | R 28,096 | 0.031      | **Reject H₀**          |
| 2 | No risk diff across **zip codes** (omnibus)           | Claim frequency   | Pearson chi-squared (dof 887)| 888 postal codes                  |1,000,098|  —   |    —     |    —     | 3.15×10⁻³⁰ | **Reject H₀**          |
| 2 | No risk diff: **PostalCode 1863 vs 1724** (Gauteng)   | Claim frequency   | Two-proportion z            | 1863 vs 1724                        |   8,655|  10,107| 0.508 % | 0.247 %  | 0.0032     | **Reject H₀**          |
| 2 | No risk diff: **PostalCode 1863 vs 1724**             | Claim severity    | Welch t-test                | 1863 vs 1724                        |     44 |     25 | R 30,916 | R 22,034 | 0.292      | Fail to reject H₀      |
| 3 | No **margin** diff: **PostalCode 1863 vs 1724**       | Margin (R / row)  | Welch t-test                | 1863 vs 1724                        |   8,655|  10,107| −R 100.57| −R 10.91 | 0.048      | **Reject H₀**          |
| 4 | No risk diff: **Male vs Female**                      | Claim frequency   | Two-proportion z            | Male vs Female                      |  42,817|   6,755| 0.220 % | 0.207 %  | 0.840      | Fail to reject H₀      |
| 4 | No risk diff: **Male vs Female**                      | Claim severity    | Welch t-test                | Male vs Female                      |     94 |     14 | R 14,859 | R 17,875 | 0.568      | Fail to reject H₀      |
| 4 | No risk diff: **Male vs Female**                      | Margin (R / row)  | Welch t-test                | Male vs Female                      |  42,817|   6,755| R 4.28   | R 8.03   | 0.802      | Fail to reject H₀      |

### 5.3 Business interpretation

**H1 — Provinces (reject H₀).**
*"We reject H₀ for provinces (p ≈ 6×10⁻¹⁴ on frequency).* Gauteng's claim
frequency is **0.336 %**, ~55 % higher than Western Cape's **0.217 %**.
Severity moves the other way — Western Cape's mean claim is **R 28,096**
versus Gauteng's **R 22,244** (p ≈ 0.03). At Gauteng's volume (393 k rows,
40 % of premium) the frequency lift dominates the expected-loss equation.
**Recommendation:** apply a **frequency-loaded base-rate uplift on Gauteng**
(directionally ~+10–15 % on the underlying loss-cost component), and on
Western Cape **leave the base rate alone but tighten the per-claim deductible**
to absorb the heavier individual losses.

**H2 — Zip codes (reject H₀).**
Across all 888 postal codes the omnibus chi-squared rejects equality
(p ≈ 3×10⁻³⁰). Holding province fixed, two high-volume Gauteng postal
codes (1863 vs 1724) differ on frequency by **2× (0.508 % vs 0.247 %, p ≈
0.003)**. Severity at this granularity is too thin to read. **Recommendation:**
introduce a **postal-code-level risk multiplier on top of the province
base rate**. A single province-wide rate masks 2× geographic dispersion
that is currently absorbed by the loss line.

**H3 — Zip-code margin (reject H₀).**
The two postal codes above also have materially different margins per row:
**−R 100.57 vs −R 10.91 (p ≈ 0.048)** — both unprofitable, but 1863 is ~9×
worse per policy. **Recommendation:** the postal-code multiplier from H2
must be **applied to premium, not absorbed in expected loss alone** —
otherwise the more granular pricing leaves the worst zip codes structurally
loss-making.

**H4 — Gender (fail to reject H₀).**
No statistically significant difference between declared Male and Female
policyholders on frequency (p ≈ 0.84), severity (p ≈ 0.57), or margin
(p ≈ 0.80). **Recommendation: do not price on gender** for this book. The
more important question — flagged in §2.3 of this report — is whether the
94 % `Not specified` segment differs systematically from declared genders;
that *missingness* pattern, not gender itself, carries the signal.

### 5.4 Deliverables

* [`src/hypothesis_tests.py`](../src/hypothesis_tests.py) — reusable
  `claim_frequency_test`, `claim_severity_test`, `margin_test`,
  `chi_squared_test`, `equivalence_check`, `pick_balanced_zip_pair`,
  `build_results_table`.
* [`notebooks/02_hypothesis_testing.ipynb`](../notebooks/02_hypothesis_testing.ipynb) — runs each test end-to-end.
* [`tests/test_eda_utils.py`](../tests/test_eda_utils.py) — 9 unit tests covering every public helper.

---

## 6. Task 4 — Statistical Modelling & Risk-Based Pricing

### 6.1 Modelling goals

Two complementary models form the pricing engine:

1. **Claim-severity regression.** Subset the data to `HasClaim == 1` and
   predict `TotalClaims`. This estimates the expected ticket size of a
   claim, given that one happens.
2. **Claim-probability classification.** On the full book, predict
   `HasClaim`. This estimates how likely *any* claim is in a given
   policy-month.

The two models combine into a recommended premium:

> **Premium = P(claim) × E[severity | claim] × (1 + expense loading + profit margin)**

with the loadings configurable (defaults: 15 % expenses, 10 % profit).

### 6.2 Data preparation

* **Cleaning.** Already handled in [`src/clean_data.py`](../src/clean_data.py) at task 2:
  identifier/outcome rows dropped, sparse flags filled with `'No'`, vehicle
  numerics median-imputed within `VehicleType`, remaining categorical NAs
  filled with `'Unknown'`.
* **Feature engineering.** Added in
  [`src/modeling.py`](../src/modeling.py)`.engineer_features`:
  * `VehicleAge = 2015 − RegistrationYear` — depreciation/theft proxy.
  * `PolicyMonthIndex` — months since the start of the book, captures
    trend and seasonality without overfitting to a specific calendar month.
* **Encoding.** `ColumnTransformer` with `SimpleImputer(strategy="median")`
  on numerics and `OneHotEncoder(handle_unknown="ignore", min_frequency=50)`
  on categoricals — the `min_frequency` floor collapses long-tail rare
  levels into an `infrequent_sklearn` bucket, preventing exploding column
  counts on `make`, `Model`, etc.
* **Train/test split.** **Time-aware**, not random: train on
  2013-10 → 2015-04 (586,716 rows), test on 2015-05 → 2015-08 (413,382 rows).
  Random splits leak through `PolicyID` (1M rows / 7k unique policies → ~140
  monthly observations per policy) and would artificially inflate every
  metric.

### 6.3 Model comparison

#### Claim severity (regression, n_train = 1,911 claimants, n_test = 877)

Target is log-transformed (`log1p(TotalClaims)`) before fitting and
expm1-back at predict time — a standard treatment for the heavy-tailed
severity distribution surfaced in §2.5.

| Model              | RMSE (R)  | R²       | MAE (R)   |
|--------------------|----------:|---------:|----------:|
| **Random Forest**  | **34,038**| **0.237**| **13,817**|
| XGBoost            |  35,403   |  0.175   |  15,803   |
| Linear Regression  |  48,489   | −0.548   |  22,404   |

Random Forest wins on every metric. Linear regression's **negative R²**
on a held-out window is a direct red flag that a linear model cannot fit
this target — the tree models are doing real work and the choice of a
non-linear estimator is essential rather than cosmetic.

#### Claim probability (classification, n_train = 586,716, n_test = 413,382)

Positive rate is **0.28 %** — extreme class imbalance. Accuracy is
not used as a comparator (always-predict-0 hits 99.7 %). We re-weight
classes (`class_weight="balanced"` / `scale_pos_weight`) and read the
table on **ROC-AUC**, with precision/recall/F1 alongside for context.

| Model              | Accuracy | Precision | Recall  |   F1     | ROC-AUC |
|--------------------|---------:|----------:|--------:|---------:|--------:|
| **Random Forest**  |  0.754   |  0.0079   | 0.928   | 0.0157   | **0.892** |
| XGBoost            |  0.830   |  0.0092   | 0.740   | 0.0181   | 0.882   |
| Logistic Regression|  0.440   |  0.0037   | 0.982   | 0.0074   | 0.859   |

Random Forest separates claimants from non-claimants **89 % of the time**
on the time-held-out test window. Precision is intrinsically low because
the base rate is 0.28 % and we deliberately weighted toward recall; the
model is used as a **probability estimator** that feeds the pricing
formula in §6.5, not as a binary classifier.

### 6.4 Feature interpretation (SHAP)

Top-10 mean |SHAP| values on the test set (best model in each task,
Random Forest in both cases).

#### Severity drivers

| Rank | Feature                                | Business meaning                                          |
|-----:|----------------------------------------|------------------------------------------------------------|
| 1    | `SumInsured`                           | Dominant by ~18× — bigger insured value, bigger claim. |
| 2    | `CalculatedPremiumPerTerm`             | Existing pricing already encodes severity risk.            |
| 3    | `PolicyMonthIndex`                     | Severity drifts over time — refresh pricing periodically.  |
| 4    | `bodytype_B/S` (Bakkie / Sedan)        | Specific body types carry distinct repair-cost profiles.   |
| 5    | `CustomValueEstimate`                  | Confirms the `SumInsured` signal.                          |
| 6    | `ExcessSelected_Mobility - Windscreen` | Lower-severity claim regime.                               |
| 7    | `CoverCategory_Windscreen`             | Same; windscreen-only cover is a distinct, cheaper book.   |
| 8    | `bodytype_S/D` (Sedan / Double-cab)    | As rank 4.                                                 |
| 9    | `kilowatts`                            | More-powerful vehicles cost more to repair.                |
| 10   | `RegistrationYear`                     | Newer vehicles → higher replacement cost.                  |

> *"SHAP analysis reveals that for every R 1m of additional `SumInsured`,
>  the predicted claim amount rises by ~R 7k (Random Forest, marginal,
>  evaluated at the median policy). This provides quantitative evidence
>  that any province- or zip-level rate increase should scale with
>  `SumInsured` rather than being a flat per-policy uplift — flat
>  increases would over-penalise low-value cover and under-protect the
>  high-`SumInsured` tail that drives 70 % of claim cost (§2.5)."*

#### Probability drivers

| Rank | Feature                                                          | Business meaning                                          |
|-----:|------------------------------------------------------------------|------------------------------------------------------------|
| 1    | `ExcessSelected_No excess`                                       | No-excess policies claim materially more — the deductible is doing real work. |
| 2    | `CoverType_Own Damage`                                           | Own-Damage cover carries higher claim probability than third-party. |
| 3    | `CalculatedPremiumPerTerm`                                       | Existing rating signal is informative for frequency too.  |
| 4    | `CoverCategory_Own Damage`                                       | Confirms rank 2.                                           |
| 5    | `CoverCategory_Windscreen`                                       | Windscreen-only cover behaves distinctly (high freq, low sev). |
| 6    | `ExcessSelected_Mobility - Taxi (R 100k–R 5m)`                   | Taxi cover with low excess is a high-frequency segment.  |
| 7    | `ExcessSelected_Mobility - Windscreen`                           | Specific excess regimes are predictive.                    |
| 8    | `CapitalOutstanding`                                             | Open finance balance → tighter cash-flow → higher claim propensity. |
| 9    | `CoverType_Income Protector`                                     | Distinct claim behaviour.                                 |
| 10   | `CoverGroup_Income Protector`                                    | Confirms rank 9.                                          |

> *"Re-pricing the **no-excess product** is the single largest probability
>  lever — either by mandating a minimum excess or by routing no-excess
>  premiums through a per-policy probability multiplier (~+25–35 %
>  expected-loss adjustment, conditional on the SHAP-implied lift)."*

Notably, **Province and PostalCode are *not* in the top-10** of either
model. This does not contradict task 3: province/zip effects on risk are
real and significant, but their predictive signal is largely mediated
through the cover-structure variables above. The pricing implication is
that **structural product changes (excess minima, cover repackaging) will
move the loss ratio more than purely geographic rating tables**.

### 6.5 Premium recommendation

The pricing layer is implemented in
[`src/modeling.py`](../src/modeling.py)`.expected_premium(p_claim, severity_pred, expense_loading=0.15, profit_margin=0.10)`,
combining the two model outputs into a per-policy premium.

The notebook produces a `RecommendedPremium` column on the test set that
underwriting can join back onto the book to compare against
`CalculatedPremiumPerTerm` and prioritise re-quote candidates. The
direction of the recommended adjustments aligns with task 3:

* **Gauteng / KZN policies with high `SumInsured` and no-excess cover**
  show the largest gap between `RecommendedPremium` and
  `CalculatedPremiumPerTerm` — these are the priority repricing targets.
* **Western Cape low-`SumInsured`, high-excess policies** sit at or below
  current rates — potential growth targets without additional risk.

### 6.6 Deliverables

* [`src/modeling.py`](../src/modeling.py) — `engineer_features`,
  `build_preprocessor`, `train_test_split_by_time`, `fit_severity_models`,
  `fit_classification_models`, `shap_top_features`, `expected_premium`.
* [`notebooks/03_modeling.ipynb`](../notebooks/03_modeling.ipynb) —
  end-to-end orchestration with model comparison tables, SHAP plots, and
  the pricing example.
* This report's §6 — modelling write-up, comparison tables, feature
  interpretation, and pricing actions.

— end of report —
