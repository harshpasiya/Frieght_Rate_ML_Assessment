# Freight Rate Prediction Assessment

This repository develops and runs a freight-rate prediction model for the Spotter
assessment.

## Approach

- Audited schema, missingness, duplicate IDs/rows, dates, numeric ranges,
  coordinates, drift, and target signals.
- Corrected negative training and validation weights by taking absolute values;
  missing weights remain for median imputation.
- Identified equipment-relative target outliers using price per mile:
  below 0.4x or above 2.5x the equipment median. Training outliers are excluded
  from fit data; holdout outliers are retained for full metrics and reported
  separately.
- Used a chronological January-September fit and October holdout. The holdout
  represents forward validation, though one test month is not enough to establish
  stability across multiple future periods.
- Used a HistGradientBoosting model for the submitted candidate because it
  substantially outperformed Ridge on the October holdout.

## Results

The current October holdout metrics are recorded in
`outputs/modeling/evaluation.json`.

- Mean baseline MAE: approximately $1,176
- Equipment-median price-per-mile baseline MAE: approximately $231
- HistGradientBoosting MAE: approximately $115
- HistGradientBoosting RMSE: approximately $649
- Full holdout R2: approximately 0.819
- Excluding equipment-relative target outliers: MAE approximately $58,
  RMSE approximately $145

December predictions are extrapolated from a model that did not observe
November or December. The generated December chart should not be interpreted as
proof of a holiday or seasonal effect.

`market_index` and `quote_signal` are available in labeled/validation data but
not in the fixed December input. `scripts/run_comparisons.py` includes a
reproducible auxiliary-feature candidate and Ridge comparison on the same
cleaned October holdout. The auxiliary candidate scored MAE approximately
$123.93 versus $114.86 for the submitted shared-feature candidate, so it was
not selected. Its December behavior would require an explicit imputation policy
because the fixed December input omits both fields.

## Run

Create an environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Run EDA:

```bash
.venv\Scripts\python scripts\run_eda.py
```

Run modeling and submission generation:

```bash
.venv\Scripts\python scripts\run_submission.py
```

Run Ridge and auxiliary-feature comparisons:

```bash
.venv\Scripts\python scripts\run_comparisons.py
```

The submission runner writes `validation_predictions.csv`, fills
`data/december_chart_inputs.csv`, writes
`outputs/modeling/evaluation.json`, and runs `score.py`.

## Outputs

- `validation_predictions.csv`: required 12,000 load predictions
- `data/december_chart_inputs.csv`: fixed December inputs with predictions
- `scorer_results/candidate_december.png`: scorer-generated chart
- `outputs/eda/`: EDA tables and plots
- `outputs/modeling/evaluation.json`: holdout and baseline metrics
