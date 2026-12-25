# Freight Rate Model Report

## 1. Objective

The task is to predict `posted_rate` for 12,000 validation loads and 31 fixed
December rows. This report describes the data audit, split, cleaning, model
comparison, results, limitations, and submission outputs.

## 2. Data and data quality

The labeled development data contains 48,000 rows from 2025-01-01 through
2025-10-31. Validation contains 12,000 rows from 2025-11-01 through 2025-12-31.
The audit found missing `weight` and `market_index` values, negative weights,
and duplicate-row/ID checks were clean.

Negative weights in training (292) and validation (145) are treated as sign
errors and converted to absolute values. Missing weights are median-imputed in
the modeling pipeline.

Price-per-mile outliers are defined within equipment: `posted_rate / distance`
below 0.4 times or above 2.5 times the equipment median. This identified 602
labeled training rows and 71 odd rows in the October holdout using the holdout
equipment median. Training outliers are excluded from fit data. Holdout outliers
remain in full metrics and are reported separately rather than silently removed.

## 3. Validation approach

The fit period is January through September 2025 and the holdout is October
2025. This is chronological and avoids training on future observations. It is
also limited to one test period; two future periods would be stronger.

## 3.1 Why the split is chronological

The submission target is a future period: validation begins in November 2025,
after the labeled training period ends in October 2025. A random split would
place nearby/future observations in fit data and can leak time patterns that
would not be available in deployment. The January–September fit and October
holdout therefore mirror forward prediction more closely than a random split.
This is still only one test month, so multiple future periods would strengthen
the estimate.

## 4. Model comparison

The final candidate is HistGradientBoosting with categorical one-hot encoding
and median-imputed numeric features. A mean baseline and an equipment-median
price-per-mile baseline are included for comparison.

Current October results:

| Candidate | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Mean baseline | ~1,175.74 | ~1,528.82 | ~0.00 |
| Equipment-median PPM baseline | ~231.33 | ~683.89 | ~0.800 |
| HistGradientBoosting, full holdout | ~114.86 | ~649.48 | ~0.819 |
| HistGradientBoosting, excluding odd targets | ~57.89 | ~145.08 | ~0.989 |
| Ridge (alpha=1000), full holdout, same cleaned data | ~160.31 | ~661.83 | ~0.813 |
| Ridge (alpha=1000), excluding odd targets | ~104.11 | ~179.97 | ~0.983 |

Ridge was rerun on exactly the same cleaned fit and holdout data as
HistGradientBoosting. It was worse on the full October holdout (MAE $160.31
versus $114.86) and without odd targets (MAE $104.11 versus $57.89), so its
smoother December extrapolation was not enough to justify selection.

## 5. Error slices and limitations

The full holdout remains sensitive to 71 equipment-relative target outliers.
Those rows have very large error and pull aggregate RMSE upward. The normal
subset's $57.89 MAE is substantially lower and should not be presented as the
full-holdout result.

The Ridge and HistGradientBoosting error patterns have not been fully
characterized for every short-trip slice in this report; prior uncleaned Ridge
short-trip observations are not used as evidence. Coordinates are available but
the submitted model uses city categories rather than a geographic distance or
coordinate representation.

Eight cities are absent from training and affect 1,447 validation loads
(approximately 12%). `market_index` and `quote_signal` were tested in a separate
HistGradientBoosting candidate including those fields. The reproducible
candidate-comparison script scored full-holdout MAE $123.93 and RMSE $649.44,
versus $114.86/$649.48 for the submitted shared-feature candidate. It was
therefore not selected. The auxiliary
candidate cannot generate the fixed December chart directly because December
inputs omit both fields; using it for validation and December would require
an explicit December imputation policy or a separate December model.

## 6. December

The fixed December chart is model-derived extrapolation. The model never saw
November or December. The fixed-lane predictions decline from $833 to $824;
tree date splits, rather than a demonstrated market trend, drive that pattern.
It should not be presented as a proven holiday or seasonal trend.

## 7. Submission outputs

`validation_predictions.csv` contains 12,000 finite, positive predictions with
the same load IDs as the template and validation file. `score.py` validates
both required files and generates `scorer_results/candidate_december.png`.
