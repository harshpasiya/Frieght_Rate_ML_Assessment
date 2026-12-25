# Freight Rate Prediction

Model report | Harsh Pasiyawala

## Summary

The goal is to predict the posted rate of 12,000 truckloads in November and December 2025, using 48,000 labeled loads from January to October 2025.

- **Model:** gradient boosting (scikit-learn HistGradientBoostingRegressor).
- **Validation:** trained on January to September, tested on October.
- **Result:** mean absolute error (MAE) of $114.86 on all October loads, compared with $231.33 for a price-per-mile baseline.
- **Main caveat:** the model has never seen November or December, so its results there are extrapolated.

## 1. Validation approach and data split

The predictions cover months that come after the training data. I therefore split by time instead of at random.

| Set | Period | Loads |
|---|---|---|
| Training | January to September 2025 | 42,616 after cleaning |
| Test | October 2025 | 4,853 |
| Final predictions | November to December 2025 | 12,000 |

A random split would mix later loads into training. The model could then learn from the future, and the score would look better than it should. Testing on October is closer to the real task.

After testing, I retrained the same model on all ten cleaned months before making the final predictions.

## 2. Key findings from the data

Distance is the strongest driver of price, with a correlation of 0.91. Most loads follow a clear band, but a small group sits far above or below it.

![Figure 1. Posted rate against distance for the 48,000 labeled loads.](../outputs/eda/target_vs_distance.png)

*Figure 1. Posted rate against distance for the 48,000 labeled loads.*

## 3. Data quality and cleaning

| Issue | Found | What I did |
|---|---|---|
| Negative weights | 292 training, 145 validation | Treated as sign errors and made positive |
| Missing weights | 300 training, 165 validation | Filled with the training median |
| Unusual prices | 602 labeled loads | Removed from training; kept when testing on October |
| Missing market_index | 374 training, 249 validation | No effect on the submitted model, which does not use this column |
| Duplicate rows or load IDs | None | No action needed |

A price is unusual when its price per mile is below 0.4 times or above 2.5 times the median for its equipment type. I removed these loads from training so the model learns normal pricing. I kept them when testing on October because removing them would hide real errors. The final model, trained on all ten months, leaves out all 602.

## 4. Model comparison

All models used the same October test, and the trained models used the same cleaned data. The last column leaves out the 71 October loads with unusual prices.

| Model | MAE | RMSE | R² | MAE without unusual prices |
|---|---|---|---|---|
| Average price (baseline) | $1,175.74 | $1,528.82 | 0.000 | – |
| Median price per mile × distance (baseline) | $231.33 | $683.89 | 0.800 | – |
| Ridge regression (alpha = 1000) | $160.31 | $661.83 | 0.813 | $104.11 |
| Gradient boosting + market columns | $123.93 | $649.44 | 0.819 | $67.14 |
| Gradient boosting (submitted) | $114.86 | $649.48 | 0.819 | $57.89 |

- **Why gradient boosting:** it had the lowest MAE. It can also learn how distance, location and equipment work together, which Ridge cannot do with these inputs.
- **Why not the market columns:** adding market_index and quote_signal raised the MAE to $123.93. The December chart inputs do not include them either.
- **Why RMSE is much higher than MAE:** RMSE penalizes large errors more heavily, and the 71 unusual loads cause very large ones. Without them, RMSE falls from $649.48 to $145.08.

## 5. December prediction chart

![Figure 2. Chart created by score.py: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb.](../scorer_results/candidate_december.png)

*Figure 2. Chart created by score.py: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb.*

The predicted rate moves from $833 to $824 during December. The steps come from how decision trees split dates. They are not evidence of a market or holiday trend.

## 6. Limitations and next steps

- **One test month:** I would test on several months to check that the result is stable.
- **New cities:** eight validation cities are not in the training data, affecting 1,447 loads (about 12%). The model has no city information for them. I would test using coordinates.
- **Unusual prices:** the model does not predict these well. I would ask whether they are data errors or real loads, such as urgent shipments.

## 7. Reproducing the results

The README has the setup steps. scripts/run_submission.py creates the predictions and December chart, and scripts/run_comparisons.py reproduces the Ridge and market column results. The submitted validation_predictions.csv passes the checks in score.py.
