## 2-3 Minute Loom Script

1. **Opening (15 seconds):** “This repository predicts freight posted rates for
   48,000 labeled development loads, 12,000 validation loads, and 31 fixed
   December rows.”

2. **EDA and data quality (35 seconds):** Explain date coverage and drift,
   missing/negative weights, missing auxiliary fields, duplicates, coordinates,
   and target outliers. State that negative weights are corrected as sign errors,
   missing weights are median-imputed, and training price-per-mile outliers are
   excluded.

3. **Outlier rule (20 seconds):** Define the equipment-relative rule:
   posted_rate/distance outside 0.4x–2.5x the equipment median. Training rows
   are removed from fit data; October odd rows remain in full holdout metrics
   and are reported separately.

4. **Validation and model choice (40 seconds):** Explain the January–September
   fit and October holdout. Give mean baseline ~$1,176 MAE and median PPM
   baseline ~$231 MAE. State HistGradientBoosting full-holdout MAE ~$115 versus
   cleaned Ridge alpha=1000 ~$160 on the same cleaned data. Ridge was not
   selected.

5. **Auxiliary features and limitations (25 seconds):** State that market_index
   and quote_signal were tested in a separate model, but it did not beat the
   shared-feature submitted model. Eight validation cities are absent from
   training and affect 1,447 loads.

6. **December (20 seconds):** Explain the fixed lane and $833-to-$824 December
   pattern comes from tree date splits and extrapolation; November/December was
   not observed, so this is not evidence of a market or holiday trend.

7. **Code and close (15 seconds):** Briefly show loader/audits, split, cleaning,
   training, submission runner, and `score.py`; identify outputs and close.

Camera on. This is a script only; the Loom recording/link must be created
separately.