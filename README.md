# Freight Rate Prediction Challenge

See `Freight_Rate_ML_Assessment.pdf` for the assessment instructions.

## What to do

1. Train and validate your model using `data/train_test.csv`.
2. Predict every load in `data/validation.csv`. Each load has a unique `load_id`.
3. Fill the matching `predicted_rate` values in `data/validation_predictions_template.csv` and save it as `validation_predictions.csv`.
4. Predict every row in `data/december_chart_inputs.csv` by filling its `predicted_rate` column.
5. Install requirements and run the modeling/submission pipeline:

```bash
python -m pip install -r requirements.txt
python scripts/run_submission.py
```

The runner uses an October chronological holdout, trains the final model on all labeled
development data, writes `validation_predictions.csv`, fills December predictions in
`data/december_chart_inputs.csv`, and invokes `score.py`. The scorer validates both files
and creates `scorer_results/candidate_december.png`.

EDA can be reproduced separately with:

```bash
python scripts/run_eda.py
```

## Submit

- GitHub repository containing your code, dependencies, and run instructions
- `validation_predictions.csv`
- PDF or DOCX report containing your validation, data split approach and `candidate_december.png`
- 2-3 minute Loom link
