import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modeling.candidates import (
    auxiliary_frame,
    make_auxiliary_hist_gradient_model,
    make_ridge_model,
)
from src.modeling.cleaning import (
    clean_training,
    prepare_model_input,
    target_ppm_outlier_mask,
)
from src.modeling.preprocessing import model_frame
from src.modeling.split import chronological_holdout
from src.modeling.train import make_model, metrics


def run_comparisons() -> dict:
    train = pd.read_csv(PROJECT_ROOT / "data" / "train_test.csv")
    fit, holdout, cutoff = chronological_holdout(train, "2025-10")
    fit = clean_training(fit)
    holdout = prepare_model_input(holdout)
    odd = target_ppm_outlier_mask(holdout)
    clean = ~odd

    gradient = make_model()
    gradient.fit(model_frame(fit), fit["posted_rate"])
    gradient_predictions = gradient.predict(model_frame(holdout))

    ridge = make_ridge_model(alpha=1000.0)
    ridge.fit(model_frame(fit), fit["posted_rate"])
    ridge_predictions = ridge.predict(model_frame(holdout))

    auxiliary = make_auxiliary_hist_gradient_model()
    auxiliary.fit(auxiliary_frame(fit), fit["posted_rate"])
    auxiliary_predictions = auxiliary.predict(auxiliary_frame(holdout))

    report = {
        "holdout_period": cutoff,
        "odd_holdout_rows": int(odd.sum()),
        "gradient_boosting": {
            "full": metrics(holdout["posted_rate"], gradient_predictions),
            "excluding_odd": metrics(
                holdout.loc[clean, "posted_rate"],
                gradient_predictions[clean.to_numpy()],
            ),
        },
        "ridge_alpha_1000": {
            "full": metrics(holdout["posted_rate"], ridge_predictions),
            "excluding_odd": metrics(
                holdout.loc[clean, "posted_rate"],
                ridge_predictions[clean.to_numpy()],
            ),
        },
        "auxiliary_hist_gradient_boosting": {
            "full": metrics(holdout["posted_rate"], auxiliary_predictions),
            "excluding_odd": metrics(
                holdout.loc[clean, "posted_rate"],
                auxiliary_predictions[clean.to_numpy()],
            ),
        },
    }
    output = PROJECT_ROOT / "outputs" / "modeling" / "candidate_comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_comparisons()
