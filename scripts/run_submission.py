import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEC_PATH, TRAIN_PATH, VAL_PATH
from src.modeling.cleaning import prepare_model_input
from src.modeling.preprocessing import model_frame
from src.modeling.train import evaluate, fit_final, write_evaluation_report


OUTPUT_PREDICTIONS = PROJECT_ROOT / "validation_predictions.csv"
DECEMBER_PREDICTIONS = DEC_PATH
EVALUATION_REPORT = PROJECT_ROOT / "outputs" / "modeling" / "evaluation.json"


def positive_predictions(model, frame: pd.DataFrame) -> pd.Series:
    predictions = model.predict(frame)
    return pd.Series(predictions, index=frame.index).clip(lower=0.01)


def run_submission() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VAL_PATH)
    december_df = pd.read_csv(DECEMBER_PREDICTIONS)
    template = pd.read_csv(PROJECT_ROOT / "data" / "validation_predictions_template.csv")
    if "load_id" not in validation_df or "load_id" not in template:
        raise ValueError("Validation data and template must contain load_id")
    if not validation_df["load_id"].astype(str).equals(template["load_id"].astype(str)):
        raise ValueError("Validation rows do not align with the predictions template")

    evaluation = evaluate(train_df)
    write_evaluation_report(evaluation, EVALUATION_REPORT)

    model = fit_final(train_df)

    validation_frame = model_frame(prepare_model_input(validation_df))
    validation_predictions = positive_predictions(model, validation_frame)
    validation_output = template[["load_id"]].copy()
    validation_output["predicted_rate"] = validation_predictions.to_numpy()
    validation_output.to_csv(OUTPUT_PREDICTIONS, index=False)

    december_frame = model_frame(prepare_model_input(december_df))
    december_df["predicted_rate"] = positive_predictions(model, december_frame).to_numpy()
    december_df.to_csv(DECEMBER_PREDICTIONS, index=False)

    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "score.py"),
            "--predictions",
            str(OUTPUT_PREDICTIONS),
            "--december-predictions",
            str(DECEMBER_PREDICTIONS),
            "--output-dir",
            str(PROJECT_ROOT / "scorer_results"),
        ],
        check=True,
        cwd=PROJECT_ROOT,
    )

    print(f"Wrote: {OUTPUT_PREDICTIONS}")
    print(f"Updated: {DECEMBER_PREDICTIONS}")
    print(f"Evaluation: {EVALUATION_REPORT}")


if __name__ == "__main__":
    run_submission()
