import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EDA_OUTPUT_DIR
from src.eda.drift_analysis import compare_datasets
from src.eda.loader import load_datasets
from src.eda.plots import generate_eda_plots
from src.eda.quality_audit import audit_datasets
from src.eda.target_signals import analyze_target_signals


def _write_json(path: Path, report: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, default=str, ensure_ascii=False),
        encoding="utf-8",
    )


def run_eda(output_dir: Path = EDA_OUTPUT_DIR) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, dec_df = load_datasets(add_helper_cols=True)
    datasets = {"train": train_df, "val": val_df, "dec": dec_df}

    quality = audit_datasets(datasets)
    drift = compare_datasets(train_df, val_df, dec_df)
    target = analyze_target_signals(train_df)
    plots = generate_eda_plots(train_df, val_df, dec_df, output_dir)

    _write_json(output_dir / "quality_audit.json", quality)
    _write_json(output_dir / "drift_analysis.json", drift)
    _write_json(output_dir / "target_signals.json", target)

    summary = {
        "shapes": {
            name: {"rows": int(len(df)), "columns": int(len(df.columns))}
            for name, df in datasets.items()
        },
        "quality_report": "outputs/eda/quality_audit.json",
        "drift_report": "outputs/eda/drift_analysis.json",
        "target_report": "outputs/eda/target_signals.json",
        "plots": {
            name: [path.relative_to(PROJECT_ROOT).as_posix() for path in value]
            if isinstance(value, list)
            else None
            if value is None
            else Path(value).relative_to(PROJECT_ROOT).as_posix()
            for name, value in plots.items()
        },
    }
    _write_json(output_dir / "eda_summary.json", summary)
    print(f"EDA complete. Reports and plots written to: {output_dir}")
    return summary


if __name__ == "__main__":
    run_eda()