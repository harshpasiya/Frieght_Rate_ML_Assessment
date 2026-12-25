from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import DATE_COL, EDA_OUTPUT_DIR, NUM_COLS, TARGET_COL


def _prepare_output(output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def plot_target_distribution(
    train_df: pd.DataFrame,
    output_dir: Path = EDA_OUTPUT_DIR,
) -> Path:
    """Save target histogram and box plot."""
    output_dir = _prepare_output(output_dir)
    values = pd.to_numeric(train_df[TARGET_COL], errors="coerce").dropna()
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(values, bins=50, color="#4C78A8", edgecolor="white")
    axes[0].set(title=f"{TARGET_COL} distribution", xlabel="USD", ylabel="Count")
    axes[1].boxplot(values, vert=True)
    axes[1].set(title=f"{TARGET_COL} box plot", ylabel="USD")
    figure.tight_layout()
    path = output_dir / "target_distribution.png"
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def plot_numeric_vs_target(
    train_df: pd.DataFrame,
    output_dir: Path = EDA_OUTPUT_DIR,
) -> list[Path]:
    """Save target-versus-numeric scatter plots."""
    output_dir = _prepare_output(output_dir)
    target = pd.to_numeric(train_df[TARGET_COL], errors="coerce")
    paths = []
    columns = [column for column in NUM_COLS if column in train_df.columns]
    for column in columns:
        values = pd.to_numeric(train_df[column], errors="coerce")
        valid = target.notna() & values.notna()
        if valid.sum() < 2:
            continue
        figure, axis = plt.subplots(figsize=(6.5, 4.5))
        axis.scatter(values[valid], target[valid], alpha=0.25, s=8, color="#4C78A8")
        axis.set(
            title=f"{TARGET_COL} vs {column}",
            xlabel=column,
            ylabel=TARGET_COL,
        )
        figure.tight_layout()
        path = output_dir / f"target_vs_{column}.png"
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        paths.append(path)
    return paths


def plot_target_over_time(
    train_df: pd.DataFrame,
    output_dir: Path = EDA_OUTPUT_DIR,
) -> Path | None:
    """Save mean target over time at monthly frequency."""
    if DATE_COL not in train_df or TARGET_COL not in train_df:
        return None
    output_dir = _prepare_output(output_dir)
    work = pd.DataFrame(
        {
            "date": pd.to_datetime(train_df[DATE_COL], errors="coerce"),
            "target": pd.to_numeric(train_df[TARGET_COL], errors="coerce"),
        }
    ).dropna()
    if work.empty:
        return None
    monthly = work.set_index("date").resample("MS")["target"].mean()
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(monthly.index, monthly.values, marker="o", color="#4C78A8")
    axis.set(title="Mean target over time", xlabel="Month", ylabel=f"Mean {TARGET_COL}")
    axis.grid(axis="y", alpha=0.25)
    figure.autofmt_xdate()
    figure.tight_layout()
    path = output_dir / "target_over_time.png"
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def plot_missingness(
    df: pd.DataFrame,
    name: str,
    output_dir: Path = EDA_OUTPUT_DIR,
) -> Path:
    """Save a missing-value percentage chart."""
    output_dir = _prepare_output(output_dir)
    missing = df.isna().mean().sort_values(ascending=False) * 100
    figure, axis = plt.subplots(figsize=(8, max(4, len(missing) * 0.28)))
    axis.barh(missing.index.astype(str), missing.values, color="#F58518")
    axis.invert_yaxis()
    axis.set(title=f"{name}: missing values (%)", xlabel="Percent")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    path = output_dir / f"{name}_missingness.png"
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def plot_train_validation_numeric_drift(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    output_dir: Path = EDA_OUTPUT_DIR,
) -> list[Path]:
    """Save train-versus-validation distributions for configured numeric columns."""
    output_dir = _prepare_output(output_dir)
    paths = []
    for column in NUM_COLS:
        if column not in train_df or column not in val_df:
            continue
        train_values = pd.to_numeric(train_df[column], errors="coerce").dropna()
        val_values = pd.to_numeric(val_df[column], errors="coerce").dropna()
        if train_values.empty or val_values.empty:
            continue
        figure, axis = plt.subplots(figsize=(7, 4.5))
        axis.hist(train_values, bins=40, density=True, alpha=0.55, label="Train")
        axis.hist(val_values, bins=40, density=True, alpha=0.55, label="Validation")
        axis.set(title=f"Train vs validation: {column}", xlabel=column, ylabel="Density")
        axis.legend()
        figure.tight_layout()
        path = output_dir / f"drift_{column}.png"
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        paths.append(path)
    return paths


def generate_eda_plots(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    dec_df: pd.DataFrame,
    output_dir: Path = EDA_OUTPUT_DIR,
) -> dict:
    """Generate the core EDA plot set and return created paths."""
    del dec_df
    output_dir = _prepare_output(output_dir)
    created = {
        "target_distribution": plot_target_distribution(train_df, output_dir),
        "numeric_vs_target": plot_numeric_vs_target(train_df, output_dir),
        "target_over_time": plot_target_over_time(train_df, output_dir),
        "train_missingness": plot_missingness(train_df, "train", output_dir),
        "validation_missingness": plot_missingness(val_df, "validation", output_dir),
        "numeric_drift": plot_train_validation_numeric_drift(
            train_df, val_df, output_dir
        ),
    }
    return created
