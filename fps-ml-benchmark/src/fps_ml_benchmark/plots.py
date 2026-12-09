"""Plotting functions for benchmark outputs."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


def save_regression_plots(y_true, y_pred, model_name: str, output_dir: str | Path) -> None:
    """Save prediction comparison and residual distribution plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(len(y_true)), y_true, label="Actual", alpha=0.8)
    ax.plot(range(len(y_pred)), y_pred, label="Predicted", alpha=0.8)
    ax.set(title=f"Actual vs predicted — {model_name}", xlabel="Test sample", ylabel="Target")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name}_predictions.png", dpi=150)
    plt.close(fig)

    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.histplot(residuals, kde=True, ax=ax)
    ax.set(title=f"Residual distribution — {model_name}", xlabel="Actual - predicted")
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name}_residuals.png", dpi=150)
    plt.close(fig)
