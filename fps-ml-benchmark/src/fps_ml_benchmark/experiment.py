"""High-level experiment orchestration."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer

from .models import (
    classification_models,
    regression_models,
    run_classification_benchmark,
    run_regression_benchmark,
    split_data,
)


def run_experiment(
    X,
    y,
    output_dir: str | Path,
    mode: str = "all",
    test_size: float = 0.25,
    random_state: int = 42,
    bin_counts: tuple[int, ...] = (3, 5, 7),
    strategies: tuple[str, ...] = ("kmeans", "uniform", "quantile"),
):
    """Run requested experiments and save metrics to disk."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=test_size, random_state=random_state
    )

    regression_results = pd.DataFrame()
    classification_results = pd.DataFrame()

    if mode in {"all", "regression"}:
        regression_results = run_regression_benchmark(
            X_train, X_test, y_train, y_test, random_state=random_state
        )
        regression_results.to_csv(output_dir / "regression_metrics.csv", index=False)

    if mode in {"all", "classification"}:
        discretizer = KBinsDiscretizer(encode="ordinal", subsample=None)
        result_frames = []
        for strategy in strategies:
            for n_bins in bin_counts:
                result = run_classification_benchmark(
                    X_train,
                    X_test,
                    y_train,
                    y_test,
                    discretizer,
                    approach=strategy,
                    n_bins=n_bins,
                    random_state=random_state,
                )
                if not result.empty:
                    result_frames.append(result)

        if result_frames:
            classification_results = pd.concat(result_frames, ignore_index=True)
            classification_results.to_csv(
                output_dir / "classification_metrics.csv", index=False
            )

    return regression_results, classification_results
