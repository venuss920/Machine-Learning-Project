"""Dataset loading and validation utilities."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.datasets import fetch_california_housing, load_diabetes


def load_arff_dataset(path: str | Path, target: str = "FPS") -> tuple[pd.DataFrame, pd.Series]:
    """Load an ARFF dataset, clean column names/types, and return numeric features and target."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"ARFF dataset not found: {path}")

    records, _metadata = arff.loadarff(path)
    dataframe = pd.DataFrame(records)

    # ARFF nominal/string values are sometimes returned as bytes.
    for column in dataframe.select_dtypes(include=["object"]).columns:
        dataframe[column] = dataframe[column].map(
            lambda value: value.decode("utf-8", errors="replace")
            if isinstance(value, bytes)
            else value
        )

    if target not in dataframe.columns:
        raise ValueError(
            f"Target column '{target}' was not found. Available columns: "
            f"{dataframe.columns.tolist()}"
        )

    # Keep numeric columns; non-numeric identifiers/categories are excluded by design.
    numeric = dataframe.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(axis=1, how="all")

    if target not in numeric.columns:
        raise ValueError(
            f"Target '{target}' is not numeric or contains no usable numeric values."
        )

    # Preserve the original study's policy of removing columns containing missing values.
    numeric = numeric.dropna(axis=1, how="any")
    if target not in numeric.columns:
        raise ValueError(
            f"Target '{target}' contains missing values and was removed. "
            "Choose a target with complete numeric values or implement target cleaning."
        )

    numeric = numeric.dropna(axis=0, subset=[target])
    y = numeric[target].astype(float)
    X = numeric.drop(columns=[target])

    if X.empty:
        raise ValueError("No numeric feature columns remain after cleaning.")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Feature matrix contains infinite or non-finite values.")

    return X, y


def load_builtin_dataset(name: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load a supported scikit-learn regression dataset."""
    if name == "california":
        bunch = fetch_california_housing()
    elif name == "diabetes":
        bunch = load_diabetes()
    else:
        raise ValueError(f"Unsupported built-in dataset: {name}")

    X = pd.DataFrame(bunch.data, columns=bunch.feature_names)
    y = pd.Series(bunch.target, name="target")
    return X, y


def load_dataset(
    name: str,
    data_path: str | Path | None = None,
    target: str = "FPS",
) -> tuple[pd.DataFrame, pd.Series]:
    """Load a dataset by its configured name."""
    if name == "fps":
        if data_path is None:
            raise ValueError("Dataset 'fps' requires --data-path pointing to an ARFF file.")
        return load_arff_dataset(data_path, target=target)
    return load_builtin_dataset(name)
