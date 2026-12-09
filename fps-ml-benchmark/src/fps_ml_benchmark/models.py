"""Model definitions and reusable regression/classification evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor


def split_data(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    test_size: float = 0.25,
    random_state: int = 42,
):
    """Create one reproducible train/test split."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )


def regression_models(random_state: int = 42) -> dict[str, Any]:
    """Return regression estimators and their search spaces."""
    return {
        "linear_regression": (
            LinearRegression(),
            {"model__fit_intercept": [True, False]},
        ),
        "random_forest": (
            RandomForestRegressor(random_state=random_state, n_jobs=-1),
            {
                "model__n_estimators": [50, 100],
                "model__max_depth": [None, 10],
                "model__min_samples_leaf": [1, 2],
            },
        ),
        "decision_tree": (
            DecisionTreeRegressor(random_state=random_state),
            {
                "model__max_depth": [None, 5, 10],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
            },
        ),
        "gradient_boosting": (
            GradientBoostingRegressor(random_state=random_state),
            {
                "model__n_estimators": [50, 100],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [3, 5],
            },
        ),
        "xgboost": (
            XGBRegressor(
                objective="reg:squarederror",
                random_state=random_state,
                n_jobs=-1,
                verbosity=0,
            ),
            {
                "model__n_estimators": [100],
                "model__max_depth": [3, 6],
                "model__learning_rate": [0.05, 0.1],
            },
        ),
        "knn": (
            KNeighborsRegressor(),
            {
                "model__n_neighbors": [5, 9],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
        ),
    }


def classification_models(random_state: int = 42) -> dict[str, Any]:
    """Return classification estimators and compact search spaces."""
    return {
        "random_forest": (
            RandomForestClassifier(random_state=random_state, n_jobs=-1),
            {
                "model__n_estimators": [100],
                "model__max_depth": [None, 10],
            },
        ),
        "decision_tree": (
            DecisionTreeClassifier(random_state=random_state),
            {
                "model__max_depth": [None, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=random_state),
            {
                "model__n_estimators": [50, 100],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [3],
            },
        ),
        "xgboost": (
            XGBClassifier(
                random_state=random_state,
                n_jobs=-1,
                eval_metric="mlogloss",
                verbosity=0,
            ),
            {
                "model__n_estimators": [100],
                "model__max_depth": [3, 6],
                "model__learning_rate": [0.05, 0.1],
            },
        ),
        "knn": (
            KNeighborsClassifier(),
            {
                "model__n_neighbors": [5, 9],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
        ),
    }


def _pipeline(estimator: Any) -> Pipeline:
    """Scale features without leaking test-set statistics into training."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def _fit_search(
    estimator: Any,
    parameters: dict[str, list],
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
    scoring: str,
):
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    search = GridSearchCV(
        estimator=_pipeline(estimator),
        param_grid=parameters,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Calculate standard regression metrics."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def run_regression_benchmark(
    X_train,
    X_test,
    y_train,
    y_test,
    random_state: int = 42,
) -> pd.DataFrame:
    """Tune, train, and evaluate each regression estimator."""
    rows = []
    for name, (estimator, parameters) in regression_models(random_state).items():
        search = _fit_search(
            estimator, parameters, X_train, y_train, random_state, "neg_root_mean_squared_error"
        )
        train_prediction = search.best_estimator_.predict(X_train)
        test_prediction = search.best_estimator_.predict(X_test)

        train_metrics = regression_metrics(y_train, train_prediction)
        test_metrics = regression_metrics(y_test, test_prediction)

        rows.append(
            {
                "model": name,
                "best_params": str(search.best_params_),
                "cv_rmse": float(-search.best_score_),
                "train_rmse": train_metrics["rmse"],
                "train_mae": train_metrics["mae"],
                "train_r2": train_metrics["r2"],
                "test_rmse": test_metrics["rmse"],
                "test_mae": test_metrics["mae"],
                "test_r2": test_metrics["r2"],
            }
        )

    return pd.DataFrame(rows).sort_values("test_rmse").reset_index(drop=True)


def run_classification_benchmark(
    X_train,
    X_test,
    y_train,
    y_test,
    discretizer,
    approach: str,
    n_bins: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """Train classifiers on discretized targets and evaluate class and FPS metrics."""
    # The discretizer is fitted on training targets only to avoid target-distribution leakage.
    discretizer.set_params(n_bins=n_bins, strategy=approach, encode="ordinal")
    y_train_classes = discretizer.fit_transform(np.asarray(y_train).reshape(-1, 1)).ravel()
    y_test_classes = discretizer.transform(np.asarray(y_test).reshape(-1, 1)).ravel()

    y_train_classes = y_train_classes.astype(int)
    y_test_classes = y_test_classes.astype(int)

    unique_classes = np.unique(y_train_classes)
    if len(unique_classes) < 2:
        return pd.DataFrame()

    rows = []
    for name, (estimator, parameters) in classification_models(random_state).items():
        search = _fit_search(
            estimator,
            parameters,
            X_train,
            y_train_classes,
            random_state,
            "f1_weighted",
        )
        predicted_classes = search.best_estimator_.predict(X_test).astype(int)

        # KBinsDiscretizer maps each predicted class to its representative bin value.
        reconstructed = discretizer.inverse_transform(
            predicted_classes.reshape(-1, 1)
        ).ravel()

        rows.append(
            {
                "approach": approach,
                "n_bins": n_bins,
                "model": name,
                "best_params": str(search.best_params_),
                "cv_weighted_f1": float(search.best_score_),
                "accuracy": float(accuracy_score(y_test_classes, predicted_classes)),
                "weighted_f1": float(
                    f1_score(y_test_classes, predicted_classes, average="weighted")
                ),
                "reconstructed_rmse": float(
                    np.sqrt(mean_squared_error(y_test, reconstructed))
                ),
                "reconstructed_mae": float(mean_absolute_error(y_test, reconstructed)),
                "reconstructed_r2": float(r2_score(y_test, reconstructed)),
            }
        )

    return pd.DataFrame(rows)
