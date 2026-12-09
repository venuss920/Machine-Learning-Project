import numpy as np

from fps_ml_benchmark.models import regression_metrics, split_data


def test_split_data_is_reproducible():
    X = np.arange(100).reshape(50, 2)
    y = np.arange(50)
    first = split_data(X, y, random_state=42)
    second = split_data(X, y, random_state=42)

    for first_part, second_part in zip(first, second):
        np.testing.assert_array_equal(first_part, second_part)


def test_regression_metrics():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.0])
    metrics = regression_metrics(y_true, y_pred)

    assert metrics["rmse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["r2"] == 1.0
