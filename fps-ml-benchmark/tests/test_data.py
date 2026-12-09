import pandas as pd
import pytest

from fps_ml_benchmark.data import load_builtin_dataset


@pytest.mark.parametrize("name", ["california", "diabetes"])
def test_builtin_dataset_shapes(name):
    X, y = load_builtin_dataset(name)
    assert isinstance(X, pd.DataFrame)
    assert len(X) == len(y)
    assert X.shape[1] > 0
    assert y.notna().all()
