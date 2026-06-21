import numpy as np

from cross_campus_forecasting.metrics.regression import mae, nrmse, rmse, smape


def test_regression_metrics_smoke() -> None:
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 4.0])

    assert mae(y_true, y_pred) >= 0.0
    assert rmse(y_true, y_pred) >= 0.0
    assert nrmse(y_true, y_pred) >= 0.0
    assert smape(y_true, y_pred) >= 0.0
