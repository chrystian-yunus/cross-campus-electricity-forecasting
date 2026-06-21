import numpy as np
import pandas as pd

from cross_campus_forecasting.data.dataset import BuildingDataset


def test_building_dataset_returns_expected_tuple() -> None:
    data = {
        "X_electricity": np.zeros((2, 48)),
        "X_weather": np.zeros((2, 48, 4)),
        "X_calendar_history": np.zeros((2, 48, 3)),
        "X_calendar_future": np.zeros((2, 6, 3)),
        "X_time_history": np.zeros((2, 48, 5)),
        "X_time_future": np.zeros((2, 6, 5)),
        "X_elec": np.zeros((2, 48)),
        "X_weat": np.zeros((2, 48 * 7)),
        "X_time_hist": np.zeros((2, 48 * 5)),
        "X_cal_fut": np.zeros((2, 6 * 3)),
        "X_time_fut": np.zeros((2, 6 * 5)),
        "Y": np.zeros((2, 6)),
        "domain_id": np.array([0, 1]),
        "metadata": pd.DataFrame({"campus_id": [1, 2]}),
    }
    dataset = BuildingDataset(data)

    sample = dataset[0]
    assert len(sample) == 8
    assert sample[-1].item() == 1
