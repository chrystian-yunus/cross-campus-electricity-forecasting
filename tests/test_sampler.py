import numpy as np
import pandas as pd

from cross_campus_forecasting.data.dataset import BuildingDataset
from cross_campus_forecasting.data.sampler import BalancedCampusBatchSampler


def test_balanced_sampler_yields_even_batch() -> None:
    data = {
        "X_electricity": np.zeros((4, 48)),
        "X_weather": np.zeros((4, 48, 4)),
        "X_calendar_history": np.zeros((4, 48, 3)),
        "X_calendar_future": np.zeros((4, 6, 3)),
        "X_time_history": np.zeros((4, 48, 5)),
        "X_time_future": np.zeros((4, 6, 5)),
        "X_elec": np.zeros((4, 48)),
        "X_weat": np.zeros((4, 48 * 7)),
        "X_time_hist": np.zeros((4, 48 * 5)),
        "X_cal_fut": np.zeros((4, 6 * 3)),
        "X_time_fut": np.zeros((4, 6 * 5)),
        "Y": np.zeros((4, 6)),
        "domain_id": np.array([0, 0, 1, 1]),
        "metadata": pd.DataFrame({"campus_id": [1, 1, 2, 2]}),
    }
    dataset = BuildingDataset(data)
    sampler = BalancedCampusBatchSampler(dataset=dataset, batch_size=4)

    batch = next(iter(sampler))
    assert len(batch) == 4
