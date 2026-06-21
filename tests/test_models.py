import torch

from cross_campus_forecasting.models.baseline.lstm import (
    LSTMBaseline,
    ensure_3d_future,
    ensure_3d_hist,
    make_lstm_inputs,
)
from cross_campus_forecasting.models.ltg.model import LTG


def test_lstm_forward_shape() -> None:
    model = LSTMBaseline(
        hist_input_dim=13,
        future_input_dim=8,
        horizon=6,
        hidden_dim=16,
        num_layers=2,
        dropout=0.1,
        future_hidden=8,
    )
    x_elec = torch.zeros((2, 48))
    x_weat = torch.zeros((2, 48 * 7))
    x_time_hist = torch.zeros((2, 48 * 5))
    x_cal_fut = torch.zeros((2, 6 * 3))
    x_time_fut = torch.zeros((2, 6 * 5))
    y = model(x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut)
    assert y.shape == (2, 6)


def test_lstm_input_helpers() -> None:
    x_hist = ensure_3d_hist(torch.zeros((2, 48 * 7)), 48, "x_hist")
    x_future = ensure_3d_future(torch.zeros((2, 6 * 8)), 6, "x_future")
    assert x_hist.shape == (2, 48, 7)
    assert x_future.shape == (2, 6, 8)

    hist, future = make_lstm_inputs(
        torch.zeros((2, 48)),
        torch.zeros((2, 48 * 7)),
        torch.zeros((2, 48 * 5)),
        torch.zeros((2, 6 * 3)),
        torch.zeros((2, 6 * 5)),
        horizon=6,
    )
    assert hist.shape == (2, 48, 13)
    assert future.shape == (2, 6, 8)


def test_ltg_forward_shape() -> None:
    model = LTG(
        seq_len=48,
        pred_len=6,
        aux_hist_dim=48 * 7 + 48 * 5,
        aux_fut_dim=6 * 3 + 6 * 5,
        z_shared_dim=16,
        z_specific_dim=16,
        hidden_dim=32,
        latent_dim=16,
        n_domains=2,
    )
    x_elec = torch.zeros((2, 48))
    x_weat = torch.zeros((2, 48 * 7))
    x_time_hist = torch.zeros((2, 48 * 5))
    x_cal_fut = torch.zeros((2, 6 * 3))
    x_time_fut = torch.zeros((2, 6 * 5))
    domain_id = torch.zeros((2,), dtype=torch.long)
    out = model(x_elec, x_weat, x_time_hist, x_cal_fut, x_time_fut, domain_id)
    assert out["y_hat"].shape == (2, 6)
    assert out["y_hat_scaled"].shape == (2, 6)
