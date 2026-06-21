import torch

from cross_campus_forecasting.training.lstm_baseline import domain_balanced_mae_loss


def test_domain_balanced_mae_loss_returns_scalar() -> None:
    y_hat = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    y = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    campus_id = torch.tensor([1, 2])
    loss = domain_balanced_mae_loss(y_hat, y, campus_id)
    assert loss.ndim == 0
    assert float(loss) >= 0.0
