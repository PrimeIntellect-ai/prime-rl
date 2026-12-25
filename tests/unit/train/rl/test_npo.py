import torch
from torch import nn

from prime_rl.trainer.rl.npo import NesterovAnchor


def test_nesterov_anchor_follows_its_recurrence_and_resumes():
    """The anchor follows the paper's recurrence in the anchor alone (Eq. 8),
    ``phi' = beta * phi + (1 - beta) * theta' + alpha * beta * (theta' - theta)``, and its state restores it."""
    torch.manual_seed(0)
    beta, alpha = 0.9, 0.5
    model, anchor_model = nn.Linear(4, 3), nn.Linear(4, 3)
    anchor = NesterovAnchor(model, anchor_model, beta, alpha)
    anchor.reset()
    phi = [param.detach().clone() for param in model.parameters()]
    for _ in range(3):
        theta = [param.detach().clone() for param in model.parameters()]
        with torch.no_grad():
            for param in model.parameters():
                param.add_(torch.randn_like(param))
        anchor.step()
        phi = [
            beta * f + (1 - beta) * new + alpha * beta * (new - old)
            for f, new, old in zip(phi, model.parameters(), theta)
        ]
        for expected, actual in zip(phi, anchor_model.parameters()):
            torch.testing.assert_close(actual, expected.detach())

    resumed = NesterovAnchor(model, nn.Linear(4, 3), beta, alpha)
    resumed.load_state_dict({key: value.clone() for key, value in anchor.state_dict().items()})
    for expected, actual in zip(anchor_model.parameters(), resumed.anchor.parameters()):
        torch.testing.assert_close(actual, expected)
