"""DPO (direct preference optimisation) loss in plain PyTorch."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    reference_chosen: torch.Tensor,
    reference_rejected: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Each argument is [N]: the total log-probability of an answer.

    The loss rewards the policy for preferring the chosen answer over the
    rejected one by a wider margin than the frozen reference model does.
    """
    margin = (policy_chosen - reference_chosen) - (policy_rejected - reference_rejected)
    loss = -F.logsigmoid(beta * margin).mean()
    with torch.no_grad():
        stats = {
            "margin": margin.mean().item(),
            "prefers_chosen": (policy_chosen > policy_rejected).float().mean().item(),
        }
    return loss, stats
