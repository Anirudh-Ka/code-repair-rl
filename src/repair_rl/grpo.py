"""GRPO (group relative policy optimisation) in plain PyTorch.

For each prompt the policy samples a group of K completions. A completion's
advantage is its reward standardised within its own group, so no value network
is needed. The update is the PPO clipped surrogate over completion tokens.
"""

from __future__ import annotations

import torch


def group_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Standardise rewards within each group.

    rewards: [G, K], one row per prompt. Groups whose rewards are all equal get
    zero advantage: they carry no signal about which completion was better.
    """
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, correction=0)
    return (rewards - mean) / (std + eps)


def token_logprobs(
    logits: torch.Tensor, tokens: torch.Tensor, temperature: float = 1.0
) -> torch.Tensor:
    """Log-probability of each realised token. logits [N, T, V], tokens [N, T] -> [N, T]."""
    logp = torch.log_softmax(logits.float() / temperature, dim=-1)
    return logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)


def grpo_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    mask: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped surrogate loss.

    new_logp, old_logp, mask: [N, T] over completion tokens (mask 1 = real token).
    advantages: [N], one per completion.
    Each completion is averaged over its own length, then completions are averaged,
    so long answers do not dominate the gradient.
    """
    mask = mask.to(new_logp.dtype)
    log_ratio = (new_logp - old_logp) * mask
    ratio = log_ratio.exp()
    adv = advantages.unsqueeze(1)
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)

    lengths = mask.sum(dim=1).clamp_min(1)
    loss = -((surrogate * mask).sum(dim=1) / lengths).mean()

    with torch.no_grad():
        total = mask.sum().clamp_min(1)
        approx_kl = (((ratio - 1) - log_ratio) * mask).sum() / total
        clipped = (((ratio - 1).abs() > clip_eps).to(mask.dtype) * mask).sum() / total
    return loss, {"approx_kl": approx_kl.item(), "clip_frac": clipped.item()}
