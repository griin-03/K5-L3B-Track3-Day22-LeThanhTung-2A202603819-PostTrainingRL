"""Bonus S4: Dr. GRPO objective variant (Liu et al., 2025) — removes group-std division and per-sequence length bias.

In standard GRPO:
  - Advantage divides by group std (over-weighting low-variance easy/hard prompts).
  - Loss divides each completion by its own token length |o_i| (penalizing shorter correct answers less
    and rewarding longer incorrect answers with smaller per-token penalty).

Dr. GRPO fixes both:
  1. Unnormalized group advantage: A_i = r_i - mean(r_group)  (equivalent to scale="none").
  2. Constant-length denominator across the batch: sum_{i,t} (m_{i,t} * L_{i,t}) / (N * max_len).
"""

from rlvr.objectives import clipped_token_loss, group_advantages


def dr_grpo_batch_loss(
    rewards: list[float],
    ratios: list[list[float]],
    mask: list[list[int]],
    G: int,
    max_len: int,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
) -> float:
    """Compute scalar Dr. GRPO loss with constant-length denominator N * max_len."""
    if not rewards:
        return 0.0
    advs, _ = group_advantages(rewards, G=G, scale="none")
    total_loss = 0.0
    for adv, row_r, row_m in zip(advs, ratios, mask):
        for r, m in zip(row_r, row_m):
            if m == 1:
                total_loss += clipped_token_loss(r, adv, eps_low=eps_low, eps_high=eps_high)
    return float(total_loss / (len(rewards) * max_len))
