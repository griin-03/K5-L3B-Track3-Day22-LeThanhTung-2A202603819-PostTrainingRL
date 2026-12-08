"""Hand-calculated test for Bonus S4 (Dr. GRPO objective variant)."""

import pytest

from submission.stretch.dr_grpo_objective import dr_grpo_batch_loss


def test_dr_grpo_hand_calculated():
    # Group of G=2: rewards = [1.0, 0.0] -> mean = 0.5 -> unnormalized adv = [+0.5, -0.5].
    # Completion 0 (1 kept token): ratio = 1.40, clipped to 1 + 0.28 = 1.28 -> loss = -min(1.4*0.5, 1.28*0.5) = -0.64.
    # Completion 1 (3 kept tokens): ratios = [0.70, 1.00, 1.00], adv = -0.5:
    #   t=0: ratio=0.70, clipped=0.80 -> -min(-0.35, -0.40) = +0.40
    #   t=1: ratio=1.00 -> -(-0.50) = +0.50
    #   t=2: ratio=1.00 -> -(-0.50) = +0.50
    # Sum of token losses = -0.64 + 0.40 + 0.50 + 0.50 = +0.76.
    # Constant denominator = N * max_len = 2 * 4 = 8 -> Dr. GRPO loss = 0.76 / 8 = 0.095.
    loss = dr_grpo_batch_loss(
        rewards=[1.0, 0.0],
        ratios=[[1.40, 1.00], [0.70, 1.00, 1.00]],
        mask=[[1, 0], [1, 1, 1]],
        G=2,
        max_len=4,
        eps_low=0.2,
        eps_high=0.28,
    )
    assert loss == pytest.approx(0.095, abs=1e-12)
