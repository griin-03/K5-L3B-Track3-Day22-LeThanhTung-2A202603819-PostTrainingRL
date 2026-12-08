"""Scalar exercises for grouped policy objectives."""

import math


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_finite_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _sample_std(xs: list[float]) -> float:
    n = len(xs)
    if n <= 1:
        return 0.0
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    return math.sqrt(var)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57."""
    if not isinstance(rewards, list):
        raise ValueError("rewards must be a list")
    if not _is_int(G) or G < 1:
        raise ValueError("G must be positive int")
    if scale not in ("group", "batch", "none"):
        raise ValueError(f"invalid scale {scale!r}")
    if not _is_finite_num(eps) or eps < 0.0:
        raise ValueError("eps must be finite and >= 0")
    vals: list[float] = []
    for r in rewards:
        if not _is_finite_num(r):
            raise ValueError(f"invalid reward {r!r}")
        vals.append(float(r))
    if len(vals) % G != 0:
        raise ValueError("len(rewards) must be a multiple of G")
    if not vals:
        return ([], 0.0)

    batch_std = _sample_std(vals) if scale == "batch" else 0.0
    n_groups = len(vals) // G
    zero_std_groups = 0
    advs: list[float] = []
    for gi in range(n_groups):
        grp = vals[gi * G : (gi + 1) * G]
        mean_g = sum(grp) / G
        std_g = _sample_std(grp)
        stat_std = batch_std if scale == "batch" else std_g
        if stat_std <= 1e-8:
            zero_std_groups += 1
        if scale == "group":
            denom = std_g + eps
        elif scale == "batch":
            denom = batch_std + eps
        else:
            denom = 1.0
        if denom == 0.0:
            advs.extend([0.0] * G)
        else:
            advs.extend([(r - mean_g) / denom for r in grp])
    return (advs, zero_std_groups / n_groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61."""
    if not _is_finite_num(ratio) or ratio < 0.0:
        raise ValueError("ratio must be finite and >= 0")
    if not _is_finite_num(adv):
        raise ValueError("adv must be finite")
    if not _is_finite_num(eps_low) or eps_low < 0.0:
        raise ValueError("eps_low must be finite and >= 0")
    eh = eps_low if eps_high is None else eps_high
    if not _is_finite_num(eh) or eh < 0.0:
        raise ValueError("eps_high must be finite and >= 0")
    clipped = min(max(float(ratio), 1.0 - float(eps_low)), 1.0 + float(eh))
    return float(-min(float(ratio) * float(adv), clipped * float(adv)))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63."""
    if loss_type not in ("grpo", "dapo"):
        raise ValueError(f"invalid loss_type {loss_type!r}")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")

    kept_rows: list[list[float]] = []
    for row_l, row_m in zip(per_token, mask):
        if not isinstance(row_l, list) or not isinstance(row_m, list) or len(row_l) != len(row_m):
            raise ValueError("each row of per_token and mask must be lists of equal length")
        kept: list[float] = []
        for lv, mv in zip(row_l, row_m):
            if not _is_finite_num(lv):
                raise ValueError(f"invalid token loss {lv!r}")
            if not _is_int(mv) or mv not in (0, 1):
                raise ValueError(f"invalid mask value {mv!r}")
            if mv == 1:
                kept.append(float(lv))
        kept_rows.append(kept)

    if not kept_rows:
        return 0.0

    if loss_type == "grpo":
        row_means = [sum(k) / len(k) if k else 0.0 for k in kept_rows]
        return float(sum(row_means) / len(row_means))

    total_tokens = sum(len(k) for k in kept_rows)
    if total_tokens == 0:
        return 0.0
    total_loss = sum(sum(k) for k in kept_rows)
    return float(total_loss / total_tokens)
