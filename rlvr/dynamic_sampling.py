"""Online Dynamic Sampling of DAPO as a pure-Python batch planner."""

import math


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_finite_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_signal_group(rewards: list[float], tol: float = 1e-6) -> bool:
    """Trả True nếu nhóm có tín hiệu học (signal group), xem slide 57 và 62."""
    if not isinstance(rewards, list) or len(rewards) < 2:
        raise ValueError("rewards must be a list of at least 2 finite numbers")
    if not _is_finite_num(tol) or tol < 0.0:
        raise ValueError("tol must be finite and >= 0")
    vals: list[float] = []
    for r in rewards:
        if not _is_finite_num(r):
            raise ValueError(f"invalid reward {r!r}")
        vals.append(float(r))
    return (max(vals) - min(vals)) > float(tol)


class DynamicSampler:
    """Gom nhóm có tín hiệu cho đến khi đủ `need` nhóm hoặc hết `max_rounds` vòng sinh."""

    def __init__(self, need: int, max_rounds: int = 3, tol: float = 1e-6):
        if not _is_int(need) or need < 1:
            raise ValueError("need must be a positive int")
        if not _is_int(max_rounds) or max_rounds < 1:
            raise ValueError("max_rounds must be a positive int")
        if not _is_finite_num(tol) or tol < 0.0:
            raise ValueError("tol must be finite and >= 0")
        self.need = need
        self._max_rounds = max_rounds
        self._tol = float(tol)
        self.rounds = 0
        self.groups_generated = 0
        self._kept: list[int] = []
        self._spare: list[int] = []

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        """Nhận reward của các nhóm trong một vòng, trả chỉ số toàn cục của nhóm được giữ."""
        if self.done():
            raise RuntimeError("DynamicSampler is already done")
        if not isinstance(group_rewards, list):
            raise ValueError("group_rewards must be a list")

        signals = [is_signal_group(grp, self._tol) for grp in group_rewards]
        kept_this_round: list[int] = []
        for offset, is_sig in enumerate(signals):
            gidx = self.groups_generated + offset
            if is_sig:
                if len(self._kept) < self.need:
                    self._kept.append(gidx)
                    kept_this_round.append(gidx)
            else:
                self._spare.append(gidx)
        self.rounds += 1
        self.groups_generated += len(group_rewards)
        return kept_this_round

    def done(self) -> bool:
        """True khi đã giữ đủ need nhóm có tín hiệu hoặc đã dùng hết max_rounds vòng."""
        return len(self._kept) >= self.need or self.rounds >= self._max_rounds

    def missing(self) -> int:
        """Số nhóm có tín hiệu còn thiếu để đủ need (không âm)."""
        return max(0, self.need - len(self._kept))

    def take(self) -> dict:
        """Trả kế hoạch ghép batch, chỉ gọi được khi done() là True (nếu không: RuntimeError)."""
        if not self.done():
            raise RuntimeError("DynamicSampler is not done yet")
        filled = list(self._spare[: self.need - len(self._kept)])
        return {
            "kept": list(self._kept),
            "filled": filled,
            "rounds": self.rounds,
            "groups_generated": self.groups_generated,
            "need": self.need,
            "signal_rate": len(self._kept) / self.need,
        }
