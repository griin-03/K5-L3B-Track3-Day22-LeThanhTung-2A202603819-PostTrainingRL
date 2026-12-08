"""Integer and final-line verifiers."""

import re

_CANON_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z", re.ASCII)
_FINAL_LINE_RE = re.compile(r"\AĐáp số: (0|-?[1-9][0-9]*)\Z", re.ASCII)


def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def verify_integer(text: str, answer: str) -> float:
    """Chấm hợp đồng C0, xem slide 70."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if _CANON_INT_RE.fullmatch(answer) is None:
        return 0.0
    s = text.strip()
    if _CANON_INT_RE.fullmatch(s) is None:
        return 0.0
    return 1.0 if s == answer else 0.0


def parse_final_line(text: str) -> int | None:
    """Đọc định dạng C1 và trả int hoặc None, xem slide 70 và 73."""
    if not isinstance(text, str):
        return None
    lines = text.splitlines()
    while lines and lines[-1].strip() == "":
        lines.pop()
    if not lines:
        return None
    label_count = sum(1 for ln in lines if ln.lstrip().startswith("Đáp số:"))
    if label_count != 1:
        return None
    m = _FINAL_LINE_RE.fullmatch(lines[-1])
    if m is None:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm hợp đồng C1, xem slide 70 và 73."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or _CANON_INT_RE.fullmatch(answer) is None:
        return 0.0
    value = parse_final_line(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0


def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    """Xét completion thô đã cắt padding sau EOS, xem slide 64."""
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids must be a list")
    for tid in completion_ids:
        if not isinstance(tid, int) or isinstance(tid, bool) or tid < 0:
            raise ValueError(f"invalid token id {tid!r}")
    if not isinstance(eos_token_id, int) or isinstance(eos_token_id, bool) or eos_token_id < 0:
        raise ValueError(f"invalid eos_token_id {eos_token_id!r}")
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 1:
        raise ValueError(f"invalid max_len {max_len!r}")
    return len(completion_ids) >= max_len and eos_token_id not in completion_ids
