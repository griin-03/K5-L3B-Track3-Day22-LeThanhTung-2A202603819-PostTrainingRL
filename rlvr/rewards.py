"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import parse_final_line, verify_final_line


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _extract_content(comp) -> str:
    if not isinstance(comp, list) or len(comp) != 1 or not isinstance(comp[0], dict):
        raise ValueError("each completion must be a single-element list containing a message dict")
    if "content" not in comp[0] or not isinstance(comp[0]["content"], str):
        raise ValueError("completion message must have str 'content'")
    return comp[0]["content"]


def _validate_token_ids(ids) -> list[int]:
    if not isinstance(ids, list):
        raise ValueError("each completion_ids entry must be a list")
    for tid in ids:
        if not _is_int(tid) or tid < 0:
            raise ValueError(f"invalid token id {tid!r}")
    return ids


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79."""
    if not isinstance(completions, list) or not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("completions, answer, and completion_ids must be lists")
    if not (len(completions) == len(answer) == len(completion_ids)):
        raise ValueError("completions, answer, and completion_ids must have equal length")

    max_len = kwargs.get("max_len", 128)
    if not _is_int(max_len) or max_len < 1:
        raise ValueError(f"invalid max_len {max_len!r}")

    eos_set: set[int] = set()
    eos_single = kwargs.get("eos_token_id", None)
    if eos_single is not None:
        if not _is_int(eos_single) or eos_single < 0:
            raise ValueError(f"invalid eos_token_id {eos_single!r}")
        eos_set.add(eos_single)

    eos_multi = kwargs.get("eos_token_ids", None)
    if eos_multi is not None:
        if not isinstance(eos_multi, (list, tuple, set)):
            raise ValueError("eos_token_ids must be a list/tuple/set or None")
        for eid in eos_multi:
            if not _is_int(eid) or eid < 0:
                raise ValueError(f"invalid eos token id {eid!r}")
            eos_set.add(eid)

    scores: list[float] = []
    for comp, ans, ids in zip(completions, answer, completion_ids):
        text = _extract_content(comp)
        _validate_token_ids(ids)
        truncated = len(ids) >= max_len and not any(t in eos_set for t in ids)
        scores.append(verify_final_line(text, ans, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79."""
    if not isinstance(completions, list):
        raise ValueError("completions must be a list")
    out: list[float] = []
    for comp in completions:
        text = _extract_content(comp)
        out.append(0.1 if parse_final_line(text) is not None else 0.0)
    return out


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64."""
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids must be a list")
    if not _is_int(max_len) or max_len < 1:
        raise ValueError(f"invalid max_len {max_len!r}")
    if not _is_int(cache) or not (1 <= cache <= max_len):
        raise ValueError(f"invalid cache {cache!r} for max_len={max_len!r}")

    start = max_len - cache
    out: list[float] = []
    for ids in completion_ids:
        _validate_token_ids(ids)
        length = len(ids)
        if length <= start:
            out.append(0.0)
        elif length >= max_len:
            out.append(-1.0)
        else:
            out.append(float(-(length - start) / cache))
    return out
