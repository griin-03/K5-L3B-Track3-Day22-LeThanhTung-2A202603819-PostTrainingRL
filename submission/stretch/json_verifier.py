"""Bonus S3: Strict JSON output verifier blocking duplicate keys, bools, and wrong values."""

import json


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def verify_json_answer(text: str, expected_answer: int, required_keys: tuple[str, ...] = ("answer",)) -> float:
    """Strict JSON verifier:
    - Rejects non-str inputs or non-int expected_answer (incl. bool).
    - Rejects duplicate keys via object_pairs_hook.
    - Rejects extra/missing keys (must match required_keys exactly).
    - Rejects bool values (True/False are subclasses of int in Python!) and floats/strings.
    - Returns 1.0 iff parsed['answer'] == expected_answer, else 0.0.
    """
    if not isinstance(text, str) or not isinstance(expected_answer, int) or isinstance(expected_answer, bool):
        return 0.0
    try:
        obj = json.loads(text.strip(), object_pairs_hook=_reject_duplicate_keys)
    except (ValueError, TypeError):
        return 0.0
    if not isinstance(obj, dict) or set(obj.keys()) != set(required_keys):
        return 0.0
    val = obj.get("answer")
    if not isinstance(val, int) or isinstance(val, bool):
        return 0.0
    return 1.0 if val == expected_answer else 0.0
