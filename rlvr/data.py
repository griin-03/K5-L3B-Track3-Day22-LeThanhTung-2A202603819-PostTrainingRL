"""Split tasks and calibrate offline group sampling."""

import json
import math
from collections import defaultdict

from rlvr.prompting import prompt_hash


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_finite_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "+*()-":
            tokens.append((ch, ch))
            i += 1
            continue
        if ch.isascii() and ch.isdigit():
            j = i
            while j < n and expr[j].isascii() and expr[j].isdigit():
                j += 1
            tokens.append(("NUM", expr[i:j]))
            i = j
            continue
        raise ValueError(f"Unsupported character {ch!r} in expression")
    return tokens


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88."""
    if not isinstance(expr, str):
        raise TypeError("expr must be str")
    if not expr.strip():
        raise ValueError("empty expression")

    # Tokenize while preserving adjacency for unary minus immediately before ASCII digits.
    i, n = 0, len(expr)
    tokens: list[tuple[str, str, int]] = []  # (kind, text, start_index)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "+*()-":
            tokens.append((ch, ch, i))
            i += 1
            continue
        if ch.isascii() and ch.isdigit():
            j = i
            while j < n and expr[j].isascii() and expr[j].isdigit():
                j += 1
            tokens.append(("NUM", expr[i:j], i))
            i = j
            continue
        raise ValueError(f"Unsupported character {ch!r} in expression")

    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while True:
            tk = peek()
            if tk is not None and tk[0] in ("+", "-"):
                op = tk[0]
                pos += 1
                right = parse_term()
                if op == "+":
                    a, b = (left, right) if left <= right else (right, left)
                    left = f"({a}+{b})"
                else:
                    left = f"({left}-{right})"
            else:
                break
        return left

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while True:
            tk = peek()
            if tk is not None and tk[0] == "*":
                pos += 1
                right = parse_factor()
                a, b = (left, right) if left <= right else (right, left)
                left = f"({a}*{b})"
            else:
                break
        return left

    def parse_factor() -> str:
        nonlocal pos
        tk = peek()
        if tk is None:
            raise ValueError("Unexpected end of expression")
        if tk[0] == "(":
            pos += 1
            inner = parse_expr()
            close = peek()
            if close is None or close[0] != ")":
                raise ValueError("Missing closing parenthesis")
            pos += 1
            return inner
        if tk[0] == "-":
            minus_idx = tk[2]
            pos += 1
            nxt = peek()
            if nxt is None or nxt[0] != "NUM" or nxt[2] != minus_idx + 1:
                raise ValueError("Unary minus must immediately precede an integer literal")
            pos += 1
            return str(-int(nxt[1]))
        if tk[0] == "NUM":
            pos += 1
            return str(int(tk[1]))
        raise ValueError(f"Unexpected token {tk[1]!r}")

    res = parse_expr()
    if pos != len(tokens):
        raise ValueError(f"Unexpected trailing token {tokens[pos][1]!r}")
    return res


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95."""
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families must be a collection of strings")
    heldout_set: set[str] = set()
    for fam in heldout_families:
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("heldout family must be non-empty str")
        heldout_set.add(fam)

    valid_splits = {"train_pool", "dev", "heldout"}
    split_rank = {"heldout": 0, "dev": 1, "train_pool": 2}

    prepared: list[tuple[str, int, str, str, str, str, dict]] = []
    for r in rows:
        if not isinstance(r, dict):
            raise ValueError("each row must be a dict")
        rid = r.get("id")
        fam = r.get("family")
        expr = r.get("expr")
        prompt = r.get("prompt")
        sp = r.get("split")
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError("invalid id")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("invalid family")
        if not isinstance(expr, str):
            raise ValueError("expr must be str")
        fp = expr_fingerprint(expr)
        if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("prompt must be a list of message dicts")
        try:
            ph = prompt_hash(prompt)
            canon_json = json.dumps(r, ensure_ascii=False, sort_keys=True)
        except TypeError as exc:
            raise ValueError("row is not JSON-serializable") from exc
        if sp not in valid_splits:
            raise ValueError(f"invalid split {sp!r}")
        if fam in heldout_set:
            target = "heldout"
        else:
            if sp not in ("train_pool", "dev"):
                raise ValueError(f"non-heldout family {fam!r} cannot have split {sp!r}")
            target = sp
        prepared.append((rid, split_rank[target], canon_json, target, ph, fp, r))

    prepared.sort(key=lambda item: (item[0], item[1], item[2]))

    out: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()
    for rid, _rk, _cj, target, ph, fp, r in prepared:
        if rid in seen_ids or ph in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(rid)
        seen_prompts.add(ph)
        seen_fps.add(fp)
        out[target].append(r)
    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62."""
    if not _is_finite_num(p) or p < 0.0 or p > 1.0:
        raise ValueError(f"p must be finite in [0, 1], got {p!r}")
    if not _is_int(G) or G < 1:
        raise ValueError(f"G must be int >= 1, got {G!r}")
    pf = float(p)
    return float(pf**G + (1.0 - pf) ** G)


def _validate_passrates(passrates: list[dict]) -> list[tuple[str, str, int]]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    seen: set[str] = set()
    cleaned: list[tuple[str, str, int]] = []
    for r in passrates:
        if not isinstance(r, dict):
            raise ValueError("each passrate entry must be a dict")
        rid = r.get("id")
        fam = r.get("family")
        c = r.get("c")
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError("invalid id")
        if rid in seen:
            raise ValueError(f"duplicate id {rid!r}")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("invalid family")
        if not _is_int(c) or c < 0 or c > 8:
            raise ValueError(f"c must be int in [0, 8], got {c!r}")
        if "n" in r:
            rn = r["n"]
            if not _is_int(rn) or rn != 8:
                raise ValueError(f"row n must be 8 if present, got {rn!r}")
        seen.add(rid)
        cleaned.append((rid, fam, c))
    return cleaned


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95."""
    if not _is_int(n) or n < 0:
        raise ValueError("n must be non-negative int")
    if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must be ints with 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be bool")

    cleaned = _validate_passrates(passrates)
    eligible = [(rid, fam, c) for rid, fam, c in cleaned if lo <= c <= hi]
    eligible.sort(key=lambda item: (abs(item[2] - 4), item[0]))
    if len(eligible) < n:
        raise ValueError(f"only {len(eligible)} eligible rows, need {n}")
    if n == 0:
        return []
    if not per_family:
        return [rid for rid, _fam, _c in eligible[:n]]

    by_fam: dict[str, list[str]] = defaultdict(list)
    for rid, fam, _c in eligible:
        by_fam[fam].append(rid)
    fams = sorted(by_fam.keys())
    idx = {fam: 0 for fam in fams}
    out: list[str] = []
    while len(out) < n:
        progressed = False
        for fam in fams:
            if len(out) >= n:
                break
            if idx[fam] < len(by_fam[fam]):
                out.append(by_fam[fam][idx[fam]])
                idx[fam] += 1
                progressed = True
        if not progressed:
            break
    return out


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57."""
    if not _is_int(G) or G < 1:
        raise ValueError("G must be int >= 1")
    if not isinstance(ids, list):
        raise ValueError("ids must be a list")
    cleaned = _validate_passrates(passrates)
    by_id = {rid: c for rid, _fam, c in cleaned}

    seen_req: set[str] = set()
    for rid in ids:
        if not isinstance(rid, str) or rid not in by_id:
            raise ValueError(f"missing or invalid id {rid!r}")
        if rid in seen_req:
            raise ValueError(f"duplicate id {rid!r} in ids")
        seen_req.add(rid)

    if not ids:
        return 0.0
    total = sum(zero_std_prob(by_id[rid] / 8.0, G) for rid in ids)
    return float(total / len(ids))
