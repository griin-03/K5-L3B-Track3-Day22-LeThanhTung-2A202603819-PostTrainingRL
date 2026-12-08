"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73."""
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    negs: list[dict] = []
    for r in rows:
        if not isinstance(r, dict):
            raise ValueError("each row must be a dict")
        label = r.get("label")
        truncated = r.get("truncated")
        text = r.get("text")
        answer = r.get("answer")
        if not (isinstance(label, bool) and isinstance(truncated, bool)
                and isinstance(text, str) and isinstance(answer, str)):
            raise ValueError("invalid row schema in false_positive_rates")
        if not label:
            negs.append(r)
    if not negs:
        return {"weak": 0.0, "strict": 0.0}
    n = len(negs)
    weak_fp = sum(1 for r in negs if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict_fp = sum(1 for r in negs if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0)
    return {"weak": float(weak_fp / n), "strict": float(strict_fp / n)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89."""
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    by_id: dict[str, list[float]] = defaultdict(list)
    id_fam: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()

    for r in rows:
        if not isinstance(r, dict):
            raise ValueError("each row must be a dict")
        ckpt = r.get("checkpoint")
        greedy = r.get("greedy")
        if not isinstance(ckpt, str) or not isinstance(greedy, bool):
            raise ValueError("checkpoint must be str and greedy must be bool")
        if ckpt != "dapo" or greedy:
            continue
        fam = r.get("family")
        rid = r.get("id")
        text = r.get("text")
        answer = r.get("answer")
        sidx = r.get("sample_idx")
        truncated = r.get("truncated")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("invalid family")
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError("invalid id")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text and answer must be str")
        if not _is_int(sidx) or sidx < 0:
            raise ValueError("invalid sample_idx")
        if not isinstance(truncated, bool):
            raise ValueError("truncated must be bool")

        if rid in id_fam and id_fam[rid] != fam:
            raise ValueError(f"id {rid!r} appears in multiple families")
        id_fam[rid] = fam
        pair = (rid, sidx)
        if pair in seen_pairs:
            raise ValueError(f"duplicate (id, sample_idx) pair: {pair!r}")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        by_id[rid].append(float(delta))

    if not by_id:
        return {}

    fam_id_means: dict[str, list[float]] = defaultdict(list)
    for rid, deltas in by_id.items():
        fam_id_means[id_fam[rid]].append(sum(deltas) / len(deltas))

    return {fam: float(sum(vals) / len(vals)) for fam, vals in sorted(fam_id_means.items())}
