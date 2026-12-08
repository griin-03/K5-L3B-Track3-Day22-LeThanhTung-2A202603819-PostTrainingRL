"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_finite_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90."""
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k must be ints")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError(f"invalid pass_at_k params: n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93."""
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families must be dicts")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be positive int")
    if not _is_int(seed):
        raise ValueError("seed must be int")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("a, b, families must have the same non-empty set of IDs")

    by_fam: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"invalid id {k!r}")
        if not _is_finite_num(a[k]) or not _is_finite_num(b[k]):
            raise ValueError(f"non-finite value for id {k!r}")
        fam = families[k]
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError(f"invalid family {fam!r}")
        by_fam[fam].append(k)

    fam_deltas: list[list[float]] = []
    all_deltas: list[float] = []
    for fam in sorted(by_fam.keys()):
        ids = sorted(by_fam[fam])
        ds = [float(a[i]) - float(b[i]) for i in ids]
        fam_deltas.append(ds)
        all_deltas.extend(ds)

    total_n = len(all_deltas)
    point = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for ds in fam_deltas:
            m = len(ds)
            for _ in range(m):
                acc += ds[rng.randrange(m)]
        boots.append(acc / total_n)

    boots.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = min(iters - 1, math.ceil(0.975 * iters) - 1)
    return (float(point), float(boots[lo_idx]), float(boots[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91."""
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list must be a non-empty sequence of unique positive ints")
    ks: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if not _is_int(k) or k < 1 or k in seen_k:
            raise ValueError(f"invalid or duplicate k in k_list: {k!r}")
        seen_k.add(k)
        ks.append(k)

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if not isinstance(r, dict):
            raise ValueError("each row must be a dict")
        ckpt = r.get("checkpoint")
        fam = r.get("family")
        rid = r.get("id")
        sidx = r.get("sample_idx")
        greedy = r.get("greedy")
        formatted = r.get("formatted")
        truncated = r.get("truncated")
        correct = r.get("correct")
        length = r.get("length")
        if not isinstance(ckpt, str) or not ckpt.strip():
            raise ValueError("invalid checkpoint")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("invalid family")
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError("invalid id")
        if not _is_int(sidx) or sidx < 0:
            raise ValueError("invalid sample_idx")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, truncated must be bool")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be non-negative int")
        by_ckpt[ckpt].append(r)

    def _agg_subset(sub_rows: list[dict], by_id: dict[str, list[dict]]) -> dict:
        res: dict[str, float] = {}
        ids = sorted(by_id.keys())
        for k in ks:
            vals = []
            for rid in ids:
                non_greedy = [x for x in by_id[rid] if not x["greedy"]]
                n = len(non_greedy)
                c = sum(x["correct"] for x in non_greedy)
                vals.append(pass_at_k(n, c, k))
            res[f"pass_at_{k}"] = float(sum(vals) / len(vals))
        greedy_rows = [x for x in sub_rows if x["greedy"]]
        res["greedy_accuracy"] = float(sum(x["correct"] for x in greedy_rows) / len(greedy_rows))
        total = len(sub_rows)
        res["format_rate"] = float(sum(1 for x in sub_rows if x["formatted"]) / total)
        res["truncation_rate"] = float(sum(1 for x in sub_rows if x["truncated"]) / total)
        res["mean_length"] = float(sum(x["length"] for x in sub_rows) / total)
        return res

    out: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        crows = by_ckpt[ckpt]
        by_id: dict[str, list[dict]] = defaultdict(list)
        id_fam: dict[str, str] = {}
        id_sidx: dict[str, set[int]] = defaultdict(set)
        for r in crows:
            rid = r["id"]
            if rid in id_fam and id_fam[rid] != r["family"]:
                raise ValueError(f"id {rid!r} has multiple families in checkpoint {ckpt!r}")
            id_fam[rid] = r["family"]
            if r["sample_idx"] in id_sidx[rid]:
                raise ValueError(f"duplicate sample_idx {r['sample_idx']} for ({ckpt!r}, {rid!r})")
            id_sidx[rid].add(r["sample_idx"])
            by_id[rid].append(r)

        max_k = max(ks)
        for rid, grp in by_id.items():
            n_greedy = sum(1 for x in grp if x["greedy"])
            n_normal = len(grp) - n_greedy
            if n_greedy != 1:
                raise ValueError(f"({ckpt!r}, {rid!r}) must have exactly 1 greedy row, got {n_greedy}")
            if n_normal < 1 or n_normal < max_k:
                raise ValueError(f"({ckpt!r}, {rid!r}) has {n_normal} normal samples, need >= {max_k}")

        ckpt_metrics = _agg_subset(crows, by_id)
        fams = sorted(set(id_fam.values()))
        by_family: dict[str, dict] = {}
        for fam in fams:
            fam_rows = [r for r in crows if r["family"] == fam]
            fam_by_id = {rid: grp for rid, grp in by_id.items() if id_fam[rid] == fam}
            by_family[fam] = _agg_subset(fam_rows, fam_by_id)
        ckpt_metrics["by_family"] = by_family
        out[ckpt] = ckpt_metrics
    return out
