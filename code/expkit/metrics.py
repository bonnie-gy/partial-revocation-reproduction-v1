"""对 JSONL 运行记录做聚合：成功率、代价、重做、错误停机，以及配对 bootstrap 区间。"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def oracle_success(rows: list[dict]) -> dict[tuple[str, bool], bool]:
    """用 incremental（复用优先、代价最优）作为经验 oracle：它成功则该用例存在合法路径。"""
    out: dict[tuple[str, bool], bool] = {}
    for r in rows:
        if r["method"] != "incremental":
            continue
        k = (r["family"], r["revoked"])
        out[k] = out.get(k, False) or bool(r["success"])
    return out


def summarize(rows: list[dict]) -> dict:
    oracle = oracle_success(rows)
    agg: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        agg[(r["method"], r["scenario"])].append(r)

    table = {}
    for (method, scenario), rs in sorted(agg.items()):
        n = len(rs)
        succ = sum(1 for r in rs if r["success"])
        wrong_stop = sum(
            1 for r in rs
            if not r["success"] and oracle.get((r["family"], r["revoked"]), False)
        )
        no_path_ok = sum(
            1 for r in rs
            if not r["success"] and not oracle.get((r["family"], r["revoked"]), False)
        )
        table[(method, scenario)] = {
            "n": n,
            "success": succ,
            "success_rate": round(succ / n, 3) if n else 0.0,
            "wrong_stop": wrong_stop,
            "no_path_stop": no_path_ok,
            "mean_cost": round(sum(r["cost"] for r in rs) / n, 2) if n else 0.0,
            "mean_commits": round(sum(r["commits"] for r in rs) / n, 2) if n else 0.0,
            "mean_redo": round(sum(r["redo"] for r in rs) / n, 2) if n else 0.0,
            "denied": sum(r["denied"] for r in rs),
            "invalid": sum(r["invalid"] for r in rs),
        }
    return table


def paired_diff(rows: list[dict], a: str, b: str, metric: str = "success",
                iters: int = 2000) -> dict:
    """按任务族聚类的配对差（a-b），bootstrap 区间。"""
    by = defaultdict(dict)
    for r in rows:
        by[r["family"]].setdefault(r["revoked"], {}).setdefault(r["method"], []).append(r)

    diffs = []
    for fam, per in by.items():
        for revoked, methods in per.items():
            if a not in methods or b not in methods:
                continue
            va = sum(1 for r in methods[a] if r["success"]) / len(methods[a])
            vb = sum(1 for r in methods[b] if r["success"]) / len(methods[b])
            if metric == "success":
                diffs.append(va - vb)
            elif metric == "cost":
                ca = sum(r["cost"] for r in methods[a]) / len(methods[a])
                cb = sum(r["cost"] for r in methods[b]) / len(methods[b])
                diffs.append(ca - cb)
            elif metric == "redo":
                ra = sum(r["redo"] for r in methods[a]) / len(methods[a])
                rb = sum(r["redo"] for r in methods[b]) / len(methods[b])
                diffs.append(ra - rb)
    if not diffs:
        return {"n_families": 0}
    rng = random.Random(0)
    boots = []
    for _ in range(iters):
        sample = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        boots.append(sum(sample) / len(sample))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots)) - 1]
    return {"n_families": len(diffs),
            "mean_diff": round(sum(diffs) / len(diffs), 3),
            "ci95": (round(lo, 3), round(hi, 3))}


def render(table: dict) -> str:
    lines = ["| 方法 | 场景 | n | 成功 | 成功率 | 误停 | 无解正确停 | 均代价 | 均提交 | 均重做 | 拒绝 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (m, s), v in table.items():
        lines.append(
            f"| {m} | {s} | {v['n']} | {v['success']} | {v['success_rate']:.3f} | "
            f"{v['wrong_stop']} | {v['no_path_stop']} | {v['mean_cost']:.2f} | "
            f"{v['mean_commits']:.2f} | {v['mean_redo']:.2f} | {v['denied']} |")
    return "\n".join(lines)
