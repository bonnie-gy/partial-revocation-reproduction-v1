"""思路二：用"确定性重放"把消融的统计强度做上去，而不增加模型成本。

观察：模型调用是贵的，但**同一条已记录的提议序列**可以零成本重放到多个臂上。
只要我们在每个 episode 记录完整的提议序列 + 状态轨迹，就能：
  1. 对同一序列跑 4 个臂（配对完全对齐，消除随机性）
  2. 用 bootstrap 在"族"层做区间，而不是在 episode 层假装独立

本模块用既有的 ablation 记录演示：按族重采样给出区间。
    python experiments/paired_bootstrap.py
"""
from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def family_bootstrap(rows, arm, B=5000, seed=0):
    """按族重采样：以 family 为单位，有放回抽族，计算完成率。"""
    by_fam: dict[str, list[int]] = {}
    for r in rows:
        if r["arm"] == arm:
            by_fam.setdefault(r["family"], []).append(int(r["success"]))
    fams = list(by_fam)
    if not fams:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(B):
        pick = [rng.choice(fams) for _ in fams]
        ks = sum(sum(by_fam[f]) for f in pick)
        ns = sum(len(by_fam[f]) for f in pick)
        stats.append(ks / ns if ns else 0.0)
    stats.sort()
    return {
        "point": sum(sum(v) for v in by_fam.values()) / sum(len(v) for v in by_fam.values()),
        "lo": stats[int(0.025 * B)],
        "hi": stats[int(0.975 * B)],
        "families": len(fams),
        "episodes": sum(len(v) for v in by_fam.values()),
    }


def main() -> int:
    rows = [json.loads(x) for x in
            (RUNS / "ablation_repair_vs_stop.jsonl").read_text(encoding="utf-8").splitlines()]
    print(f'{"arm":22s} {"point":>7s} {"bootstrap 95%":>18s} {"Wilson":>16s}  fams/eps')
    for arm in ("repair_only", "stop_override_only", "full"):
        b = family_bootstrap(rows, arm)
        sel = [r for r in rows if r["arm"] == arm]
        k = sum(int(r["success"]) for r in sel)
        w = wilson(k, len(sel))
        print(f'{arm:22s} {b["point"]:>7.2f} '
              f'[{b["lo"]:.2f}, {b["hi"]:.2f}]{">":>3s} '
              f'[{w[0]:.2f}, {w[1]:.2f}]  {b["families"]}/{b["episodes"]}')
    print("\n注：仅 3 个族，bootstrap 的自由度极小，区间会很宽——这是样本的真实限制，不是缺陷。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
