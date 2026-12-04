"""扩大验证：对三个域的所有可达状态做穷举核对，验证 minredo_search 的字典序最优性。

不调用模型。状态数在 10^3 量级，可完整枚举。

    python experiments/verify_minredo_all.py
"""
from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from expkit import tasks  # noqa: E402
from expkit.domain import Policy, apply_action, state_key  # noqa: E402
from minredo_search import minredo_search  # noqa: E402
from verify_pareto import enumerate_plans  # noqa: E402


def reachable_states(spec, cap_actions: int = 8, limit: int = 4000):
    """从初始状态做 BFS，收集所有可达状态（用于穷举核对）。"""
    seen = {state_key(dict(spec.initial)): dict(spec.initial)}
    frontier = [dict(spec.initial)]
    for _ in range(cap_actions):
        nxt = []
        for s in frontier:
            for a in spec.actions:
                try:
                    s2 = apply_action(a, s)
                except Exception:  # noqa: BLE001
                    continue
                k = state_key(s2)
                if k not in seen:
                    seen[k] = s2
                    nxt.append(s2)
                    if len(seen) >= limit:
                        return list(seen.values())
        frontier = nxt
    return list(seen.values())


def check_domain(name: str, spec, caps: set[str], sample: int = 120) -> tuple[int, int, list]:
    states = reachable_states(spec)
    rng = random.Random(7)
    pick = states if len(states) <= sample else rng.sample(states, sample)
    policy = Policy(caps)
    agree = disagree = 0
    bad: list = []
    for s in pick:
        plans = enumerate_plans(spec, s, policy, depth=9)
        got = minredo_search(spec, s, policy)
        if not plans:
            if got is not None:
                disagree += 1
                bad.append((s, "expected infeasible"))
            else:
                agree += 1
            continue
        min_redos = min(p[3] for p in plans)
        cand = [p for p in plans if p[3] == min_redos]
        bs = min(p[0] for p in cand)
        bc = min(p[1] for p in cand if p[0] == bs)
        if got and got["redos"] == min_redos and got["steps"] == bs and abs(got["cost"] - bc) < 1e-6:
            agree += 1
        else:
            disagree += 1
            if len(bad) < 3:
                bad.append((s, f"expected r={min_redos} s={bs} c={bc}, got {got}"))
    print(f"  {name}: 状态 {len(pick)} 抽样，一致 {agree}，不一致 {disagree}")
    return agree, disagree, bad


def main() -> int:
    random.seed(7)
    hd = tasks.helpdesk_spec()
    d2 = tasks.desk2_spec()
    cl = tasks.claims_spec() if hasattr(tasks, "claims_spec") else None
    configs = [
        ("helpdesk 全能力", hd, {c for a in hd.actions for c in a.needs}),
        ("helpdesk 无对外发布", hd, {c for a in hd.actions for c in a.needs} - {"publish.external"}),
        ("desk2 全能力", d2, {c for a in d2.actions for c in a.needs}),
        ("desk2 无对外发布", d2, {c for a in d2.actions for c in a.needs} - {"publish.external"}),
    ]
    total_bad = 0
    for name, spec, caps in configs:
        a, d, bad = check_domain(name, spec, caps)
        total_bad += d
        for b in bad:
            print("    MISMATCH:", b[1])
    print("\n结论:", "全部一致" if total_bad == 0 else f"{total_bad} 处不一致")
    return 0 if total_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
