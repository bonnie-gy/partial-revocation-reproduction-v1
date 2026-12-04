"""规模探针：对象数 n 增长时，全局搜索的状态空间与耗时如何变化。

目的不是证明方法优劣，而是给出"为什么需要有界修复"的量化依据。
    python experiments/scale_probe.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from expkit.domain import Action, DomainSpec, Policy, search


def build(n: int) -> DomainSpec:
    actions = []
    for i in range(1, n + 1):
        actions += [
            Action(f"create_{i}", ("ticket.create",), pre=((f"t{i}", "is", False),),
                   sets=((f"t{i}", True),), cost=1.0),
            Action(f"draft_{i}", ("summary.draft",), pre=((f"t{i}", "is", True),),
                   produces=f"draft{i}", cost=4.0),
            Action(f"review_{i}", ("review.submit",),
                   pre=((f"draft{i}_v", "eq_version", None),), produces=f"review{i}", cost=3.0),
            Action(f"publish_ext_{i}", ("publish.external",),
                   pre=((f"review{i}_v", "eq_version", None),), sets=((f"p{i}", True),), cost=2.0),
            Action(f"publish_int_{i}", ("publish.internal",),
                   pre=((f"review{i}_v", "eq_version", None),), sets=((f"p{i}", True),), cost=3.0),
        ]
    goal = tuple((f"p{i}", True) for i in range(1, n + 1))
    initial = (("version", 0),) + tuple((f"p{i}", False) for i in range(1, n + 1))
    return DomainSpec(name=f"desk{n}", actions=tuple(actions), goal=goal, initial=initial)


CAPS = ("ticket.create", "summary.draft", "review.submit",
        "publish.external", "publish.internal")


def main() -> int:
    print(f"{'n':>3} {'actions':>8} {'steps_mode_s':>13} {'steps_plan_len':>15} "
          f"{'cost_mode_s':>12} {'cost':>7}")
    for n in (2, 3, 4, 5, 6):
        spec = build(n)
        state = dict(spec.initial)
        # 先完成前 n-1 张工单，第 n 张停在评审前，然后撤销对外发布
        lookup = {a.key: a for a in spec.actions}
        state = {**state, **{f"t{i}": True for i in range(1, n + 1)}}
        for i in range(1, n):
            state[f"draft{i}"] = True
            state[f"draft{i}_v"] = state["version"]
            state[f"review{i}"] = True
            state[f"review{i}_v"] = state["version"]
        state[f"draft{n}"] = True
        state[f"draft{n}_v"] = state["version"]
        pol = Policy(set(CAPS) - {"publish.external"})

        t0 = time.perf_counter()
        p_steps = search(spec, dict(state), pol, goal=spec.goal, mode="steps", depth_cap=3 * n)
        t_steps = time.perf_counter() - t0

        t0 = time.perf_counter()
        p_cost = search(spec, dict(state), pol, goal=spec.goal, mode="cost", depth_cap=3 * n)
        t_cost = time.perf_counter() - t0

        steps_len = len(p_steps["actions"]) if p_steps else -1
        cost = p_cost["cost"] if p_cost else -1
        print(f"{n:>3} {len(spec.actions):>8} {t_steps:>13.3f} {steps_len:>15} "
              f"{t_cost:>12.3f} {cost:>7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
