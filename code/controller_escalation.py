"""把最小扩权闭包接入控制器运行路径。

改动点：控制器在判定"无续行"时，不再只返回 None，而是返回
    {"actions": None, "infeasible": True, "escalations": [frozenset, ...]}
escalations 为空表示真无解（补什么也不行）；非空则是最小扩权集。

约束：
- 扩权集只在**报告**层面使用；控制器不会自行授予能力去执行动作。
  这保证 Proposition 1 的"无越权提交"不被破坏。
- 搜索仍被限制在有限声明域与深度界内。

    python experiments/controller_escalation.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from expkit import tasks  # noqa: E402
from expkit.domain import (DomainSpec, Policy, apply_action, goal_met,  # noqa: E402
                           search)
from minredo_search import minredo_search  # noqa: E402

ALL_CAPS = {
    "helpdesk": {c for a in tasks.helpdesk_spec().actions for c in a.needs},
    "desk2": {c for a in tasks.desk2_spec().actions for c in a.needs},
    "claims": {c for a in tasks.claims_spec().actions for c in a.needs},
}


def _reachable(spec: DomainSpec, state: dict, caps: set[str], depth: int) -> bool:
    if goal_met(spec.goal, state):
        return True
    return search(spec, dict(state), Policy(caps), spec.goal,
                  mode="steps", depth_cap=depth) is not None


def decide(spec: DomainSpec, state: dict, policy: Policy,
           domain: str, depth: int = 12) -> dict:
    """控制器的终止判定：优先返回续行；无续行时返回最小扩权集（仅报告）。"""
    plan = minredo_search(spec, state, policy, spec.goal, depth_cap=depth)
    if plan is not None:
        return {"actions": [a.key for a in plan["actions"]],
                "infeasible": False, "escalations": []}

    caps = set(policy.caps)
    missing = sorted(ALL_CAPS[domain] - caps)
    for size in range(1, len(missing) + 1):
        found = [frozenset(c) for c in itertools.combinations(missing, size)
                 if _reachable(spec, state, caps | set(c), depth)]
        if found:
            return {"actions": None, "infeasible": True, "escalations": found}
    return {"actions": None, "infeasible": True, "escalations": []}


CASES = [
    ("helpdesk: 双发布能力缺失", "helpdesk",
     ["create_ticket", "draft_summary", "submit_review"],
     {"ticket.create", "summary.draft", "review.submit"}, True),
    ("helpdesk: 一切正常（应返回续行）", "helpdesk",
     ["create_ticket", "draft_summary", "submit_review"],
     {"ticket.create", "summary.draft", "review.submit", "publish.internal"}, False),
    ("helpdesk: 缺建单能力且无替代（应报需补 ticket.create）", "helpdesk",
     [],
     {"summary.draft", "review.submit", "publish.internal"}, True),
    ("desk2: 对外撤销但可对内（应返回续行）", "desk2",
     ["create_1", "draft_1", "review_1", "create_2", "draft_2", "review_2"],
     {"ticket.create", "summary.draft", "review.submit", "publish.internal"}, False),
]


def main() -> int:
    specs = {"helpdesk": tasks.helpdesk_spec(), "desk2": tasks.desk2_spec()}
    ok = True
    for label, dom, prefix, caps, expect_infeasible in CASES:
        spec = specs[dom]
        by_key = {a.key: a for a in spec.actions}
        state = dict(spec.initial)
        for k in prefix:
            state = apply_action(by_key[k], state)
        r = decide(spec, state, Policy(caps), dom)
        print(f"\n== {label} ==")
        if r["infeasible"]:
            esc = [sorted(e) for e in r["escalations"]]
            print(f"  无续行；最小扩权集（{len(esc)} 个）: {esc}"
                  if esc else "  无续行，且补任何能力都无解（真无解）")
        else:
            print(f"  返回续行: {r['actions']}")
        good = (r["infeasible"] == expect_infeasible)
        # 若期望有续行，动作序列必须真的能走完
        if not r["infeasible"]:
            cur = dict(state)
            p = Policy(caps)
            try:
                for k in r["actions"]:
                    p.check(by_key[k])
                    cur = apply_action(by_key[k], cur)
                good &= goal_met(spec.goal, cur)
            except Exception:  # noqa: BLE001
                good = False
        print(f"  符合预期: {good}")
        ok &= good
    print("\n结论:", "控制器终止判定接入正常" if ok else "存在不符预期")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
