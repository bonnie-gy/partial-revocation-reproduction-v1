"""方向一：可证明的最优续行（Pareto 完备）。

核心主张（待验证）：
    给定已提交状态 S、目标 G、能力集 C，reuse_search 返回的计划在
    所有"合法且不重做已存在产物所需重做次数最少"的计划中，(步数, 代价) Pareto 最优。

验证方式：域很小，直接**穷举**全部合法动作序列（带 visited 去重与深度上限），
枚举出全部到目标的计划，再核对 reuse_search 的输出是否落在 Pareto 前沿上。
纯确定性，不调用模型。

    python experiments/verify_pareto.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from expkit import tasks  # noqa: E402
from expkit.domain import Policy, apply_action, goal_met, search, state_key  # noqa: E402

DEPTH = 7          # 穷举深度上限（大于任何最短解）
MAX_PLANS = 20000  # 安全阀


def enumerate_plans(spec, state: dict, policy: Policy, depth: int = DEPTH):
    """枚举所有到目标的合法计划（带状态去重，避免无限循环）。返回 [(steps, cost, keys, redos)]。"""
    goal = spec.goal
    actions = [a for a in spec.actions if policy.allows(a)]
    results: list[tuple] = []

    def dfs(s: dict, path: list, cost: float, redos: int, seen: frozenset, depth_left: int):
        if len(results) >= MAX_PLANS:
            return
        if goal_met(goal, s):
            results.append((len(path), cost, tuple(path), redos))
            return
        if depth_left == 0:
            return
        for a in actions:
            redo = a.is_artifact_redo(s)
            try:
                nxt = apply_action(a, s)
            except Exception:  # noqa: BLE001  Invalid
                continue
            k = state_key(nxt)
            if k in seen:
                continue
            dfs(nxt, path + [a.key], cost + a.cost, redos + (1 if redo else 0),
                seen | {k}, depth_left - 1)

    dfs(dict(state), [], 0.0, 0, frozenset({state_key(state)}), depth)
    return results


def pareto_front(plans):
    """(steps, cost) 的 Pareto 前沿：不存在另一计划在两个维度上都不差且至少一维更优。"""
    pts = sorted({(p[0], p[1]) for p in plans})
    front = []
    for st, c in pts:
        dominated = any((s2 <= st and c2 <= c) and (s2 < st or c2 < c) for s2, c2 in pts)
        if not dominated:
            front.append((st, c))
    return front


def check_case(spec, state: dict, caps: set[str], label: str) -> dict:
    policy = Policy(caps)
    plans = enumerate_plans(spec, state, policy)
    if not plans:
        return {"label": label, "plans": 0, "note": "no legal plan (unsolvable)"}

    front = pareto_front(plans)
    # 最少重做次数
    min_redo = min(p[3] for p in plans)
    # 最少重做计划中，再看其 (steps, cost) 是否覆盖 Pareto 前沿
    min_redo_front = pareto_front([p for p in plans if p[3] == min_redo])

    got = search(spec, dict(state), policy, spec.goal, mode="reuse")
    if got is None:
        return {"label": label, "plans": len(plans), "front": front,
                "min_redo": min_redo, "result": None, "ok": False,
                "why": "reuse_search returned None but plans exist"}

    got_pt = (got["steps"], round(got["cost"], 6))
    on_front = any(got_pt[0] == f[0] and abs(got_pt[1] - f[1]) < 1e-6 for f in front)
    # 也检查其重做次数是否达到最少
    got_redos = None
    for st, c, keys, r in plans:
        if st == got["steps"] and abs(c - got["cost"]) < 1e-6:
            got_redos = r
            break
    return {
        "label": label, "plans": len(plans), "front": front,
        "min_redo": min_redo, "min_redo_front": min_redo_front,
        "result": got_pt, "result_redos": got_redos,
        "on_pareto": on_front,
    }


CASES = [
    # (说明, 域, 已提交前缀, 剩余能力)
    ("helpdesk: 已建单+草稿，评审未做", "helpdesk",
     ["create_ticket", "draft_summary"], {"ticket.create", "summary.draft", "review.submit",
                                          "publish.internal"}),
    ("helpdesk: 评审后客户资料更新（草稿过期）", "helpdesk",
     ["create_ticket", "draft_summary", "submit_review", "update_customer"],
     {"summary.draft", "review.submit", "publish.internal"}),
    ("helpdesk: 已建单+草稿+评审，对外已撤销", "helpdesk",
     ["create_ticket", "draft_summary", "submit_review"],
     {"review.submit", "publish.internal"}),
]


def main() -> int:
    specs = {"helpdesk": tasks.helpdesk_spec(), "desk2": tasks.desk2_spec()}
    all_ok = True
    for label, dom, prefix, caps in CASES:
        spec = specs[dom]
        by_key = {a.key: a for a in spec.actions}
        state = dict(spec.initial)
        for k in prefix:
            state = apply_action(by_key[k], state)
        r = check_case(spec, state, caps, label)
        print(f"\n== {label} ==")
        print(f"  合法计划数 {r['plans']}  Pareto 前沿 {r['front']}")
        if r["plans"] == 0:
            print("  （该状态无解）")
            continue
        print(f"  最少重做次数 {r['min_redo']}；对应前沿 {r.get('min_redo_front')}")
        print(f"  reuse_search 输出 {r['result']}，重做次数 {r['result_redos']}，"
              f"在 Pareto 前沿上: {r['on_pareto']}")
        if not r["on_pareto"]:
            all_ok = False
    print("\n结论:", "全部用例在 Pareto 前沿上" if all_ok else "存在不在前沿的用例（需修正算法或主张）")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
