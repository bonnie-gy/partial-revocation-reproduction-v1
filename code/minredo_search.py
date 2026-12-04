"""方向一（修正版）：最小重做优先、其次 (步数, 代价) Pareto 最优的续行搜索。

设计（与 expkit.domain.search 的区别，逐条说明）：
1. **先最小化重做次数**，再在重做次数最少的计划中最小化 (步数, 代价)。
   旧实现把重做罚折算进单一标量代价，导致 (3 步, 代价 7) 与 (3 步, 代价 11) 无法区分最优性，
   而且"重做 2 次"与"重做 1 次+多走一步"之间的取舍不可解释。
2. 搜索在 **(状态, 重做次数)** 上做字典序 Dijkstra，可证明对"重做次数"是最优的，
   对同重做次数下的 (步数, 代价) 也是最优的。

    python experiments/minredo_search.py            # 自检
"""
from __future__ import annotations

import heapq
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from expkit import tasks  # noqa: E402
from expkit.domain import (Action, DomainSpec, Policy, apply_action,  # noqa: E402
                           goal_met, state_key)


def minredo_search(spec: DomainSpec, state: dict, policy: Policy,
                   goal=None, depth_cap: int = 14) -> dict | None:
    """字典序最优：最小重做次数 -> 最小步数 -> 最小代价。

    返回 {"actions": [...], "steps": n, "cost": c, "redos": r}；无解返回 None。
    """
    goal = goal if goal is not None else spec.goal
    if goal_met(goal, state):
        return {"actions": [], "steps": 0, "cost": 0.0, "redos": 0}

    actions = [a for a in spec.actions if policy.allows(a)]
    start = (state_key(state), 0)                     # (状态, 已重做次数)
    best: dict[tuple, tuple[int, int, float]] = {start: (0, 0, 0.0)}
    parent: dict[tuple, tuple | None] = {start: None}
    chosen: dict[tuple, Action] = {}
    states: dict[tuple, dict] = {(state_key(state), 0): dict(state)}

    heap: list[tuple[int, int, float, tuple]] = [(0, 0, 0.0, start)]

    while heap:
        redos, steps, cost, node = heapq.heappop(heap)
        key, r = node
        cur = states[node]
        if goal_met(goal, cur):
            plan: list[Action] = []
            n = node
            while n is not None and parent[n] is not None:
                plan.append(chosen[n])
                n = parent[n]
            plan.reverse()
            return {"actions": plan, "steps": steps, "cost": round(cost, 6), "redos": redos}

        if steps > depth_cap:
            continue
        if best.get(node, (10**9, 10**9, 1e18)) < (redos, steps, cost):
            continue

        for act in actions:
            redo = act.is_artifact_redo(cur)
            try:
                nxt = apply_action(act, cur)
            except Exception:  # noqa: BLE001  Invalid
                continue
            nk = (state_key(nxt), r + (1 if redo else 0))
            cand = (redos + (1 if redo else 0), steps + 1, cost + act.cost)
            if cand < best.get(nk, (10**9, 10**9, 1e18)):
                best[nk] = cand
                parent[nk] = node
                chosen[nk] = act
                states[nk] = nxt
                heapq.heappush(heap, (cand[0], cand[1], cand[2], nk))
    return None


CASES = [
    ("已建单+草稿", ["create_ticket", "draft_summary"],
     {"ticket.create", "summary.draft", "review.submit", "publish.internal"}),
    ("评审后资料更新（草稿过期）",
     ["create_ticket", "draft_summary", "submit_review", "update_customer"],
     {"summary.draft", "review.submit", "publish.internal"}),
    ("已评审，对外撤销", ["create_ticket", "draft_summary", "submit_review"],
     {"review.submit", "publish.internal"}),
    ("已建单，其余未做", ["create_ticket"],
     {"ticket.create", "summary.draft", "review.submit", "publish.internal"}),
]


def main() -> int:
    from verify_pareto import enumerate_plans, pareto_front

    spec = tasks.helpdesk_spec()
    by_key = {a.key: a for a in spec.actions}
    ok = True
    for label, prefix, caps in CASES:
        state = dict(spec.initial)
        for k in prefix:
            state = apply_action(by_key[k], state)
        policy = Policy(caps)
        plans = enumerate_plans(spec, state, policy)
        got = minredo_search(spec, state, policy)
        print(f"\n== {label} ==")
        if not plans:
            print("  无解；minredo_search ->", got)
            ok &= got is None
            continue
        min_redos = min(p[3] for p in plans)
        cand = [p for p in plans if p[3] == min_redos]
        best_steps = min(p[0] for p in cand)
        best_cost = min(p[1] for p in cand if p[0] == best_steps)
        print(f"  穷举: 最少重做 {min_redos}，其中最优 (steps={best_steps}, cost={best_cost})")
        print(f"  本算法: redos={got['redos']} steps={got['steps']} cost={got['cost']}")
        good = (got["redos"] == min_redos and got["steps"] == best_steps
                and abs(got["cost"] - best_cost) < 1e-6)
        print(f"  一致: {good}")
        ok &= good
    print("\n结论:", "全部用例达到字典序最优" if ok else "存在不一致")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
