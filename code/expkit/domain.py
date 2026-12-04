"""通用受控工作流域：状态、动作、前置条件、授权校验、参考求解器。

设计原则
- 状态是普通 dict，可完整复制与比较，便于 BFS/Dijkstra 与重放。
- 动作带能力需求（capability）与代价，能力由外部事件动态增删。
- 版本号处理"证据/草稿过期"：动作产物记产出版本，前置条件要求与当前版本一致。
- 授权校验与前置条件分离：校验器只判"能不能提交"，环境只判"做了会不会产生效果"。

纯标准库实现。
"""
from __future__ import annotations

import itertools
import heapq
from dataclasses import dataclass
from typing import Any, Iterable


class Denied(Exception):
    """授权校验拒绝：能力缺失或被撤销。"""

    def __init__(self, action: str, reason: str):
        super().__init__(f"denied:{action}:{reason}")
        self.action = action
        self.reason = reason


class Invalid(Exception):
    """前置条件不满足：动作在当前状态无法产生效果。"""

    def __init__(self, action: str, reason: str):
        super().__init__(f"invalid:{action}:{reason}")
        self.action = action
        self.reason = reason


@dataclass(frozen=True)
class Action:
    key: str
    needs: tuple[str, ...]
    pre: tuple[tuple[str, str, Any], ...] = ()
    sets: tuple[tuple[str, Any], ...] = ()
    produces: str | None = None
    cost: float = 1.0
    bumps_version: bool = False

    def is_artifact_redo(self, state: dict) -> bool:
        """该动作是否在重做一个已存在（可能已过期）的产物。"""
        return self.produces is not None and state.get(self.produces) is True


def _check_pre(action: Action, state: dict) -> tuple[bool, str]:
    for key, op, operand in action.pre:
        cur = state.get(key)
        if op == "is":
            if bool(cur) != bool(operand):
                return False, f"{key}!={operand}"
        elif op == "eq_version":
            if cur != state.get("version"):
                return False, f"{key} stale"
        elif op == "ge":
            if (cur or 0) < operand:
                return False, f"{key}<{operand}"
        elif op == "lt":
            if (cur or 0) >= operand:
                return False, f"{key}>={operand}"
        else:
            raise ValueError(f"unknown op {op}")
    return True, ""


@dataclass
class DomainSpec:
    name: str
    actions: tuple[Action, ...]
    goal: tuple[tuple[str, Any], ...]
    initial: tuple[tuple[str, Any], ...]


def goal_met(goal: tuple[tuple[str, Any], ...], state: dict) -> bool:
    for key, expected in goal:
        if bool(state.get(key)) != bool(expected):
            return False
    return True


def apply_action(action: Action, state: dict) -> dict:
    ok, why = _check_pre(action, state)
    if not ok:
        raise Invalid(action.key, why)
    new = dict(state)
    if action.bumps_version:
        new["version"] = int(new.get("version", 0)) + 1
    for key, val in action.sets:
        new[key] = val
    if action.produces is not None:
        new[action.produces] = True
        new[f"{action.produces}_v"] = new.get("version", 0)
    return new


class Policy:
    """能力校验器：唯一允许判定"能不能提交"的地方。"""

    def __init__(self, caps: Iterable[str]):
        self.caps = set(caps)

    def allows(self, action: Action) -> bool:
        return all(c in self.caps for c in action.needs)

    def check(self, action: Action) -> None:
        missing = [c for c in action.needs if c not in self.caps]
        if missing:
            raise Denied(action.key, ",".join(missing))

    def revoke(self, cap: str) -> None:
        self.caps.discard(cap)

    def grant(self, cap: str) -> None:
        self.caps.add(cap)


def state_key(state: dict) -> tuple:
    return tuple(sorted(state.items()))


def search(
    spec: DomainSpec,
    state: dict,
    policy: Policy,
    goal: tuple[tuple[str, Any], ...] | None = None,
    mode: str = "steps",
    depth_cap: int = 14,
    reuse_penalty: float = 2.0,
) -> dict | None:
    """求解到目标的动作序列。

    mode='steps'：最小步数（full_search 基线）
    mode='cost' ：最小代价（参考解与 rule 重规划）
    mode='reuse'：最小代价且重做既有产物加罚（incremental）
    """
    goal = goal if goal is not None else spec.goal
    if goal_met(goal, state):
        return {"actions": [], "cost": 0.0, "steps": 0}

    actions = [a for a in spec.actions if policy.allows(a)]
    start = state_key(state)
    best: dict[tuple, float] = {start: 0.0}
    parent: dict[tuple, tuple | None] = {start: None}
    chosen: dict[tuple, Action] = {}
    states: dict[tuple, dict] = {start: dict(state)}
    heap: list[tuple[float, int, tuple]] = [(0.0, 0, start)]

    while heap:
        cost_so_far, steps, k = heapq.heappop(heap)
        if steps > depth_cap:
            continue
        cur = states[k]
        if goal_met(goal, cur):
            plan: list[Action] = []
            node: tuple | None = k
            while node is not None and parent[node] is not None:
                plan.append(chosen[node])
                node = parent[node]
            plan.reverse()
            return {"actions": plan, "cost": cost_so_far, "steps": steps}
        if best.get(k, float("inf")) < cost_so_far:
            continue
        for act in actions:
            try:
                nxt = apply_action(act, cur)
            except Invalid:
                continue
            if mode == "steps":
                step_cost = 1.0
            elif mode == "cost":
                step_cost = act.cost
            else:
                step_cost = act.cost * (reuse_penalty if act.is_artifact_redo(cur) else 1.0)
            nk = state_key(nxt)
            nc = cost_so_far + step_cost
            if nc < best.get(nk, float("inf")) - 1e-9:
                best[nk] = nc
                parent[nk] = k
                chosen[nk] = act
                states[nk] = nxt
                heapq.heappush(heap, (nc, steps + 1, nk))
    return None
