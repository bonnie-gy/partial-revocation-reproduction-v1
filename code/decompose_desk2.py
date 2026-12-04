"""在论文真实使用的 desk2 域上验证对象分解。

desk2 = 两张独立工单，目标 p1 ∧ p2。动作按 _1/_2 后缀天然分属两个对象，
且所有 pre 只引用本对象键（已核对），因此应可分解。

验证内容：
1. 多个起点态下，全局搜索 vs 分解求解 的步数与可达性一致
2. 量化分解带来的状态空间节省
3. 揭示一个必须如实报告的事实：含 update_* 的对象会让 version 无上界增长，
   因而单对象的状态空间本身不是有限的——分解把"笛卡尔积爆炸"降为"单对象有界部分 + 无界计数器"

    python experiments/decompose_desk2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from expkit import tasks  # noqa: E402
from expkit.domain import (Action, DomainSpec, Policy, apply_action,  # noqa: E402
                           goal_met, search, state_key)
from decomposition import decomposable  # noqa: E402


def object_of(key: str) -> str | None:
    if key.endswith("_1"):
        return "1"
    if key.endswith("_2"):
        return "2"
    return None


def split_goal(goal, obj: str):
    return tuple((k, v) for k, v in goal if k.endswith(obj))


def desk2_objects(spec: DomainSpec) -> dict[str, DomainSpec]:
    buckets: dict[str, list[Action]] = {}
    for a in spec.actions:
        o = object_of(a.key)
        if o is None:
            continue
        buckets.setdefault(o, []).append(a)
    return {o: DomainSpec(name=f"desk2_obj{o}", actions=tuple(acts),
                          goal=split_goal(spec.goal, o), initial=())
            for o, acts in buckets.items()}


def solve_decomposed_desk2(spec: DomainSpec, state: dict, policy: Policy):
    subs = desk2_objects(spec)
    plan: list[str] = []
    cur = dict(state)
    for o in sorted(subs):
        r = search(subs[o], cur, policy, subs[o].goal, mode="steps", depth_cap=8)
        if r is None:
            return None
        for a in r["actions"]:
            cur = apply_action(a, cur)
            plan.append(a.key)
    return plan if goal_met(spec.goal, cur) else None


def reach_limited(spec, depth: int) -> int:
    """在指定深度内可达的状态数（version 无界，故必须有深度界）。"""
    seen = {state_key(dict(spec.initial))}
    front = [dict(spec.initial)]
    for _ in range(depth):
        nxt = []
        for s in front:
            for a in spec.actions:
                try:
                    s2 = apply_action(a, s)
                except Exception:  # noqa: BLE001
                    continue
                k = state_key(s2)
                if k not in seen:
                    seen.add(k)
                    nxt.append(s2)
        if not nxt:
            break
        front = nxt
    return len(seen)


def main() -> int:
    spec = tasks.desk2_spec()
    caps = {c for a in spec.actions for c in a.needs}
    p = Policy(caps)

    print(f"desk2: 动作 {len(spec.actions)}；pre 检查可分解 = {decomposable(spec)}")
    subs = desk2_objects(spec)
    for o in sorted(subs):
        has_update = any(a.bumps_version for a in subs[o].actions)
        print(f"  对象 {o}: {len(subs[o].actions)} 动作, 含 update(版本无界) = {has_update}")

    # --- 步数一致性 ---
    states = [dict(spec.initial)]
    by_key = {a.key: a for a in spec.actions}
    for keys in (["create_1"],
                 ["create_1", "draft_1", "review_1"],
                 ["create_1", "draft_1", "review_1", "create_2"],
                 ["create_1", "draft_1", "review_1", "create_2", "draft_2", "review_2"]):
        s = dict(spec.initial)
        for k in keys:
            s = apply_action(by_key[k], s)
        states.append(s)

    print(f"\n{'起点(已提交)':46s} {'全局':>5s} {'分解':>5s} {'一致':>5s}")
    all_ok = True
    names = ["(initial)", "create_1", "create_1+draft_1+review_1",
             "…+create_2", "…两对象全部就绪"]
    for name, s in zip(names, states):
        g = search(spec, s, p, spec.goal, mode="steps", depth_cap=10)
        d = solve_decomposed_desk2(spec, s, p)
        gs = "-" if g is None else str(g["steps"])
        ds = "-" if d is None else str(len(d))
        ok = g is not None and d is not None and g["steps"] == len(d)
        if d:
            cur = dict(s)
            for k in d:
                cur = apply_action(by_key[k], cur)
            ok = ok and goal_met(spec.goal, cur)
        all_ok &= ok
        print(f"{name:46s} {gs:>5s} {ds:>5s} {str(ok):>5s}")

    # --- 状态空间对比（深度界 8，因 version 无界）---
    depth = 8
    full = reach_limited(spec, depth)
    sub_sizes = {o: reach_limited(s, depth) for o, s in sorted(subs.items())}
    print(f"\n深度 {depth} 内可达状态：全局 {full}；分解 {sub_sizes}；合计 {sum(sub_sizes.values())}")
    print(f"压缩比约 {full / sum(sub_sizes.values()):.1f}x")

    # --- 如实报告：含 update 的对象状态空间无界 ---
    print("\n注意：对象 1 含 update_1（bumps_version），version 无上界，")
    print("      故其状态空间本身不有限——分解把『笛卡尔积爆炸』降为")
    print("      『各对象有界部分 + 一个无界计数器』，后者需在部署中加上界或按需重置。")

    print("\n结论:", "desk2 上分解与全局同解" if all_ok else "存在不一致")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
