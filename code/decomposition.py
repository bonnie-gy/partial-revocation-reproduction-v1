"""思路一：用"对象分解"打破指数界。

观察：命题 3 的指数来自"可达状态集 = 各对象状态的笛卡尔积"。
但若目标也是可分解的（每个对象各自达成），则续行问题可以**逐对象独立求解**，
再拼接，复杂度从 O(6^k) 降到 O(k · 6)。

本模块验证这个分解在"无跨对象前置条件"时是精确的（与全局搜索同解）。

    python experiments/decomposition.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from expkit.domain import Action, DomainSpec, Policy, apply_action, goal_met, search, state_key


def k_object(k: int, cross_dep: bool = False) -> DomainSpec:
    """k 个对象；cross_dep=True 时给第 i 个对象加一条前向依赖（制造不可分解）。"""
    acts = []
    for i in range(1, k + 1):
        acts += [
            Action(f"create_{i}", (), pre=((f"t{i}", "is", False),),
                   sets=((f"t{i}", True),), cost=1.0),
            Action(f"draft_{i}", (), pre=((f"t{i}", "is", True),), produces=f"d{i}", cost=1.0),
            Action(f"pub_{i}", (), pre=((f"d{i}_v", "eq_version", None),),
                   sets=((f"p{i}", True),), cost=1.0),
        ]
    if cross_dep and k >= 2:
        # 对象 2 的发布需要对象 1 已发布：跨对象依赖，不可分解
        acts.append(Action("pub_2", (), pre=((f"d2_v", "eq_version", None),
                                              ("p1", "is", True)),
                           sets=(("p2", True),), cost=1.0))
        acts = [a for a in acts if not (a.key == "pub_2" and "p1" not in str(a.pre))]
    goal = tuple((f"p{i}", True) for i in range(1, k + 1))
    return DomainSpec(name=f"k{k}", actions=tuple(acts), goal=goal, initial=())


def objects_of(spec: DomainSpec) -> dict[str, list[Action]]:
    """按动作键后缀归属对象：create_1/draft_1/pub_1 -> 对象 1。"""
    out: dict[str, list[Action]] = {}
    for a in spec.actions:
        idx = a.key.rsplit("_", 1)[-1]
        out.setdefault(idx, []).append(a)
    return out


def decomposable(spec: DomainSpec) -> bool:
    """粗糙判据：若某动作的 pre 引用了其它对象的键，则不可分解。"""
    for a in spec.actions:
        idx = a.key.rsplit("_", 1)[-1]
        for (k, _, _v) in a.pre:
            other = k.rstrip("_v").rstrip("0123456789").rstrip("_")
            num = "".join(ch for ch in k if ch.isdigit())
            if num and num != idx:
                return False
    return True


def solve_decomposed(spec: DomainSpec, state: dict, policy: Policy) -> list[str] | None:
    """按对象独立求解后拼接；不可分解则返回 None。"""
    if not decomposable(spec):
        return None
    plan_all: list[str] = []
    cur = dict(state)
    for idx, acts in sorted(objects_of(spec).items()):
        sub = DomainSpec(name=f"sub{idx}", actions=tuple(acts),
                         goal=tuple((k, v) for k, v in spec.goal if k.endswith(idx)),
                         initial=())
        r = search(sub, cur, policy, sub.goal, mode="steps")
        if r is None:
            return None
        for a in r["actions"]:
            cur = apply_action(a, cur)
            plan_all.append(a.key)
    return plan_all if goal_met(spec.goal, cur) else None


def main() -> int:
    policy_caps = {"x"}  # 所有动作 needs 为空，任意能力集即可
    print(f'{"k":>3} {"全局解步数":>10} {"分解解步数":>10} {"一致":>6} {"可分解":>8}')
    for k in range(1, 7):
        spec = k_object(k)
        p = Policy(policy_caps)
        g = search(spec, dict(spec.initial), p, spec.goal, mode="steps", depth_cap=4 * k)
        d = solve_decomposed(spec, dict(spec.initial), p)
        gs = "None" if g is None else str(g["steps"])
        ds = "None" if d is None else str(len(d))
        ok = (g is not None) and (d is not None) and (g["steps"] == len(d))
        print(f'{k:>3} {gs:>10} {ds:>10} {str(ok):>6} {str(decomposable(spec)):>8}')

    print("\n不可分解情形（对象 2 依赖对象 1）：")
    spec = k_object(3, cross_dep=True)
    p = Policy(policy_caps)
    print("  decomposable =", decomposable(spec),
          "| 分解求解 ->", solve_decomposed(spec, dict(spec.initial), p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
