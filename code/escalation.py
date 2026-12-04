"""方向二：最小能力扩权闭包（Minimal Capability Escalation Set）。

问题：当前能力集 C 下无解时，不仅报告"无解"，还回答"最少需要补哪几条能力即可解"。

定义：
    给定状态 S、目标 G、当前能力 C，扩权闭包 E ⊆ 全部可用能力 \\ C，满足
      1) 存在性：在 C ∪ E 下 G 可达成；
      2) 最小性：任何真子集 E' ⊂ E 下 G 不可达成。

验证：域小，直接穷举所有能力子集，核对返回的 E 确实最小且唯一（在最小基数下可能有多个，报告全部）。

    python experiments/escalation.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from expkit import tasks  # noqa: E402
from expkit.domain import (DomainSpec, Policy, apply_action,  # noqa: E402
                           goal_met, search, state_key)


def solvable(spec: DomainSpec, state: dict, caps: set[str], depth: int = 10) -> bool:
    if goal_met(spec.goal, state):
        return True
    return search(spec, dict(state), Policy(caps), spec.goal, mode="steps", depth_cap=depth) is not None


def minimal_escalations(spec: DomainSpec, state: dict, caps: set[str],
                        all_caps: set[str], max_resolve: int = 10) -> list[frozenset]:
    """返回所有最小扩权集（可能多于一个）。"""
    missing = sorted(all_caps - caps)
    if solvable(spec, state, caps):
        return [frozenset()]                       # 已可解，无需扩权
    found: list[frozenset] = []
    for size in range(1, len(missing) + 1):
        if found:                                  # 已找到最小基数，不用再看更大的
            break
        for combo in itertools.combinations(missing, size):
            if solvable(spec, state, caps | set(combo), depth=max_resolve):
                found.append(frozenset(combo))
    return found


CASES = [
    ("helpdesk 双发布能力都被撤：应报需补 publish.internal（或 external）",
     "helpdesk",
     ["create_ticket", "draft_summary", "submit_review"],
     {"ticket.create", "summary.draft", "review.submit"}),
    ("helpdesk 只有评审能力缺失",
     "helpdesk",
     ["create_ticket", "draft_summary"],
     {"ticket.create", "summary.draft", "publish.internal"}),
    ("desk2 对外发布被撤：应报需补 publish.external 或改用 internal（已具）",
     "desk2",
     ["create_1", "draft_1", "review_1", "create_2", "draft_2", "review_2"],
     {"ticket.create", "summary.draft", "review.submit", "publish.external"}),
]


def main() -> int:
    specs = {
        "helpdesk": tasks.helpdesk_spec(),
        "desk2": tasks.desk2_spec(),
    }
    ok = True
    for label, dom, prefix, caps in CASES:
        spec = specs[dom]
        by_key = {a.key: a for a in spec.actions}
        state = dict(spec.initial)
        for k in prefix:
            state = apply_action(by_key[k], state)
        all_caps = {c for a in spec.actions for c in a.needs}
        esc = minimal_escalations(spec, state, caps, all_caps)
        print(f"\n== {label} ==")
        if not esc:
            print("  在全部能力下仍不可解（真无解）")
        elif esc == [frozenset()]:
            print("  当前已可解，无需扩权")
        else:
            print(f"  最小扩权集（{len(esc)} 个，大小 {len(next(iter(esc)))}）："
                  f"{[sorted(e) for e in esc]}")
        # 自洽性：每个报告的最小集都应可解，且缺任意一条即不可解
        for e in esc:
            if not e:
                continue
            if not solvable(spec, state, caps | set(e)):
                print(f"    ✗ {sorted(e)} 并集后仍不可解")
                ok = False
            for c in e:
                if solvable(spec, state, caps | (set(e) - {c})):
                    print(f"    ✗ {sorted(e)} 的子集（去掉 {c}）已可解，不最小")
                    ok = False
    print("\n结论:", "全部最小扩权集自洽" if ok else "存在不自洽")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
