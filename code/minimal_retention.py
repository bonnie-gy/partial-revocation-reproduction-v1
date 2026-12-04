"""最小保留集（Minimal Retention Set）——部分撤权的对偶问题。v2 修正。

问题
----
给定能力集 C、目标 G、待撤候选集 R ⊆ C。
求 **最小保留集 K ⊆ R**：
  (a) G 在 (C \\ R) ∪ K 下可达；
  (b) K 是最小的（|K| 最小，且不可再删任一元素）。

v1 的错误
--------
v1 用"只剩 c 一条时能否活"逐条判定，这在**多个候选需要组合**时出错：
例如 L1、L2、provisional 三条，实际只需 {L1, L2}，但 v1 认为三条都必要。

v2 做法
-------
直接做**按大小递增的穷举**（R 通常很小，≤ 6 个），找最小可行的 K。
这是精确的，且与"最小保留集"的定义完全一致。

    python experiments/minimal_retention.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from expkit import tasks  # noqa: E402
from expkit.domain import DomainSpec, Policy, goal_met, apply_action, search  # noqa: E402


def reachable(spec, state, caps, depth=12) -> bool:
    if goal_met(spec.goal, state):
        return True
    return search(spec, dict(state), Policy(caps), spec.goal,
                  mode="steps", depth_cap=depth) is not None


def min_retention(spec, state, caps, candidates, depth=12):
    """精确求最小保留集：按 |K| 递增枚举，第一个可行的即最小。

    返回 (结果列表, 是否唯一)。多个同大小最小集时返回第一个并标记不唯一。
    """
    if not reachable(spec, state, caps, depth):
        return None, False
    base = caps - candidates
    cands = sorted(candidates)
    for r in range(len(cands) + 1):
        sols = [set(c) for c in itertools.combinations(cands, r)
                if reachable(spec, state, base | set(c), depth)]
        if sols:
            return sorted(sols[0]), len(sols) == 1
    return None, False


def verify(spec, state, caps, candidates, keep, depth=12) -> tuple[bool, str]:
    """独立验证：充分性 + 最小性。"""
    base = caps - candidates
    if not reachable(spec, state, base | set(keep), depth):
        return False, "充分性失败：保留集不足以完成任务"
    for c in keep:
        if reachable(spec, state, base | (set(keep) - {c}), depth):
            return False, f"最小性失败：去掉 {c} 仍可达"
    return True, "ok"


CASES = [
    ("helpdesk: 两条发布路径（平行）", "helpdesk",
     ["create_ticket", "draft_summary", "submit_review"],
     {"ticket.create", "summary.draft", "review.submit", "publish.external", "publish.internal"},
     {"publish.external", "publish.internal"}),
    ("claims: L1 与临时审批（平行）", "claims",
     ["open_case", "upload_doc", "assess"],
     {"claims.open", "claims.doc", "claims.assess",
      "claims.approve.l1", "claims.approve.provisional", "claims.approve.l2", "claims.pay"},
     {"claims.approve.l1", "claims.approve.provisional"}),
    ("claims: L1 与 L2（串行，必须都留）", "claims",
     ["open_case", "upload_doc", "assess"],
     {"claims.open", "claims.doc", "claims.assess",
      "claims.approve.l1", "claims.approve.l2", "claims.pay"},
     {"claims.approve.l1", "claims.approve.l2"}),
    ("claims: 三条审批能力作为候选", "claims",
     ["open_case", "upload_doc", "assess"],
     {"claims.open", "claims.doc", "claims.assess",
      "claims.approve.l1", "claims.approve.provisional", "claims.approve.l2", "claims.pay"},
     {"claims.approve.l1", "claims.approve.provisional", "claims.approve.l2"}),
]


def main() -> int:
    specs = {"helpdesk": tasks.helpdesk_spec(), "claims": tasks.claims_spec()}
    ok_all = True
    for label, dom, prefix, caps, cands in CASES:
        spec = specs[dom]
        by_key = {a.key: a for a in spec.actions}
        state = dict(spec.initial)
        for k in prefix:
            state = apply_action(by_key[k], state)

        keep, unique = min_retention(spec, state, caps, cands)
        valid, why = verify(spec, state, caps, cands, keep)
        print(f"\n== {label}")
        print(f"  候选: {sorted(cands)}")
        print(f"  最小保留集: {keep}  (唯一: {unique})")
        print(f"  独立验证: {why}")
        ok_all &= valid
    print("\n结论:", "P4 在全部用例成立（充分性+最小性均通过独立验证）"
          if ok_all else "存在不成立")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
