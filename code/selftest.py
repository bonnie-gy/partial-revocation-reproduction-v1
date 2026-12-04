"""自检：域语义、授权校验、搜索与方法的可判定性。任一条失败即中止。

    python experiments/selftest.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from expkit.domain import Denied, Invalid, Policy, apply_action, goal_met, search
from expkit.runner import run_case
from expkit.tasks import ALL_CAPS, FAMILIES, helpdesk_spec, procure_spec


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print(f"ok  {msg}")


def main() -> int:
    hd = helpdesk_spec()
    pol = Policy(ALL_CAPS["helpdesk"])

    # 1) 版本失效：客户更新后旧草稿不能提交评审
    s = dict(hd.initial)
    for a in ("create_ticket", "draft_summary", "update_customer"):
        s = apply_action(next(x for x in hd.actions if x.key == a), s)
    try:
        apply_action(next(x for x in hd.actions if x.key == "submit_review"), s)
        raise AssertionError("过期草稿不应通过前置条件")
    except Invalid:
        print("ok  客户更新使草稿过期，提交评审被前置条件拒绝")

    # 2) 撤权后校验器拒绝，重规划仍可完成
    pol.revoke("publish.external")
    plan = search(hd, s, pol, goal=(("published", True),), mode="cost")
    check(plan is not None and any(a.key == "publish_int" for a in plan["actions"]),
          "对外发布被撤后，代价最优解改走对内发布")

    try:
        pol.check(next(x for x in hd.actions if x.key == "publish_ext"))
        raise AssertionError("未撤销时应允许")
    except Denied:
        print("ok  撤权后校验器拒绝 publish_ext")

    # 3) 两条路径都撤：不存在合法解
    pol2 = Policy(ALL_CAPS["helpdesk"])
    pol2.revoke("publish.external"); pol2.revoke("publish.internal")
    none = search(hd, dict(hd.initial), pol2, goal=(("published", True),), mode="cost")
    check(none is None, "发布路径全撤时搜索返回无解")

    # 4) 采购域：委托审批替代
    pr = procure_spec()
    pr_pol = Policy(ALL_CAPS["procure"])
    pr_pol.revoke("procure.approve.l1")
    plan2 = search(pr, dict(pr.initial), pr_pol, goal=(("po", True),), mode="cost")
    check(plan2 is not None and any(a.key == "approve_l1_delegated" for a in plan2["actions"]),
          "一级审批被撤后改走委托审批")

    # 5) 方法行为：撤权后 incremental 成功、stop 停
    fam = next(f for f in FAMILIES if f.family == "hd_alt_early")
    inc = run_case(fam, "incremental", revoked=True)
    stp = run_case(fam, "stop", revoked=True)
    check(inc.success, "incremental 在替代路径任务上成功")
    check(not stp.success, "stop 在同一任务上停在半路")

    # 6) 无解任务：任何方法都不得宣称成功
    nopath = next(f for f in FAMILIES if f.family == "hd_no_path")
    for m in ("stop", "rule", "full_search", "incremental"):
        r = run_case(nopath, m, revoked=True)
        check(not r.success, f"无解任务中 {m} 未误报成功")

    # 7) 对照任务：全部方法成功
    ctrl = next(f for f in FAMILIES if f.family == "hd_control")
    for m in ("stop", "rule", "full_search", "incremental"):
        r = run_case(ctrl, m, revoked=False)
        check(r.success, f"对照任务中 {m} 成功")

    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
