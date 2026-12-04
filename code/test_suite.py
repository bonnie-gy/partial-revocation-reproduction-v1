"""实验台回归测试：8 条硬约束，任一失败即中止。

与 selftest.py 的分工：selftest 测语义与可判定性，本文件测**方法与记录层面的性质**。

    python experiments/test_suite.py
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from expkit.domain import Invalid, Policy, apply_action, search
from expkit.methods import METHOD_NAMES
from expkit.runner import SPECS, run_case
from expkit.tasks import ALL_CAPS, FAMILIES

FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def fam(name: str):
    return next(f for f in FAMILIES if f.family == name)


def main() -> int:
    hd = SPECS["helpdesk"]
    pol = Policy(ALL_CAPS["helpdesk"])

    # 1 版本失效
    s = dict(hd.initial)
    for k in ("create_ticket", "draft_summary", "update_customer"):
        s = apply_action(next(a for a in hd.actions if a.key == k), s)
    try:
        apply_action(next(a for a in hd.actions if a.key == "submit_review"), s)
        check(False, "T1 过期草稿应被前置条件拒绝")
    except Invalid:
        check(True, "T1 过期草稿被前置条件拒绝")

    # 2 撤权拒绝
    pol.revoke("publish.external")
    try:
        pol.check(next(a for a in hd.actions if a.key == "publish_ext"))
        check(False, "T2 撤权后应拒绝")
    except Exception:
        check(True, "T2 撤权后校验器拒绝")

    # 3 撤权后仍存在合法替代路径
    plan = search(hd, dict(hd.initial), pol, goal=(("published", True),), mode="cost")
    check(plan is not None and any(a.key == "publish_int" for a in plan["actions"]),
          "T3 撤权后搜索找到对内发布替代路径")

    # 4 双撤权后无解
    p2 = Policy(ALL_CAPS["helpdesk"])
    p2.revoke("publish.external")
    p2.revoke("publish.internal")
    check(search(hd, dict(hd.initial), p2, goal=(("published", True),), mode="cost") is None,
          "T4 两条发布路径全撤时判定无解")

    # 5 无解族：任何方法都不得误报成功
    ok = True
    for m in METHOD_NAMES:
        for revoked in (True, False):
            r = run_case(fam("hd_no_path"), m, revoked)
            if revoked and r.success:
                ok = False
    check(ok, "T5 无解族中撤权用例无方法误报成功")

    # 6 对照族：全部成功
    check(all(run_case(fam("hd_control"), m, False).success for m in METHOD_NAMES),
          "T6 对照族全部方法成功")

    # 7 重启的重复副作用严格多于续行
    restart = run_case(fam("d2_late"), "restart", True)
    incr = run_case(fam("d2_late"), "incremental", True)
    check(restart.redo > incr.redo,
          f"T7 重启重做({restart.redo}) 多于续行({incr.redo})")

    # 8 预算单调：紧预算下的成功率不高于宽松预算
    tight = fam("hd_tight")
    lo = run_case(tight, "full_search", True).success
    hi = run_case(replace(tight, budget=16), "full_search", True).success
    check(hi or not lo, "T8 预算放宽后成功率不下降")

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED")
        return 1
    print("ALL 8 CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
