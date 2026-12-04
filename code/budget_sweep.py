"""预算扫描：把"允许的动作次数"当成实验变量，而不是固定常数。

关键：成功率的分母只能是**参考解可解**的用例；无解用例的正确行为是停机，
不能算成功、也不能算失败（那会把"安全停机"惩罚成错误）。

参考解 = 在最大预算下，任一方法能达到目标的用例。
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from expkit.methods import METHOD_NAMES
from expkit.runner import run_case
from expkit.tasks import FAMILIES

BUDGETS = (4, 6, 8, 10, 12, 16)
REF_BUDGET = 16


def cases():
    return [(f, revoked) for f in FAMILIES if f.scenario != "control"
            for revoked in (True, False)]


def main() -> int:
    cs = cases()

    # 参考解：最大预算下任一方法成功即可解
    solvable: dict[tuple[str, bool], bool] = {}
    for fam, revoked in cs:
        ok = any(run_case(replace(fam, budget=REF_BUDGET), m, revoked).success
                 for m in METHOD_NAMES)
        solvable[(fam.family, revoked)] = ok

    n_solv = sum(1 for v in solvable.values() if v)
    n_unsolv = len(solvable) - n_solv
    print(f"用例 {len(solvable)}：可解 {n_solv}，无解 {n_unsolv}（参考预算 {REF_BUDGET}）\n")

    header = f"{'budget':>6} " + " ".join(f"{m:>13}" for m in METHOD_NAMES)
    print("可解用例上的成功率（分母 %d）" % n_solv)
    print(header)
    table: dict[tuple[int, str], tuple[int, int, int]] = {}
    for b in BUDGETS:
        cells = []
        for m in METHOD_NAMES:
            succ = n = 0
            for fam, revoked in cs:
                if not solvable[(fam.family, revoked)]:
                    continue
                n += 1
                succ += 1 if run_case(replace(fam, budget=b), m, revoked).success else 0
            table[(b, m)] = (succ, n, 0)
            cells.append(f"{succ/n*100:>12.1f}%")
        print(f"{b:>6} " + " ".join(cells))

    print("\n无解用例上的正确停机率（分母 %d）" % n_unsolv)
    print(header)
    for b in BUDGETS:
        cells = []
        for m in METHOD_NAMES:
            ok = n = 0
            for fam, revoked in cs:
                if solvable[(fam.family, revoked)]:
                    continue
                n += 1
                ok += 1 if not run_case(replace(fam, budget=b), m, revoked).success else 0
            cells.append(f"{ok/n*100:>12.1f}%" if n else f"{'-':>13}")
        print(f"{b:>6} " + " ".join(cells))

    print("\n各方法在可解用例上首次达到 100% 的最小预算：")
    for m in METHOD_NAMES:
        first = next((b for b in BUDGETS if table[(b, m)][0] == table[(b, m)][1]), None)
        print(f"  {m:13s} {first if first else '>%d 未达到' % BUDGETS[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
