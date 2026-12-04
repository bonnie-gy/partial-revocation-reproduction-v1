"""部分撤权的实验：对每个域的全部可达状态 × 全部候选组，统计
  - 可行撤销方案数（撤一部分仍可达的组合数）
  - 不可行（必须全撤或全留）的情形
  - 最小保留集大小的分布

零模型调用，纯确定性。输出供论文 §4 使用。

    python experiments/exp_partial_revocation.py
"""
from __future__ import annotations

import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from expkit import tasks  # noqa: E402
from expkit.domain import Policy, apply_action, goal_met, search, state_key  # noqa: E402
from minimal_retention import min_retention  # noqa: E402

RUNS = HERE / "runs"


def reachable_states(spec, limit=200):
    seen = {state_key(dict(spec.initial)): dict(spec.initial)}
    front = [dict(spec.initial)]
    for _ in range(5):
        nxt = []
        for s in front:
            for a in spec.actions:
                try:
                    s2 = apply_action(a, s)
                except Exception:  # noqa: BLE001
                    continue
                k = state_key(s2)
                if k not in seen:
                    seen[k] = s2
                    nxt.append(s2)
                    if len(seen) >= limit:
                        return list(seen.values())
        if not nxt:
            break
        front = nxt
    return list(seen.values())


def reachable(spec, state, caps, depth=12):
    if goal_met(spec.goal, state):
        return True
    return search(spec, dict(state), Policy(caps), spec.goal,
                  mode="steps", depth_cap=depth) is not None


def main():
    specs = {
        "helpdesk": tasks.helpdesk_spec(),
        "desk2": tasks.desk2_spec(),
        "claims": tasks.claims_spec(),
        "procure": tasks.procure_spec(),
    }
    result = {}
    for name, spec in specs.items():
        caps_all = {c for a in spec.actions for c in a.needs}
        groups = defaultdict(list)
        for c in caps_all:
            groups[c.rsplit(".", 1)[0]].append(c)
        cand_groups = [sorted(v) for v in groups.values() if 2 <= len(v) <= 3]

        states = reachable_states(spec)
        keep_sizes = Counter()
        total = 0
        partial_possible = 0     # 存在"撤了一部分仍可达"的方案
        all_or_nothing = 0       # 只有全留才行（撤任何一条都不行）
        for s in states:
            if not reachable(spec, s, caps_all):
                continue
            for cands in cand_groups:
                keep, unique = min_retention(spec, s, caps_all, set(cands))
                if keep is None:
                    continue
                total += 1
                keep_sizes[len(keep)] += 1
                if len(keep) == len(cands):
                    all_or_nothing += 1
                else:
                    partial_possible += 1
        result[name] = {
            "candidate_groups": cand_groups,
            "states": len(states),
            "cases": total,
            "partial_possible": partial_possible,
            "all_or_nothing": all_or_nothing,
            "keep_size_hist": dict(sorted(keep_sizes.items())),
        }
        print(f"\n== {name}")
        print(f"  可达状态 {len(states)}，候选组 {cand_groups}")
        print(f"  检验 {total} 例：可部分撤 {partial_possible}，只能全留 {all_or_nothing}")
        print(f"  最小保留集大小分布: {dict(sorted(keep_sizes.items()))}")

    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "partial_revocation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {RUNS / 'partial_revocation.json'}")


if __name__ == "__main__":
    main()
